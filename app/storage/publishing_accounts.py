"""One active grant per platform in the single-owner workspace."""
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
import secrets

from cryptography.fernet import Fernet
import sqlalchemy as sa

from app.domain.base import new_id, utc_now
from app.domain.hashing import digest
from app.domain.publishing import PublishingAccount
from app.domain.publishing_delivery import ProviderReply
from app.publisher.oauth import Grant, SCOPES
from app.storage.repository import StoreError
from app.storage.resource_service import time_us
from app.storage.tables import publishing_accounts as accounts, publishing_logins as logins, publishing_originals


@dataclass(frozen=True)
class OwnerSession:
    owner_id: str
    session_id: str = field(repr=False)


def denied():
    return StoreError("publishing_callback_invalid", "Restart account connection from the owner session.", 403)


def unavailable():
    return StoreError("publishing_reconnect_required", "Reconnect the selected publishing account.", 409)


class AccountService:
    def __init__(self, repository, clients, *, key, clock=utc_now):
        if any(name not in SCOPES or client.platform != name for name, client in clients.items()):
            raise ValueError("Unexpected publishing platform")
        self.engine, self.clients, self.clock = repository.engine, clients, clock
        self.cipher = Fernet(key)

    @contextmanager
    def _write(self):
        with self.engine.begin() as db:
            db.exec_driver_sql("BEGIN IMMEDIATE")
            yield db

    def start(self, session, platform, redirect):
        if platform not in self.clients:
            raise denied()
        state = secrets.token_urlsafe(32)
        with self._write() as db:
            db.execute(logins.delete().where(logins.c.platform == platform))
            db.execute(logins.insert().values(platform=platform, state_hash=digest(state),
                session_hash=digest([session.owner_id, session.session_id]), redirect_uri=redirect,
                expires_us=time_us(self.clock() + timedelta(minutes=10)), claimed=False))
        return self.clients[platform].authorize(redirect, state)

    def finish(self, session, platform, redirect, state, code):
        if platform not in self.clients:
            raise denied()
        login = sa.and_(logins.c.platform == platform, logins.c.state_hash == digest(state),
            logins.c.session_hash == digest([session.owner_id, session.session_id]),
            logins.c.redirect_uri == redirect)
        with self._write() as db:
            if db.execute(logins.update().where(login, logins.c.claimed.is_(False),
                    logins.c.expires_us > time_us(self.clock())).values(claimed=True)).rowcount != 1:
                raise denied()
        # Never hold the SQLite writer during an identity or token request.
        if not code:
            raise denied()
        try:
            grant = self.clients[platform].exchange(code, redirect)
            if grant.expires_at is not None and grant.expires_at <= self.clock():
                raise ValueError()
        except Exception:
            raise unavailable() from None
        with self._write() as db:
            if db.execute(logins.delete().where(login, logins.c.expires_us > time_us(self.clock()))).rowcount != 1:
                raise denied()
            previous = db.execute(sa.select(accounts).where(accounts.c.platform == platform)).one_or_none()
            if previous and previous.owner_id != session.owner_id:
                raise denied()
            db.execute(accounts.delete().where(accounts.c.platform == platform))
            db.execute(accounts.insert().values(platform=platform, owner_id=session.owner_id,
                account_id=grant.account_id, **self._seal(session.owner_id, platform, grant)))
        if previous and previous.account_id != grant.account_id:
            return self._revoke(previous)
        return True

    def _seal(self, owner, platform, grant):
        context = digest([owner, platform, grant.account_id]).encode()
        encrypted = self.cipher.encrypt(context + grant.model_dump_json().encode())
        return dict(credentials=encrypted, version=new_id(), display_name=grant.display_name)

    def _open(self, row):
        payload = self.cipher.decrypt(row.credentials)
        prefix = digest([row.owner_id, row.platform, row.account_id]).encode()
        if not payload.startswith(prefix):
            raise ValueError()
        return Grant.model_validate_json(payload[len(prefix):])

    def identities(self, owner):
        with self.engine.connect() as db:
            fields = accounts.c
            return [dict(row) for row in db.execute(sa.select(fields.platform, fields.account_id, fields.display_name)
                .where(fields.owner_id == owner).order_by(fields.platform)).mappings()]

    def _revoke(self, row):
        try:
            return self.clients[row.platform].revoke(self._open(row))
        except Exception:
            return False

    def remove(self, owner, platform=None, *, enabled_only=False):
        if enabled_only and platform not in self.clients:
            raise denied()
        # Remove locally even if the provider cannot confirm remote revocation.
        with self._write() as db:
            condition = accounts.c.owner_id == owner
            if platform is None:
                db.execute(publishing_originals.delete().where(publishing_originals.c.owner_id == owner))
                db.execute(logins.delete())
            else:
                condition &= accounts.c.platform == platform
                db.execute(logins.delete().where(logins.c.platform == platform))
            removed = db.execute(sa.select(accounts).where(condition)).all()
            db.execute(accounts.delete().where(condition))
        return {"manual_revocation_required": [row.platform for row in removed if not self._revoke(row)]}

    def credential(self, owner, account: PublishingAccount):
        selected = sa.and_(accounts.c.owner_id == owner, accounts.c.platform == account.platform,
                           accounts.c.account_id == account.account_id)
        with self.engine.connect() as db:
            row = db.execute(sa.select(accounts).where(selected)).one_or_none()
        if row is None:
            raise unavailable()
        try:
            grant = self._open(row)
            checked = self.clients[account.platform].usable_grant(grant, self.clock())
            if checked.account_id != account.account_id:
                raise ValueError()
        except Exception:
            raise unavailable() from None
        current = sa.and_(selected, accounts.c.version == row.version)
        if checked != grant:
            with self._write() as db:
                if db.execute(accounts.update().where(current)
                        .values(**self._seal(owner, account.platform, checked))).rowcount != 1:
                    raise unavailable()
        elif checked is not grant:
            with self.engine.connect() as db:
                if db.execute(sa.select(accounts.c.version).where(current)).scalar_one_or_none() is None:
                    raise unavailable()
        return checked.access_token


class ConnectedProvider:
    """Resolve only the immutable account on the operation, including reconciliation."""
    def __init__(self, service, owner, adapter):
        self.service, self.owner, self.adapter = service, owner, adapter
        if callable(getattr(adapter, "prepare", None)):
            self.prepare = lambda operation, object_id: self._call(adapter.prepare, operation, object_id)

    def _call(self, method, operation, *args):
        try:
            token = self.service.credential(self.owner, operation.account)
        except StoreError:
            return ProviderReply(outcome="account_unavailable")
        return method(operation, *args, access_token=token)

    def send(self, operation, object_id):
        return self._call(self.adapter.send, operation, object_id)

    def check(self, operation):
        return self._call(self.adapter.check, operation)
