"""Fenced checkpoints for a private upload. Never persist a plaintext session URL."""
from cryptography.fernet import Fernet, InvalidToken
import sqlalchemy as sa

from app.domain.base import utc_now
from app.storage import tables as t
from app.storage.publishing_dispatch import ClaimLost
from app.storage.publishing_service import authorization_error
from app.storage.resource_service import time_us


class PreparationJournal:
    def __init__(self, repository, platform, clock, *, instagram_owner=None):
        self.engine, self.platform, self.clock = repository.engine, platform, clock
        self.instagram_owner = instagram_owner

    def _current(self, db, operation, *, sending=False):
        x, d, r = t.publishing_dispatch, t.publishing_deliveries, t.publishing_reservations
        now = time_us(self.clock())
        active = sa.select(x.c.delivery_id).select_from(x.join(d).join(r)).where(
            x.c.delivery_id == operation.delivery_id, x.c.claim_id == operation.claim_id,
            x.c.lease_expires_us > now, r.c.account_id == operation.account.account_id,
            r.c.platform == self.platform, r.c.sha256 == operation.sha256)
        if sending:
            active = active.where(x.c.operation_id == operation.id, d.c.state == "sending", r.c.scheduled_us <= now)
        else:
            active = active.where(x.c.operation_id.is_(None), d.c.state.in_(("queued", "retrying")))
        if not operation.claim_id or not db.scalar(active):
            raise ClaimLost()

    def permitted(self, operation, *, sending=False):
        """Check the lease, global switch and connected account immediately before a write."""
        c, a = t.publishing_control, t.publishing_accounts
        with self.engine.connect() as db:
            db.exec_driver_sql("BEGIN")
            self._current(db, operation, sending=sending)
            return (db.scalar(sa.select(c.c.paused).where(c.c.id == 1)) is False and
                    authorization_error(db, operation, instagram_owner=self.instagram_owner) is None and
                    db.scalar(sa.select(a.c.account_id).where(a.c.platform == self.platform)) == operation.account.account_id)


class UploadJournal(PreparationJournal):
    def __init__(self, repository, *, key, clock=utc_now, instagram_owner=None):
        super().__init__(repository, "youtube", clock, instagram_owner=instagram_owner)
        self.cipher = Fernet(key)

    def load(self, delivery_id):
        u = t.publishing_uploads
        with self.engine.connect() as db:
            return db.execute(sa.select(u).where(u.c.delivery_id == delivery_id)).one_or_none()

    def session(self, row):
        prefix = (row.delivery_id + ":").encode()
        try:
            secret = self.cipher.decrypt(row.session)
        except InvalidToken:
            return None
        if secret.startswith(prefix):
            return secret[len(prefix):].decode()
        return None

    def begin(self, operation, session):
        sealed = self.cipher.encrypt((operation.delivery_id + ":" + session).encode())
        with self.engine.begin() as db:
            db.exec_driver_sql("BEGIN IMMEDIATE")
            self._current(db, operation)
            db.execute(t.publishing_uploads.insert().values(delivery_id=operation.delivery_id, session=sealed))

    def accepted(self, operation, video_id):
        u = t.publishing_uploads
        with self.engine.begin() as db:
            db.exec_driver_sql("BEGIN IMMEDIATE")
            self._current(db, operation)
            if db.execute(u.update().where(u.c.delivery_id == operation.delivery_id, u.c.video_id.is_(None))
                          .values(session=None, video_id=video_id)).rowcount != 1:
                raise ClaimLost()
