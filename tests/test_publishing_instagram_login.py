"""Verify the opt-in Unified Login credential path with disposable Meta responses."""
from datetime import timedelta
from io import BytesIO
from urllib.parse import parse_qs, urlsplit

from cryptography.fernet import Fernet
import pytest

from app.api.publishing import PREFIX
from app.domain.publishing import PublishingAccount
from app.publisher import instagram_login
from app.publisher.instagram_login import InstagramUnifiedLogin, graph_get
from app.storage import tables
from app.storage.publishing_accounts import AccountService, OwnerSession
from app.storage.repository import StoreError
from test_publishing_queue import Clock, repo, rows


class MetaFixture:
    app_id, config_id, account_id, business_id = "10011", "10012", "10013", "10014"
    secret, token = "private-app-fixture", "private-suat-fixture"
    code = "private-callback-fixture"

    def __init__(self, origin="https://owner.invalid"):
        self.redirect = origin + PREFIX + "/instagram/callback"
        self.clock, self.exchanges = Clock(), 0
        self.details = {"app_id": self.app_id, "type": "SYSTEM_USER", "is_valid": True, "expires_at": 0,
                        "scopes": ["public_profile", "instagram_basic", "instagram_content_publish"],
                        "granular_scopes": [{"scope": "instagram_content_publish", "target_ids": [self.account_id]}],
                        "user_id": "10015"}
        self.business = {"id": "10015", "client_business_id": self.business_id}
        self.assigned = {"data": [{"id": self.account_id, "username": "reel_fixture"}]}

    def client(self):
        return InstagramUnifiedLogin(self.app_id, self.config_id, self.account_id, self.secret, self, self.clock)

    def __call__(self, path, *, params, bearer=None):
        if path == "oauth/access_token":
            assert params == {"client_id": self.app_id, "client_secret": self.secret,
                              "redirect_uri": self.redirect, "code": self.code} and bearer is None
            self.exchanges += 1
            return {"access_token": self.token}
        if path == "debug_token":
            assert bearer == f"{self.app_id}|{self.secret}" and params == {"input_token": self.token}
            return {"data": self.details}
        assert bearer == self.token
        if path == "me":
            assert params == {"fields": "client_business_id"}
            return self.business
        assert path == "me/assigned_instagram_accounts" and params == {"fields": "id,username", "limit": 2}
        return self.assigned


@pytest.mark.parametrize(("section", "field", "value"), [
    ("details", "is_valid", False), ("details", "app_id", "111"), ("details", "type", "USER"),
    ("details", "scopes", ["instagram_basic"]),
    ("details", "scopes", ["instagram_basic", "instagram_content_publish", "ads_management"]),
    ("details", "granular_scopes", [{"scope": "instagram_content_publish", "target_ids": ["111"]}]),
    ("details", "expires_at", 1), ("details", "data_access_expires_at", 1),
    ("business", "client_business_id", ""), ("business", "id", "111"),
    ("assigned", "data", []), ("assigned", "data", [{"id": "111", "username": "another"}]),
    ("assigned", "data", [{"id": "10013", "username": "one"}, {"id": "111", "username": "another"}]),
    ("assigned", "paging", {"next": "https://graph.facebook.com/next?access_token=private-suat-fixture"}),
])
def test_unified_login_rejects_unapproved_token_or_identity(section, field, value):
    meta = MetaFixture()
    getattr(meta, section)[field] = value
    with pytest.raises(ValueError):
        meta.client().exchange(meta.code, meta.redirect)


def test_connection_reopens_and_detects_remote_removal(repo):
    meta = MetaFixture()
    key = Fernet.generate_key()
    service = AccountService(repo, {"instagram": meta.client()}, key=key, clock=meta.clock)
    session = OwnerSession("owner", "browser")
    url = service.start(session, "instagram", meta.redirect)
    state, = parse_qs(urlsplit(url).query)["state"]
    assert service.finish(session, "instagram", meta.redirect, state, meta.code)
    row, = rows(repo, tables.publishing_accounts)
    assert meta.token.encode() not in row["credentials"]

    reopened = AccountService(repo, {"instagram": meta.client()}, key=key, clock=meta.clock)
    with repo.engine.connect() as db:
        grant = reopened._open(db.execute(tables.publishing_accounts.select()).one())
    assert grant.expires_at is None and grant.instagram_business.business_id == meta.business_id
    account = PublishingAccount(platform="instagram", account_id=meta.account_id)
    assert reopened.credential("owner", account) == meta.token
    meta.details["is_valid"] = False
    with pytest.raises(StoreError, match="Reconnect"):
        reopened.credential("owner", account)
    assert reopened.remove("owner", "instagram") == {"manual_revocation_required": ["instagram"]}
    assert not rows(repo, tables.publishing_accounts)


def test_finite_system_token_uses_earliest_deadline():
    meta = MetaFixture()
    first = meta.clock.now + timedelta(hours=1)
    meta.details.update(expires_at=int((first + timedelta(hours=1)).timestamp()),
                        data_access_expires_at=int(first.timestamp()))
    grant = meta.client().exchange(meta.code, meta.redirect)
    assert grant.expires_at == first
    meta.clock.now = first
    with pytest.raises(ValueError, match="Reconnect"):
        meta.client().usable_grant(grant, meta.clock.now)


@pytest.mark.parametrize(("status", "response", "ok"), [
    (200, b'{"id":"123"}', True), (302, b'{"id":"123"}', False),
    (200, b'{"error":"private-suat-fixture"}', False), (403, b'private-suat-fixture', False),
    (200, b' ' * instagram_login.RESPONSE_LIMIT + b'{}', False),
], ids=["success", "redirect", "graph-error", "http-error", "oversize"])
def test_graph_transport_uses_tls_and_redacts_failures(monkeypatch, status, response, ok):
    class Connection:
        def __init__(self, host, timeout):
            assert host == "graph.facebook.com" and timeout == 10

        def request(self, method, target, headers):
            assert method == "GET" and target == "/v27.0/me?fields=client_business_id"
            assert headers == {"Authorization": "Bearer private-suat-fixture"}

        def getresponse(self):
            result = BytesIO(response)
            result.status = status
            return result

        def close(self):
            pass

    monkeypatch.setattr(instagram_login, "HTTPSConnection", Connection)
    if ok:
        assert graph_get("me", params={"fields": "client_business_id"}, bearer="private-suat-fixture") == {"id": "123"}
    else:
        with pytest.raises(ValueError, match="^Meta request failed$"):
            graph_get("me", params={"fields": "client_business_id"}, bearer="private-suat-fixture")
