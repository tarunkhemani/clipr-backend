"""Offline owner authentication, grant lifecycle and original-file lookup."""
from datetime import timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from alembic import command
from alembic.config import Config
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from app.api import owner_session
from app.api.publishing import PREFIX, PublishingAccess, install_publishing
from app.api.v1 import router, install_errors
from app.domain.base import new_id
from app.domain.records import Provenance
from app.publisher.oauth import OAuthClient, SCOPES
from app.storage import tables as t
from app.storage.asset_service import AssetService
from app.storage.job_service import JobService
from app.storage.publishing_accounts import AccountService, ConnectedProvider, OwnerSession
from app.storage.publishing_originals import attach_original
from app.storage.repository import StoreError
from app.worker.runtime import Worker
from app.worker.clip_evidence import source_binding
from test_publisher import ready, slots
from test_publishing_queue import ACCOUNTS, Clock, URL, client_for, media_fixture, repo, rows, saved_request
from test_publishing_staging import portrait_mp4s

ORIGIN = "https://owner.invalid"
SHARE = "https://youtu.be/AbCdEfGhI_1"
OTHER = "https://youtube.com/shorts/AbCdEfGhI_2"


class IdentityFixture:
    def __init__(self, *, origin=ORIGIN):
        self.origin = origin
        self.ids = {a.platform: a.account_id for a in ACCOUNTS}
        self.scopes = SCOPES.copy()
        self.kind = "BUSINESS"
        self.exchanges = self.refreshes = self.revocations = 0
        self.fail = None
        self.on_exchange = self.on_refresh = None
        self.key = Fernet.generate_key()
        self.clock = Clock()

    def service(self, repo):
        clients = {p: OAuthClient(p, "public-fixture", "private-fixture", self, self.clock) for p in SCOPES}
        return AccountService(repo, clients, key=self.key, clock=self.clock)

    def __call__(self, method, url, *, data=None, params=None, bearer=None):
        endpoint = urlsplit(url).path
        if self.fail == endpoint:
            raise RuntimeError("private-fixture simulated sensitive provider body")
        if endpoint in ("/token", "/oauth/access_token", "/refresh_access_token"):
            if data and data.get("grant_type") == "authorization_code":
                self.exchanges += 1
                platform = "youtube" if endpoint == "/token" else "instagram"
                assert data["redirect_uri"] == self.origin + PREFIX + f"/{platform}/callback"
                if self.on_exchange:
                    self.on_exchange()
            else:
                self.refreshes += 1
                if self.on_refresh:
                    self.on_refresh()
            if endpoint == "/oauth/access_token":
                return dict(user_id=self.ids["instagram"], access_token="short-fixture",
                            permissions=self.scopes["instagram"])
            if endpoint == "/token":
                return dict(scope=" ".join(self.scopes["youtube"]), expires_in=3600,
                            access_token=f"token-fixture-{self.refreshes}", refresh_token=f"refresh-fixture-{self.refreshes}")
        if endpoint in ("/access_token", "/refresh_access_token"):
            return dict(access_token=f"token-fixture-{self.refreshes}", expires_in=60 * 86400)
        if endpoint == "/youtube/v3/channels":
            assert params["mine"] == "true" and bearer
            return {"items": [{"id": self.ids["youtube"], "snippet": {"title": "Fixture channel"}}]}
        if endpoint == "/me":
            return dict(user_id=self.ids["instagram"], username="fixture_creator", account_type=self.kind)
        if endpoint == "/revoke" or endpoint.endswith("/permissions"):
            self.revocations += 1
            return {"success": True}
        pytest.fail("Unexpected provider request")


def owner_client(repo, provider, *, simulation=False, instagram_queue=False):
    app = FastAPI()
    app.state.repository = repo
    app.include_router(router)
    install_errors(app)
    sessions = {"first": OwnerSession("owner", "first"), "second": OwnerSession("owner", "second"),
                "visitor": OwnerSession("visitor", "visitor")}
    access = PublishingAccess(origin=ORIGIN, owner_id="owner",
        authenticate=lambda request: sessions.get(request.cookies.get("session")))
    install_publishing(app, provider.service(repo), access, simulation=simulation,
                       connections_only=instagram_queue, instagram_queue=instagram_queue)
    return TestClient(app, base_url=ORIGIN, headers={"Origin": ORIGIN}, cookies={"session": "first"},
                      follow_redirects=False)


@pytest.fixture
def pair(repo):
    provider = IdentityFixture()
    with owner_client(repo, provider) as client:
        yield provider, client


def start(client, platform="youtube"):
    response = client.post(f"{PREFIX}/{platform}/connect")
    assert response.status_code == 303 and response.headers["cache-control"] == "no-store"
    fields = parse_qs(urlsplit(response.headers["location"]).query)
    assert set(fields["scope"][0].replace(",", " ").split()) == set(SCOPES[platform])
    assert "private-fixture" not in response.headers["location"]
    callback = fields["redirect_uri"][0]
    assert callback == ORIGIN + PREFIX + f"/{platform}/callback"
    return callback + "?state=" + fields["state"][0] + "&code=code-fixture"


def connect(client, platform="youtube"):
    url = start(client, platform)
    response = client.get(url)
    assert response.status_code == 303 and response.headers["location"] == PREFIX + "/accounts"
    assert response.headers["referrer-policy"] == "no-referrer"
    return url


def test_gateway_owner_session_binds_oauth_callback(repo, monkeypatch):
    provider = IdentityFixture()
    token = "G" * 43
    monkeypatch.setenv("CLIPR_OWNER_ORIGIN", ORIGIN)
    monkeypatch.setenv("CLIPR_OWNER_GATEWAY_TOKEN", token)
    monkeypatch.setenv("CLIPR_OWNER_SESSION_KEY", Fernet.generate_key().decode("ascii"))
    app = FastAPI()
    app.state.repository = repo
    install_errors(app)
    access = owner_session.install_owner_sessions(app, clock=lambda: provider.clock().timestamp())
    install_publishing(app, provider.service(repo), access)

    session_path = PREFIX + "/session"
    proof = {owner_session.GATEWAY_HEADER: token, "x-forwarded-proto": "https"}
    with TestClient(app, base_url=ORIGIN, follow_redirects=False) as client:
        assert client.post(session_path, headers={"origin": ORIGIN, "x-forwarded-proto": "https"}).status_code == 403
        assert client.post(session_path, headers={**proof, "origin": "https://elsewhere.invalid"}).status_code == 403
        assert client.post(session_path, headers={**proof, "origin": ORIGIN, "host": "elsewhere.invalid"}).status_code == 403
        assert client.post(session_path, headers={**proof, "origin": ORIGIN, "x-forwarded-proto": "http"}).status_code == 403
        assert client.post(session_path, headers=[*proof.items(), (owner_session.GATEWAY_HEADER, token),
                                                  ("origin", ORIGIN)]).status_code == 403

        # The external browser uses HTTPS even when the gateway reaches the API over HTTP.
        response = client.post(ORIGIN.replace("https:", "http:") + session_path,
                               headers={**proof, "origin": ORIGIN})
        assert response.status_code == 204 and response.headers["cache-control"] == "no-store"
        assert all(flag in response.headers["set-cookie"] for flag in (
            "HttpOnly", "Secure", "SameSite=lax", "Path=/", "Max-Age=1800"))
        signed_cookie = client.cookies[owner_session.COOKIE]
        assert client.get(PREFIX + "/accounts").status_code == 403

        client.headers.update({**proof, "origin": ORIGIN})
        callback = start(client)
        assert "set-cookie" not in client.post(session_path).headers
        client.cookies.clear()
        assert client.post(session_path).status_code == 204
        assert client.get(callback).status_code == 403 and provider.exchanges == 0
        client.cookies.clear()
        client.cookies.set(owner_session.COOKIE, signed_cookie)
        del client.headers["origin"]
        assert client.get(callback).status_code == 303 and provider.exchanges == 1
        assert client.get(PREFIX + "/accounts").json()[0]["account_id"] == provider.ids["youtube"]
        provider.clock.now += timedelta(seconds=owner_session.SESSION_SECONDS + 1)
        assert client.get(PREFIX + "/accounts").status_code == 403


@pytest.mark.parametrize("platform", SCOPES)
def test_grant_rotation_reopen_disconnect_and_replay(repo, pair, platform):
    provider, client = pair
    callback = connect(client, platform)
    assert client.get(callback).status_code == 403 and provider.exchanges == 1
    account = next(a for a in ACCOUNTS if a.platform == platform)
    identities = client.get(PREFIX + "/accounts").json()
    assert identities == [dict(platform=platform, account_id=account.account_id,
        display_name="Fixture channel" if platform == "youtube" else "fixture_creator")]
    before, = rows(repo, t.publishing_accounts)
    assert b"token-fixture" not in before["credentials"] and b"refresh-fixture" not in before["credentials"]
    service = provider.service(repo)
    assert service.credential("owner", account) == "token-fixture-0"
    provider.clock.now += timedelta(minutes=58) if platform == "youtube" else timedelta(days=55)
    assert service.credential("owner", account) == "token-fixture-1"
    after, = rows(repo, t.publishing_accounts)
    assert before["credentials"] != after["credentials"]
    assert provider.service(repo).credential("owner", account) == "token-fixture-1"
    assert provider.refreshes == 1
    pending = start(client, platform)
    assert client.delete(f"{PREFIX}/{platform}/connection").json() == {"manual_revocation_required": []}
    assert client.get(pending).status_code == 403 and provider.revocations == 1
    assert client.get(PREFIX + "/accounts").json() == []
    with pytest.raises(StoreError):
        service.credential("owner", account)


@pytest.mark.parametrize("cookie", ["visitor", "unknown"])
def test_owner_only(pair, cookie):
    provider, client = pair
    callback = start(client)
    client.cookies.set("session", cookie)
    for method, url in [("POST", PREFIX + "/youtube/connect"), ("GET", callback), ("GET", PREFIX + "/accounts"),
                        ("DELETE", PREFIX + "/data"), ("DELETE", PREFIX + "/youtube/connection")]:
        assert client.request(method, url, headers={"X-Clipr-Client-ID": "owner", "X-Owner": "owner"}).status_code == 403
    assert client.post(PREFIX + "/originals", json=dict(asset_id=new_id(), rights_confirmed=True)).status_code == 403
    assert provider.exchanges == 0


def test_exact_session_state_origin_redirect_and_expiry(repo, pair):
    provider, client = pair
    assert client.post(PREFIX + "/youtube/connect", headers={"origin": "https://elsewhere.invalid"}).status_code == 403
    url = start(client)
    assert parse_qs(urlsplit(url).query)["state"][0] not in str(rows(repo, t.publishing_logins))
    client.cookies.set("session", "second")
    assert client.get(url).status_code == 403
    client.cookies.set("session", "first")
    for wrong in (url.replace("state=", "state=wrong"), url.replace("https:", "http:"),
                  url.replace("owner.invalid", "other.invalid"), url.replace("/youtube/", "/instagram/"),
                  url.replace("callback", "%63allback"), url + "&state=second", url + "&code=second",
                  url + "&redirect_uri=https://other.invalid"):
        assert client.get(wrong, headers={"cookie": "session=first"}).status_code == 403
    later = start(client)
    assert client.get(url).status_code == 403
    provider.clock.now += timedelta(minutes=10)
    assert client.get(later).status_code == 403
    assert provider.exchanges == 0


@pytest.mark.parametrize("failure", ["denied", "scope", "personal", "provider", "interrupted"])
def test_redacted_failure_consumes_callback(repo, pair, failure, caplog):
    provider, client = pair
    url = start(client, "instagram")
    if failure == "scope":
        provider.scopes["instagram"] = ["instagram_business_basic"]
    if failure == "personal":
        provider.kind = "PERSONAL"
    if failure == "provider":
        provider.fail = "/me"
    if failure == "interrupted":
        provider.on_exchange = lambda: provider.service(repo).remove("owner")
    response = client.get(url + ("&error=access_denied" if failure == "denied" else ""))
    assert response.status_code in (403, 409)
    assert client.get(url).status_code == 403
    assert not rows(repo, t.publishing_accounts)
    for private in ("code-fixture", "private-fixture", "sensitive provider body", "token-fixture"):
        assert private not in response.text + caplog.text


@pytest.mark.parametrize("platform,other", [("youtube", "instagram"), ("instagram", "youtube")])
def test_replacement_pauses_queued_delivery_without_sending(repo, pair, platform, other):
    provider, client = pair
    connect(client, platform)
    original = provider.ids[platform]
    _, publisher, youtube, instagram = ready(repo, count=1)
    provider.ids[platform] = "replacement"
    connect(client, platform)
    assert provider.revocations == 1
    assert client.get(PREFIX + "/accounts").json()[0]["account_id"] == "replacement"
    publisher.providers[platform] = ConnectedProvider(provider.service(repo), "owner", publisher.providers[platform])
    assert publisher.deliver_next(platform)
    delivery, = slots(repo, platform)
    assert delivery.account_id == original and delivery.state == "paused"
    assert delivery.error_code == "account_unavailable" and not youtube.calls and not instagram.calls
    assert slots(repo, other)[0].state == "queued"


@pytest.mark.parametrize("failure", ["wrong_key", "changed_identity", "disconnected"])
def test_grants_fail_closed(repo, pair, failure):
    provider, client = pair
    connect(client)
    provider.clock.now += timedelta(minutes=59)
    if failure == "wrong_key":
        provider.key = Fernet.generate_key()
    if failure == "changed_identity":
        provider.ids["youtube"] = "someone-else"
    if failure == "disconnected":
        provider.on_refresh = lambda: provider.service(repo).remove("owner", "youtube")
    with pytest.raises(StoreError, match="Reconnect"):
        provider.service(repo).credential("owner", ACCOUNTS[0])
    assert bool(rows(repo, t.publishing_accounts)) == (failure != "disconnected")


def upload(repo, provenance=None):
    source, path = media_fixture(repo, b"independent upload", provenance=provenance or Provenance(origin="upload"))
    repo.register_asset(source, path)
    return source.id, path


def test_lookup_runs_real_import_handler_without_downloading_or_consent(repo, pair, monkeypatch, tmp_path):
    provider, client = pair
    connect(client)
    project, request = saved_request(repo, bind=False)
    path = f"/api/v1/projects/{project}/creations"
    body = request.model_dump(mode="json")
    monkeypatch.setattr(AssetService, "import_youtube", lambda *_: pytest.fail("Downloader must not run"))
    assert client.post(path, json=body).status_code == 409 and not rows(repo, t.job_queue)
    video = portrait_mp4s(tmp_path)[0]
    uploaded = client.post("/api/v1/assets/clip-source", files={"file": ("original.mp4", video, "video/mp4")})
    assert uploaded.status_code == 201
    asset_id = uploaded.json()["id"]
    asset, original = AssetService(repo).resolve(asset_id)
    assert original.read_bytes() == video
    assert all(source_binding(asset, adapter) is None for adapter in ("youtube_comments", "youtube_replay"))
    mapping = dict(url=SHARE, asset_id=asset_id, rights_confirmed=True)
    for _ in range(2):
        assert client.post(PREFIX + "/originals", json=mapping).json() == dict(video_id="AbCdEfGhI_1", asset_id=asset_id)
    response = client.post(path, json=body)
    assert response.status_code == 202
    job_id = response.json()["id"]
    worker = Worker(repo)
    parameters = worker.queue.plan_for(job_id).parameters
    assert parameters["file_mode"] == "automatic" and parameters["source_asset_id"] == asset_id and "url" not in parameters
    assert worker.run_once() and worker.queue.results(job_id)["import"].artifact_ids == [asset_id]
    intent, = rows(repo, t.publishing_intents)
    assert intent["instruction"]["source_eligible"] and not any(d["authorized"] for d in intent["instruction"]["destinations"])
    assert provider.exchanges == 1
    provider.fail = "/revoke"
    assert client.delete(PREFIX + "/data").json() == {"manual_revocation_required": ["youtube"]}
    assert not rows(repo, t.publishing_accounts) and not rows(repo, t.publishing_originals)
    assert original.exists() and client.post(path, json=body).json()["id"] == job_id
    assert not rows(repo, t.publishing_deliveries)


def test_reject_wrong_owner_conflicts_and_unapproved_sources(repo, pair):
    _, client = pair
    asset_id, _ = upload(repo)
    other, _ = upload(repo)
    provider_id, _ = upload(repo, Provenance(origin="provider", provider="youtube", source_identity=URL))
    mismatched, _ = upload(repo, Provenance(origin="upload", source_identity=OTHER))
    mapping = dict(asset_id=asset_id, url=URL, rights_confirmed=True)
    for changes, status in [({"rights_confirmed": False}, 403), ({"asset_id": provider_id}, 409),
                            ({"asset_id": mismatched}, 409), ({"url": SHARE + "?v=AbCdEfGhI_2"}, 422)]:
        assert client.post(PREFIX + "/originals", json={**mapping, **changes}).status_code == status
    attach_original(repo, "someone-else", **mapping)
    for changes in ({}, {"asset_id": other}, {"url": OTHER}, {"asset_id": other, "url": OTHER}):
        assert client.post(PREFIX + "/originals", json={**mapping, **changes}).status_code == 409
    project, request = saved_request(repo, bind=False)
    path = f"/api/v1/projects/{project}/creations"
    body = request.model_dump(mode="json")
    assert client.post(path, json=body).status_code == 409
    with client_for(repo) as default:
        assert default.post(path, json=body).status_code == 403
        assert default.get(PREFIX + "/accounts").status_code == 404
    assert not rows(repo, t.submissions) and not rows(repo, t.publishing_intents)


@pytest.mark.parametrize("failure", ["changed", "missing", "withdrawn"])
def test_source_unavailable_or_withdrawn_during_submission(repo, failure):
    project, request = saved_request(repo, bind=False)
    asset_id, path = upload(repo)
    attach_original(repo, "owner", asset_id, url=URL, rights_confirmed=True)

    def withdraw(*args):
        with repo.engine.begin() as db:
            db.execute(t.publishing_originals.delete())
        return ACCOUNTS

    if failure == "missing":
        path.unlink()
    elif failure == "changed":
        path.write_bytes(b"X" * path.stat().st_size)
    jobs = JobService(repo, publishing_owner="owner", publishing_approval=withdraw)
    with pytest.raises(StoreError) as caught:
        jobs.submit_saved_creation(project, request)
    assert caught.value.code == {"changed": "asset_changed", "missing": "asset_missing",
                                 "withdrawn": "publishing_original_conflict"}[failure]
    assert not rows(repo, t.job_queue) and not rows(repo, t.publishing_intents)


def test_rollback_invalidates_pending_callbacks_preserves_revocable_grants_and_originals(repo, pair):
    provider, client = pair
    connect(client)
    saved_request(repo)
    before = rows(repo, t.publishing_originals)
    pending = start(client)
    with repo.engine.begin() as db:
        config = Config()
        config.set_main_option("script_location", str(Path(t.__file__).with_name("migrations")))
        config.attributes["connection"] = db
        command.downgrade(config, "0015")
        assert db.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0015"
    repo.database.upgrade()
    assert client.get(pending).status_code == 403 and not rows(repo, t.publishing_logins)
    assert rows(repo, t.publishing_originals) == before
    assert provider.service(repo).credential("owner", ACCOUNTS[0]) == "token-fixture-0"
    assert client.delete(PREFIX + "/data").json() == {"manual_revocation_required": []}
    assert provider.revocations == 1


def test_superseded_callback_and_manual_revocation_notice(repo, pair):
    provider, client = pair
    connect(client)
    provider.on_exchange = lambda: start(client)
    assert client.get(start(client)).status_code == 403
    provider.on_exchange = None
    provider.fail = "/revoke"
    provider.ids["youtube"] = "new-channel"
    response = client.get(start(client))
    assert response.json()["manual_revocation_required"] == ["youtube"]
    assert response.json()["accounts"][0]["account_id"] == "new-channel"
    assert "private-fixture" not in response.text


def test_expired_instagram_requires_new_consent_and_reconnect_preserves_id(repo, pair):
    provider, client = pair
    connect(client, "instagram")
    provider.clock.now += timedelta(days=61)
    with pytest.raises(StoreError, match="Reconnect"):
        provider.service(repo).credential("owner", ACCOUNTS[1])
    assert provider.refreshes == 0
    connect(client, "instagram")
    assert provider.service(repo).credential("owner", ACCOUNTS[1]) == "token-fixture-0"
    assert provider.revocations == 0 and provider.exchanges == 2


def test_concurrent_replay_cannot_repeat_exchange(repo, pair):
    provider, client = pair
    callback = start(client)
    responses = []

    def retry():
        with owner_client(repo, provider) as second:
            responses.append(second.get(callback).status_code)

    provider.on_exchange = retry
    assert client.get(callback).status_code == 303
    assert responses == [403] and provider.exchanges == 1
