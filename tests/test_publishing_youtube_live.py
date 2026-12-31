"""Owner queue to YouTube through the real adapter, with only Google's HTTP replies simulated."""
from datetime import timedelta
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from app.api.instagram_setup import setup_page
from app.api.publishing import PREFIX
from app.domain.publishing import InstagramConsent
from app.domain.publishing_metadata import short_title
from app.publisher.runtime import Publisher
from app.publisher.youtube import QuotaExceeded, YouTubeAdapter
from app.publisher.youtube_data import YouTubeData, google_call, google_from_environment, google_request
from app.storage import tables as t
from app.storage.publishing_accounts import ConnectedProvider
from app.worker.runtime import Worker
from test_publishing_access import IdentityFixture, connect, owner_client
from test_publishing_instagram_queue import declare, enqueue, register_upload, request_for, save_link
from test_publishing_queue import URL, claim_render, complete_render, media_fixture, repo, rows
from test_publishing_staging import PrivateStore
from test_publishing_youtube import portrait

SESSION = "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&upload_id=fixture"
SHORT = dict(account=dict(platform="youtube", account_id="fake-channel"), visibility="public",
             made_for_kids=False, contains_synthetic_media=False)


class FakeGoogle:
    """The documented resumable upload, videos.list and videos.update replies."""
    def __init__(self):
        self.received, self.calls, self.refuse, self.locked = bytearray(), [], None, False
        self.video = None

    def __call__(self, method, url, *, headers=None, body=None, timeout=30):
        assert headers["Authorization"].startswith("Bearer token-fixture")
        path, query = urlsplit(url).path, parse_qs(urlsplit(url).query)
        self.calls.append((method, path))
        if self.refuse:
            return 403, {}, json.dumps({"error": {"errors": [{"reason": self.refuse}]}}).encode()
        if method == "POST":
            assert path == "/upload/youtube/v3/videos" and query["part"] == ["snippet,status"]
            self.size, self.metadata = int(headers["X-Upload-Content-Length"]), json.loads(body)
            return 200, {"Location": SESSION}, b""
        if path == "/upload/youtube/v3/videos":
            assert url == SESSION and headers["Content-Range"].endswith(f"/{self.size}")
            self.received.extend(body)
            if len(self.received) < self.size:
                return 308, {"Range": f"bytes=0-{len(self.received) - 1}"}, b""
            self.video = {"id": "short-001", "snippet": {**self.metadata["snippet"], "channelId": "fake-channel"},
                          "status": {**self.metadata["status"], "uploadStatus": "processed", "license": "youtube",
                                     "embeddable": True, "madeForKids": False}}
            return 201, {}, json.dumps({"id": "short-001"}).encode()
        if method == "PUT":
            change = json.loads(body)
            assert query["part"] == ["status"] and change["id"] == "short-001"
            self.update = change["status"]
            if not self.locked:
                self.video["status"].update(change["status"])
        else:
            assert query == {"part": ["snippet,status"], "id": ["short-001"]}
        return 200, {}, json.dumps({"items": [self.video]}).encode()


def queue_clip(repo, client, worker, payload, consent):
    project, revision = save_link(client, URL, "shorts", count=1)
    declare(client, register_upload(repo, b"original"), URL)
    body = request_for(revision)
    body["consent"].update(consent)
    body["consent"] = {key: value for key, value in body["consent"].items() if value is not None}
    receipt = enqueue(client, project, body)
    assert receipt["consent"] == body["consent"]
    job_id = worker.intake.promote_next()
    claim = claim_render(worker.queue, job_id)
    asset, path = media_fixture(repo, payload)
    worker.queue.register_asset(claim, asset, path, alias=("clip", job_id, 1),
        clip_card=dict(clip_number=1, title="Who won <the race>?", selection_method="ranked",
                       recommendation=dict(source=dict(start_us=10_000_000, end_us=40_000_000))))
    complete_render(worker.queue, claim)
    return receipt


@pytest.fixture
def live(repo):
    identity, google, store = IdentityFixture(), FakeGoogle(), None
    with owner_client(repo, identity, instagram_queue=True) as client:
        connect(client, "instagram")
        connect(client, "youtube")
        worker = Worker(repo)
        worker.queue.clock = identity.clock
        store = PrivateStore(identity.clock)
        adapter = YouTubeAdapter(repo, store, YouTubeData(call=google, clock=identity.clock), key=identity.key,
                                 clock=identity.clock, instagram_owner="owner")
        publisher = Publisher(repo, store, {"youtube": ConnectedProvider(identity.service(repo), "owner", adapter)},
                              max_bytes=50_000_000, clock=identity.clock, instagram_owner="owner")
        yield identity, google, client, worker, publisher


@pytest.mark.parametrize("both", [False, True])
def test_queue_posts_a_public_short(repo, live, portrait, both):
    identity, google, client, worker, publisher = live
    consent = dict(youtube=SHORT) if both else dict(youtube=SHORT, account=None)
    queue_clip(repo, client, worker, portrait, consent)
    publisher.run_once()
    # The same clip on the other platform is not a repeat.
    assert not any("repeats" in item for item in client.get(PREFIX + "/overview").json()[0]["reels"])
    publisher.run_once()
    entry, = client.get(PREFIX + "/overview").json()
    reels = {item["platform"]: item for item in entry["reels"]}
    assert set(reels) == ({"instagram", "youtube"} if both else {"youtube"})
    short = reels["youtube"]
    assert short["state"] == "published" and short["link"] == "https://www.youtube.com/shorts/short-001"
    assert short["metadata"]["text"]["title"] == "Who won the race ?" and not short["editable"]
    assert google.received == portrait and google.metadata["status"]["privacyStatus"] == "private"
    assert google.metadata["snippet"]["description"] == request_for(1)["consent"]["metadata"]["reel_caption"]
    assert google.update == dict(privacyStatus="public", license="youtube", embeddable=True,
                                 selfDeclaredMadeForKids=False, containsSyntheticMedia=False)
    assert sum(call == ("POST", "/upload/youtube/v3/videos") for call in google.calls) == 1
    if both:
        # The Reel keeps its own approval and queue state for the Instagram provider.
        assert reels["instagram"]["state"] == "queued"
        assert reels["instagram"]["metadata"] == request_for(1)["consent"]["metadata"]


def test_video_that_google_keeps_private_needs_review(repo, live, portrait):
    identity, google, client, worker, publisher = live
    google.locked = True
    queue_clip(repo, client, worker, portrait, dict(youtube=SHORT, account=None))
    publisher.run_once()
    publisher.run_once()
    short, = client.get(PREFIX + "/overview").json()[0]["reels"]
    assert (short["state"], short["reason"], short["link"]) == ("needs_review", "visibility_mismatch", None)
    identity.clock.now += timedelta(hours=2)
    publisher.run_once()
    assert sum(call[0] == "POST" for call in google.calls) == 1
    # The owner can settle it, but a Short is never uploaded a second time.
    entry, = client.get(PREFIX + "/overview").json()
    short, = entry["reels"]
    assert "posted" in short["actions"] and "missing" in short["actions"] and "repost" not in short["actions"]
    url = f"{PREFIX}/queue/{entry['receipt']['sequence']}/reels/{short['id']}/answer"
    body = dict(version=short["version"], confirmed=True)
    assert client.post(url, json=dict(body, action="repost")).status_code == 409
    assert client.post(url, json=dict(body, action="missing")).status_code == 204
    assert rows(repo, t.publishing_deliveries)[0].state == "failed"
    publisher.run_once()
    assert sum(call[0] == "POST" for call in google.calls) == 1


def test_disconnected_channel_does_not_hold_back_instagram(repo, live, portrait):
    identity, google, client, worker, publisher = live
    receipt = queue_clip(repo, client, worker, portrait, dict(youtube=SHORT))
    with repo.engine.begin() as db:
        db.execute(t.publishing_accounts.delete().where(t.publishing_accounts.c.platform == "youtube"))
    publisher.run_once()
    entry, = client.get(PREFIX + "/overview").json()
    assert [item["platform"] for item in entry["reels"]] == ["instagram"]
    assert entry["holds"] == ["destination_not_authorized"] and not entry["account_connected"] and not google.calls


def test_quota_waits_before_retrying(repo, live, portrait):
    identity, google, client, worker, publisher = live
    google.refuse = "quotaExceeded"
    start = identity.clock.now
    queue_clip(repo, client, worker, portrait, dict(youtube=SHORT, account=None))
    publisher.run_once()
    before = len(google.calls)
    identity.clock.now += timedelta(hours=1)
    publisher.run_once()
    assert len(google.calls) == before
    assert rows(repo, t.publishing_deliveries)[0].state == "retrying"
    assert rows(repo, t.publishing_dispatch)[0].error_code == "quota_exhausted"
    google.refuse = None
    identity.clock.now = start + timedelta(hours=6, minutes=1)
    publisher.run_once()
    publisher.run_once()
    assert rows(repo, t.publishing_deliveries)[0].state == "published" and google.received == portrait


def test_unknown_channel_is_refused_at_submission(repo, live):
    client = live[2]
    project, revision = save_link(client, URL, "wrong", count=1)
    body = request_for(revision)
    body["consent"]["youtube"] = {**SHORT, "account": {"platform": "youtube", "account_id": "someone-else"}}
    assert client.post(f"{PREFIX}/projects/{project}/queue", json=body).status_code == 409
    body["consent"]["youtube"] = {**SHORT, "made_for_kids": None}
    assert client.post(f"{PREFIX}/projects/{project}/queue", json=body).status_code == 422
    del body["consent"]["youtube"], body["consent"]["account"]
    assert client.post(f"{PREFIX}/projects/{project}/queue", json=body).status_code == 422
    assert not rows(repo, t.publishing_intake)


def test_saved_instagram_consent_is_unchanged():
    saved = request_for(1)["consent"]
    assert InstagramConsent.model_validate(saved).model_dump(mode="json") == saved


def test_titles():
    assert short_title(" a\n<b> ", "x") == "a b" and short_title(None, " \n", "Clip 2") == "Clip 2"
    assert len(short_title("🎬" * 90).encode("utf-16-le")) == 200


def test_google_requests_stay_on_google(monkeypatch):
    for url in ("http://www.googleapis.com/x", "https://evil.invalid/x", "https://googleapis.com.evil.invalid/x"):
        with pytest.raises(OSError):
            google_call("GET", url)
    with pytest.raises(ValueError):
        google_request("GET", "https://evil.invalid/x", call=None)
    with pytest.raises(ValueError):
        google_request("GET", "https://www.googleapis.com/x", call=lambda *a, **kw: (400, {}, b"{}"))
    refused = YouTubeData(call=lambda *a, **kw: (403, {}, b'{"error":{"errors":[{"reason":"forbidden"}]}}'))
    with pytest.raises(OSError):
        refused.initiate("token", {}, 1)
    limited = YouTubeData(call=lambda *a, **kw: (403, {}, b'{"error":{"errors":[{"reason":"uploadLimitExceeded"}]}}'))
    with pytest.raises(QuotaExceeded):
        limited.initiate("token", {}, 1)


def test_google_settings_and_connection_page(monkeypatch):
    monkeypatch.delenv("CLIPR_GOOGLE_CLIENT_ID", raising=False)
    monkeypatch.delenv("CLIPR_GOOGLE_CLIENT_SECRET", raising=False)
    assert google_from_environment() is None
    monkeypatch.setenv("CLIPR_GOOGLE_CLIENT_ID", "1-a.apps.googleusercontent.com")
    with pytest.raises(ValueError):
        google_from_environment()
    monkeypatch.setenv("CLIPR_GOOGLE_CLIENT_SECRET", "fixture-secret")
    client = google_from_environment()
    query = parse_qs(urlsplit(client.authorize("https://freeclip.studio/callback", "state")).query)
    assert query["scope"] == ["https://www.googleapis.com/auth/youtube.force-ssl"] and query["access_type"] == ["offline"]
    assert "fixture-secret" not in repr(client)
    page = setup_page("youtube").body.decode()
    assert "Continue to Google" in page and "/youtube/authorization" in page and "Meta" not in page and "__" not in page
