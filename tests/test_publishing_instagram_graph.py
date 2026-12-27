from datetime import timedelta
from http.client import RemoteDisconnected
import json
from urllib.parse import parse_qs

import pytest

from app.api.publishing import PREFIX
from app.domain.publishing_delivery import MAX_FAILURES
from app.domain.records import Provenance
from app.publisher import instagram_graph, instagram_runtime
from app.publisher.instagram import ProviderRefusal, RateLimited
from app.storage import tables as t
from app.storage.publishing_dispatch import CLAIM_LEASE
from app.storage.publishing_originals import withdraw_original
from app.worker.runtime import Worker
from test_publisher import slots
from test_publishing_access import IdentityFixture, connect, owner_client
from test_publishing_instagram import assert_redacted, mp4
from test_publishing_instagram_queue import CAPTIONS, declare, enqueue, register_upload, request_for, save_link
from test_publishing_queue import URL, claim_render, complete_render, media_fixture, register_clip, repo, rows
from test_publishing_staging import PrivateStore

ACCOUNT = "12345678"
SIGNED = "https://objects.invalid/publishing/fixture.mp4?X-Amz-Signature=fixture-only-secret"
LINK = "https://www.instagram.com/reel/Fixture_15/"


class FakeGraph:
    def __init__(self, clock):
        self.clock = clock
        self.creates, self.publishes = [], 0
        self.fail_publish = None
        self.fetch_error = False
        self.quota = 0
        self.before_send = None
        self.status = "IN_PROGRESS"
        self.timestamp = None

    def __call__(self, method, path, *, token, params):
        assert token.startswith("token-fixture")
        if method == "GET" and path == f"{ACCOUNT}/content_publishing_limit":
            if self.before_send and self.status == "FINISHED":
                self.before_send()
            return {"data": [{"quota_usage": self.quota, "config": {"quota_total": 12}}]}
        if method == "POST" and path == f"{ACCOUNT}/media":
            assert params["video_url"] == SIGNED and params["media_type"] == "REELS"
            self.creates.append(params["caption"])
            return {"id": "99991"}
        if method == "GET" and path == "99991":
            if self.status == "IN_PROGRESS":
                self.status = "ERROR" if self.fetch_error else "FINISHED"
            return {"id": "99991", "status_code": self.status}
        if method == "POST" and path == f"{ACCOUNT}/media_publish":
            assert params == {"creation_id": "99991"}
            self.publishes += 1
            self.status = "PUBLISHED"
            self.timestamp = self.clock()
            if self.fail_publish:
                raise self.fail_publish(SIGNED)
            return {"id": "87654"}
        if method == "GET" and path == "87654":
            return {"id": path, "owner": {"id": ACCOUNT}, "media_product_type": "REELS",
                    "permalink": LINK, "timestamp": self.timestamp.isoformat()}
        pytest.fail("Unexpected Graph endpoint")


@pytest.fixture
def scene(repo, mp4, monkeypatch, request):
    identity = IdentityFixture()
    identity.ids["instagram"] = ACCOUNT
    clock = identity.clock
    graph = FakeGraph(clock)
    monkeypatch.setattr(instagram_runtime, "InstagramGraph", lambda: instagram_graph.InstagramGraph(request=graph))
    worker = Worker(repo)
    worker.queue.clock = clock
    worker.intake.clock = clock
    media = mp4.read_bytes()
    with owner_client(repo, identity, instagram_queue=True) as client:
        connect(client, "instagram")
        project, revision = save_link(client, URL, "PUB15 generated media", count=2)
        source_kind = getattr(request, "param", "upload")
        approval = request_for(revision, account=ACCOUNT)
        source = None
        if source_kind == "upload":
            original = register_upload(repo, media)
            declare(client, original, URL)
        else:
            approval["consent"]["download_confirmed"] = True
            provenance = Provenance(origin="provider", provider=source_kind, source_identity=URL)
            source, path = media_fixture(repo, media, provenance=provenance)
            repo.register_asset(source, path)
            original = source.id
        assert enqueue(client, project, approval)["state"] == "waiting"
        job = worker.intake.promote_next()
        assert worker.queue.plan_for(job).parameters.get("publishing_direct_import", False) == (source is not None)
        claim = claim_render(worker.queue, job, source=source)
        register_clip(worker.queue, claim, 1, media)
        # A different MP4 checksum prevents account-level deduplication of the second result.
        register_clip(worker.queue, claim, 2, media + b"\x00\x00\x00\x08free")
        complete_render(worker.queue, claim)
        store = PrivateStore(clock)
        store.sign_get = lambda object_id, *, expires_at: SIGNED

        def publisher(**kwargs):
            login = identity.service(repo).clients["instagram"]
            return instagram_runtime.build_instagram_publisher(repo, store, login, owner="owner", key=identity.key,
                                                               clock=clock, **kwargs)

        yield publisher, clock, graph, client, original


@pytest.mark.parametrize("scene", ["upload", "youtube"], indirect=True)
def test_real_queue_is_dormant_then_confirms_exact_reel(repo, scene, caplog):
    build, clock, graph, client, _ = scene
    dormant = build()
    assert dormant.prepare_next() and dormant.prepare_next()
    assert not dormant.deliver_next("instagram") and not graph.creates
    active = build(sending_enabled=True)
    active.dispatch.set_paused(True)
    assert not active.deliver_next("instagram")
    active.dispatch.set_paused(False)
    graph.quota = 12
    assert active.deliver_next("instagram") and not graph.creates
    graph.quota = 0
    clock.now += timedelta(minutes=5)
    assert active.deliver_next("instagram") and graph.creates == [CAPTIONS[0]]
    clock.now += timedelta(minutes=1)
    assert active.deliver_next("instagram") and graph.publishes == 0

    def reject_competing_worker():
        assert not build(sending_enabled=True).deliver_next("instagram")

    graph.before_send = reject_competing_worker
    assert active.deliver_next("instagram") and graph.publishes == 1
    first, second = slots(repo, "instagram")
    assert first.post_id == "87654" and first.state == "published"
    assert second.scheduled_us - first.published_us == 3_600_000_000
    item = client.get(PREFIX + "/overview").json()[0]["reels"][0]
    assert item["link"] == LINK and item["published_at"] and item["metadata"]["reel_caption"] == CAPTIONS[0]
    assert_redacted(repo, caplog)


@pytest.mark.parametrize("scene", ["wikimedia_commons"], indirect=True)
def test_unapproved_import_provenance_cannot_publish(repo, scene):
    build, _, graph, client, _ = scene
    publisher = build(sending_enabled=True)
    assert publisher.prepare_next()
    assert not publisher.deliver_next("instagram") and not graph.creates
    assert not rows(repo, t.publishing_deliveries)
    assert client.get(PREFIX + "/overview").json()[0]["reels"] == []


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_lost_acknowledgement_keeps_account_blocked(repo, scene, error, caplog):
    build, clock, graph, client, _ = scene
    active = build(sending_enabled=True)
    assert active.prepare_next() and active.prepare_next() and active.deliver_next("instagram")
    clock.now += timedelta(minutes=1)
    assert active.deliver_next("instagram")
    graph.fail_publish = error
    if error is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            active.deliver_next("instagram")
    else:
        assert active.deliver_next("instagram")
    restarted = build()
    assert not restarted.deliver_next("instagram")
    clock.now += max(CLAIM_LEASE, timedelta(minutes=1))
    retries_before_restart = 0 if error is KeyboardInterrupt else 1
    for _ in range(MAX_FAILURES - retries_before_restart):
        assert restarted.deliver_next("instagram")
        clock.now += timedelta(minutes=5)
    clock.now += timedelta(hours=2)
    assert not build(sending_enabled=True).deliver_next("instagram")
    first, second = slots(repo, "instagram")
    assert first.state == "needs_review" and first.operation_id and second.state == "queued"
    assert [row["record"]["action"] for row in rows(repo, t.publishing_attempts)].count("send") == 1
    assert client.get(PREFIX + "/overview").json()[0]["reel_state"] == "needs_review"
    assert graph.publishes == 1 and graph.creates == [CAPTIONS[0]]
    assert_redacted(repo, caplog)


@pytest.mark.parametrize("failure", ["transfer", "withdrawal", "reconnect"])
def test_failed_transfer_and_changed_authorization_never_publish(repo, scene, failure):
    build, clock, graph, _, original = scene
    active = build(sending_enabled=True)
    assert active.prepare_next() and active.prepare_next() and active.deliver_next("instagram")
    graph.fetch_error = failure == "transfer"
    clock.now += timedelta(minutes=1)
    assert active.deliver_next("instagram")
    if failure == "withdrawal":
        def withdraw():
            with repo.engine.begin() as db:
                withdraw_original(db, "owner", original)
        graph.before_send = withdraw
        assert active.deliver_next("instagram")
    elif failure == "reconnect":
        with repo.engine.begin() as db:
            db.execute(t.publishing_accounts.update().values(account_id="87654321"))
        assert active.deliver_next("instagram")
    first = slots(repo, "instagram")[0]
    assert first.state == ("failed" if failure == "transfer" else "paused")
    assert not first.operation_id and not graph.publishes


def test_graph_http_classifies_only_confirmed_refusals(monkeypatch):
    class Response:
        status, code = 400, 190

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def getheader(self, name):
            return "180"

        def read(self, limit):
            return json.dumps({"error": {"code": self.code, "message": SIGNED}}).encode()

    response = Response()
    writes = []

    class Connection:
        def request(self, method, target, *, body, headers):
            assert headers["Authorization"] == "Bearer fixture-token"
            writes.append((method, target, parse_qs(body)))

        def getresponse(self):
            if response.code is None:
                raise RemoteDisconnected(SIGNED)
            return response

        def close(self):
            pass

    def connection(host, timeout):
        assert host == "graph.facebook.com" and timeout == 10
        return Connection()

    monkeypatch.setattr(instagram_graph, "HTTPSConnection", connection)
    service = instagram_graph.InstagramGraph()
    with pytest.raises(ProviderRefusal) as refusal:
        service.create("fixture-token", ACCOUNT, media_type="REELS", video_url=SIGNED, caption=CAPTIONS[1],
                       is_ai_generated=True)
    assert refusal.value.outcome == "token_expired"
    assert writes == [("POST", f"/v27.0/{ACCOUNT}/media", {"media_type": ["REELS"], "video_url": [SIGNED],
        "caption": [CAPTIONS[1]], "is_ai_generated": ["true"]})]
    response.code = 80002
    with pytest.raises(RateLimited) as limit:
        service.media_publish("fixture-token", ACCOUNT, creation_id="99991")
    assert limit.value.seconds == 180
    for status, code in ((400, 100), (503, 190), (503, None)):
        response.status, response.code = status, code
        with pytest.raises(OSError) as ambiguous:
            service.media_publish("fixture-token", ACCOUNT, creation_id="99991")
        assert SIGNED not in str(ambiguous.value)
    assert len(writes) == 5 and all(write[2] == {"creation_id": ["99991"]} for write in writes[1:])
