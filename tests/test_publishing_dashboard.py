"""PUB08 owner controls against the real submission and dispatch transactions."""
from datetime import timedelta
import json
from pathlib import Path
from types import SimpleNamespace

from alembic import command
from alembic.config import Config
from cryptography.fernet import Fernet
import pytest

from app.api.publishing import PREFIX
from app.domain.base import new_id, utc_now
from app.domain.publishing_delivery import ProviderReply
from app.publisher.instagram import InstagramAdapter
from app.publisher.runtime import Publisher
from app.publisher.youtube import YouTubeAdapter
from app.storage import tables as t
from app.storage.publishing_accounts import ConnectedProvider
from app.storage.publishing_dashboard import PublishingDashboard
from app.storage.publishing_dispatch import ClaimLost, PublishingDispatch
from app.storage.publishing_metadata import PublishingMetadata
from app.storage.publishing_service import PublishingQueue
from app.storage.publishing_staging import PublishingStaging
from app.storage.publishing_uploads import PreparationJournal
from app.worker.queue import JobQueue
from test_publishing_access import IdentityFixture, connect, owner_client
from test_publishing_instagram import FakeInstagram, mp4
from test_publishing_queue import (claim_render, complete_render, register_clip, repo, rows, saved_request)
from test_publishing_staging import PrivateStore
from test_publishing_youtube import FakeYouTube


@pytest.fixture
def batch(repo):
    provider = IdentityFixture()
    with owner_client(repo, provider, simulation=True) as client:
        for platform in provider.ids:
            connect(client, platform)
        project, request = saved_request(repo)
        body = request.model_dump(mode="json")
        body["publishing"]["simulation"] = dict(confirmed=True, rights_confirmed=True, reels_public=True,
            review_first=False, interval_minutes=30, metadata=dict(
                text=dict(title="Local test", description="Only here", reel_caption="Test Reel", language="en"),
                visibility="unlisted", made_for_kids=False, contains_synthetic_media=True))
        yield client, f"/api/v1/projects/{project}/creations", body, provider


def finish(repo, batch, review=False, stage=True):
    client, path, body, _ = batch
    body["publishing"]["simulation"]["review_first"] = review
    response = client.post(path, json=body)
    assert response.status_code == 202, response.text
    job = response.json()["id"]
    assert client.post(path, json=body).json()["id"] == job
    queue = JobQueue(repo)
    assert queue.plan_for(job).parameters["publishing_export"]
    claim = claim_render(queue, job)
    for number in range(1, 4):
        register_clip(queue, claim, number, str(number).encode(), draft=number == 3)
    complete_render(queue, claim)
    assert PublishingQueue(repo).expand_next()
    staging = PublishingStaging(repo, PrivateStore(utc_now), max_bytes=1024)
    if stage:
        assert staging.stage_next() and staging.stage_next()
    return f"{PREFIX}/jobs/{job}", staging


def action(client, url, item, name, **kwargs):
    return client.post(url + "/" + item["id"], json=dict(action=name, version=item["version"], **kwargs))


def test_explicit_consent_and_current_account_required(repo, batch):
    client, path, body, provider = batch
    assert client.get("/api/v1/capabilities").json()["publishing_simulation"]
    with owner_client(repo, provider) as off:
        assert "publishing_simulation" not in off.get("/api/v1/capabilities").json()
        assert off.post(path, json=body).status_code == 403
    consent = body["publishing"]["simulation"]
    for field in ("confirmed", "rights_confirmed", "reels_public"):
        consent[field] = False
        assert client.post(path, json=body).status_code == 422
        consent[field] = True
    consent["start_at"] = (utc_now() + timedelta(days=2)).isoformat()
    assert client.post(path, json=body).status_code == 409
    del consent["start_at"]
    provider.ids["youtube"] = "other"
    connect(client)
    assert client.post(path, json=body).status_code == 409
    assert not rows(repo, t.publishing_intents) and not rows(repo, t.job_queue)


def test_review_first_blocks_both_publishers_and_stale_edits(repo, batch):
    client = batch[0]
    url, staging = finish(repo, batch, review=True, stage=False)
    response = client.get(url)
    assert response.headers["cache-control"] == "no-store"
    assert "token-fixture" not in response.text and "owner_id" not in response.text
    status = response.json()
    assert status["holds"][0]["reason"] == "draft_needs_review"
    assert len(status["deliveries"]) == 4
    yt, ig = status["deliveries"][:2]
    assert yt["platform"] == "youtube" and ig["metadata"]["visibility"] == "public"
    assert all(item["state"] == "needs_review" and not item["approved"] for item in status["deliveries"])
    assert not rows(repo, t.publishing_metadata)
    metadata = yt["metadata"]
    metadata["text"]["title"] = "Approved change"
    assert action(client, url, yt, "edit", metadata=metadata).status_code == 409
    assert action(client, url, ig, "edit", metadata=metadata, confirmed=True).status_code == 409
    assert action(client, url, yt, "edit", metadata=metadata, confirmed=True).json()["deliveries"][0]["state"] == "preparing"
    assert staging.stage_next() and staging.stage_next()
    assert action(client, url, yt, "edit", metadata=metadata, confirmed=True).status_code == 409
    assert rows(repo, t.publishing_metadata)[0]["record"] == metadata
    dispatch = PublishingDispatch(repo)
    for prepare in (True, False):
        assert dispatch.claim("instagram", new_id(), prepare=prepare) is None
    assert dispatch.claim("youtube", new_id(), prepare=True)
    assert PublishingDashboard(repo, "other").status(url.split("/")[-1]) == {"active": False}
    client.cookies.set("session", "visitor")
    assert client.get(url).status_code == action(client, url, ig, "cancel").status_code == 403


def test_reschedule_moves_only_one_account_and_preserves_gap(repo, batch):
    client = batch[0]
    first = utc_now() + timedelta(minutes=10)
    batch[2]["publishing"]["simulation"]["start_at"] = first.isoformat()
    url, _ = finish(repo, batch)
    yt, ig, second, last = client.get(url).json()["deliveries"]
    assert yt["approved"] and yt["metadata"]["visibility"] == "unlisted"
    assert ig["approved"] and ig["metadata"]["visibility"] == "public"
    assert yt["scheduled_at"] == ig["scheduled_at"] == first.isoformat()
    assert action(client, url, second, "reschedule", scheduled_at=(first + timedelta(minutes=5)).isoformat()).status_code == 409
    target = first + timedelta(hours=2)
    moved = action(client, url, yt, "reschedule", scheduled_at=target.isoformat()).json()["deliveries"]
    assert moved[0]["scheduled_at"] == target.isoformat()
    assert moved[2]["scheduled_at"] == (target + timedelta(minutes=30)).isoformat()
    assert moved[1] == ig and moved[3] == last
    paused = action(client, url, moved[0], "pause").json()["deliveries"][0]
    metadata = paused["metadata"]
    metadata["visibility"] = "private"
    edited = action(client, url, paused, "edit", metadata=metadata, confirmed=True).json()["deliveries"][0]
    assert edited["state"] == "paused" and edited["metadata"]["visibility"] == "private"
    assert PublishingMetadata(repo).approved(yt["id"]).visibility == "private"
    assert rows(repo, t.publishing_metadata)[0]["record"]["visibility"] == "unlisted"
    with repo.engine.begin() as db:
        cfg = Config()
        cfg.set_main_option("script_location", str(Path(t.__file__).with_name("migrations")))
        cfg.attributes["connection"] = db
        command.downgrade(cfg, "0018")
    repo.database.upgrade()
    assert PublishingMetadata(repo).approved(yt["id"]).visibility == "private"
    assert action(client, url, edited, "resume").json()["deliveries"][0]["state"] == "queued"


@pytest.mark.parametrize("timing", ["cancel", "replace", "armed", "withdraw"])
def test_cancel_or_replace_at_send_boundary(repo, batch, timing):
    client, _, _, provider = batch
    url, staging = finish(repo, batch)
    dispatch = PublishingDispatch(repo)
    yt = client.get(url).json()["deliveries"][0]
    with repo.engine.begin() as db:
        db.execute(t.publishing_uploads.insert().values(delivery_id=yt["id"], ready=True, video_id="test_id"))
    claim = dispatch.claim("youtube", new_id(), prepare=True)
    assert claim and not claim.preparing
    current = client.get(url).json()["deliveries"][0]
    assert "edit" not in current["actions"]
    transfer = staging.acquire_transfer(yt["id"])
    if timing == "cancel":
        assert action(client, url, current, "cancel").json()["deliveries"][0]["state"] == "cancelled"
        with pytest.raises(ClaimLost):
            dispatch.start(claim, transfer)
    elif timing == "replace":
        provider.ids["youtube"] = "other"
        connect(client)
        assert not dispatch.start(claim, transfer)
        paused = client.get(url).json()["deliveries"][0]
        assert paused["reason"] == "account_unavailable" and "resume" not in paused["actions"]
    else:
        assert dispatch.start(claim, transfer)
        assert action(client, url, current, "cancel").status_code == 409
        assert client.get(url).json()["deliveries"][0]["in_flight"]
        journal = PreparationJournal(repo, "youtube", utc_now)
        assert journal.permitted(claim.operation, sending=True)
        if timing == "withdraw":
            with repo.engine.begin() as db:
                db.execute(t.publishing_originals.delete())
            assert not journal.permitted(claim.operation, sending=True)
            return
        dispatch.finish(claim, ProviderReply(outcome="published", published_at=utc_now(), post_id="test_id"))
        result = client.get(url).json()["deliveries"][0]
        assert result["published_at"] and result["link"].endswith("/test_id") and not result["actions"]
        assert action(client, url, result, "cancel").status_code == 409


def test_edited_delivery_reaches_both_simulators(repo, batch, mp4, tmp_path):
    client, path, body, identity = batch
    job = client.post(path, json=body).json()["id"]
    url = f"{PREFIX}/jobs/{job}"
    queue = JobQueue(repo)
    claim = claim_render(queue, job)
    register_clip(queue, claim, 1, mp4.read_bytes())
    complete_render(queue, claim)
    clock = identity.clock
    clock.now = utc_now()
    store = PrivateStore(clock)
    youtube = FakeYouTube(clock)
    instagram = FakeInstagram(SimpleNamespace(store=store, clock=clock))
    accounts = identity.service(repo)
    publisher = Publisher(repo, store, {
        "youtube": ConnectedProvider(accounts, "owner", YouTubeAdapter(
            repo, store, youtube, key=Fernet.generate_key(), clock=clock)),
        "instagram": ConnectedProvider(accounts, "owner", InstagramAdapter(
            repo, store, instagram, sign_get=instagram.sign, clock=clock)),
    }, max_bytes=10_000_000, clock=clock)
    assert publisher.prepare_next()
    yt, ig = client.get(url).json()["deliveries"]
    for item, key in [(yt, "title"), (ig, "reel_caption")]:
        metadata = item["metadata"]
        metadata["text"][key] = f"Approved {key}"
        assert action(client, url, item, "edit", metadata=metadata, confirmed=True).status_code == 200
    publisher.run_once()
    yt, ig = client.get(url).json()["deliveries"]
    assert "edit" not in yt["actions"] and "edit" not in ig["actions"]
    assert ig["next_attempt"] and not ig["published_at"]
    first_retry = ig["next_attempt"]
    clock.now += timedelta(minutes=1)
    publisher.run_once()
    publisher.run_once()
    assert youtube.starts[0]["snippet"]["title"] == "Approved title"
    assert instagram.requests == [("Approved reel_caption", True)]
    assert bytes(youtube.received) == mp4.read_bytes() == instagram.fetches[0]
    assert len(youtube.updates) == len(instagram.publishes) == 1
    final = client.get(url).json()["deliveries"]
    assert all(item["state"] == "published" and item["published_at"] and not item["actions"] for item in final)
    assert final[0]["link"].endswith(youtube.video) and final[1]["link"] == instagram.media.permalink
    (tmp_path / "delivery.json").write_text(json.dumps(dict(simulated=True, first_reel_check=first_retry,
        file_bytes=len(youtube.received), approvals=len(rows(repo, t.publishing_edits)),
        posts=[{key: item[key] for key in ("platform", "state", "scheduled_at", "published_at", "link", "actions")}
               for item in final]), indent=2) + "\n", encoding="utf8")
