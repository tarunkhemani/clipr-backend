"""Exercise real per-link instructions with disposable sources and no provider writes."""
from contextlib import closing
from copy import deepcopy
from datetime import timedelta, timezone
import json

import pytest

from app.api.publishing import PREFIX, intake
from app.domain.base import new_id
from app.domain.records import Provenance
from app.media.errors import MediaError
from app.media.probe import validate_media
from app.media.versions import REEL_EXPORT
from app.storage import tables as t
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.publishing_dispatch import PublishingDispatch
from app.storage.publishing_metadata import PublishingMetadata
from app.storage.publishing_staging import PublishingStaging
from app.storage.repository import Repository
from app.storage.resource_service import time_us
from app.storage.retention_service import from_us
from app.worker.contracts import StageOutput
from app.worker.runtime import Worker
from test_publishing_access import IdentityFixture, OTHER, SHARE, connect, owner_client
from test_publishing_queue import URL, claim_render, complete_render, media_fixture, register_clip, repo, rows
from test_publishing_staging import PrivateStore
from test_publishing_workflow import HOUR, LINES, MINUTE, attach, install_scripted_selection, offline, original
from test_worker import finish

CAPTIONS = ("Episode 1 🎙️\n\nFrom the coast #Coast", "Episode 2 🌊\nA second story #Freeclip  ")
IST = timezone(timedelta(hours=5, minutes=30))


def save_link(client, url, key, *, project_id=None, revision=1, captions=True, count=5):
    if project_id is None:
        project = client.post("/api/v1/projects", json={"name": key, "kind": "clips"})
        assert project.status_code == 201, project.text
        project_id = project.json()["id"]
    draft = client.put(f"/api/v1/projects/{project_id}/draft", json=dict(
        expected_revision=revision, save_id=new_id(), name=key, draft=dict(kind="clips", url=url,
            clip_style="best", include_gameplay=False, include_captions=captions, max_clips=count,
            min_duration_seconds=3, max_duration_seconds=6)))
    assert draft.status_code == 200, draft.text
    return project_id, draft.json()["draft_revision"]


def request_for(revision, url=URL, *, account="fake-reels", key="link", caption=CAPTIONS[0]):
    return dict(expected_revision=revision, source_url=url, idempotency_key=key, consent=dict(
        account=dict(platform="instagram", account_id=account), rights_confirmed=True, confirmed=True,
        interval_minutes=60, metadata=dict(reel_caption=caption, visibility="public", without_caption=not caption)))


def enqueue(client, project_id, request):
    response = client.post(f"{PREFIX}/projects/{project_id}/queue", json=request)
    assert response.status_code == 202, response.text
    return response.json()


def register_upload(repo, payload):
    asset, path = media_fixture(repo, payload, provenance=Provenance(origin="upload"))
    repo.register_asset(asset, path)
    return asset.id


def declare(client, asset_id, url):
    response = client.post(PREFIX + "/originals", json=dict(asset_id=asset_id, url=url, rights_confirmed=True))
    assert response.status_code == 200, response.text


@pytest.fixture
def owner(repo):
    identity = IdentityFixture()
    with owner_client(repo, identity, instagram_queue=True) as client:
        connect(client, "instagram")
        yield identity, client


@pytest.mark.parametrize("changes, expected", [
    ({"consent.account.platform": "youtube"}, 422),
    ({"consent.account.platform": "both"}, 422),
    ({"consent.destinations": [{"platform": "instagram", "account_id": "fake-reels"}]}, 422),
    ({"simulation": {}}, 422),
    ({"consent.rights_confirmed": False}, 422),
    ({"consent.confirmed": False}, 422),
    ({"consent.account.account_id": "old-account"}, 409),
    ({"consent.interval_minutes": 59}, 422),
    ({"consent.metadata.visibility": "private"}, 422),
    ({"consent.metadata.reel_caption": "🌊" * 2201}, 422),
    ({"consent.metadata.reel_caption": "#a #b #c #d #e #f"}, 422),
    ({"consent.metadata.reel_caption": ""}, 422),
    ({"consent.metadata.reel_caption": " \n"}, 422),
    ({"consent.metadata.without_caption": True}, 422),
    ({"source_url": OTHER}, 409),
    ({"source_url": SHARE + "?v=AbCdEfGhI_2"}, 422),
    ({"expected_revision": 1}, 409),
])
def test_rejects_invalid_instagram_instruction(repo, owner, changes, expected):
    _, client = owner
    project, revision = save_link(client, URL, "reject")
    body = request_for(revision)
    for path, value in changes.items():
        fields = path.split(".")
        target = body
        for parent in fields[:-1]:
            target = target[parent]
        target[fields[-1]] = value
    assert client.post(f"{PREFIX}/projects/{project}/queue", json=body).status_code == expected
    assert not rows(repo, t.publishing_intake) and not rows(repo, t.publishing_intents)


@pytest.mark.parametrize("count, failed", [(4, None), (5, None), (5, 2)])
def test_numbered_captions_survive_retry_and_partial_render(repo, owner, count, failed):
    identity, client = owner
    project, revision = save_link(client, URL, "numbered", count=count)
    declare(client, register_upload(repo, b"original"), URL)
    body = request_for(revision)
    captions = [request_for(revision, caption=text)["consent"]["metadata"]
                for text in (*CAPTIONS, "Third", "", "Fifth")[:count]]
    body["consent"]["metadata"] = captions
    receipt = enqueue(client, project, body)
    assert receipt["consent"]["metadata"] == captions
    assert enqueue(client, project, body) == receipt
    changed = deepcopy(body)
    changed["consent"]["metadata"][1]["reel_caption"] += " edit"
    assert client.post(f"{PREFIX}/projects/{project}/queue", json=changed).status_code == 409

    worker = Worker(repo)
    worker.queue.clock = identity.clock
    claim = claim_render(worker.queue, worker.intake.promote_next())
    numbers = [n for n in range(1, count + 1) if n != failed]
    for n in numbers:
        register_clip(worker.queue, claim, n, f"render {n}".encode())
    if failed:
        register_clip(worker.queue, claim, count + 1, b"outside approval")
    complete_render(worker.queue, claim, failed_number=failed)
    restarted = Worker(repo)
    restarted.publishing.clock = identity.clock
    assert restarted.publishing.expand_next()
    entry, = client.get(PREFIX + "/overview").json()
    assert entry["receipt"]["consent"]["metadata"] == captions
    assert [item["clip_number"] for item in entry["reels"]] == numbers
    for item in entry["reels"]:
        approved = PublishingMetadata(repo).approved(item["id"])
        assert approved.model_dump() == item["metadata"] == captions[item["clip_number"] - 1]


@pytest.mark.parametrize("size", [0, 3, 4, 5, 6])
def test_reject_incomplete_or_invalid_caption_list(repo, owner, size):
    _, client = owner
    project, revision = save_link(client, URL, "invalid list", count=4)
    body = request_for(revision)
    captions = [dict(body["consent"]["metadata"]) for _ in range(size)]
    if size == 4:
        captions[-1]["reel_caption"] = " "
    body["consent"]["metadata"] = captions
    response = client.post(f"{PREFIX}/projects/{project}/queue", json=body)
    assert response.status_code == 422
    if size in (3, 5):
        assert response.json()["error"]["code"] == "caption_count_mismatch"
    assert not rows(repo, t.publishing_intake)


def test_owner_only_and_ordinary_creation(repo, owner):
    identity, client = owner
    project, revision = save_link(client, URL, "owner")
    url = f"{PREFIX}/projects/{project}/queue"
    body = request_for(revision, caption="")
    assert client.post(url, json=body, headers={"origin": "https://elsewhere.invalid"}).status_code == 403
    with owner_client(repo, identity) as dormant:
        assert dormant.post(url, json=body).status_code == 404
    first = enqueue(client, project, body)
    assert first["consent"]["metadata"]["without_caption"] and first["state"] == "needs_original"
    path = f"{PREFIX}/queue/{first['sequence']}"
    listing = client.get(f"{PREFIX}/queue")
    assert listing.json() == [first] and listing.headers["cache-control"] == "no-store"
    assert client.get(f"{PREFIX}/queue/before/{first['sequence']}").json() == []
    client.cookies.set("session", "visitor")
    assert client.get(path).status_code == client.get(f"{PREFIX}/queue").status_code == 403
    assert client.post(url, json=body).status_code == client.delete(path).status_code == 403
    client.cookies.set("session", "second")
    assert client.get(path).json() == first
    assert client.delete(path).json()["state"] == "cancelled"
    assert client.delete(path).json()["state"] == "cancelled"
    response = client.post(f"/api/v1/projects/{project}/creations",
                           json=dict(expected_revision=revision, idempotency_key="ordinary"))
    assert response.status_code == 202, response.text
    assert not rows(repo, t.publishing_intents)


def test_overview_receipt_recovery_and_reel_controls(repo, owner):
    identity, client = owner
    worker = Worker(repo)
    worker.queue.clock = identity.clock
    a, rev = save_link(client, URL, "First")
    b, other_rev = save_link(client, OTHER, "Second", captions=False, count=2)
    declare(client, register_upload(repo, b"original A"), URL)
    declare(client, register_upload(repo, b"original B"), OTHER)
    first = enqueue(client, a, request_for(rev, key="original-key"))
    job = worker.intake.promote_next()
    claim = claim_render(worker.queue, job)
    second = enqueue(client, b, request_for(other_rev, OTHER, caption=CAPTIONS[1]))
    path = PREFIX + f"/queue/{first['sequence']}/reels"
    overview = PREFIX + "/overview"
    recovery = PREFIX + f"/projects/{a}/queue/recover"
    key = dict(client_id="local", idempotency_key="original-key")
    client.cookies.set("session", "visitor")
    assert client.post(recovery, json=key).status_code == client.get(overview).status_code == 403
    assert client.post(path, json={"action": "pause"}).status_code == 403
    client.cookies.set("session", "second")
    recovered = client.post(recovery, json=key).json()
    assert recovered["sequence"] == first["sequence"] and recovered["job_id"] == job
    assert client.post(recovery, json={**key, "idempotency_key": "different"}).status_code == 404
    listing = client.get(overview).json()
    queued, processing = listing
    assert queued["receipt"] == second and queued["position"] == 1
    assert queued["processing_state"] == "waiting" and not queued["subtitles"]
    assert processing["processing_state"] == "running" and processing["stage"] == "render"
    assert processing["receipt"]["consent"]["metadata"]["reel_caption"] == CAPTIONS[0]
    assert client.get(overview + f"/before/{second['sequence']}").json() == [processing]
    assert client.post(path, json={"action": "pause"}).status_code == 204
    assert repo.get_job(job).state == "running"
    for number in (1, 2, 3):
        register_clip(worker.queue, claim, number, f"render {number}".encode())
    complete_render(worker.queue, claim)
    restarted = Worker(repo)
    restarted.publishing.clock = identity.clock
    assert restarted.publishing.expand_next()
    assert {row.state for row in rows(repo, t.publishing_deliveries)} == {"paused"}
    item = client.get(overview).json()[1]["reels"][0]
    edit = dict(version=item["version"], confirmed=True, metadata=dict(reel_caption="New exact caption 🎞️\n #Update ",
                visibility="public", without_caption=False))
    assert client.post(path + "/" + item["id"], json={**edit, "confirmed": False}).status_code == 409
    assert client.post(path + "/" + item["id"], json=edit).status_code == 204
    assert client.post(path + "/" + item["id"], json=edit).status_code == 409
    edited = client.get(overview).json()[1]
    assert edited["reels"][0]["metadata"] == edit["metadata"]
    assert edited["receipt"]["consent"]["metadata"]["reel_caption"] == CAPTIONS[0]
    assert client.post(path, json={"action": "resume"}).status_code == 204

    published, sending = [reel["id"] for reel in edited["reels"][1:]]
    published_us = time_us(identity.clock())
    permalink = "https://www.instagram.com/reel/Fixture_7/"
    with repo.engine.begin() as connection:
        connection.execute(t.publishing_deliveries.update().where(t.publishing_deliveries.c.id == published).values(state="published"))
        connection.execute(t.publishing_deliveries.update().where(t.publishing_deliveries.c.id == sending).values(state="processing"))
        connection.execute(t.publishing_reservations.update().where(t.publishing_reservations.c.delivery_id == published)
                           .values(published_us=published_us))
        connection.execute(t.publishing_dispatch.update().where(t.publishing_dispatch.c.delivery_id == published)
                           .values(post_id="8101"))
        connection.execute(t.publishing_reels.insert().values(id=new_id(), delivery_id=published,
                           created_us=published_us, media_id="8101", permalink=permalink))
        connection.execute(t.publishing_dispatch.update().where(t.publishing_dispatch.c.delivery_id == sending)
                           .values(operation_id=new_id()))
    assert client.post(path, json={"action": "cancel"}).status_code == 204
    assert client.post(path, json={"action": "resume"}).status_code == 409
    assert client.post(path, json={"action": "cancel"}).status_code == 204
    status = client.get(overview).json()[1]
    assert status["reel_state"] == "cancelled"
    assert [reel["state"] for reel in status["reels"]] == ["cancelled", "published", "processing"]
    assert status["reels"][1]["link"] == permalink
    assert status["reels"][1]["published_at"] == "2026-12-22T06:30:00Z"
    assert status["reels"][2]["in_flight"] and not status["reels"][2]["editable"]
    assert not rows(repo, t.publishing_attempts)


def test_withdrawn_and_conflicting_binding_recovers_original_queue_number(repo, owner):
    identity, client = owner
    worker = Worker(repo)
    worker.queue.clock = identity.clock
    project, revision = save_link(client, SHARE, "missing")
    body = request_for(revision, URL)
    first = enqueue(client, project, body)
    assert first["state"] == "needs_original" and worker.intake.promote_next() is None
    path = f"{PREFIX}/queue/{first['sequence']}"
    other = register_upload(repo, b"another recording")
    declare(client, other, OTHER)
    assert client.post(path + "/original", json=dict(asset_id=other, url=OTHER, rights_confirmed=True)).status_code == 409
    assert client.post(path + "/original", json=dict(asset_id=other, rights_confirmed=True)).status_code == 409
    assert client.get(path).json() == first

    source = register_upload(repo, b"first declaration")
    attached = client.post(path + "/original", json=dict(asset_id=source, url=SHARE, rights_confirmed=True))
    assert attached.status_code == 200 and attached.json()["sequence"] == first["sequence"]
    assert client.delete(f"{PREFIX}/originals/{source}").status_code == 204
    replacement = register_upload(repo, b"replacement declaration")
    declare(client, replacement, "https://www.youtube.com/shorts/AbCdEfGhI_1")
    assert worker.intake.promote_next() is None
    assert client.get(path).json()["state"] == "needs_original"
    assert not rows(repo, t.jobs)
    reattach = dict(asset_id=replacement, rights_confirmed=True)
    ready = client.post(path + "/original", json=reattach)
    assert ready.status_code == 200 and ready.json()["state"] == "waiting"
    assert client.post(path + "/original", json=reattach).json() == ready.json()
    job_id = worker.intake.promote_next()
    assert job_id and worker.intake.promote_next() is None
    assert worker.queue.plan_for(job_id).parameters["source_asset_id"] == replacement
    assert enqueue(client, project, request_for(revision, SHARE))["job_id"] == job_id

    claim = claim_render(worker.queue, job_id, source=repo.get_asset(replacement))
    register_clip(worker.queue, claim, 1, b"ready")
    assert client.delete(f"{PREFIX}/originals/{replacement}").status_code == 204
    assert complete_render(worker.queue, claim).state == "completed"
    assert worker.publishing.expand_next()
    assert rows(repo, t.publishing_batches)[0]["holds"] == [{"reason": "source_ineligible", "clip_number": None, "account": None}]
    assert not rows(repo, t.publishing_deliveries)


def test_account_replaced_before_admission(repo, owner):
    identity, client = owner
    asset_id = register_upload(repo, b"account test")
    declare(client, asset_id, URL)
    project, revision = save_link(client, URL, "account")
    first = enqueue(client, project, request_for(revision))
    identity.ids["instagram"] = "replacement-account"
    connect(client, "instagram")
    worker = Worker(repo)
    assert worker.intake.promote_next() is None
    status = worker.intake.get("owner", first["sequence"])
    assert (status.state, status.reason) == ("failed", "account_changed")
    assert not rows(repo, t.jobs) and not rows(repo, t.publishing_deliveries)


def test_partial_drafts_and_duplicate_files(repo, owner):
    identity, client = owner
    worker = Worker(repo)
    worker.queue.clock = identity.clock
    asset_id = register_upload(repo, b"partial original")
    declare(client, asset_id, URL)
    project, revision = save_link(client, URL, "partial")
    enqueue(client, project, request_for(revision))
    job_id = worker.intake.promote_next()
    claim = claim_render(worker.queue, job_id, source=repo.get_asset(asset_id))
    register_clip(worker.queue, claim, 1, b"one final")
    register_clip(worker.queue, claim, 2, b"unranked", draft=True)
    register_clip(worker.queue, claim, 3, b"one final")
    register_clip(worker.queue, claim, 5, b"depends on the picture", needs_media=True)
    assert complete_render(worker.queue, claim, failed_number=4).state == "partial"
    assert worker.publishing.expand_next()
    first, = rows(repo, t.publishing_reservations)
    assert {hold["reason"] for hold in rows(repo, t.publishing_batches)[0]["holds"]} == {
        "render_failed", "draft_needs_review", "duplicate_file"}
    held = [hold["clip_number"] for hold in rows(repo, t.publishing_batches)[0]["holds"] if hold["reason"] == "draft_needs_review"]
    assert held == [2, 5]

    _, later_revision = save_link(client, OTHER, "later", project_id=project, revision=revision)
    later = enqueue(client, project, request_for(later_revision, OTHER, key="later", caption=""))
    assert later["state"] == "needs_original" and worker.intake.promote_next() is None
    late_asset = register_upload(repo, b"late original")
    attached = client.post(f"{PREFIX}/queue/{later['sequence']}/original",
                           json=dict(asset_id=late_asset, rights_confirmed=True))
    assert attached.status_code == 200 and attached.json()["sequence"] == later["sequence"]
    job_id = worker.intake.promote_next()
    claim = claim_render(worker.queue, job_id, source=repo.get_asset(late_asset))
    register_clip(worker.queue, claim, 1, b"one final")
    register_clip(worker.queue, claim, 2, b"new final")
    assert complete_render(worker.queue, claim).state == "completed"
    assert worker.publishing.expand_next()
    assert worker.publishing.expand_next() is None
    first, next_slot = rows(repo, t.publishing_reservations, t.publishing_reservations.c.scheduled_us)
    assert from_us(next_slot["scheduled_us"]) - from_us(first["scheduled_us"]) == HOUR
    assert PublishingMetadata(repo).approved(first["delivery_id"]).reel_caption == CAPTIONS[0]
    blank = PublishingMetadata(repo).approved(next_slot["delivery_id"])
    assert blank.without_caption and blank.reel_caption == ""


@pytest.mark.parametrize("outcome", ["zero", "failed", "cancelled"])
def test_no_posts_for_empty_or_unsuccessful_jobs(repo, owner, outcome):
    _, client = owner
    worker = Worker(repo)
    asset_id = register_upload(repo, b"outcome original")
    declare(client, asset_id, URL)
    project, revision = save_link(client, URL, outcome)
    enqueue(client, project, request_for(revision))
    job_id = worker.intake.promote_next()
    if outcome == "zero":
        claim = claim_render(worker.queue, job_id, source=repo.get_asset(asset_id))
        assert worker.queue.complete(claim, StageOutput(no_candidates=True)).state == "completed"
    elif outcome == "failed":
        claim = worker.queue.claim(new_id())
        assert worker.queue.fail(claim, MediaError("source_failed", "The fixture import failed.", stage="import")).state == outcome
    else:
        assert worker.queue.cancel(job_id).state == outcome
    worker.publishing.expand_next()
    assert not rows(repo, t.publishing_deliveries)


def test_five_and_two_keep_exact_captions_through_worker_restart(repo, offline, tmp_path, monkeypatch):
    clock = offline.clock
    worker = Worker(repo)
    worker.queue.clock = clock
    with owner_client(repo, offline, instagram_queue=True) as client:
        client.app.dependency_overrides[intake] = lambda: worker.intake
        source_a = attach(client, 0, original(tmp_path, 0, 5))
        project, revision_a = save_link(client, URL, "first")
        a = enqueue(client, project, request_for(revision_a, SHARE, key="a"))
        assert a["state"] == "waiting"
        source_b = attach(client, 1, original(tmp_path, 1, 2))
        _, revision_b = save_link(client, OTHER, "second", project_id=project, revision=revision_a, captions=False, count=2)
        with monkeypatch.context() as patch:
            install_scripted_selection(patch, LINES[:5])
            assert worker.run_once()
            job_a = worker.intake.get("owner", a["sequence"]).job_id
            assert job_a
            clock.now += timedelta(seconds=1)
            body_b = request_for(revision_b, OTHER, key="b", caption=CAPTIONS[1])
            b = enqueue(client, project, body_b)
            assert b["state"] == "waiting" and b["job_id"] is None
            assert b == enqueue(client, project, {**body_b, "source_url": "https://youtu.be/AbCdEfGhI_2"})
            changed = deepcopy(body_b)
            changed["consent"]["metadata"]["reel_caption"] += "edit"
            response = client.post(f"{PREFIX}/projects/{project}/queue", json=changed)
            assert response.status_code == 409 and response.json()["error"]["code"] == "idempotency_conflict"
            assert finish(worker, job_a).state == "completed"
    clock.now += MINUTE
    with closing(Database(repo.store.root)) as reopened:
        reopened.upgrade()
        recovered = Repository(reopened)
        restarted = Worker(recovered)
        restarted.queue.clock = clock
        with monkeypatch.context() as patch:
            install_scripted_selection(patch, [LINES[0], LINES[5]])
            assert restarted.run_once()
            job_b = restarted.intake.get("owner", b["sequence"]).job_id
            assert job_b and finish(restarted, job_b).state == "completed"
        assert restarted.worker_id != worker.worker_id and restarted.publishing.expand_next()
        assert recovered.get_project(project).current_revision == revision_b
        files, batches, orders = {}, {}, []
        for job_id, source_id, revision, captions in (
                (job_a, source_a, revision_a, True), (job_b, source_b, revision_b, False)):
            plan = restarted.queue.plan_for(job_id)
            assert plan.parameters["include_captions"] is captions
            assert plan.parameters["publishing_export"] == REEL_EXPORT
            assert plan.parameters["source_asset_id"] == source_id and "url" not in plan.parameters
            assert recovered.get_job(job_id).revision == revision
            cards = restarted.queue.results(job_id)["render"].data["clips"]
            files[job_id] = [card["asset_id"] for card in cards]
            for asset_id in files[job_id]:
                _, path = AssetService(recovered).resolve(asset_id)
                media = validate_media(path, required=("video", "audio"))
                assert (media.video.width, media.video.height, media.video.codec, media.audio.codec) == (1080, 1920, "h264", "aac")
            batches[job_id] = dict(job_id=job_id, revision=revision, subtitles=captions, clips=files[job_id])
        assert [len(files[job]) for job in (job_a, job_b)] == [5, 2]
        slots = rows(recovered, t.publishing_reservations, t.publishing_reservations.c.scheduled_us)
        assert len(slots) == 7 and {slot["platform"] for slot in slots} == {"instagram"}
        approved = PublishingMetadata(recovered)
        deliveries = {row["id"]: row for row in rows(recovered, t.publishing_deliveries)}
        base = from_us(slots[0]["scheduled_us"])
        for i, slot in enumerate(slots):
            delivery = deliveries[slot["delivery_id"]]
            job_id, caption = (job_a, CAPTIONS[0]) if i < 5 else (job_b, CAPTIONS[1])
            assert delivery["asset_id"] == files[job_id][i % 5]
            at = from_us(slot["scheduled_us"])
            assert at == base + i * HOUR and slot["interval_minutes"] == 60
            assert approved.approved(delivery["id"]).reel_caption == caption
            orders.append(dict(job_id=job_id, asset_id=delivery["asset_id"], delivery_id=delivery["id"],
                               caption=caption, scheduled_ist=at.astimezone(IST).isoformat()))
        store = PrivateStore(clock)
        staging = PublishingStaging(recovered, store, max_bytes=64_000_000, clock=clock)
        assert all(staging.stage_next() for _ in slots)
        assert {row["state"] for row in rows(recovered, t.publishing_deliveries)} == {"queued"}
        dispatch = PublishingDispatch(recovered, clock=clock)
        dispatch.set_paused(False)
        assert dispatch.claim("instagram", new_id(), prepare=True) is None
        assert not rows(recovered, t.publishing_attempts)
        (tmp_path / "instagram-queue.json").write_text(json.dumps(dict(
            local=True, account_fixture=True, automatic_caption_approval=True, worker_restarted=True,
            queue_numbers=[a["sequence"], b["sequence"]], batches=list(batches.values()),
            reservations=orders, publishing_attempts=0), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
