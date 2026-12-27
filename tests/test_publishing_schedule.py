"""PUB14 acceptance with a simulated clock, private bytes and independent publishers."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta
from hashlib import sha256
import json
from threading import Barrier

import pytest

from app.api.publishing import PREFIX
from app.domain.base import new_id
from app.media.probe import binary
from app.media.process import run_process
from app.publisher.instagram import InstagramAdapter
from app.publisher.runtime import Publisher
from app.storage import tables as t
from app.storage.database import Database
from app.storage.publishing_accounts import ConnectedProvider
from app.storage.publishing_dispatch import CLAIM_LEASE
from app.storage.publishing_service import PublishingQueue
from app.storage.publishing_staging import ObjectReceipt, RECOVERY_MARGIN, STAGED_MAX_AGE
from app.storage.repository import Repository
from app.storage.resource_service import time_us
from app.storage.retention_service import RetentionService, from_us
from app.worker.runtime import Worker
from test_publisher import ready, slots, times
from test_publishing_access import OTHER, owner_client
from test_publishing_instagram_queue import CAPTIONS, IST, declare, enqueue, owner, register_upload, request_for, save_link
from test_publishing_queue import (ACCOUNTS, Clock, URL, approved_jobs, claim_render, complete_render,
                                   legacy_download_job, register_clip, repo, rows)
from test_publishing_staging import PrivateStore, expanded_batch
from test_publishing_workflow import HOUR, MINUTE, Reels, offline, saved_link

INSTAGRAM = "instagram"


def receipt(tmp_path, name, result):
    (tmp_path / name).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


@pytest.fixture
def mp4s(tmp_path):
    output = []
    for index in range(7):
        path = tmp_path / f"reel-{index + 1}.mp4"
        run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=teal:s=144x256:r=30:d=4",
            "-f", "lavfi", "-i", f"sine=frequency={440 + index * 40}:sample_rate=48000:duration=4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "30", "-threads", "1", "-c:a", "aac",
            "-b:a", "96k", "-use_editlist", "0", "-movflags", "+faststart", str(path)])
        output.append(path.read_bytes())
    return output


class StalledReels(Reels):
    def media_publish(self, token, account, *, creation_id):
        if not self.publishes:
            self.clock.now += 45 * MINUTE
        return super().media_publish(token, account, creation_id=creation_id)


def test_numbered_captions_reach_matching_instagram_uploads(repo, owner, mp4s):
    identity, client = owner
    clock = identity.clock
    worker = Worker(repo)
    worker.queue.clock = clock
    declare(client, register_upload(repo, mp4s[-1]), URL)
    project, revision = save_link(client, URL, "numbered")
    captions = [*CAPTIONS, "Third", "", "Last one #Final"]
    body = request_for(revision)
    body["consent"]["metadata"] = [request_for(revision, caption=caption)["consent"]["metadata"]
                                   for caption in captions]
    enqueue(client, project, body)
    claim = claim_render(worker.queue, worker.intake.promote_next())
    for number, payload in enumerate(mp4s[:5], 1):
        register_clip(worker.queue, claim, number, payload)
    complete_render(worker.queue, claim)
    store = PrivateStore(clock)
    simulator = Reels(store, clock)
    adapter = InstagramAdapter(repo, store, simulator, sign_get=simulator.sign, clock=clock, instagram_owner="owner")
    provider = ConnectedProvider(identity.service(repo), "owner", adapter)
    publisher = Publisher(repo, store, {INSTAGRAM: provider}, max_bytes=1_000_000, clock=clock, instagram_owner="owner")
    publisher.dispatch.set_paused(False)
    for _ in captions:
        assert publisher.prepare_next()
    for number in range(5):
        due = from_us(slots(repo, INSTAGRAM)[number].scheduled_us)
        clock.now = max(clock.now, due - 15 * MINUTE)
        assert publisher.deliver_next(INSTAGRAM)
        clock.now += MINUTE
        assert publisher.deliver_next(INSTAGRAM)
        clock.now = max(clock.now, due)
        assert publisher.deliver_next(INSTAGRAM)
        if number == 0:  # The simulator drops the first publish receipt.
            clock.now += MINUTE
            assert publisher.deliver_next(INSTAGRAM)
    assert [text for text, _ in simulator.requests] == captions
    assert [data for _, data in simulator.posts.values()] == mp4s[:5]
    assert [item.state for item in slots(repo, INSTAGRAM)] == ["published"] * 5
    assert simulator.publishes == [simulator.publishes[0] + i * HOUR for i in range(5)]


def test_two_links_reels_after_midnight_stall_and_restart(repo, offline, mp4s, tmp_path):
    clock = offline.clock
    first_due = datetime(2026, 12, 27, 23, 30, tzinfo=IST)
    clock.now = first_due - 15 * MINUTE
    store = PrivateStore(clock)
    simulator = StalledReels(store, clock)

    def publisher_for(repository):
        adapter = InstagramAdapter(repository, store, simulator, sign_get=simulator.sign, clock=clock)
        provider = ConnectedProvider(offline.service(repository), "owner", adapter)
        return Publisher(repository, store, {INSTAGRAM: provider}, max_bytes=1_000_000, clock=clock)

    def submit(client, index, caption):
        url = (URL, OTHER)[index]
        project, body = saved_link(client, index, (5, 2)[index], destinations=(ACCOUNTS[1],))
        consent = body["publishing"]["simulation"]
        consent["start_at"] = max(clock(), first_due).isoformat()
        consent["metadata"]["text"]["reel_caption"] = caption
        source = register_upload(repo, mp4s[-(index + 1)])
        declare(client, source, url)
        response = client.post(f"/api/v1/projects/{project}/creations", json=body)
        assert response.status_code == 202, response.text
        return response.json()["id"]

    def render(worker, job, payloads):
        claim = claim_render(worker.queue, job)
        files = [register_clip(worker.queue, claim, number, payload) for number, payload in enumerate(payloads, 1)]
        complete_render(worker.queue, claim)
        return files

    worker = Worker(repo)
    worker.queue.clock = clock
    publisher = publisher_for(repo)
    with owner_client(repo, offline, simulation=True) as client:
        a = submit(client, 0, CAPTIONS[0])
        files_a = render(worker, a, mp4s[:5])
        for _ in files_a:
            assert publisher.prepare_next()
        assert times(repo, INSTAGRAM) == [first_due + i * HOUR for i in range(5)]
        assert publisher.deliver_next(INSTAGRAM)
        clock.now += MINUTE
        assert publisher.deliver_next(INSTAGRAM)
        clock.now = first_due
        assert publisher.deliver_next(INSTAGRAM)
        actual_first = first_due + 45 * MINUTE
        assert simulator.publishes == [actual_first]
        stalled = slots(repo, INSTAGRAM)[0]
        assert stalled.state == "sending" and stalled.published_us is None
        b = submit(client, 1, CAPTIONS[1])
        files_b = render(worker, b, mp4s[5:])
        for _ in files_b:
            assert publisher.prepare_next()
        initial = times(repo, INSTAGRAM)
        assert initial == [first_due + i * HOUR for i in range(7)]
        assert slots(repo, INSTAGRAM)[0].operation_id == stalled.operation_id
        assert all(item.published_us is None for item in slots(repo, INSTAGRAM))

    with closing(Database(repo.store.root)) as reopened:
        reopened.upgrade()
        recovered = Repository(reopened)
        restarted = publisher_for(recovered)
        assert restarted.deliver_next(INSTAGRAM)
        assert from_us(slots(recovered, INSTAGRAM)[0].published_us) == actual_first
        after_confirmation = times(recovered, INSTAGRAM)
        assert after_confirmation == [first_due] + [actual_first + i * HOUR for i in range(1, 7)]

        next_id = slots(recovered, INSTAGRAM)[1].delivery_id
        restarted.dispatch.change(next_id, "pause")
        clock.now += 3 * HOUR
        assert not restarted.deliver_next(INSTAGRAM) and simulator.publishes == [actual_first]
        RetentionService(recovered, clock=clock).sweep()
        media = {row.asset_id: row for row in rows(recovered, t.publishing_media)}
        staged = []
        with owner_client(recovered, offline, simulation=True) as client:
            for job, files, caption in ((a, files_a, CAPTIONS[0]), (b, files_b, CAPTIONS[1])):
                for number, (asset, path) in enumerate(files, 1):
                    status = client.get(f"/api/v1/assets/{asset.id}/content", params={"job_id": job})
                    assert status.status_code == 410 and not path.exists()
                    obj = media[asset.id]
                    assert store.head(obj.id) == ObjectReceipt(asset.size_bytes, asset.sha256)
                    assert store.puts.count(obj.id) == 1
                    staged.append(dict(job_id=job, clip=number, caption=caption, sha256=asset.sha256,
                        size_bytes=asset.size_bytes, object_id=obj.id, normal_download_status=status.status_code,
                        staged_until=from_us(obj.retain_until_us).isoformat()))

        restarted.dispatch.change(next_id, "resume")
        after_resume = times(recovered, INSTAGRAM)
        resumed = clock()
        assert after_resume == [first_due] + [resumed + i * HOUR for i in range(6)]
        assert restarted.deliver_next(INSTAGRAM)
        clock.now += MINUTE
        assert restarted.deliver_next(INSTAGRAM)
        competing = publisher_for(recovered)
        barrier = Barrier(2)

        def claim(candidate):
            barrier.wait(timeout=5)
            return candidate.dispatch.claim(INSTAGRAM, candidate.worker_id, prepare=True)

        with ThreadPoolExecutor(max_workers=2) as pool:
            claims = list(pool.map(claim, (restarted, competing)))
        assert len([item for item in claims if item]) == 1
        assert len(simulator.publishes) == 1
        clock.now += CLAIM_LEASE
        assert restarted.deliver_next(INSTAGRAM)
        for _ in range(5):
            pending = next(item for item in slots(recovered, INSTAGRAM) if item.state == "queued")
            clock.now = from_us(pending.scheduled_us) - 15 * MINUTE
            assert restarted.deliver_next(INSTAGRAM)
            clock.now += MINUTE
            assert restarted.deliver_next(INSTAGRAM)
            clock.now = from_us(pending.scheduled_us)
            assert restarted.deliver_next(INSTAGRAM)

        final = slots(recovered, INSTAGRAM)
        assert len(final) == len(simulator.posts) == 7 and not slots(recovered, "youtube")
        assert len({item.post_id for item in final}) == 7 and all(item.state == "published" for item in final)
        assert [item[0] for item in simulator.requests] == [CAPTIONS[0]] * 5 + [CAPTIONS[1]] * 2
        assert [sha256(data).hexdigest() for _, data in simulator.posts.values()] == [item["sha256"] for item in staged]
        intervals = [(late - early).total_seconds() for early, late in zip(simulator.publishes, simulator.publishes[1:])]
        assert intervals == [10_890] + [3600] * 5
        attempts = rows(recovered, t.publishing_attempts, t.publishing_attempts.c.started_us)
        first_attempts = [item.record for item in attempts if item.delivery_id == stalled.delivery_id]
        recovery = [item for item in first_attempts if item["action"] in ("send", "check")]
        assert [item["outcome"] for item in recovery] == ["lease_expired", "published"]
        assert len({item["operation_id"] for item in recovery}) == 1
        assert len({item["worker_id"] for item in recovery}) == 2
        restarted.staging.sweep()
        assert not store.objects and not rows(recovered, t.publishing_transfers)
        receipt(tmp_path, "two-links.json", dict(simulated=True, offline_seconds=10_800,
            planned_ist=[date.astimezone(IST).isoformat() for date in initial],
            after_confirmation_ist=[date.astimezone(IST).isoformat() for date in after_confirmation],
            after_resume_ist=[date.astimezone(IST).isoformat() for date in after_resume],
            actual_ist=[date.astimezone(IST).isoformat() for date in simulator.publishes],
            actual_intervals_seconds=intervals, competing_claims=2, granted_claims=1, recovery=recovery, files=staged))


def test_start_rechecks_latest_confirmation_after_claim(repo):
    clock, publisher, _, _ = ready(repo)
    assert publisher.deliver_next(INSTAGRAM)
    clock.now += HOUR
    claim = publisher.dispatch.claim(INSTAGRAM, new_id())
    transfer = publisher.staging.acquire_transfer(claim.operation.delivery_id)
    first = slots(repo, INSTAGRAM)[0]
    confirmed = clock() - 5 * MINUTE
    with repo.engine.begin() as db:
        # Correct the first receipt after claim but before arming the second operation.
        r = t.publishing_reservations
        db.execute(r.update().where(r.c.delivery_id == first.delivery_id).values(published_us=time_us(confirmed)))
    assert not publisher.dispatch.start(claim, transfer)
    publisher.staging.release_transfer(transfer.id)
    second = slots(repo, INSTAGRAM)[1]
    assert second.operation_id is None and not second.claim_id
    assert from_us(second.scheduled_us) == confirmed + HOUR
    assert not publisher.deliver_next(INSTAGRAM)
    clock.now = confirmed + HOUR
    assert publisher.deliver_next(INSTAGRAM)
    assert from_us(slots(repo, INSTAGRAM)[1].published_us) == confirmed + HOUR


def test_maintenance_extends_an_existing_unexpired_copy(repo):
    clock, publisher, _, _ = ready(repo, 1)
    media, = rows(repo, t.publishing_media)
    due = clock() + 27 * HOUR
    with repo.engine.begin() as db:
        # Earlier publishers kept even far-future reservations for only 24 hours.
        r = t.publishing_reservations
        db.execute(r.update().where(r.c.platform == INSTAGRAM).values(scheduled_us=time_us(due)))
    clock.now = from_us(media.retain_until_us) - MINUTE
    publisher.staging.sweep()
    assert from_us(rows(repo, t.publishing_media)[0].retain_until_us) == due + RECOVERY_MARGIN
    clock.now = due
    publisher.staging.sweep()
    assert publisher.staging.store.head(media.id)


def test_queue_checks_capacity_before_promising_any_slot(repo, tmp_path):
    clock = Clock()
    jobs = approved_jobs(repo, clock)
    queue = PublishingQueue(repo, max_bytes=10, clock=clock)
    for payload in (b"first!", b"too much", b"file is too big", b"fits"):
        job = legacy_download_job(repo, jobs)
        render = claim_render(jobs.queue, job.id)
        register_clip(jobs.queue, render, 1, payload)
        complete_render(jobs.queue, render)
        assert queue.expand_next() == render.attempt_id
    # The first unsettled file owns its bytes even before any stager starts.
    files = rows(repo, t.publishing_files)
    accepted = [file.size_bytes for file in files if file.protected_until_us]
    assert sorted(accepted) == [4, 6] and not rows(repo, t.publishing_media)
    assert len(slots(repo, INSTAGRAM)) == 2 and len(slots(repo, "youtube")) == 2
    holds = [hold for batch in rows(repo, t.publishing_batches) for hold in batch.holds]
    assert sorted(hold["reason"] for hold in holds) == ["staging_file_too_large"] * 2 + ["staging_storage_full"] * 2
    receipt(tmp_path, "capacity.json", dict(cap_bytes=10, reserved_file_sizes=accepted, staged_before_admission=0,
        held=[dict(reason=hold["reason"], platform=hold["account"]["platform"]) for hold in holds]))


def test_backlog_extends_private_copies_within_limit_and_surfaces_attention(repo, owner, mp4s, tmp_path, monkeypatch):
    from app.api import publishing

    identity, client = owner
    clock = identity.clock
    start = clock()
    # Keep the real overview and control routes on the publication test clock.
    dashboard = publishing.InstagramQueueDashboard
    monkeypatch.setattr(publishing, "InstagramQueueDashboard", lambda service, **_: dashboard(service, clock=clock))
    store = PrivateStore(clock)
    publisher = Publisher(repo, store, {}, max_bytes=1_000_000, clock=clock)
    jobs = approved_jobs(repo, clock)
    a = legacy_download_job(repo, jobs)
    render = claim_render(jobs.queue, a.id)
    older = [register_clip(jobs.queue, render, i, f"backlog fixture {i}".encode() if i != 42 else mp4s[-1])
             for i in range(1, 44)]
    complete_render(jobs.queue, render)
    for _ in older:
        assert publisher.prepare_next()
    original = times(repo, INSTAGRAM)
    assert original == [start + i * HOUR for i in range(43)]
    before = {row.asset_id: row for row in rows(repo, t.publishing_media)}
    asset, path = older[-2]
    old_deadline = from_us(before[asset.id].retain_until_us)
    assert old_deadline == start + 45 * HOUR

    clock.now += 3 * HOUR
    project, rev = save_link(client, OTHER, "Backlog", count=3)
    declare(client, register_upload(repo, b"authorized second source"), OTHER)
    accepted = enqueue(client, project, request_for(rev, OTHER, caption=CAPTIONS[1]))
    worker = Worker(repo)
    worker.queue.clock = clock
    b = worker.intake.promote_next()
    render = claim_render(worker.queue, b)
    newer = [register_clip(worker.queue, render, i, payload) for i, payload in enumerate(mp4s[:3], 1)]
    complete_render(worker.queue, render)
    assert publisher.prepare_next() and publisher.prepare_next() and not publisher.prepare_next()
    projected = times(repo, INSTAGRAM)
    assert projected == [start + i * HOUR for i in range(3, 48)]
    overview, = client.get(PREFIX + "/overview").json()
    assert overview["receipt"]["sequence"] == accepted["sequence"]
    assert overview["reel_state"] == "needs_review" and overview["holds"] == ["staging_window_exceeded"]
    assert [datetime.fromisoformat(item["retain_until"]) for item in overview["reels"]] == [start + 50 * HOUR, start + 51 * HOUR]
    assert [item["metadata"]["reel_caption"] for item in overview["reels"]] == [CAPTIONS[1]] * 2
    reserved = slots(repo, INSTAGRAM)
    assert reserved[-3].state == "needs_review" and reserved[-3].error_code == "staging_window_exceeded"
    assert not rows(repo, t.publishing_attempts)

    after = {row.asset_id: row for row in rows(repo, t.publishing_media)}
    last = reserved[-4]
    assert last.sha256 == asset.sha256
    assert from_us(after[asset.id].retain_until_us) == start + STAGED_MAX_AGE
    assert from_us(after[asset.id].retain_until_us) == from_us(last.scheduled_us) + RECOVERY_MARGIN
    staged = []
    for record, _ in older + newer:
        obj = after.get(record.id)
        if obj:
            assert store.head(obj.id) == ObjectReceipt(record.size_bytes, record.sha256)
        staged.append(dict(asset_id=record.id, size_bytes=record.size_bytes, sha256=record.sha256,
            object_id=obj.id if obj else None, retain_until=from_us(obj.retain_until_us).isoformat() if obj else None))
    clock.now = start + 46 * HOUR
    RetentionService(repo, clock=clock).sweep()
    download = client.get(f"/api/v1/assets/{asset.id}/content", params={"job_id": a.id})
    assert download.status_code == 410 and not path.exists()
    transfer = publisher.staging.acquire_transfer(last.delivery_id)
    orphan = new_id()
    store.objects[orphan] = (b"orphan", clock() - 2 * HOUR)
    assert sha256(store.read(transfer.object_id)).hexdigest() == asset.sha256
    clock.now = start + STAGED_MAX_AGE - timedelta(seconds=1)
    publisher.staging.release_transfer(transfer.id)
    transfer = publisher.staging.acquire_transfer(last.delivery_id)
    clock.now += timedelta(seconds=1)
    publisher.staging.sweep()
    publisher.staging.sweep_orphans()
    assert store.head(orphan) is None and store.head(transfer.object_id)
    warning, = client.get(PREFIX + "/overview").json()
    assert warning["reels"][0]["reason"] == "staging_deadline_near"
    publisher.staging.release_transfer(transfer.id)
    publisher.staging.sweep()
    assert store.head(transfer.object_id) is None
    receipt(tmp_path, "backlog.json", dict(simulated=True, initial_ist=[at.astimezone(IST).isoformat() for at in original],
        projected_ist=[at.astimezone(IST).isoformat() for at in projected], intervals_seconds=[3600] * (len(projected) - 1),
        verified_after_hours=46, normal_download_status=download.status_code, recovered_sha256=asset.sha256,
        old_deadline=old_deadline.isoformat(), extended_deadline=(start + STAGED_MAX_AGE).isoformat(),
        active_transfer_protected=True, orphan_cleaned=True, queue_attention=overview["holds"],
        warning_before_expiry=warning["reels"][0]["reason"], files=staged))
