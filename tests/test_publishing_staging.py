"""Stage real test clips and exercise private-store recovery with an injected clock."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256 as hash_bytes
from pathlib import Path
from threading import Event, Lock

import pytest
import sqlalchemy as sa

from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.records import Asset, MediaMetadata, Provenance
from app.domain.speech import SpeechAnalysis, TranscriptionRequest
from app.domain.timeline import Interval, Transcript
from app.media.probe import binary
from app.media.process import run_process
from app.storage import tables as t
from app.storage.asset_service import RAW_SPEECH_VALIDATOR_VERSION
from app.storage.database import Database
from app.storage.publishing_service import PublishingQueue, STAGING_HOLD
from app.storage.publishing_staging import ObjectReceipt, PublishingStaging
from app.storage.repository import Repository, StoreError
from app.storage.resource_service import time_us
from app.storage.retention_service import RetentionService
from test_publishing_queue import (Clock, NOON_IST, URL, approved_jobs, claim_render, client_for, complete_render,
                                   legacy_download_job, media_fixture, register_clip, repo, rows, saved_request)


class PrivateStore:
    def __init__(self, clock):
        self.clock = clock
        self.objects = {}
        self.puts = []
        self.before_put = None
        self.after_put = None
        self.lock = Lock()

    def head(self, object_id):
        with self.lock:
            entry = self.objects.get(object_id)
        if entry is None:
            return None
        payload, _ = entry
        return ObjectReceipt(len(payload), hash_bytes(payload).hexdigest())

    def put_if_absent(self, object_id, source_path, *, size_bytes, sha256):
        if self.before_put:
            self.before_put()
        payload = Path(source_path).read_bytes()
        assert (len(payload), hash_bytes(payload).hexdigest()) == (size_bytes, sha256)
        with self.lock:
            self.puts.append(object_id)
            self.objects.setdefault(object_id, (payload, self.clock()))
        if self.after_put:
            self.after_put()

    def read(self, object_id):
        with self.lock:
            return self.objects[object_id][0]

    def delete(self, object_id):
        with self.lock:
            self.objects.pop(object_id, None)

    def old_objects(self, before):
        with self.lock:
            return tuple(key for key, (_, created) in self.objects.items() if created < before)


def register_transcription_control(repo, source, clock):
    asset_id, analysis_id = new_id(), new_id()
    payload = b'{"text":"Synthetic speech.","segments":[{"start":0,"end":1,"text":"Synthetic speech."}]}'
    path = repo.store.root / "uploads" / f"{asset_id}.bin"
    path.write_bytes(payload)
    asset = Asset(id=asset_id, sha256=hash_bytes(payload).hexdigest(), size_bytes=len(payload),
        media_type="application/octet-stream", metadata=MediaMetadata(kind="data"), retain_original=False,
        provenance=Provenance(origin="provider", provider="fixture", parent_asset_ids=[source.id]),
        created_at=clock(), validated_at=clock(), validator_version=RAW_SPEECH_VALIDATOR_VERSION)
    interval = Interval(start_us=0, end_us=1_000_000)
    transcript = Transcript(id=analysis_id, asset_id=source.id, text="Synthetic speech.", timing_granularity="segment",
        segments=[interval], segment_texts=["Synthetic speech."], raw_asr_asset_id=asset.id)
    record = SpeechAnalysis(id=analysis_id, source_asset_id=source.id, source_interval=interval,
        provider="fixture", model="fixture", adapter_version="fixture-v1", input_hash=asset.sha256,
        request=TranscriptionRequest(), outcome="speech", raw_response_asset_id=asset.id,
        transcript=transcript, created_at=clock())
    repo.register_speech_analysis(record, [(asset, path)])
    return analysis_id, path


def expanded_batch(repo, clock, payloads, *, include_cleanup_controls=False):
    jobs = approved_jobs(repo, clock)
    job = legacy_download_job(repo, jobs) if include_cleanup_controls else jobs.submit_saved_creation(*saved_request(repo))
    source = None
    controls = None
    if include_cleanup_controls:
        source, source_path = media_fixture(repo, b"source", provenance=Provenance(
            origin="provider", provider="youtube", source_identity=URL))
        source = source.model_copy(update={"metadata": source.metadata.model_copy(update={"has_audio": True})})
        repo.register_asset(source, source_path)
        analysis_id, transcript_path = register_transcription_control(repo, source, clock)
    claim = claim_render(jobs.queue, job.id, source=source)
    files = [register_clip(jobs.queue, claim, number, payload, parents=[source.id] if source else ())
             for number, payload in enumerate(payloads, 1)]
    if include_cleanup_controls:
        _, draft_path = register_clip(jobs.queue, claim, len(files) + 1, b"draft", draft=True)
        controls = (analysis_id, (source_path, transcript_path, draft_path))
    complete_render(jobs.queue, claim)
    assert PublishingQueue(repo, clock=clock).expand_next() == claim.attempt_id
    return job, files, controls


def deliveries_for(repo, asset):
    return [row for row in rows(repo, t.publishing_deliveries) if row["asset_id"] == asset.id]


def set_delivery_state(repo, delivery_ids, state):
    deliveries = t.publishing_deliveries
    with repo.engine.begin() as connection:
        connection.execute(sa.update(deliveries).where(deliveries.c.id.in_(delivery_ids)).values(state=state))


def portrait_mp4s(tmp_path):
    payloads = []
    for index, color in enumerate(("red", "green", "blue", "yellow", "purple")):
        path = tmp_path / f"portrait-{index}.mp4"
        run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", f"color={color}:s=24x32:r=10:d=1",
                     "-f", "lavfi", "-i", f"sine=frequency={440 + index * 40}:sample_rate=48000:duration=1",
                     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-threads", "1", str(path)])
        payloads.append(path.read_bytes())
    return payloads


def test_five_clips_survive_download_expiry_for_both_destinations(repo, tmp_path, monkeypatch):
    from app.api import v1

    clock = Clock()
    settings = get_settings()
    retention = RetentionService(repo, settings, clock)
    monkeypatch.setattr(v1, "RetentionService", lambda repo: retention)
    payloads = portrait_mp4s(tmp_path)
    job, files, (analysis_id, cleanup_paths) = expanded_batch(repo, clock, payloads, include_cleanup_controls=True)
    store = PrivateStore(clock)
    staging = PublishingStaging(repo, store, max_bytes=sum(map(len, payloads)), clock=clock)
    object_ids = [staging.stage_next() for _ in files]
    assert all(isinstance(key, str) for key in object_ids)
    assert len(set(object_ids)) == 5 and len(store.puts) == 5
    assert staging.stage_next() is None
    assert all(row["protected_until_us"] is None for row in rows(repo, t.publishing_files))

    reservations = rows(repo, t.publishing_reservations)
    for index, ((asset, _), payload) in enumerate(zip(files, payloads, strict=True)):
        own = [row for row in reservations if row["sha256"] == asset.sha256]
        assert {row["platform"] for row in own} == {"youtube", "instagram"}
        assert {row["scheduled_us"] for row in own} == {time_us(NOON_IST + timedelta(hours=index))}
        assert store.head(object_ids[index]) == ObjectReceipt(len(payload), asset.sha256)
        for delivery in deliveries_for(repo, asset):
            assert delivery["state"] == "queued"
            status = staging.status(delivery["id"])
            assert status.state == "ready" and status.retain_until == NOON_IST + timedelta(hours=24)

    # At the first slot both consumers can finish while ordinary downloads remain open.
    first_ids = [record["id"] for record in deliveries_for(repo, files[0][0])]
    for delivery_id in first_ids:
        transfer = staging.acquire_transfer(delivery_id)
        assert store.read(transfer.object_id) == payloads[0]
        staging.release_transfer(transfer.id)
    set_delivery_state(repo, first_ids, "published")
    staging.sweep()
    assert store.head(object_ids[0]) is None

    with client_for(repo) as client:
        clock.now = NOON_IST + timedelta(seconds=1199)
        asset, _ = files[-1]
        route = f"/api/v1/assets/{asset.id}/content"
        assert client.get(route, params={"job_id": job.id}).content == payloads[-1]
        transcript_route = f"/api/v1/transcriptions/{analysis_id}"
        assert client.get(transcript_route).status_code == 200
        clock.now += timedelta(seconds=1)
        retention.sweep()
        assert all(not path.exists() for _, path in files)
        assert all(not path.exists() for path in cleanup_paths)
        assert client.get(transcript_route).status_code == 410
        for asset, _ in files:
            route = f"/api/v1/assets/{asset.id}/content"
            assert client.get(route, params={"job_id": job.id}).status_code == 410
            assert client.get(route).status_code == 410

    reopened = Database(repo.store.root)
    reopened.upgrade()
    try:
        recovered_repo = Repository(reopened)
        recovered = PublishingStaging(recovered_repo, store, max_bytes=sum(map(len, payloads)), clock=clock)
        for index, ((asset, _), payload) in enumerate(zip(files, payloads, strict=True)):
            if index in {0, 4}:
                continue
            clock.now = NOON_IST + timedelta(hours=index)
            delivery_ids = [row["id"] for row in deliveries_for(recovered_repo, asset)]
            for delivery_id in delivery_ids:
                transfer = recovered.acquire_transfer(delivery_id)
                assert store.read(transfer.object_id) == payload
                recovered.release_transfer(transfer.id)
            set_delivery_state(recovered_repo, delivery_ids, "published")
            recovered.sweep()

        clock.now = NOON_IST + timedelta(hours=4, seconds=1)
        fifth_ids = [row["id"] for row in deliveries_for(recovered_repo, files[4][0])]
        first, second = [recovered.acquire_transfer(delivery_id) for delivery_id in fifth_ids]
        assert first.object_id == second.object_id == object_ids[4]
        assert store.read(first.object_id) == store.read(second.object_id) == payloads[4]
        downloaded = tmp_path / "delivery-five.mp4"
        downloaded.write_bytes(store.read(first.object_id))
        run_process([binary("ffmpeg"), "-v", "error", "-xerror", "-i", str(downloaded), "-map", "0:v:0",
                     "-map", "0:a:0", "-f", "null", "-"])

        set_delivery_state(recovered_repo, [fifth_ids[0]], "published")
        recovered.release_transfer(first.id)
        recovered.sweep()
        assert store.head(second.object_id) is not None
        set_delivery_state(recovered_repo, [fifth_ids[1]], "published")
        recovered.renew_transfer(second.id)
        recovered.sweep()
        assert store.head(second.object_id) is not None
        recovered.release_transfer(second.id)
        recovered.sweep()
        assert not store.objects and len(store.puts) == 5
        assert recovered.status(fifth_ids[0]).state == "deleted"
    finally:
        reopened.close()


def test_paused_deadline_blocks_new_reads_and_sweep_keeps_active_transfer(repo):
    clock = Clock()
    _, [(asset, _)], _ = expanded_batch(repo, clock, [b"final media"])
    delivery_ids = [row["id"] for row in deliveries_for(repo, asset)]
    store = PrivateStore(clock)
    staging = PublishingStaging(repo, store, max_bytes=1024, clock=clock)
    staging.stage_next()
    expiry = staging.status(delivery_ids[0]).retain_until
    clock.now = expiry - timedelta(seconds=5)
    transfer = staging.acquire_transfer(delivery_ids[0])
    set_delivery_state(repo, delivery_ids, "paused")
    old_orphan, fresh_orphan = new_id(), new_id()
    store.objects[old_orphan] = (b"orphan", clock.now - timedelta(days=3))
    store.objects[fresh_orphan] = (b"fresh", clock.now)
    clock.now = expiry
    staging.sweep()
    staging.sweep_orphans()
    with pytest.raises(StoreError):
        staging.acquire_transfer(delivery_ids[1])
    assert store.head(old_orphan) is None and store.head(fresh_orphan) is not None
    assert store.read(transfer.object_id) == b"final media"
    staging.release_transfer(transfer.id)
    staging.sweep()
    assert store.head(transfer.object_id) is None
    for delivery in deliveries_for(repo, asset):
        assert delivery["state"] == "needs_review"
        status = staging.status(delivery["id"])
        assert status.error == "staged_media_expired" and status.retain_until == expiry


@pytest.mark.parametrize("recovery_elapsed", [timedelta(seconds=1), timedelta(minutes=5)])
def test_concurrent_staging_recovers_a_lost_put_reply_without_recopying(repo, recovery_elapsed):
    clock = Clock()
    _, [(asset, _)], _ = expanded_batch(repo, clock, [b"recover this file"])
    store = PrivateStore(clock)
    staging = PublishingStaging(repo, store, max_bytes=1024, clock=clock)
    entered, resume = Event(), Event()

    def lose_reply():
        entered.set()
        assert resume.wait(timeout=8)
        raise OSError("simulated lost reply after atomic PUT")

    store.after_put = lose_reply
    reopened = Database(repo.store.root)
    reopened.upgrade()
    try:
        recovered = PublishingStaging(Repository(reopened), store, max_bytes=1024, clock=clock)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(staging.stage_next)
            try:
                assert entered.wait(timeout=8)
                assert recovered.stage_next() is None
            finally:
                resume.set()
            pending.result(timeout=8)
        assert len(store.puts) == 1
        delivery_id = deliveries_for(repo, asset)[0]["id"]
        assert recovered.status(delivery_id).error == "staging_store_unavailable"
        assert recovered.status(delivery_id).state != "ready"
        store.after_put = None
        clock.now += STAGING_HOLD + recovery_elapsed
        recovered.stage_next()
        if recovery_elapsed >= timedelta(minutes=5):
            assert recovered.status(delivery_id).error == "staging_hold_expired"
            recovered.sweep()
            assert not store.objects and len(store.puts) == 1
            return
        assert recovered.status(delivery_id).state == "ready"
        transfer = recovered.acquire_transfer(delivery_id)
        assert store.read(transfer.object_id) == b"recover this file" and len(store.puts) == 1
        recovered.release_transfer(transfer.id)
    finally:
        reopened.close()


def test_interrupted_copy_keeps_original_held_until_verified(repo):
    clock = Clock()
    _, [(asset, path)], _ = expanded_batch(repo, clock, [b"copy only complete bytes"])
    store = PrivateStore(clock)
    staging = PublishingStaging(repo, store, max_bytes=1024, clock=clock)

    def stop_before_commit():
        raise OSError("interrupted before object became visible")

    clock.now += timedelta(minutes=20)
    store.before_put = stop_before_commit
    staging.stage_next()
    assert not store.objects
    retention = RetentionService(repo, get_settings(), clock)
    retention.sweep()
    assert path.exists()
    assert all(row["state"] == "preparing" for row in deliveries_for(repo, asset))
    with pytest.raises(StoreError):
        staging.acquire_transfer(deliveries_for(repo, asset)[0]["id"])
    clock.now += timedelta(minutes=5, seconds=1)
    store.before_put = None
    staging.stage_next()
    assert len(store.objects) == 1
    assert rows(repo, t.publishing_files)[0]["protected_until_us"] is None
    retention.sweep()
    assert not path.exists()


@pytest.mark.parametrize("recover_capacity", [True, False])
def test_storage_capacity_delays_second_copy_and_never_extends_hold(repo, recover_capacity):
    clock = Clock()
    _, [(first, _), (second, _)], _ = expanded_batch(repo, clock, [b"AAAA", b"BBBB"])
    store = PrivateStore(clock)
    staging = PublishingStaging(repo, store, max_bytes=4, clock=clock)
    staging.stage_next()
    staging.stage_next()
    second_ids = [row["id"] for row in deliveries_for(repo, second)]
    status = staging.status(second_ids[0])
    assert status.state == "waiting" and status.error == "staging_storage_full"
    assert len(store.puts) == 1
    if recover_capacity:
        set_delivery_state(repo, [row["id"] for row in deliveries_for(repo, first)], "cancelled")
        staging.sweep()
        clock.now += timedelta(minutes=5, seconds=1)
        staging.stage_next()
        assert len(store.puts) == 2 and staging.status(second_ids[0]).state == "ready"
    else:
        clock.now = NOON_IST + STAGING_HOLD
        staging.stage_next()
        staging.sweep()
        assert len(store.puts) == 1 and staging.status(second_ids[0]).error == "staging_hold_expired"
        assert all(row["state"] == "needs_review" for row in deliveries_for(repo, second))
    assert len(store.objects) == 1


@pytest.mark.parametrize("change,code", [("missing", "staging_original_missing"), ("changed", "staging_integrity_mismatch")])
def test_missing_or_changed_original_requires_review(repo, change, code):
    clock = Clock()
    _, [(asset, path)], _ = expanded_batch(repo, clock, [b"original"])
    if change == "missing":
        path.unlink()
    else:
        path.write_bytes(b"new data")
    store = PrivateStore(clock)
    staging = PublishingStaging(repo, store, max_bytes=1024, clock=clock)
    staging.stage_next()
    staging.sweep()
    assert not store.objects
    assert rows(repo, t.publishing_files)[0]["protected_until_us"] is None
    for delivery in deliveries_for(repo, asset):
        assert delivery["state"] == "needs_review"
        assert staging.status(delivery["id"]).error == code
        with pytest.raises(StoreError):
            staging.acquire_transfer(delivery["id"])


@pytest.mark.parametrize("invalid_receipt", ["size", "checksum"])
def test_stage_requires_both_verified_size_and_checksum(repo, monkeypatch, invalid_receipt):
    clock = Clock()
    _, [(asset, _)], _ = expanded_batch(repo, clock, [b"final media"])
    store = PrivateStore(clock)
    head = store.head

    def wrong_receipt(object_id):
        receipt = head(object_id)
        if receipt is None:
            return None
        if invalid_receipt == "size":
            return ObjectReceipt(receipt.size_bytes + 1, receipt.sha256)
        return ObjectReceipt(receipt.size_bytes, "0" * 64)

    monkeypatch.setattr(store, "head", wrong_receipt)
    staging = PublishingStaging(repo, store, max_bytes=1024, clock=clock)
    staging.stage_next()
    assert len(store.puts) == 1
    for delivery in deliveries_for(repo, asset):
        assert delivery["state"] == "needs_review"
        assert staging.status(delivery["id"]).error == "staging_integrity_mismatch"
        with pytest.raises(StoreError):
            staging.acquire_transfer(delivery["id"])
    staging.sweep()
    assert not store.objects
