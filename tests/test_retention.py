"""Expiry protects media history, live work and transfers across crashes/processes."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
import io
import os
from pathlib import Path
import threading

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
import pytest
import sqlalchemy as sa

from app.api.artifacts import LeasedFileResponse
from app.api.v1 import artifact_response, install_errors, router
from app.core.settings import get_settings, initialize_storage, load_settings
from app.domain.base import new_id, utc_now
from app.domain.cache import SceneAsset
from app.domain.hashing import digest
from app.domain.records import Asset, JobRequest, MediaMetadata, ProjectCreate, Provenance, Usage
from app.domain.timeline import EditSnapshot
from app.media.errors import MediaError
from app.storage import tables as t
from app.storage.asset_service import AssetService, VALIDATOR_VERSION, sha256_file
from app.storage.cache_service import CacheService
from app.storage.database import Database
from app.storage.repository import Repository, StoreError
from app.storage.resource_service import ExecutionContext, ResourceService, operation, time_us
from app.storage.retention_service import RetentionService
from app.worker.contracts import StageOutput, WorkPlan
from app.worker.queue import JobQueue
from app.worker.runtime import Worker


class Clock:
    def __init__(self):
        self.now = utc_now()

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPR_ENV_FILE", "")
    monkeypatch.setenv("CLIPR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CLIPR_RETENTION_GRACE_SECONDS", "10")
    monkeypatch.setenv("CLIPR_WORKER_HEARTBEAT_SECONDS", "1")
    monkeypatch.setenv("CLIPR_WORKER_LEASE_SECONDS", "3")
    for key in ("GEMINI_API_KEY", "GROQ_API_KEY", "PEXELS_API_KEY", "PIXABAY_API_KEY"):
        monkeypatch.setenv(key, "")
    get_settings.cache_clear()
    initialize_storage(get_settings())
    database = Database(get_settings().data_dir)
    database.upgrade()
    yield Repository(database)
    database.close()
    get_settings.cache_clear()


@pytest.fixture
def clock():
    return Clock()


def image_asset(repo, *, origin="derived", retain=False, parents=()):
    output = io.BytesIO()
    Image.new("RGB", (32, 24), "red").save(output, format="PNG")
    aid = new_id()
    path = repo.store.root / "clips" / f"{aid}.png"
    path.write_bytes(output.getvalue())
    asset = Asset(id=aid, sha256=sha256_file(path), size_bytes=path.stat().st_size,
        media_type="image/png", metadata=MediaMetadata(kind="image", width=32, height=24),
        provenance=Provenance(origin=origin, parent_asset_ids=list(parents)), retain_original=retain,
        created_at=utc_now(), validated_at=utc_now(), validator_version=VALIDATOR_VERSION)
    return repo.register_asset(asset, path), path


def terminal_files(repo, clock, *, directory=True, files=2):
    with operation(repo, "retention-fixture", settings=get_settings(), clock=clock) as context:
        if directory:
            path = repo.store.root / "tmp" / new_id()
            path.mkdir()
            context.track(path, directory=True)
            nested = path / "nested"
            nested.mkdir()
            for index in range(files):
                (nested / f"{index}.bin").write_bytes(f"owned-{index}".encode())
        else:
            path = repo.store.output(repo.store.root / "clips" / f"{new_id()}.mp4")
            path.write_bytes(b"owned-terminal-checkpoint")
        context.check(force=True)
        execution_id = context.id
    return execution_id, path


def object_for(service, key):
    with service.engine.connect() as connection:
        return connection.execute(sa.select(t.retention_objects).where(
            t.retention_objects.c.storage_key == key)).mappings().one()


def due(service, clock, path):
    service.sweep()
    clock.advance(service.settings.retention_grace_seconds)
    return object_for(service, path.relative_to(service.store.root).as_posix())


def test_derivative_grace_is_persisted_not_mtime_and_original_record_stays_immutable(repo, clock):
    asset, path = image_asset(repo)
    os.utime(path, (0, 0))
    service = RetentionService(repo, clock=clock)
    service.sweep()
    with repo.engine.connect() as connection:
        before = connection.execute(sa.select(t.assets.c.record).where(t.assets.c.id == asset.id)).scalar_one()
    scheduled = service.asset_lifecycle(asset.id)
    clock.advance(9)
    assert service.sweep().expired_objects == 0 and path.is_file()
    other = Database(repo.store.root)
    other.upgrade()
    try:
        restored = RetentionService(Repository(other), clock=clock)
        assert restored.asset_lifecycle(asset.id).expires_at == scheduled.expires_at
        clock.advance(1)
        assert restored.sweep().expired_objects == 1 and not path.exists()
        assert restored.asset_lifecycle(asset.id).availability == "expired"
        with other.engine.connect() as connection:
            assert connection.execute(sa.select(t.assets.c.record).where(t.assets.c.id == asset.id)).scalar_one() == before
            assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []
    finally:
        other.close()
    with pytest.raises(StoreError) as expired:
        AssetService(repo).resolve(asset.id)
    assert expired.value.code == "asset_expired" and expired.value.status == 410


@pytest.mark.parametrize("origin,retain", [("upload", False), ("provider", False), ("legacy_output", False), ("derived", True)])
def test_originals_provider_scene_media_and_explicit_retention_are_preserved(repo, clock, origin, retain):
    asset, path = image_asset(repo, origin=origin, retain=retain)
    clock.advance(100_000)
    assert RetentionService(repo, clock=clock).sweep().expired_objects == 0
    assert sha256_file(path) == asset.sha256


def test_raw_failure_body_is_preserved_even_without_a_successful_cache(repo, clock):
    path = repo.store.root / "uploads" / f"{new_id()}.json"
    path.write_bytes(b'{"failed":true,"timing":[]}')
    asset = AssetService(repo)._record(path, MediaMetadata(kind="data"), "application/json", Provenance(origin="derived"))
    repo.register_asset(asset, path)
    assert not asset.retain_original
    clock.advance(100_000)
    RetentionService(repo, clock=clock).sweep()
    assert path.read_bytes() == b'{"failed":true,"timing":[]}'


def test_all_revisions_and_archived_projects_keep_their_media(repo, clock):
    asset, path = image_asset(repo)
    project = repo.create_project(ProjectCreate(name="Saved source"))
    repo.save(project.id, 1, EditSnapshot(asset_ids=[asset.id]))
    repo.save(project.id, 2, EditSnapshot(), archived=True)
    clock.advance(100_000)
    RetentionService(repo, clock=clock).sweep()
    assert path.is_file() and repo.get_revision(project.id, 2).snapshot.asset_ids == [asset.id]


def test_retained_child_protects_all_ancestor_media(repo, clock):
    grandparent, original_path = image_asset(repo)
    parent, parent_path = image_asset(repo, parents=[grandparent.id])
    _, child_path = image_asset(repo, retain=True, parents=[parent.id])
    clock.advance(100_000)
    assert RetentionService(repo, clock=clock).sweep().scheduled_objects == 0
    assert all(path.exists() for path in (original_path, parent_path, child_path))


def test_new_reference_cancels_scheduled_expiry(repo, clock):
    asset, path = image_asset(repo)
    service = RetentionService(repo, clock=clock)
    service.sweep()
    project = repo.create_project(ProjectCreate(name="Attach before expiry"))
    repo.save(project.id, 1, EditSnapshot(asset_ids=[asset.id]))
    clock.advance(100)
    service.sweep()
    assert service.asset_lifecycle(asset.id).state == "retained" and path.is_file()


def test_cache_references_protect_bytes_and_rejections_keep_evidence_when_bytes_expire(repo, clock):
    asset, path = image_asset(repo)
    cache = CacheService(repo)
    key = digest("retained-creation")
    cache.register("creation", key, asset)
    service = RetentionService(repo, clock=clock)
    clock.advance(100)
    assert service.sweep().scheduled_objects == 0
    with repo.engine.connect() as connection:
        evidence = connection.execute(sa.select(t.artifact_cache)).mappings().one()
    cache._reject(evidence["id"], "cache_dependency_changed")
    service.sweep()
    clock.advance(10)
    assert service.sweep().expired_objects == 1 and not path.exists()
    assert cache.find("creation", key) is None
    with repo.engine.connect() as connection:
        assert connection.execute(sa.select(t.artifact_cache.c.record)).scalar_one() == evidence["record"]
        assert connection.execute(sa.select(t.artifact_cache_rejections.c.reason)).scalar_one() == "cache_dependency_changed"


def test_scene_original_record_survives_rejected_cache_and_unselected_scene(repo, clock):
    asset, path = image_asset(repo)
    scene = SceneAsset(id=new_id(), asset_id=asset.id, input_hash=digest("scene"), kind="image",
        width=32, height=24, created_at=clock())
    with repo.engine.begin() as connection:
        connection.execute(t.scene_assets.insert().values(id=scene.id, asset_id=asset.id,
            input_hash=scene.input_hash, record=scene.model_dump(mode="json")))
    CacheService(repo).register("scene", scene.input_hash, scene)
    clock.advance(100)
    RetentionService(repo, clock=clock).sweep()
    assert path.exists()


def test_failed_job_keeps_completed_artifacts_and_attempt_history(repo, clock):
    asset, path = image_asset(repo)
    queue = JobQueue(repo, clock=clock)
    project = repo.create_project(ProjectCreate(name="Retained failed checkpoint"))
    job = queue.submit(JobRequest(project_id=project.id, revision=1, kind="analysis", idempotency_key="failure"),
        WorkPlan(workflow="analysis", stages=["first", "second"]))
    queue.complete(queue.claim(new_id()), StageOutput(artifact_ids=[asset.id]))
    claim = queue.claim(new_id())
    failed = queue.fail(claim, MediaError("invalid_input", "Permanent offline failure.", retryable=False))
    clock.advance(100)
    RetentionService(repo, clock=clock).sweep()
    assert path.exists() and repo.get_job(job.id) == failed
    assert failed.stages[0].artifact_ids == [asset.id] and failed.stages[1].attempts[0].state == "failed"


@pytest.mark.parametrize("directory", [False, True])
def test_terminal_owned_files_expire_and_unjournaled_neighbors_remain(repo, clock, directory):
    execution_id, path = terminal_files(repo, clock, directory=directory)
    neighbor = path.parent / "private-unowned.bin"
    neighbor.write_bytes(b"keep me")
    model = repo.store.root / "models" / "cached-model.bin"
    model.write_bytes(b"keep model")
    service = RetentionService(repo, clock=clock)
    service.sweep()
    assert path.exists()
    clock.advance(10)
    assert service.sweep().expired_objects >= 1 and not path.exists()
    assert neighbor.read_bytes() == b"keep me" and model.read_bytes() == b"keep model"
    with repo.engine.connect() as connection:
        assert connection.execute(sa.select(t.executions.c.record).where(t.executions.c.id == execution_id)).scalar_one()["state"] == "completed"
        assert connection.execute(sa.select(t.execution_paths).where(t.execution_paths.c.execution_id == execution_id)).first()


def test_active_synchronous_execution_and_shared_lease_delay_cleanup(repo, clock):
    _, old_path = terminal_files(repo, clock)
    service = RetentionService(repo, clock=clock)
    service.sweep()
    clock.advance(10)
    with operation(repo, "live-operation", settings=get_settings(), clock=clock) as context:
        with context.capacity("provider"):
            assert service.sweep().expired_objects == 0 and old_path.exists()
    assert service.sweep().expired_objects >= 1 and not old_path.exists()


def test_unfinished_job_with_expired_worker_lease_keeps_owned_files_until_terminal(repo, clock):
    queue = JobQueue(repo, clock=clock)
    project = repo.create_project(ProjectCreate(name="Interrupted owned paths"))
    job = queue.submit(JobRequest(project_id=project.id, revision=1, kind="analysis", idempotency_key="owned"),
        WorkPlan(workflow="analysis", stages=["first"]))
    claim = queue.claim(new_id())
    with operation(repo, "analysis", settings=get_settings(), job_id=job.id, owner_id=claim.attempt_id, clock=clock) as context:
        path = repo.store.output(repo.store.root / "clips" / f"{new_id()}.mp4")
        path.write_bytes(b"interrupted-owned-output")
        context.check(force=True)
    clock.advance(100)
    service = RetentionService(repo, clock=clock)
    service.sweep()
    assert path.exists() and repo.get_job(job.id).state == "running"
    cancelled = queue.cancel(job.id)
    assert cancelled.state == "cancelled"
    service.sweep()
    clock.advance(10)
    service.sweep()
    assert not path.exists() and repo.get_job(job.id) == cancelled


def test_terminal_execution_still_holding_a_resource_lease_is_protected(repo, clock):
    execution_id, path = terminal_files(repo, clock)
    service = RetentionService(repo, clock=clock)
    service.sweep()
    clock.advance(10)
    with repo.engine.begin() as connection:
        connection.execute(t.resource_leases.insert().values(id=new_id(), execution_id=execution_id,
            owner_id=new_id(), resource="provider", key="", capacity=2, lease_expires_us=time_us(clock()) + 3_000_000))
    service.sweep()
    assert path.exists()
    clock.advance(3)
    service.sweep()
    assert not path.exists()


def test_download_lease_renewal_protects_past_initial_expiry_and_release_allows_cleanup(repo, clock):
    asset, path = image_asset(repo)
    service = RetentionService(repo, clock=clock)
    due(service, clock, path)
    lease = service.acquire_download(asset.id)
    clock.advance(2)
    service.renew_download(lease)
    clock.advance(2)
    assert service.sweep().active_downloads == 1 and path.exists()
    service.release_download(lease)
    assert service.sweep().expired_objects == 1 and not path.exists()


def test_slow_journal_scan_allows_publication_and_download_and_rechecks_ownership(repo, clock, monkeypatch):
    with operation(repo, "retention-fixture", settings=get_settings(), clock=clock):
        path = repo.store.output(repo.store.root / "clips" / f"{new_id()}.png")
        Image.new("RGB", (32, 24), "red").save(path)
    asset = AssetService(repo)._record(path, MediaMetadata(kind="image", width=32, height=24),
        "image/png", Provenance(origin="upload"))
    service = RetentionService(repo, clock=clock)
    scanning, resume = threading.Event(), threading.Event()
    exists = Path.exists

    def slow_exists(candidate):
        if candidate == path and not scanning.is_set():
            scanning.set()
            assert resume.wait(timeout=10)
        return exists(candidate)

    def publish_and_open():
        repo.register_asset(asset, path)
        return service.acquire_download(asset.id)

    monkeypatch.setattr(Path, "exists", slow_exists)
    clock.advance(2 * service.settings.retention_grace_seconds)
    with ThreadPoolExecutor(max_workers=2) as pool:
        sweep = pool.submit(service.sweep)
        try:
            assert scanning.wait(timeout=5)
            lease = pool.submit(publish_and_open).result(timeout=3)
        finally:
            resume.set()
        status = sweep.result(timeout=5)
    assert status.active_downloads == 1 and status.scheduled_objects == status.expired_objects == 0
    service.release_download(lease)
    assert service.sweep().expired_objects == 0 and sha256_file(path) == asset.sha256


def test_crashed_download_lease_expires_without_being_resurrected(repo, clock):
    asset, path = image_asset(repo)
    service = RetentionService(repo, clock=clock)
    due(service, clock, path)
    lease = service.acquire_download(asset.id)
    clock.advance(3)
    with pytest.raises(StoreError, match="lease"):
        service.renew_download(lease)
    assert service.sweep().expired_objects == 1


def test_competing_download_and_expiry_are_arbitrated_by_the_database_writer(repo, clock):
    asset, path = image_asset(repo)
    service = RetentionService(repo, clock=clock)
    entry = due(service, clock, path)
    other = Database(repo.store.root)
    other.upgrade()
    barrier, owner = threading.Barrier(2), new_id()
    competing = RetentionService(Repository(other), clock=clock)
    def prepare():
        barrier.wait(timeout=5)
        return service.prepare(entry["id"], owner)
    def download():
        barrier.wait(timeout=5)
        try:
            return competing.acquire_download(asset.id)
        except StoreError as error:
            return error.code
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.submit(prepare), pool.submit(download)
            prepared, downloaded = first.result(), second.result()
        assert prepared == (downloaded == "asset_expired")
        if prepared:
            assert service.remove(entry["id"], owner)
        else:
            assert path.exists()
            competing.release_download(downloaded)
    finally:
        other.close()


def test_competing_cleaners_cannot_adopt_a_live_deletion_lease(repo, clock):
    _, path = image_asset(repo)
    service = RetentionService(repo, clock=clock)
    entry = due(service, clock, path)
    other = Database(repo.store.root)
    other.upgrade()
    competing = RetentionService(Repository(other), clock=clock)
    owners, barrier = [new_id(), new_id()], threading.Barrier(2)
    def prepare(pair):
        cleaner, owner = pair
        barrier.wait(timeout=5)
        return cleaner.prepare(entry["id"], owner)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(prepare, zip([service, competing], owners)))
        assert sum(results) == 1
        winner = results.index(True)
        assert [service, competing][winner].remove(entry["id"], owners[winner])
    finally:
        other.close()


def test_prepared_expiry_blocks_late_reference_registration_and_content(repo, clock):
    asset, path = image_asset(repo)
    service = RetentionService(repo, clock=clock)
    entry = due(service, clock, path)
    assert service.prepare(entry["id"], new_id())
    assert path.exists() and repo.get_asset(asset.id).availability == "expiring"
    project = repo.create_project(ProjectCreate(name="Late reference"))
    with pytest.raises(StoreError) as late:
        repo.save(project.id, 1, EditSnapshot(asset_ids=[asset.id]))
    assert late.value.code == "asset_expired"
    with pytest.raises(StoreError):
        repo.register_asset(asset, path)
    with pytest.raises(sa.exc.IntegrityError, match="expired"):
        with repo.engine.begin() as connection:
            connection.execute(t.revision_assets.insert().values(project_id=project.id, revision=1, asset_id=asset.id))
    with pytest.raises(StoreError) as expired:
        artifact_response(repo, asset.id)
    assert expired.value.status == 410


@pytest.mark.parametrize("directory", [False, True])
def test_crash_after_unlink_recovers_committed_manifest_and_keeps_history(repo, clock, monkeypatch, directory):
    if directory:
        _, path = terminal_files(repo, clock)
        asset = None
    else:
        asset, path = image_asset(repo)
    service = RetentionService(repo, clock=clock)
    entry = due(service, clock, path)
    assert service.prepare(entry["id"], new_id())
    owner = object_for(service, entry["storage_key"])["owner_id"]
    original_unlink = Path.unlink
    def crash(target, *args, **kwargs):
        original_unlink(target, *args, **kwargs)
        raise SystemExit("offline crash after one unlink")
    monkeypatch.setattr(Path, "unlink", crash)
    with pytest.raises(SystemExit):
        service.remove(entry["id"], owner)
    monkeypatch.setattr(Path, "unlink", original_unlink)
    assert object_for(service, entry["storage_key"])["state"] == "deleting"
    other = Database(repo.store.root)
    other.upgrade()
    try:
        clock.advance(3)
        restored = RetentionService(Repository(other), clock=clock)
        restored.sweep(new_id())
        assert object_for(restored, entry["storage_key"])["state"] == "expired" and not path.exists()
        if asset:
            with other.engine.connect() as connection:
                assert connection.execute(sa.select(t.assets.c.record).where(t.assets.c.id == asset.id)).scalar_one() == asset.model_dump(mode="json")
    finally:
        other.close()


def test_failed_expiry_commit_after_unlink_is_recoverable(repo, clock, monkeypatch):
    _, path = image_asset(repo)
    service = RetentionService(repo, clock=clock)
    entry = due(service, clock, path)
    owner = new_id()
    assert service.prepare(entry["id"], owner)
    event = service._event
    def lost_commit(connection, object_id, kind, code=None):
        event(connection, object_id, kind, code)
        if kind == "expired":
            raise OSError("offline lost transaction outcome")
    monkeypatch.setattr(service, "_event", lost_commit)
    assert not service.remove(entry["id"], owner) and not path.exists()
    assert object_for(service, entry["storage_key"])["state"] == "deleting"
    monkeypatch.setattr(service, "_event", event)
    assert service.remove(entry["id"], owner)


def test_locked_file_remains_journaled_until_a_later_cleanup_succeeds(repo, clock, monkeypatch):
    _, path = image_asset(repo)
    service = RetentionService(repo, clock=clock)
    entry = due(service, clock, path)
    owner = new_id()
    assert service.prepare(entry["id"], owner)
    unlink = Path.unlink
    def locked(target, *args, **kwargs):
        if target == path:
            raise PermissionError("offline Windows sharing violation")
        return unlink(target, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", locked)
    assert not service.remove(entry["id"], owner) and path.exists()
    assert object_for(service, entry["storage_key"])["error_code"] == "retention_io_error"
    monkeypatch.setattr(Path, "unlink", unlink)
    assert service.remove(entry["id"], owner) and not path.exists()


def test_bounded_partial_directory_cleanup_recovers_without_rewriting_the_manifest(repo, clock):
    _, path = terminal_files(repo, clock, files=130)
    service = RetentionService(repo, clock=clock)
    due(service, clock, path)
    service.sweep()
    entry = object_for(service, path.relative_to(service.store.root).as_posix())
    assert entry["state"] == "deleting" and len(list(path.rglob("*.bin"))) == 2
    clock.advance(3)
    service.sweep()
    completed = object_for(service, entry["storage_key"])
    assert completed["state"] == "expired" and not path.exists()
    assert completed["manifest"] == entry["manifest"]


def test_ownership_without_a_valid_terminal_timestamp_never_authorizes_cleanup(repo, clock):
    execution_id, path = terminal_files(repo, clock)
    with repo.engine.begin() as connection:
        row = connection.execute(sa.select(t.executions.c.record).where(t.executions.c.id == execution_id)).scalar_one()
        row["finished_at"] = None
        connection.execute(t.executions.update().where(t.executions.c.id == execution_id).values(record=row))
    clock.advance(100_000)
    assert RetentionService(repo, clock=clock).sweep().scheduled_objects == 0 and path.exists()


@pytest.mark.parametrize("change", ["before_prepare", "after_prepare", "restored_metadata", "unexpected_child", "hard_link"])
def test_changed_or_linked_cleanup_files_are_preserved(repo, clock, change):
    if change == "unexpected_child":
        _, path = terminal_files(repo, clock)
    else:
        _, path = image_asset(repo)
    service = RetentionService(repo, clock=clock)
    entry = due(service, clock, path)
    owner = new_id()
    if change == "before_prepare":
        path.write_bytes(b"changed validated bytes")
        assert not service.prepare(entry["id"], owner)
    elif change == "hard_link":
        os.link(path, repo.store.root / "private-hardlink.png")
        assert not service.prepare(entry["id"], owner)
    else:
        assert service.prepare(entry["id"], owner)
        if change in {"after_prepare", "restored_metadata"}:
            prior = path.stat()
            path.write_bytes(b"x" * prior.st_size)
            if change == "restored_metadata":
                os.utime(path, ns=(prior.st_atime_ns, prior.st_mtime_ns))
        else:
            (path / "new-unowned.bin").write_bytes(b"keep external addition")
        assert not service.remove(entry["id"], owner)
    assert path.exists()
    assert object_for(service, entry["storage_key"])["error_code"] in {"retention_asset_changed", "retention_path_changed", "unsafe_retention_path"}


@pytest.mark.parametrize("key,directory", [("../outside.bin", False), ("clipr.sqlite3", False),
    ("models/private.bin", False), ("tmp", True), ("uploads", True), ("tmp/non-generated", True)])
def test_damaged_owned_path_journal_cannot_authorize_cleanup(repo, clock, key, directory):
    execution_id, path = terminal_files(repo, clock, directory=False)
    outside = repo.store.root.parent / "outside.bin"
    outside.write_bytes(b"outside-original")
    with repo.engine.begin() as connection:
        connection.execute(t.execution_paths.insert().values(execution_id=execution_id, path=key, directory=directory))
    clock.advance(10)
    RetentionService(repo, clock=clock).sweep()
    assert outside.read_bytes() == b"outside-original" and repo.database.path.is_file()
    assert not path.exists()


def test_damaged_manifest_fails_closed(repo, clock):
    _, path = terminal_files(repo, clock)
    service = RetentionService(repo, clock=clock)
    entry = due(service, clock, path)
    owner = new_id()
    assert service.prepare(entry["id"], owner)
    with repo.engine.begin() as connection:
        connection.exec_driver_sql("DROP TRIGGER retention_plan_immutable")
        connection.execute(t.retention_objects.update().where(t.retention_objects.c.id == entry["id"]).values(
            manifest={"files": [], "directories": {}}))
    assert not service.remove(entry["id"], owner) and path.exists()
    assert object_for(service, entry["storage_key"])["error_code"] == "unsafe_retention_manifest"


def test_retention_can_be_disabled_and_idle_worker_runs_bounded_cleanup(repo, clock):
    _, path = terminal_files(repo, clock)
    clock.advance(10)
    disabled = replace(get_settings(), retention_enabled=False)
    assert RetentionService(repo, settings=disabled, clock=clock).sweep().expired_objects == 0
    assert path.exists()
    worker = Worker(repo, handler=lambda _: pytest.fail("No job should be executed"))
    worker.queue.clock = clock
    assert not worker.run_once() and not path.exists()
    assert worker.retention.status().expired_objects >= 1


def test_interrupted_execution_expiry_preserves_unknown_and_late_usage(repo, clock):
    service = ResourceService(repo, clock=clock)
    context = ExecutionContext(service, "offline-interrupted-provider")
    context.open()
    try:
        path = repo.store.root / "clips" / f"{new_id()}.mp4"
        path.write_bytes(b"owned interrupted file")
        context.track(path)
        context.check(force=True)
        call_id = service.provider_started(context, "offline", "fixture", 1, "requests").id
    finally:
        # Simulate process loss without marking its pending request completed.
        context.stopped.set()
        context.monitor.join(timeout=2)
    clock.advance(3)
    retention = RetentionService(repo, clock=clock)
    retention.sweep()
    unknown = service.usage(context.id)
    assert unknown.state == "interrupted" and unknown.calls[0].outcome == "unknown"
    clock.advance(10)
    retention.sweep()
    assert not path.exists()
    receipt = Usage(provider="offline", model="fixture", cost_microunits=77, currency="USD")
    service.provider_finished(call_id, "completed", receipt, None)
    after = service.usage(context.id)
    assert after.calls[0].id == call_id and after.calls[0].usage.cost_microunits == 77
    assert after.state == "interrupted"


@pytest.fixture
def api(repo):
    app = FastAPI()
    app.state.repository = repo
    app.include_router(router)
    install_errors(app)
    import main
    app.add_api_route("/download/short/{short_id}", main.download_short)
    app.add_api_route("/download/clip/{unique_id}/{clip_number}", main.download_clip)
    return app


@pytest.mark.parametrize("inline", [False, True])
def test_api_expiry_is_410_and_missing_file_stays_404_with_private_lifecycle(api, repo, clock, inline):
    expired, path = image_asset(repo)
    missing, missing_path = image_asset(repo, retain=True)
    missing_path.unlink()
    service = RetentionService(repo, clock=clock)
    due(service, clock, path)
    service.sweep()
    with TestClient(api) as client:
        status = client.get(f"/api/v1/assets/{expired.id}")
        assert status.status_code == 200 and status.json()["availability"] == "expired"
        lifecycle = client.get(f"/api/v1/assets/{expired.id}/retention")
        assert lifecycle.json()["state"] == "expired" and lifecycle.json()["expired_at"]
        assert "storage_key" not in lifecycle.text and str(repo.store.root) not in lifecycle.text
        content = client.get(f"/api/v1/assets/{expired.id}/content", params={"inline": inline})
        assert content.status_code == 410 and content.json()["error"]["code"] == "asset_expired"
        assert client.get(f"/api/v1/assets/{missing.id}/content", params={"inline": inline}).status_code == 404
        assert client.get(f"/api/v1/assets/{missing.id}").json()["availability"] == "missing"
        assert client.get("/api/v1/retention").json()["expired_objects"] == 1


def test_legacy_routes_preserve_expired_error_instead_of_collapsing_it_to_missing(api, repo, clock):
    asset, path = image_asset(repo)
    service = RetentionService(repo, clock=clock)
    entry = due(service, clock, path)
    service.sweep()
    # Pre-migration aliases may still point at an already expired file. Preserve
    # those historical IDs without granting publication/reference permission.
    with repo.engine.begin() as connection:
        connection.exec_driver_sql("DROP TRIGGER artifact_aliases_expired_reference")
        connection.execute(t.aliases.insert(), [{"kind": "short", "legacy_id": "old-short", "item": 0, "asset_id": asset.id},
            {"kind": "clip", "legacy_id": "old-clip", "item": 1, "asset_id": asset.id}])
    with TestClient(api) as client:
        for route in ("/download/short/old-short", "/download/clip/old-clip/1"):
            response = client.get(route)
            assert response.status_code == 410 and response.json()["error"]["code"] == "asset_expired"
        assert client.get("/download/short/unknown").status_code == 404
    assert object_for(service, entry["storage_key"])["state"] == "expired"


@pytest.mark.parametrize("inline", [False, True])
def test_file_response_ranges_and_failed_construction_release_download_leases(api, repo, inline):
    asset, path = image_asset(repo, retain=True)
    service = RetentionService(repo)
    with TestClient(api) as client:
        response = client.get(f"/api/v1/assets/{asset.id}/content", params={"inline": inline}, headers={"Range": "bytes=0-9"})
        assert response.status_code == 206 and response.content == path.read_bytes()[:10]
        assert response.headers["content-range"] == f"bytes 0-9/{asset.size_bytes}"
        assert response.headers["content-disposition"].startswith("inline;" if inline else "attachment;")
        assert response.headers["content-type"] == asset.media_type
        assert response.headers["x-content-type-options"] == "nosniff"
        assert service.status().active_downloads == 0
        invalid = client.get(f"/api/v1/assets/{asset.id}/content", params={"inline": inline}, headers={"Range": "bytes=99999-100000"})
        assert invalid.status_code == 416 and service.status().active_downloads == 0
    path.write_bytes(b"changed")
    with pytest.raises(StoreError):
        artifact_response(repo, asset.id)
    assert service.status().active_downloads == 0


@pytest.mark.parametrize("inline", [False, True])
def test_slow_stream_renews_lease_until_last_send_and_disables_deferred_pathsend(repo, inline):
    asset, path = image_asset(repo)
    settings = replace(get_settings(), retention_grace_seconds=1)
    service = RetentionService(repo, settings=settings)
    service.sweep()
    lease = service.acquire_download(asset.id)
    response = LeasedFileResponse(path, media_type="image/png", filename="preview.png",
        content_disposition_type="inline" if inline else "attachment", retention=service, lease_id=lease)
    sent = []
    async def run():
        async def receive():
            return {"type": "http.request"}
        async def send(message):
            sent.append(message["type"])
            if message["type"] == "http.response.body":
                await asyncio.sleep(3.8)  # Longer than the initial three-second lease.
        async def inspect():
            await asyncio.sleep(3.3)
            status = await asyncio.to_thread(service.sweep)
            assert status.active_downloads == 1 and status.expired_objects == 0 and path.exists()
        await asyncio.gather(response({"type": "http", "method": "GET", "headers": [],
            "asgi": {"spec_version": "2.4"},
            "extensions": {"http.response.pathsend": {}}}, receive, send), inspect())
    asyncio.run(run())
    assert "http.response.pathsend" not in sent and "http.response.body" in sent
    assert service.status().active_downloads == 0
    assert service.sweep().expired_objects == 1 and not path.exists()


def test_disconnected_file_response_releases_lease_after_the_file_is_closed(repo):
    asset, path = image_asset(repo)
    service = RetentionService(repo)
    lease = service.acquire_download(asset.id)
    response = LeasedFileResponse(path, retention=service, lease_id=lease)
    async def run():
        async def receive():
            return {"type": "http.request"}
        async def send(message):
            if message["type"] == "http.response.body":
                raise OSError("offline disconnected receiver")
        with pytest.raises(ExceptionGroup):
            await response({"type": "http", "method": "GET", "headers": [], "asgi": {"spec_version": "2.4"}}, receive, send)
    asyncio.run(run())
    assert service.status().active_downloads == 0 and path.exists()


def test_upgrade_from_cache_schema_preserves_records_and_cache_fingerprints(tmp_path):
    root = tmp_path / "old-cache"
    database = Database(root)
    database.upgrade("0010")
    repo = Repository(database)
    (root / "clips").mkdir(exist_ok=True)
    asset, path = image_asset(repo, retain=True)
    before = digest(asset)
    CacheService(repo).register("creation", digest("previous-cache"), asset)
    database.upgrade()
    assert database.retention_ready and digest(repo.get_asset(asset.id)) == before
    assert CacheService(repo).find("creation", digest("previous-cache")).id == asset.id
    with database.engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0012"
        assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []
        with pytest.raises(sa.exc.IntegrityError, match="immutable"):
            connection.execute(t.assets.update().where(t.assets.c.id == asset.id).values(record={}))
    assert path.exists()
    database.close()


def test_prepared_manifest_and_expiry_history_cannot_be_rewritten_or_deleted(repo, clock):
    _, path = image_asset(repo)
    service = RetentionService(repo, clock=clock)
    entry = due(service, clock, path)
    owner = new_id()
    assert service.prepare(entry["id"], owner)
    for mutation in (t.retention_objects.update().where(t.retention_objects.c.id == entry["id"]).values(manifest={}),
            t.retention_objects.delete().where(t.retention_objects.c.id == entry["id"]),
            t.retention_events.delete().where(t.retention_events.c.object_id == entry["id"])):
        with pytest.raises(sa.exc.IntegrityError):
            with repo.engine.begin() as connection:
                connection.execute(mutation)
    assert service.remove(entry["id"], owner)
    with pytest.raises(sa.exc.IntegrityError, match="final"):
        with repo.engine.begin() as connection:
            connection.execute(t.retention_objects.update().where(t.retention_objects.c.id == entry["id"]).values(state="retained"))


@pytest.mark.parametrize("name,value", [("CLIPR_RETENTION_ENABLED", "perhaps"),
    ("CLIPR_RETENTION_GRACE_SECONDS", "0"), ("CLIPR_RETENTION_INTERVAL_SECONDS", "0"),
    ("CLIPR_RETENTION_BATCH_SIZE", "501")])
def test_invalid_retention_settings_fail_before_cleanup(name, value):
    with pytest.raises(ValueError):
        load_settings({"CLIPR_ENV_FILE": "", name: value})
