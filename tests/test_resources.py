"""Shared process limits, honest waiting, runtime cutoffs and actual media growth."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
import json
from pathlib import Path
import sys
import threading
import time

from fastapi.testclient import TestClient
import pytest
import sqlalchemy as sa

from app.core.settings import get_settings, initialize_storage, load_settings
from app.domain.base import new_id, utc_now
from app.domain.narration import NarrationRequest
from app.domain.records import JobRequest, ProjectCreate, Provenance, Usage
from app.domain.timeline import ScriptWord
from app.media.assets import AssetStore
from app.media.errors import MediaError
from app.media.probe import binary
from app.media.process import run_process
from app.providers.http import response_file, response_json
from app.providers.usage import provider_call
from app.storage import tables as t
from app.storage.asset_service import AssetService, sha256_file
from app.storage.database import Database
from app.storage.narration_service import NarrationService
from app.storage.repository import Repository, StoreError
from app.storage.resource_service import (ExecutionContext, ResourceService, before_write, capacity,
                                         current_execution, operation)
from app.worker.contracts import StageOutput, WorkPlan
from app.worker.queue import JobQueue
from app.worker.runtime import Worker
from app.worker.workflows import creation_status


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPR_ENV_FILE", "")
    monkeypatch.setenv("CLIPR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CLIPR_WORKER_LEASE_SECONDS", "30")  # Tests here let 31 seconds pass and the lease is gone.
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "PEXELS_API_KEY", "PIXABAY_API_KEY"):
        monkeypatch.setenv(name, "")
    get_settings.cache_clear()
    initialize_storage(get_settings())
    database = Database(get_settings().data_dir)
    database.upgrade()
    yield Repository(database)
    database.close()
    get_settings.cache_clear()


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    from tools.generate_fixtures import generate
    directory = tmp_path_factory.mktemp("resource-originals")
    generate(directory)
    return directory


def wait_for(function, seconds=8):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = function()
        if value:
            return value
        time.sleep(.02)
    raise AssertionError("Resource fixture did not reach the expected state")


class Clock:
    def __init__(self):
        self.now = utc_now()
    def __call__(self):
        return self.now
    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)


def queued(repo, *, queue=None, stages=("only",)):
    queue = queue or JobQueue(repo)
    project = repo.create_project(ProjectCreate(name="Measured resource fixture"))
    job = queue.submit(JobRequest(project_id=project.id, revision=1, kind="analysis", idempotency_key="fixture"),
                       WorkPlan(workflow="analysis", stages=list(stages)))
    return queue, job


HOLDER = """
from pathlib import Path
import sys, time
from app.storage.database import Database
from app.storage.repository import Repository
from app.storage.resource_service import operation, capacity
database = Database(Path(sys.argv[1]))
database.upgrade()
try:
    with operation(Repository(database), 'separate-process'):
        with capacity(sys.argv[2]):
            Path(sys.argv[3]).write_text('ready')
            deadline = time.monotonic() + 15
            while not Path(sys.argv[4]).exists():
                if time.monotonic() >= deadline:
                    raise RuntimeError('Fixture release was not received')
                time.sleep(.02)
finally:
    database.close()
"""


@pytest.mark.parametrize("resource,limit", [("render", 1), ("provider", 2), ("import", 2)])
def test_independent_os_processes_share_capacity_and_release_it(repo, tmp_path, resource, limit):
    ready, release = tmp_path / "ready", tmp_path / "release"
    with ThreadPoolExecutor(max_workers=1) as executor:
        child = executor.submit(run_process, [sys.executable, "-B", "-c", HOLDER, str(repo.store.root), resource,
                                             str(ready), str(release)], timeout=20)
        try:
            wait_for(ready.exists)
            other = Database(repo.store.root)
            other.upgrade()
            try:
                with operation(Repository(other), "api-competitor") as context:
                    leases = [context.service.acquire(context, resource, "") for _ in range(limit - 1)]
                    assert all(leases)
                    assert context.service.acquire(context, resource, "") is None
                    status = context.service.status()
                    field = {"render": "active_renders", "provider": "active_provider_calls", "import": "active_imports"}[resource]
                    assert getattr(status, field) == limit
                    for lease in leases:
                        context.service.release(context, lease)
            finally:
                other.close()
        finally:
            release.write_text("release", encoding="utf-8")
        assert child.result(timeout=20).returncode == 0
    assert ResourceService(repo).status().active_executions == []
    with operation(repo, "capacity-reused"):
        with capacity(resource):
            pass


def test_waiting_worker_keeps_stage_identity_and_resumes_without_an_extra_request(repo):
    queue, job = queued(repo)
    calls = []
    def handler(context):
        with provider_call("offline", "waiting"):
            calls.append(context.claim.attempt_id)
        return StageOutput()
    settings = replace(get_settings(), provider_concurrency=1)
    with ThreadPoolExecutor(max_workers=1) as executor, operation(repo, "api-provider", settings=settings):
        with capacity("provider"):
            worker = Worker(repo, settings=settings, handler=handler)
            task = executor.submit(worker.run_once)
            wait_for(lambda: repo.get_job(job.id).waiting_for == "provider")
            pending = repo.get_job(job.id)
            assert pending.state == "running" and len(pending.stages[0].attempts) == 1
            status = creation_status(queue, pending)
            assert status["status"] == "pending" and status["waiting_for"] == "provider"
            assert "resume automatically" in status["message"]
            assert ResourceService(repo).status().waiting_jobs == 1 and calls == []
            assert [event.kind for event in queue.events(job.id)] == ["queued", "claimed", "waiting"]
        assert task.result(timeout=8)
    completed = repo.get_job(job.id)
    assert completed.state == "completed" and completed.waiting_for is None
    assert calls == [completed.stages[0].attempts[0].id]
    assert [event.kind for event in queue.events(job.id)] == ["queued", "claimed", "waiting", "resumed", "completed"]
    assert len(queue.usage(job.id).calls) == 1


@pytest.mark.parametrize("scene_threads,provider_slots", [(1, 2), (3, 1), (3, 2)])
def test_scene_pool_respects_instance_thread_and_global_provider_limits(repo, media, monkeypatch, scene_threads, provider_slots):
    import scene_video_builder as builder
    lock, active, peak, threads = threading.Lock(), [0], [0], set()
    def prepare(arg):
        with provider_call("offline-images", "bounded-pool"):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
                threads.add(threading.get_ident())
            time.sleep(.05)
            with lock:
                active[0] -= 1
        return {"status": "success"}
    monkeypatch.setattr(builder, "prepare_scene_parallel", prepare)
    monkeypatch.setattr(builder, "concatenate_scenes", lambda *args, **kwargs: "offline-output")
    settings = replace(get_settings(), scene_concurrency=scene_threads, provider_concurrency=provider_slots)
    queue, job = queued(repo)
    def handler(context):
        builder.build_script_video([{"duration": 1} for _ in range(8)], str(media / "audio_only.wav"), "unused", "offline-output")
        return StageOutput()
    assert Worker(repo, settings=settings, handler=handler).run_once()
    assert repo.get_job(job.id).state == "completed"
    assert 1 <= peak[0] <= min(scene_threads, provider_slots)
    assert len(threads) <= scene_threads
    assert len(queue.usage(job.id).calls) == 8
    assert queue.usage(job.id).execution.provider_call_count == 8


def test_job_deadline_survives_stage_changes_and_a_worker_restart(repo):
    clock = Clock()
    settings = replace(get_settings(), job_timeout_seconds=10, local_job_reserve_seconds=1)
    queue, job = queued(repo, queue=JobQueue(repo, settings=settings, clock=clock), stages=("first", "second"))
    calls = []
    def handler(context):
        calls.append(context.claim.stage)
        clock.advance(6)
        return StageOutput(data={"saved": True})
    first = Worker(repo, settings=settings, handler=handler)
    first.queue = queue
    clock.advance(100)  # Time before the first claim is queue age, not execution.
    assert first.run_once()
    deadline = queue.usage(job.id).execution.deadline_at
    assert deadline == clock.now + timedelta(seconds=4)
    clock.advance(5)
    restarted = Worker(repo, settings=settings, handler=handler)
    restarted.queue = queue
    assert restarted.run_once() is False
    failed = repo.get_job(job.id)
    assert failed.state == "failed" and failed.errors[0].code == "job_time_limit"
    assert failed.stages[0].state == "completed" and failed.stages[1].state == "failed"
    assert calls == ["first"] and queue.results(job.id)["first"].data == {"saved": True}
    assert queue.usage(job.id).execution.deadline_at == deadline
    assert queue.usage(job.id).admission.state == "released"


@pytest.mark.parametrize("saved,config,expected", [
    (None, {}, 16200), ("missing", {}, 1800), ("short", {}, 1800), ("long", {}, 6600), ("different_url", {}, 1800),
    (None, {"CLIPR_YOUTUBE_DOWNLOAD_TIMEOUT_SECONDS": "4000", "CLIPR_YOUTUBE_VALIDATION_TIMEOUT_SECONDS": "3200"}, 9000),
    (None, {"CLIPR_JOB_TIMEOUT_SECONDS": "900"}, 900), ("long", {"CLIPR_JOB_TIMEOUT_SECONDS": "900"}, 900),
    (None, {"CLIPR_JOB_TIMEOUT_SECONDS": "900", "CLIPR_YOUTUBE_JOB_TIMEOUT_SECONDS": "2400"}, 2400),
    ("long", {"CLIPR_YOUTUBE_JOB_TIMEOUT_SECONDS": "2400"}, 2400),
    ("long", {"CLIPR_SAVED_YOUTUBE_JOB_MIN_SECONDS": "16200"}, 16200),
    ("commons", {"CLIPR_SAVED_YOUTUBE_JOB_MIN_SECONDS": "16200"}, 16200),
    ("device_file", {}, 6600), ("device_file", {"CLIPR_SAVED_YOUTUBE_JOB_MIN_SECONDS": "16200"}, 16200),
    ("short", {"CLIPR_SAVED_YOUTUBE_JOB_MIN_SECONDS": "16200", "CLIPR_YOUTUBE_JOB_TIMEOUT_SECONDS": "2400"}, 2400),
    ("different_url", {"CLIPR_SAVED_YOUTUBE_JOB_MIN_SECONDS": "16200"}, 1800),
])
def test_youtube_clip_deadline_covers_the_captured_source_and_survives_restart(repo, saved, config, expected):
    settings = load_settings({"CLIPR_ENV_FILE": "", "CLIPR_DATA_DIR": str(repo.store.root), **config})
    clock = Clock()
    queue = JobQueue(repo, settings=settings, clock=clock)
    project = repo.create_project(ProjectCreate(name="Clip job deadline"))
    parameters = {"url": "https://www.youtube.com/watch?v=AbCdEfGhI_1"}
    if saved == "device_file":
        parameters = {"file_mode": "automatic"}
    if saved == "missing":
        parameters["source_asset_id"] = new_id()
    elif saved:
        # Two real frames give FFprobe a long measured timeline at tiny fixture cost.
        frame_seconds = 1 if saved == "short" else 3300
        url = "https://www.youtube.com/watch?v=Different_1" if saved == "different_url" else parameters.get("url")
        provenance = Provenance(origin="upload") if saved == "device_file" else Provenance(
            origin="provider", provider="wikimedia_commons" if saved == "commons" else "youtube", source_identity=url)
        with repo.store.attempt() as attempt:
            path = attempt.path(".mp4")
            run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", f"color=s=32x32:r=1/{frame_seconds}",
                         "-frames:v", "2", "-c:v", "libx264", str(path)], timeout=30)
            asset = AssetService(repo).import_owned(attempt, path, provenance=provenance)
        assert asset.metadata.duration_us == 2 * frame_seconds * 1_000_000
        parameters["source_asset_id"] = asset.id
    job = queue.submit(JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key="deadline"),
                       WorkPlan(workflow="clip_extraction", parameters=parameters, stages=["import", "transcription"]))
    first = queue.claim(new_id())
    deadline = clock.now + timedelta(seconds=expected)
    assert queue.usage(job.id).execution.deadline_at == deadline
    assert queue.usage(job.id).execution.timeout_seconds == expected
    queue.complete(first, StageOutput())
    clock.advance(expected - 5)
    restarted = JobQueue(repo, settings=replace(settings, youtube_job_timeout_seconds=60), clock=clock)
    assert restarted.claim(new_id()).stage == "transcription"
    assert restarted.usage(job.id).execution.deadline_at == deadline


def test_execution_deadline_stops_an_owned_process_tree(repo, tmp_path):
    heartbeat = tmp_path / "child-heartbeat"
    child = "import pathlib,sys,time\np=pathlib.Path(sys.argv[1])\nwhile True:\n p.write_text(str(time.monotonic()))\n time.sleep(.02)"
    parent = "import subprocess,sys,time\nsubprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]])\ntime.sleep(30)"
    queue, job = queued(repo)
    def handler(context):
        run_process([sys.executable, "-c", parent, child, str(heartbeat)], timeout=30)
        return StageOutput()
    started = time.monotonic()
    assert Worker(repo, settings=replace(get_settings(), job_timeout_seconds=2), handler=handler).run_once()
    assert time.monotonic() - started < 7
    failed = repo.get_job(job.id)
    assert failed.state == "failed" and failed.errors[0].code == "job_time_limit"
    assert heartbeat.exists()
    before = heartbeat.read_bytes()
    time.sleep(.2)
    assert heartbeat.read_bytes() == before
    assert failed.artifact_ids == []
    assert ResourceService(repo).status().active_renders == 0


def test_provider_remains_counted_until_it_returns_after_a_deadline(repo):
    entered, release = threading.Event(), threading.Event()
    settings = replace(get_settings(), job_timeout_seconds=1, provider_concurrency=1)
    queue, job = queued(repo)
    def handler(context):
        with provider_call("offline", "late-priced-result") as receipt:
            entered.set()
            assert release.wait(5)
            receipt.report(cost_microunits=7, currency="USD")
        return StageOutput()
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(Worker(repo, settings=settings, handler=handler).run_once)
        try:
            assert entered.wait(5)
            time.sleep(1.1)
            assert ResourceService(repo).status().active_provider_calls == 1
            with operation(repo, "another-api", settings=settings):
                with pytest.raises(StoreError) as caught:
                    with provider_call("offline", "must-not-start"):
                        raise AssertionError("A second provider request started")
            assert caught.value.code == "provider_busy"
        finally:
            release.set()
        assert pending.result(timeout=5)
    failed = repo.get_job(job.id)
    assert failed.state == "failed" and failed.errors[0].code == "job_time_limit"
    call = queue.usage(job.id).calls[0]
    assert call.outcome == "completed" and call.usage.cost_microunits == 7
    assert queue.usage(job.id).known_cost_microunits == 7
    assert ResourceService(repo).status().active_provider_calls == 0


def test_publication_checks_deadline_after_validation_and_preserves_originals(repo, media):
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    _, original = AssetService(repo).resolve(source.id)
    checksum = sha256_file(original)
    clock = Clock()
    settings = replace(get_settings(), job_timeout_seconds=10)
    queue, job = queued(repo, queue=JobQueue(repo, settings=settings, clock=clock))
    destination = repo.store.root / "clips" / "late.bin"
    def handler(context):
        with repo.store.attempt() as attempt:
            temporary = Path(attempt.path(".bin"))
            temporary.write_bytes(b"owned new output")
            repo.store.publish(attempt, temporary, destination, validate=lambda path: clock.advance(11))
        return StageOutput()
    worker = Worker(repo, settings=settings, handler=handler)
    worker.queue = queue
    assert worker.run_once()
    assert repo.get_job(job.id).errors[0].code == "job_time_limit"
    assert not destination.exists() and not list((repo.store.root / "tmp").iterdir())
    assert sha256_file(original) == checksum


def test_subprocess_storage_growth_is_measured_stopped_and_not_published(repo):
    queue, job = queued(repo)
    def handler(context):
        with repo.store.attempt() as attempt:
            output = attempt.path(".bin")
            script = "import sys,time\nf=open(sys.argv[1],'wb',buffering=0)\nwhile True:\n f.write(b'x'*4096)\n time.sleep(.02)"
            run_process([sys.executable, "-c", script, output], timeout=20)
        return StageOutput()
    worker = Worker(repo, settings=replace(get_settings(), job_max_bytes=1024), handler=handler)
    started = time.monotonic()
    assert worker.run_once()
    assert time.monotonic() - started < 5
    failed = repo.get_job(job.id)
    assert failed.state == "failed" and failed.errors[0].code == "job_storage_budget"
    usage = queue.usage(job.id).execution
    assert usage.peak_generated_bytes > 1024 and usage.generated_bytes == 0
    assert not list((repo.store.root / "tmp").iterdir())
    assert failed.artifact_ids == [] and ResourceService(repo).status().active_renders == 0


def test_generated_byte_budget_includes_published_checkpoints_across_stages(repo):
    settings = replace(get_settings(), job_max_bytes=1000)
    queue, job = queued(repo, queue=JobQueue(repo, settings=settings), stages=("first", "second"))
    checkpoint = repo.store.root / "uploads" / "completed-checkpoint.bin"
    late = repo.store.root / "uploads" / "over-budget.bin"
    def handler(context):
        with repo.store.attempt() as attempt:
            path = Path(attempt.path(".bin"))
            path.write_bytes(b"x" * (600 if context.claim.stage == "first" else 500))
            repo.store.publish(attempt, path, checkpoint if context.claim.stage == "first" else late, validate=lambda value: None)
        return StageOutput(data={"saved": True})
    worker = Worker(repo, settings=settings, handler=handler)
    assert worker.run_once()
    assert queue.usage(job.id).execution.generated_bytes == 600
    assert worker.run_once()
    failed = repo.get_job(job.id)
    assert failed.state == "failed" and failed.errors[0].code == "job_storage_budget"
    assert failed.stages[0].state == "completed" and checkpoint.read_bytes() == b"x" * 600
    assert not late.exists()
    assert queue.usage(job.id).execution.generated_bytes == 600
    assert queue.usage(job.id).execution.peak_generated_bytes == 1100


@pytest.mark.parametrize("lasting", [False, True])
def test_a_file_that_is_briefly_unreadable_does_not_end_a_job(repo, monkeypatch, lasting):
    """Windows answers "access denied" for a moment while another program or thread deletes a file."""
    from app.storage import resource_service
    settings = replace(get_settings(), local_max_storage_bytes=64 * 1024**3)
    queue, job = queued(repo, queue=JobQueue(repo, settings=settings))
    real, refused = resource_service.os.scandir, []

    def scandir(path):
        if armed.is_set() and (lasting or len(refused) < 3):
            refused.append(path)
            raise PermissionError(13, "Access is denied", str(path))
        return real(path)
    armed = threading.Event()
    monkeypatch.setattr(resource_service.os, "scandir", scandir)

    def handler(context):
        armed.set()
        wait_for(lambda: len(refused) >= 3)
        time.sleep(.3)
        return StageOutput(data={"saved": True})
    worker = Worker(repo, settings=settings, handler=handler)
    assert worker.run_once()
    armed.clear()
    finished = repo.get_job(job.id)
    assert finished.state == ("failed" if lasting else "completed"), finished.errors
    if lasting:
        saved, = (repo.store.root / "failures").glob("*.json")
        assert "Access is denied" in saved.read_text("utf8")


def test_unregistered_and_temporary_media_count_toward_instance_storage(repo):
    orphan = repo.store.root / "uploads" / "unregistered.bin"
    orphan.write_bytes(b"x" * 4096)
    settings = replace(get_settings(), local_max_storage_bytes=4096, local_job_reserve_bytes=1)
    with pytest.raises(StoreError) as caught:
        queued(repo, queue=JobQueue(repo, settings=settings))
    assert caught.value.code == "job_storage_limit"
    assert ResourceService(repo).stored_media_bytes() == 4096
    with pytest.raises(StoreError) as caught:
        with operation(repo, "direct-write", settings=settings):
            with repo.store.attempt() as attempt:
                before_write(attempt.path(".bin"), 1)
    assert caught.value.code == "execution_storage_limit"
    assert orphan.read_bytes() == b"x" * 4096


def test_admission_counts_an_already_streamed_input_once(repo):
    settings = replace(get_settings(), local_max_storage_bytes=600, local_job_reserve_bytes=100)
    queue = JobQueue(repo, settings=settings)
    with repo.store.attempt() as attempt:
        Path(attempt.path(".bin")).write_bytes(b"x" * 500)
        with queue.transaction() as connection:
            queue.admission.check(connection, queue.admission.estimate("template_video"), utc_now(), additional_input_bytes=500)


def test_resource_journal_shares_an_existing_publication_transaction(repo):
    queue = JobQueue(repo)
    destination = repo.store.root / "uploads" / "transaction.bin"
    with operation(repo, "import") as context, repo.store.attempt() as attempt:
        path = Path(attempt.path(".bin"))
        path.write_bytes(b"atomic budget journal")
        with queue.transaction() as connection:
            repo.store.publish(attempt, path, destination, validate=lambda value: None)
            keys = connection.execute(sa.select(t.execution_paths.c.path).where(t.execution_paths.c.execution_id == context.id)).scalars().all()
            assert destination.relative_to(repo.store.root).as_posix() in keys
    assert destination.read_bytes() == b"atomic budget journal"


def test_owned_directory_cleanup_waits_for_a_budget_path_scan(repo, monkeypatch):
    scanning, release = threading.Event(), threading.Event()
    original = ResourceService.path_size
    def hold_scan(service, path, directory=False):
        if directory and len(Path(path).name) == 32 and threading.current_thread().name == "clipr-execution-monitor":
            scanning.set()
            assert release.wait(5)
        return original(service, path, directory)
    monkeypatch.setattr(ResourceService, "path_size", hold_scan)
    with operation(repo, "cleanup-race") as context:
        manager = repo.store.attempt()
        attempt = manager.__enter__()
        Path(attempt.path(".bin")).write_bytes(b"owned bytes")
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                assert scanning.wait(5)
                cleanup = executor.submit(manager.__exit__, None, None, None)
                time.sleep(.05)
                assert not cleanup.done(), "Cleanup raced an active containment scan"
            finally:
                release.set()
            cleanup.result(timeout=5)
        context.check(force=True)
        assert context.generated_bytes == 0 and not attempt.directory.exists()


def test_byte_budget_counts_live_outputs_once_among_cleaned_attempts(repo, monkeypatch):
    service = ResourceService(repo)
    paths = {f"tmp/{i:032x}": True for i in range(80)}
    paths.update({"tmp/current": True, "tmp/current/frame.bin": False, "clips/ranked.mp4": False})
    root = repo.store.root
    (root / "tmp/current").mkdir()
    (root / "tmp/current/frame.bin").write_bytes(b"frame")
    (root / "clips/ranked.mp4").write_bytes(b"clip")
    counted = []
    path_size = service.path_size

    def count(path, directory=False):
        counted.append(path.relative_to(root).as_posix())
        return path_size(path, directory)

    monkeypatch.setattr(service, "path_size", count)
    assert service.owned_bytes(paths) == 9
    assert sorted(counted) == ["clips/ranked.mp4", "tmp/current"]
    # Each check observes the current filesystem, including paths absent at the last check.
    returning = root / f"tmp/{0:032x}"
    returning.mkdir()
    (returning / "next.bin").write_bytes(b"next")
    assert service.owned_bytes(paths) == 13


def test_provider_request_cap_does_not_issue_or_journal_an_extra_remote_call(repo):
    settings = replace(get_settings(), job_max_provider_calls=2)
    queue, job = queued(repo)
    issued = []
    def handler(context):
        for index in range(10):
            with provider_call("offline", "finite-calls"):
                issued.append(index)
        return StageOutput()
    assert Worker(repo, settings=settings, handler=handler).run_once()
    assert repo.get_job(job.id).errors[0].code == "provider_request_budget"
    assert issued == [0, 1] and len(queue.usage(job.id).calls) == 2
    assert queue.usage(job.id).execution.provider_call_count == 2


def test_youtube_import_checks_global_provider_capacity_before_downloading(repo, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("An import bypassed the provider limit")
    monkeypatch.setattr("app.media.youtube.download_into", forbidden)
    settings = replace(get_settings(), provider_concurrency=1)
    with operation(repo, "held-provider", settings=settings) as context:
        lease = context.service.acquire(context, "provider", "")
        try:
            with pytest.raises(StoreError) as caught:
                AssetService(repo).import_youtube("https://www.youtube.com/watch?v=AbCdEfGhI_1")
            assert caught.value.code == "provider_busy"
            assert context.service.usage(context.id).provider_call_count == 0
        finally:
            context.service.release(context, lease)
    assert not list((repo.store.root / "tmp").iterdir())


@pytest.mark.parametrize("priced", [False, True])
def test_direct_provider_observations_and_cost_holds_participate_in_local_spending(repo, priced):
    settings = replace(get_settings(), local_job_cost_reserve_microunits=30)
    with operation(repo, "direct-narration", settings=settings) as context:
        with provider_call("offline", "direct-price") as receipt:
            if priced:
                receipt.report(cost_microunits=40, currency="USD")
    usage = ResourceService(repo, settings=settings).usage(context.id)
    assert usage.provider_call_count == 1
    assert usage.known_cost_microunits == (40 if priced else 0)
    assert usage.held_cost_microunits == (0 if priced else 30)
    assert usage.cost_complete is priced
    capped = replace(settings, local_spend_limit_microunits=29)
    with pytest.raises(StoreError) as caught:
        queued(repo, queue=JobQueue(repo, settings=capped))
    assert caught.value.code == "spending_limit"


def test_direct_spending_rejection_runs_no_provider_and_missing_prices_stay_unknown(repo):
    with operation(repo, "unpriced-history") as context:
        with provider_call("offline", "unknown-price"):
            pass
    usage = ResourceService(repo).usage(context.id)
    assert usage.calls[0].usage is None and usage.cost_complete is False
    settings = replace(get_settings(), local_spend_limit_microunits=100, local_job_cost_reserve_microunits=10)
    with pytest.raises(StoreError) as caught:
        with operation(repo, "capped-direct", settings=settings):
            with provider_call("offline", "must-not-start"):
                raise AssertionError("Unreserved provider work started")
    assert caught.value.code == "spending_history_unpriced"


def test_reported_overspending_stops_subsequent_requests_in_an_existing_job(repo):
    settings = replace(get_settings(), local_spend_limit_microunits=20, local_job_cost_reserve_microunits=10)
    queue, job = queued(repo, queue=JobQueue(repo, settings=settings))
    issued = []
    def handler(context):
        for index in range(2):
            with provider_call("offline", "reported-overspend") as receipt:
                issued.append(index)
                receipt.report(cost_microunits=35, currency="USD")
        return StageOutput()
    assert Worker(repo, settings=settings, handler=handler).run_once()
    assert issued == [0] and repo.get_job(job.id).errors[0].code == "spending_limit"
    assert queue.usage(job.id).known_cost_microunits == 35


def test_expired_resource_cannot_renew_or_publish_but_late_usage_can_be_recorded(repo):
    clock = Clock()
    service = ResourceService(repo, clock=clock)
    old = ExecutionContext(service, "interrupted-operation")
    old.open()
    old.stopped.set()
    old.monitor.join(2)
    lease = service.acquire(old, "provider", "")
    call = service.provider_started(old, "offline", "late-observation", 1, "requests")
    clock.advance(31)
    replacement = ExecutionContext(service, "replacement")
    replacement.open()
    replacement.stopped.set()
    replacement.monitor.join(2)
    try:
        new_lease = service.acquire(replacement, "provider", "")
        assert new_lease is not None and new_lease != lease
        for action in (lambda: service.heartbeat(old), lambda: service.save_statistics(old)):
            with pytest.raises(StoreError) as caught:
                action()
            assert caught.value.code == "resource_lease_lost"
        assert service.usage(old.id).state == "interrupted"
        assert service.usage(old.id).calls[0].outcome == "unknown"
        service.provider_finished(call.id, "completed", Usage(provider="offline", model="late-observation", cost_microunits=9, currency="USD"), None)
        assert service.usage(old.id).known_cost_microunits == 9
        assert service.usage(replacement.id).provider_call_count == 0
    finally:
        old.close(True)
        replacement.close()


def test_interrupted_worker_usage_is_unknown_in_both_journals_and_late_price_is_fenced(repo):
    clock = Clock()
    queue, job = queued(repo, queue=JobQueue(repo, clock=clock))
    old = queue.claim(new_id())
    service = ResourceService(repo, clock=clock)
    context = ExecutionContext(service, "analysis", job_id=job.id, owner_id=old.attempt_id)
    context.open()
    context.stopped.set()
    context.monitor.join(2)
    execution_call = service.provider_started(context, "offline", "interrupted", 1, "requests")
    job_call = queue.provider_started(old, "offline", "interrupted", 1)
    clock.advance(31)
    replacement = queue.claim(new_id())
    try:
        usage = queue.usage(job.id)
        assert usage.calls[0].outcome == usage.execution.calls[0].outcome == "unknown"
        assert usage.cost_complete is False
        price = Usage(provider="offline", model="interrupted", cost_microunits=9, currency="USD")
        service.provider_finished(execution_call.id, "completed", price, None)
        queue.provider_finished(old, job_call.id, "completed", price)
        current = repo.get_job(job.id)
        assert current.state == "running" and current.stages[0].attempts[-1].id == replacement.attempt_id
        assert current.stages[0].attempts[0].state == "stale"
        assert queue.usage(job.id).known_cost_microunits == queue.usage(job.id).execution.known_cost_microunits == 9
        queue.complete(replacement, StageOutput())
    finally:
        context.close(True)


class StreamResponse:
    def __init__(self, chunks, headers=None):
        self.chunks, self.headers = chunks, headers or {}
    def iter_content(self, **kwargs):
        yield from self.chunks


@pytest.mark.parametrize("declared", [False, True])
def test_provider_stream_limits_reject_declared_and_actual_oversized_responses(tmp_path, declared):
    response = StreamResponse([b"x" * 9], {"Content-Length": "9"} if declared else {})
    path = tmp_path / "provider.bin"
    with pytest.raises(MediaError) as caught:
        response_file(response, path, maximum=8, started=time.monotonic(), seconds=5)
    assert caught.value.code == "provider_response_too_large"
    assert not path.exists() or path.stat().st_size == 0


def test_continuously_streaming_provider_cannot_reset_its_elapsed_deadline(tmp_path):
    def chunks():
        for _ in range(100):
            time.sleep(.02)
            yield b"x"
    started = time.monotonic()
    with pytest.raises(MediaError) as caught:
        response_file(StreamResponse(chunks()), tmp_path / "provider.bin", maximum=100,
                      started=started, seconds=.06)
    assert caught.value.code == "provider_timeout" and time.monotonic() - started < .5
    assert response_json(StreamResponse([b'{"videos":[]}']), started=time.monotonic()) == {"videos": []}


def test_sync_narration_cache_lock_is_shared_and_reuse_makes_no_provider_request(repo, media):
    entered, release = threading.Event(), threading.Event()
    class Narrator:
        provider, version = "offline", "shared-cache-v1"
        max_timing_bytes, max_audio_bytes = 2 * 1024 * 1024, 32 * 1024 * 1024
        calls = 0
        def synthesize(self, request, path):
            self.calls += 1
            entered.set()
            assert release.wait(8)
            path.write_bytes((media / "audio_only.wav").read_bytes())
            return json.dumps([{"type": "WordBoundary", "offset": 0, "duration": 10_000_000, "text": "Go"}]).encode()
    provider = Narrator()
    request = NarrationRequest(text="Go", script=[ScriptWord(id=new_id(), text="Go")])
    other = Database(repo.store.root)
    other.upgrade()
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(NarrationService(repo, provider).create, request)
            try:
                assert entered.wait(8)
                with pytest.raises(StoreError) as caught:
                    NarrationService(Repository(other), provider).create(request)
                assert caught.value.code == "narration_busy" and provider.calls == 1
            finally:
                release.set()
            result = pending.result(timeout=10)
        assert result.outcome == "aligned"
        assert NarrationService(Repository(other), provider).create(request).id == result.id
        assert provider.calls == 1
        with repo.engine.connect() as connection:
            assert connection.execute(sa.select(sa.func.count()).select_from(t.execution_calls)).scalar_one() == 1
    finally:
        other.close()


def test_resources_and_measured_usage_api_are_checked_and_keep_paths_private(repo, monkeypatch):
    import main
    monkeypatch.setattr(main, "settings", get_settings())
    with operation(repo, "visible-api-operation") as context, capacity("render"), TestClient(main.app) as client:
        response = client.get("/api/v1/resources")
        assert response.status_code == 200 and response.json()["active_renders"] == 1
        assert response.json()["active_executions"][0]["id"] == context.id
        assert str(repo.store.root) not in response.text
        measured = client.get(f"/api/v1/executions/{context.id}")
        assert measured.status_code == 200 and measured.json()["state"] == "active"
        assert client.get("/health").json()["capabilities"]["resources"]["active_renders"] == 1
        assert client.get("/api/v1/capabilities").json()["execution_limits"] is True
        limits = client.get("/api/v1/limits").json()
        assert limits["execution_timeout_seconds"] == 1800 and limits["job_reserve_seconds"] == 1800
        assert client.get(f"/api/v1/executions/{new_id()}").status_code == 404


@pytest.mark.parametrize("name", ["CLIPR_RENDER_CONCURRENCY", "CLIPR_PROVIDER_CONCURRENCY", "CLIPR_SCENE_CONCURRENCY",
                                  "CLIPR_JOB_TIMEOUT_SECONDS", "CLIPR_JOB_MAX_PROVIDER_CALLS"])
def test_execution_settings_reject_zero(name):
    with pytest.raises(ValueError):
        load_settings({"CLIPR_ENV_FILE": "", name: "0"})


@pytest.mark.parametrize("name", ["CLIPR_JOB_MAX_BYTES", "CLIPR_LOCAL_MAX_STORAGE_BYTES", "CLIPR_IMPORT_MAX_BYTES",
                                  "CLIPR_YOUTUBE_MAX_BYTES", "CLIPR_IMPORT_MAX_DURATION_SECONDS"])
def test_optional_media_caps_accept_zero_and_reject_negative_values(name):
    settings = load_settings({"CLIPR_ENV_FILE": "", name: "0"})
    assert getattr(settings, name.removeprefix("CLIPR_").lower()) == 0
    with pytest.raises(ValueError):
        load_settings({"CLIPR_ENV_FILE": "", name: "-1"})


def test_execution_migration_preserves_existing_job_hashes_and_does_not_invent_usage(tmp_path):
    database = Database(tmp_path / "old-database")
    database.upgrade("0008")
    repo = Repository(database)
    try:
        queue, job = queued(repo)
        before = repo.get_job(job.id).model_dump(mode="json")
        database.upgrade()
        assert repo.get_job(job.id).model_dump(mode="json") == before
        assert queue.usage(job.id).execution is None
        with repo.engine.connect() as connection:
            assert connection.execute(sa.select(sa.func.count()).select_from(t.executions)).scalar_one() == 0
            assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0021"
            assert connection.exec_driver_sql("PRAGMA foreign_key_check").fetchall() == []
    finally:
        database.close()


def test_a_job_survives_a_disk_that_stands_still_for_a_minute(repo, monkeypatch):
    """Seen while FFmpeg copied a 3 GB download: no other write got through for up to 40 seconds."""
    monkeypatch.delenv("CLIPR_WORKER_LEASE_SECONDS")
    get_settings.cache_clear()
    clock = Clock()
    queue, _ = queued(repo, queue=JobQueue(repo, clock=clock))
    claim = queue.claim(new_id())
    with operation(repo, "analysis", job_id=claim.job.id, owner_id=claim.attempt_id, clock=clock) as context:
        for _ in range(3):
            clock.advance(60)
            queue.heartbeat(claim)
            context.service.heartbeat(context)
        assert queue.claim(new_id()) is None
