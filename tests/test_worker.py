"""Cross-connection claims, fenced publication, restart reuse and real media jobs."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time

from fastapi.testclient import TestClient
import pytest
import sqlalchemy as sa

from app.core.settings import get_settings, initialize_storage, load_settings
from app.domain.base import new_id, utc_now
from app.domain.records import JobRequest, ProjectCreate
from app.domain.timeline import AudioItem, EditSnapshot, Interval, Sequence, SequenceItem
from app.media.errors import JobCancelled, MediaError
from app.media.probe import probe_media, validate_media
from app.media.process import run_process
from app.storage import tables as t
from app.storage.asset_service import AssetService, sha256_file
from app.storage.database import Database
from app.storage.job_service import JobService
from app.storage.narration_service import NarrationService
from app.storage.repository import Repository, StoreError
from app.worker.contracts import StageOutput, WorkPlan
from app.worker.queue import JobQueue, LeaseLost
from app.worker.runtime import Worker, failure_cause
from app.worker.workflows import creation_status


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPR_ENV_FILE", "")
    monkeypatch.setenv("CLIPR_DATA_DIR", str(tmp_path / "data"))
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
    folder = tmp_path_factory.mktemp("worker-originals")
    generate(folder)
    return folder


class Clock:
    def __init__(self):
        self.now = utc_now()

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)


def queued(repo, stages=("first", "second"), *, queue=None):
    queue = queue or JobQueue(repo)
    project = repo.create_project(ProjectCreate(name="Worker transaction fixture"))
    return queue.submit(JobRequest(project_id=project.id, revision=1, kind="analysis", idempotency_key="fixture"),
                        WorkPlan(workflow="analysis", stages=list(stages)))


def saved(repo, media):
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    project = repo.create_project(ProjectCreate(name="Immutable worker export"))
    duration, start = 973469, 133367
    span, cut = Interval(start_us=0, end_us=duration), Interval(start_us=start, end_us=start + duration)
    sequence = Sequence(id=new_id(), width=96, height=160, duration_us=duration,
        items=[SequenceItem(id=new_id(), asset_id=source.id, source=cut, timeline=span, framing="fit")],
        audio=[AudioItem(id=new_id(), asset_id=source.id, source=cut, timeline=span, role="original")])
    revision = repo.save(project.id, 1, EditSnapshot(asset_ids=[source.id], sequences=[sequence]))
    return project.id, revision, source


def finish(worker, job_id, *, max_stages=8):
    for _ in range(max_stages):
        job = worker.queue.repository.get_job(job_id)
        if job.state in {"completed", "partial", "failed"}:
            return job
        assert worker.run_once()
    raise AssertionError("Worker did not reach a terminal state")


def test_competing_independent_claimers_have_one_winner(repo):
    job = queued(repo)
    other = Database(repo.store.root)
    other.upgrade()
    try:
        queues = [JobQueue(repo), JobQueue(Repository(other))]
        barrier = threading.Barrier(2)
        def claim(queue):
            barrier.wait(timeout=3)
            return queue.claim(new_id())
        with ThreadPoolExecutor(max_workers=2) as pool:
            claims = list(pool.map(claim, queues))
        winners = [claim for claim in claims if claim]
        assert len(winners) == 1 and winners[0].job.id == job.id
        stage = repo.get_job(job.id).stages[0]
        assert len(stage.attempts) == 1 and stage.attempts[0].id == winners[0].attempt_id
        assert [e.kind for e in queues[0].events(job.id)] == ["queued", "claimed"]
    finally:
        other.close()


@pytest.mark.parametrize("stage", ["import", "transcription"])
def test_slow_checkpoint_allows_heartbeat_and_cancellation(repo, monkeypatch, stage):
    queue = JobQueue(repo)
    job = queued(repo, (stage, "selection"), queue=queue)
    claim = queue.claim(new_id())
    started, release = threading.Event(), threading.Event()
    checkpoint_hash = queue._checkpoint_hash

    def slow_check(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return checkpoint_hash(*args, **kwargs)

    monkeypatch.setattr(queue, "_checkpoint_hash", slow_check)
    other = Database(repo.store.root)
    try:
        with other.engine.connect() as connection:
            connection.exec_driver_sql("PRAGMA busy_timeout=200")
        observer = JobQueue(Repository(other))
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(queue.complete, claim, StageOutput())
            try:
                assert started.wait(5)
                observer.heartbeat(claim)
                assert observer.cancel(job.id).cancel_requested_at
            finally:
                release.set()
            with pytest.raises(JobCancelled):
                pending.result(5)
        assert not queue.results(job.id)
    finally:
        other.close()


def reuse_file_checks(monkeypatch, reuse):
    """The switch as it is by default, and off as in earlier versions."""
    monkeypatch.setenv("CLIPR_REUSE_FILE_CHECKS", str(reuse).lower())
    get_settings.cache_clear()


@pytest.mark.parametrize("reuse", [True, False])
def test_interrupted_import_recovers_only_its_own_verified_source(repo, media, monkeypatch, reuse):
    reuse_file_checks(monkeypatch, reuse)
    from app.domain.records import Provenance
    from app.storage import asset_service

    url = "https://www.youtube.com/watch?v=AbCdEfGhI_1"
    project = repo.create_project(ProjectCreate(name="Interrupted import"))
    clock = Clock()
    queue = JobQueue(repo, clock=clock)
    job = queue.submit(JobRequest(project_id=project.id, revision=1, kind="clip_extraction",
        idempotency_key="interrupted"), WorkPlan(workflow="clip_extraction",
        parameters={"url": url}, stages=["import", "transcription"]))
    published = []

    def interrupt(context):
        with repo.store.attempt() as attempt:
            path = attempt.path(".mp4")
            shutil.copyfile(media / "landscape_audio.mp4", path)
            published.append(AssetService(repo).import_owned(attempt, path,
                provenance=Provenance(origin="provider", provider="youtube", source_identity=url)))
        raise LeaseLost()

    worker = Worker(repo, handler=interrupt)
    worker.queue = queue
    assert worker.run_once()
    source, = published
    assets = AssetService(repo)
    assert assets.interrupted_youtube_source(new_id(), url) is None
    assert assets.interrupted_youtube_source(job.id, url[:-1] + "2") is None
    assert not repo.saved_youtube_source_ids(url)
    clock.advance(31)
    retry = Worker(repo)
    retry.queue = queue
    monkeypatch.setattr(AssetService, "import_youtube", lambda *_: pytest.fail("download repeated"))
    reads = []
    def verify(path):
        reads.append(path)
        return sha256_file(path)
    monkeypatch.setattr(asset_service, "sha256_file", verify)
    time.sleep(.15)  # A file that changed a moment ago is always read again.
    assert retry.run_once()
    assert queue.results(job.id)["import"].artifact_ids == [source.id]
    path = repo.asset_path(source.id)[1]
    # Recovery and independent checkpoint verification.
    assert reads == ([path] if reuse else [path, path])
    change_file_without_changing_size_or_mtime(path)
    assert assets.interrupted_youtube_source(job.id, url) is None


def test_creation_source_hash_leaves_writer_free_and_rechecks_changed_bytes(repo, media, monkeypatch):
    from app.domain.records import Provenance
    from app.storage import asset_service

    assets = AssetService(repo)
    source = assets.import_source_path(media / "landscape_audio.mp4")
    original = repo.asset_path(source.id)[1]
    target = repo.store.root / "uploads" / f"{new_id()}.mp4"
    shutil.copyfile(original, target)
    result = assets._record(target, source.metadata, source.media_type,
        Provenance(origin="derived", parent_asset_ids=[source.id]))
    queue = JobQueue(repo)
    queued(repo, ("render",), queue=queue)
    claim = queue.claim(new_id())
    reads = []
    def observe(path):
        if path == original:
            reads.append(path)
            if len(reads) == 1:
                with repo.engine.connect() as writer:
                    writer.exec_driver_sql("PRAGMA busy_timeout=200")
                    writer.exec_driver_sql("BEGIN IMMEDIATE")
        return sha256_file(path)
    monkeypatch.setattr(asset_service, "sha256_file", observe)
    register = repo.register_asset
    def replace_input(*args, **kwargs):
        registered = register(*args, **kwargs)
        change_file_without_changing_size_or_mtime(original)
        return registered
    monkeypatch.setattr(repo, "register_asset", replace_input)
    with pytest.raises(StoreError) as rejected:
        queue.register_asset(claim, result, target, cache_hash="a" * 64)
    assert rejected.value.code == "asset_changed" and reads == [original, original]
    with pytest.raises(StoreError, match="Asset not found"):
        repo.get_asset(result.id)


def test_database_failure_diagnostic_uses_sqlite_result_name(repo):
    with repo.engine.connect() as connection, pytest.raises(sa.exc.OperationalError) as caught:
        connection.exec_driver_sql("SELECT * FROM missing_fixture_table")
    assert failure_cause(caught.value) == "SQLITE_ERROR"
    assert failure_cause(RuntimeError("private details")) == "RuntimeError"


def test_busy_clip_render_retries_only_render_and_stops_at_limit(repo):
    clock = Clock()
    queue = JobQueue(repo, clock=clock)
    project = repo.create_project(ProjectCreate(name="Busy render"))
    request = JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key="busy")
    job = queue.submit(request, WorkPlan(workflow=request.kind, stages=["selection", "render"]))
    queue.complete(queue.claim(new_id()), StageOutput(data={"candidates": [1, 2]}))
    with repo.engine.connect() as blocker, repo.engine.connect() as writer:
        blocker.exec_driver_sql("BEGIN IMMEDIATE")
        writer.exec_driver_sql("PRAGMA busy_timeout=1")
        with pytest.raises(sa.exc.OperationalError) as caught:
            writer.exec_driver_sql("BEGIN IMMEDIATE")
    assert failure_cause(caught.value) == "SQLITE_BUSY"
    for attempt in range(1, 4):
        claim = queue.claim(new_id())
        assert claim.stage == "render" and claim.results["selection"].data["candidates"] == [1, 2]
        job = queue.fail(claim, caught.value)
        assert len(job.stages[0].attempts) == 1
        assert job.stages[1].attempts[-1].error.code == "render_database_busy"
        if attempt < 3:
            assert job.state == "queued" and job.stages[1].state == "waiting_retry"
            clock.advance(35)
    assert job.state == "failed" and not job.errors[0].retryable and queue.claim(new_id()) is None


def test_other_sqlite_errors_do_not_trigger_render_retries(repo):
    queue = JobQueue(repo)
    project = repo.create_project(ProjectCreate(name="Permanent failure"))
    request = JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key="permanent")
    queue.submit(request, WorkPlan(workflow=request.kind, stages=["render"]))
    with repo.engine.connect() as connection, pytest.raises(sa.exc.OperationalError) as caught:
        connection.exec_driver_sql("SELECT * FROM missing_fixture_table")
    job = queue.fail(queue.claim(new_id()), caught.value)
    assert job.state == "failed" and job.errors[0].code == "render_failed"
    assert not job.errors[0].retryable and queue.claim(new_id()) is None


def test_one_global_stage_slot_bounds_different_jobs(repo):
    queue = JobQueue(repo)
    first, second = queued(repo, ("only",)), queued(repo, ("only",))
    claim = queue.claim(new_id())
    assert claim.job.id == first.id
    assert queue.claim(new_id()) is None
    queue.complete(claim, StageOutput())
    assert queue.claim(new_id()).job.id == second.id


def test_expired_attempt_recovers_and_late_heartbeat_success_failure_are_fenced(repo):
    clock = Clock()
    queue = JobQueue(repo, clock=clock)
    job = queued(repo, ("only",), queue=queue)
    old = queue.claim(new_id())
    clock.advance(20)
    queue.heartbeat(old)
    clock.advance(11)
    assert queue.claim(new_id()) is None  # The extended lease is still live.
    clock.advance(20)
    replacement = queue.claim(new_id())
    assert replacement.job.id == job.id and replacement.attempt_id != old.attempt_id
    assert [a.state for a in replacement.job.stages[0].attempts] == ["stale", "running"]
    for operation in (lambda: queue.heartbeat(old), lambda: queue.complete(old, StageOutput()),
                      lambda: queue.fail(old, RuntimeError("late failure"))):
        with pytest.raises(LeaseLost):
            operation()
    completed = queue.complete(replacement, StageOutput(data={"saved": True}))
    assert completed.state == "completed"
    assert queue.results(job.id)["only"].data == {"saved": True}
    events = queue.events(job.id)
    assert [e.kind for e in events] == ["queued", "claimed", "recovered", "claimed", "completed"]
    assert queue.events(job.id, after=events[2].id) == events[3:]
    assert "unknown remote outcome" in events[2].error.message


def test_repeated_worker_crashes_have_a_bounded_recovery_limit(repo):
    clock = Clock()
    queue = JobQueue(repo, clock=clock)
    job = queued(repo, ("only",), queue=queue)
    for _ in range(queue.settings.worker_recovery_limit):
        assert queue.claim(new_id())
        clock.advance(queue.settings.worker_lease_seconds + 1)
    assert queue.claim(new_id()) is None
    failed = repo.get_job(job.id)
    assert failed.state == "failed" and failed.errors[0].code == "worker_recovery_limit"
    assert all(a.state == "stale" for a in failed.stages[0].attempts)


def test_submissions_are_atomic_and_changed_inputs_cannot_take_an_existing_key(repo):
    project = repo.create_project(ProjectCreate(name="Submission fixture"))
    request = JobRequest(project_id=project.id, revision=1, kind="analysis", idempotency_key="lost-response")
    queue, plan = JobQueue(repo), WorkPlan(workflow="analysis", stages=["only"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = list(pool.map(lambda _: queue.submit(request, plan), range(2)))
    assert jobs[0].id == jobs[1].id and len(repo.list_jobs(project.id)) == 1
    with pytest.raises(StoreError) as conflict:
        queue.submit(request, plan.model_copy(update={"parameters": {"changed": True}}))
    assert conflict.value.code == "idempotency_conflict"
    assert len(queue.events(jobs[0].id)) == 1


def test_worker_saves_each_stage_and_binds_next_inputs_to_checkpoint(repo):
    job = queued(repo)
    before = job.stages[1].input_hash
    calls = []
    def handler(context):
        calls.append(context.claim.stage)
        return StageOutput(data={"previous": context.claim.results.get("first").data if context.claim.results else None})
    worker = Worker(repo, handler=handler)
    assert worker.run_once()
    after = repo.get_job(job.id)
    assert after.state == "queued" and after.stages[0].state == "completed"
    assert after.stages[1].input_hash != before
    assert worker.run_once() and not worker.run_once()
    assert calls == ["first", "second"] and repo.get_job(job.id).state == "completed"


def test_long_stage_renews_lease_and_keeps_competing_worker_out(repo):
    settings = replace(get_settings(), worker_heartbeat_seconds=1, worker_lease_seconds=3)
    entered, release = threading.Event(), threading.Event()
    job = queued(repo, ("only",))
    def handler(context):
        entered.set()
        assert release.wait(6)
        return StageOutput()
    worker = Worker(repo, settings=settings, handler=handler)
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(worker.run_once)
        try:
            assert entered.wait(2)
            time.sleep(3.1)
            assert JobQueue(repo, settings=settings).claim(new_id()) is None
            attempt = repo.get_job(job.id).stages[0].attempts[-1]
            assert attempt.heartbeat_at > attempt.started_at
            assert worker.queue.status()["running"]
        finally:
            release.set()
        assert task.result(timeout=3)
    assert repo.get_job(job.id).state == "completed"


def test_lease_loss_stops_existing_supervised_subprocess_and_cannot_complete(repo):
    clock = Clock()
    settings = replace(get_settings(), worker_heartbeat_seconds=.05, worker_lease_seconds=.2)
    entered = threading.Event()
    job = queued(repo, ("only",))
    def handler(context):
        entered.set()
        run_process([sys.executable, "-c", "import time; time.sleep(10)"], timeout=15)
        return StageOutput()
    worker = Worker(repo, settings=settings, handler=handler)
    worker.queue.clock = clock
    competing = JobQueue(repo, settings=settings, clock=clock)
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(worker.run_once)
        assert entered.wait(2)
        clock.advance(1)
        replacement = competing.claim(new_id())
        assert replacement is not None
        assert task.result(timeout=3)
    running = repo.get_job(job.id)
    assert running.state == "running" and [a.state for a in running.stages[0].attempts] == ["stale", "running"]
    assert competing.complete(replacement, StageOutput()).state == "completed"


class NarrationProvider:
    provider, version = "offline-worker", "narration-v1"
    max_audio_bytes, max_timing_bytes = 1024 * 1024, 1024 * 1024

    def __init__(self, audio):
        self.audio, self.calls = audio, 0

    def synthesize(self, request, path):
        self.calls += 1
        shutil.copyfile(self.audio, path)
        return json.dumps([{"type": "WordBoundary", "text": word.text,
            "offset": start * 10, "duration": (end - start) * 10}
            for word, (start, end) in zip(request.script, [(100003, 231111), (400009, 720001)])]).encode()


def narrated_job(repo, media, monkeypatch):
    import app.worker.workflows as workflows
    import script_generator
    source = AssetService(repo).import_source_path(media / "narrow_silent.mp4")
    provider = NarrationProvider(media / "audio_only.wav")
    monkeypatch.setattr(workflows, "NarrationService", lambda repo: NarrationService(repo, provider))
    monkeypatch.setattr(script_generator, "generate_script", lambda *args: "Go, go!")
    job = JobService(repo).submit_creation("template_video", {"source_asset_id": source.id,
        "topic": "Offline repeat words", "template": "facts", "voice": "guy"})
    return job, source, provider


def test_restart_after_narration_reuses_validated_audio_timing_and_completed_stages(repo, media, monkeypatch):
    import app.media.render as renderer
    job, source, provider = narrated_job(repo, media, monkeypatch)
    worker = Worker(repo)
    assert worker.run_once() and worker.run_once()
    before = repo.get_job(job.id)
    narration = worker.queue.results(job.id)["narration"]
    audio_id = narration.data["audio_asset_id"]
    _, audio = AssetService(repo).resolve(audio_id)
    checksum = sha256_file(audio)
    clock = Clock()
    interrupted_queue = JobQueue(repo, clock=clock)
    interrupted = interrupted_queue.claim(new_id())
    assert interrupted.stage == "render"
    clock.advance(31)
    other = Database(repo.store.root)
    other.upgrade()
    commands, original = [], renderer.run_process
    def observe(args, **options):
        if "libx264" in args:
            commands.append(args)
        return original(args, **options)
    monkeypatch.setattr(renderer, "run_process", observe)
    try:
        restarted = Worker(Repository(other))
        restarted.queue.clock = clock
        completed = finish(restarted, job.id)
        assert completed.state == "completed", completed.errors
        assert provider.calls == 1 and len(commands) == 1
        assert restarted.queue.results(job.id)["narration"] == narration
        assert sha256_file(audio) == checksum
        assert completed.stages[0].input_hash == before.stages[0].input_hash
        assert completed.stages[1].input_hash == before.stages[1].input_hash
        assert [a.state for a in completed.stages[-1].attempts] == ["stale", "completed"]
        _, output = AssetService(restarted.queue.repository).resolve(completed.artifact_ids[0])
        validate_media(output, required=("video", "audio"))
        status = creation_status(restarted.queue, completed)
        assert status["status"] == "done" and status["download_url"].endswith(job.id)
        assert status["caption_timing"] == "word"
        assert source.sha256 == sha256_file(AssetService(repo).resolve(source.id)[1])
    finally:
        other.close()


def test_changed_completed_narration_is_rejected_without_repeating_provider(repo, media, monkeypatch):
    job, source, provider = narrated_job(repo, media, monkeypatch)
    worker = Worker(repo)
    worker.run_once()
    worker.run_once()
    audio_id = worker.queue.results(job.id)["narration"].data["audio_asset_id"]
    _, audio = repo.asset_path(audio_id)
    audio.write_bytes(b"changed completed audio")
    assert worker.run_once()
    failed = repo.get_job(job.id)
    assert failed.state == "failed" and failed.errors[0].code == "asset_changed"
    assert provider.calls == 1 and failed.artifact_ids == []
    assert AssetService(repo).resolve(source.id)[0].sha256 == source.sha256


@pytest.mark.parametrize("kind", ["preview", "export"])
def test_revision_render_jobs_share_the_renderer_reuse_cache_and_ignore_late_edits(repo, media, monkeypatch, kind):
    import app.media.render as renderer
    project_id, revision, source = saved(repo, media)
    sequence = revision.snapshot.sequences[0]
    request = JobRequest(project_id=project_id, revision=2, kind=kind, sequence_id=sequence.id, idempotency_key="first")
    job = JobService(repo).submit(request)
    commands, original = [], renderer.run_process
    def observe(args, **options):
        if "libx264" in args:
            commands.append(args)
        return original(args, **options)
    monkeypatch.setattr(renderer, "run_process", observe)
    worker = Worker(repo)
    assert worker.run_once()  # Save preparation before the edit.
    changed = revision.snapshot.model_copy(deep=True)
    changed.sequences[0].items[0].framing = "fill"
    repo.save(project_id, 2, changed)
    first = finish(worker, job.id)
    assert first.state == "completed" and first.revision == 2 and len(first.export_ids) == 1
    export = repo.get_export(first.export_ids[0])
    assert export.kind == kind and export.revision == 2
    _, output = AssetService(repo).resolve(export.asset_id)
    measured = probe_media(output, required=("video", "audio"))
    assert measured.video.width == 96 and measured.video.height == 160
    assert len(commands) == 1
    repeated = JobService(repo).submit(request.model_copy(update={"idempotency_key": "second"}))
    second = finish(worker, repeated.id)
    assert second.export_ids == first.export_ids and second.artifact_ids == first.artifact_ids
    assert len(commands) == 1 and sha256_file(AssetService(repo).resolve(source.id)[1]) == source.sha256


def test_empty_render_is_failed_and_partial_outputs_keep_all_item_errors(repo, media):
    project_id, revision, source = saved(repo, media)
    request = JobRequest(project_id=project_id, revision=2, kind="export", sequence_id=revision.snapshot.sequences[0].id, idempotency_key="empty")
    job = JobService(repo).submit(request)
    empty = finish(Worker(repo, handler=lambda context: StageOutput()), job.id)
    assert empty.state == "failed" and empty.errors[0].code == "no_valid_outputs"
    error = MediaError("clip_failed", "One clip failed.", stage="render").public()
    queue = JobQueue(repo)
    request = request.model_copy(update={"idempotency_key": "partial", "kind": "clip_extraction", "sequence_id": None})
    partial_job = queue.submit(request, WorkPlan(workflow="clip_extraction", stages=["render"]))
    result = finish(Worker(repo, handler=lambda context: StageOutput(artifact_ids=[source.id], errors=[error],
        data={"clips": [{"asset_id": source.id}], "failures": [{"clip_number": 2, "error": error}]})), partial_job.id)
    assert result.state == "partial" and result.errors[0].code == "clip_failed"
    assert creation_status(queue, result)["failures"][0]["clip_number"] == 2


def change_file_without_changing_size_or_mtime(path):
    original = path.stat()
    with path.open("r+b") as output:
        byte = output.read(1)
        output.seek(0)
        output.write(bytes([byte[0] ^ 255]))
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert path.stat().st_size == original.st_size and path.stat().st_mtime_ns == original.st_mtime_ns


@pytest.mark.parametrize("fault", ["none", "silent", "wrong_streams", "interrupted_validation", "changed_during_validation",
                                  "temporary_changed", "temporary_missing", "final_changed", "final_missing", "cancel"])
def test_automatic_clip_reuses_only_completed_validation_for_unchanged_bytes(repo, media, monkeypatch, fault):
    import clipper
    from app.media import export, probe
    from app.media.render_capture import capture_renders
    from app.worker.workflows import clip_results

    original = AssetService(repo).import_source_path(media / (
        "narrow_silent.mp4" if fault == "silent" else "landscape_audio.mp4"))
    project = repo.create_project(ProjectCreate(name="Clip publication fixture"))
    revision = repo.save(project.id, 1, EditSnapshot(asset_ids=[original.id]))
    queue = JobQueue(repo)
    job = queue.submit(JobRequest(project_id=project.id, revision=revision.revision, kind="clip_extraction",
                                  idempotency_key="publication"),
                       WorkPlan(workflow="clip_extraction", stages=["render"]))
    source = repo.asset_path(original.id)[1]
    directory = repo.store.root / "clips" / job.id
    decodes, count_frames = [], []
    decode, count, extract = probe.run_process, export.run_process, clipper.extract_clip
    validate_export = export.validate_export

    def observe_decode(args, **kwargs):
        if args[-3:] == ["-f", "null", "-"]:
            decodes.append(args)
        return decode(args, **kwargs)

    def observe_count(args, **kwargs):
        if "-count_frames" in args:
            count_frames.append(args)
        return count(args, **kwargs)

    def verify_export(*args):
        validate_export(*args)
        if fault == "interrupted_validation":
            raise MediaError("validation_interrupted", "Fixture interrupted export checks.", stage="validation")
        if fault == "changed_during_validation":
            change_file_without_changing_size_or_mtime(args[0])

    def alter(path):
        if fault.endswith("_changed"):
            change_file_without_changing_size_or_mtime(path)
        else:
            path.unlink()

    def after_validation(*args, **kwargs):
        if fault == "wrong_streams":
            args = (str(media / "narrow_silent.mp4"), *args[1:])
        path = extract(*args, **kwargs)
        if fault.startswith("temporary_"):
            alter(Path(path))
        elif fault == "cancel":
            queue.cancel(job.id)
        return path

    def render(context):
        with capture_renders(clip_validation=True) as records:
            context.render_recipes = records
            item, = clipper.iter_clips(str(source), [{"start_time": 0, "end_time": .6,
                "selection_method": "model_transcript"}], [], str(directory), job.id,
                False, fill_frame=False, arcade_loop=None)
            if fault.startswith("final_"):
                alter(Path(item["output_path"]))
            return clip_results(context, [item])

    monkeypatch.setattr(probe, "run_process", observe_decode)
    monkeypatch.setattr(export, "run_process", observe_count)
    monkeypatch.setattr(export, "validate_export", verify_export)
    monkeypatch.setattr(clipper, "extract_clip", after_validation)
    assert Worker(repo, handler=render).run_once()
    job = repo.get_job(job.id)
    assert len(decodes) == len(count_frames) == 1
    if fault in {"none", "silent"}:
        assert job.state == "completed"
        asset, path = AssetService(repo).resolve(repo.resolve_alias("clip", job.id, 1))
        assert asset.metadata.has_audio == (fault == "none")
        assert asset.metadata.duration_us == 600_000 and sha256_file(path) == asset.sha256
    else:
        assert job.state == ("cancelled" if fault == "cancel" else "failed") and not job.artifact_ids
        with pytest.raises(StoreError) as rejected:
            repo.resolve_alias("clip", job.id, 1)
        assert rejected.value.code == "asset_missing"
        if fault != "cancel":
            failure, = queue.results(job.id)["render"].data["failures"]
            expected = {"temporary_missing": "media_missing", "final_missing": "asset_missing",
                        "interrupted_validation": "validation_interrupted", "wrong_streams": "no_audio"}
            assert failure["error"]["code"] == expected.get(fault, "asset_changed")
        if not fault.startswith("final_"):
            assert not list(directory.glob("*.mp4"))
    assert not list((repo.store.root / "tmp").iterdir())


@pytest.mark.parametrize("reuse", [True, False])
@pytest.mark.parametrize("fault", ["same_size", "missing"])
def test_checkpoint_hash_reuse_notices_a_changed_file(repo, media, monkeypatch, fault, reuse):
    reuse_file_checks(monkeypatch, reuse)
    from app.storage import asset_service

    project_id, revision, source = saved(repo, media)
    queue = JobQueue(repo)
    job = queue.submit(JobRequest(project_id=project_id, revision=revision.revision,
        kind="analysis", idempotency_key="checkpoint-hashes"),
        WorkPlan(workflow="analysis", stages=["one", "two", "three"]))
    worker = Worker(repo, handler=lambda _: StageOutput(artifact_ids=[source.id]))
    assert worker.run_once() and worker.run_once()
    claim = queue.claim(new_id())
    assert claim.job.id == job.id and claim.stage == "three"
    path = repo.asset_path(source.id)[1]
    reads = []

    def observe(file):
        reads.append(file)
        return sha256_file(file)

    monkeypatch.setattr(asset_service, "sha256_file", observe)
    time.sleep(.15)
    monkeypatch.setattr(asset_service, "_process_checks", asset_service.FileChecks())  # As after a restart.
    queue.validate_results(claim)
    assert reads == [path]  # Project revision and both completed stages refer to it.
    if fault == "same_size":
        change_file_without_changing_size_or_mtime(path)
    else:
        path.unlink()
    with pytest.raises(StoreError) as rejected:
        queue.validate_results(claim)
    assert rejected.value.code == ("asset_changed" if fault == "same_size" else "asset_missing")
    assert len(reads) == (2 if fault == "same_size" else 1)


def test_failed_intermediate_stage_cannot_claim_narration_as_a_finished_video(repo, media):
    audio = AssetService(repo).import_source_path(media / "audio_only.wav")
    project = repo.create_project(ProjectCreate(name="Intermediate failure"))
    queue = JobQueue(repo)
    job = queue.submit(JobRequest(project_id=project.id, revision=1, kind="script_video", idempotency_key="failed"),
        WorkPlan(workflow="script_video", stages=["narration", "render"]))
    error = MediaError("alignment_failed", "Narration timing failed.", stage="alignment").public()
    failed = finish(Worker(repo, handler=lambda ctx: StageOutput(artifact_ids=[audio.id], errors=[error])), job.id)
    assert failed.state == "failed" and not failed.artifact_ids
    assert failed.stages[0].artifact_ids == [audio.id] and failed.stages[1].state == "skipped"


def test_api_submission_status_events_and_health_work_while_worker_is_busy(repo, media, monkeypatch):
    import main
    monkeypatch.setattr(main, "settings", get_settings())
    project_id, revision, source = saved(repo, media)
    entered, release = threading.Event(), threading.Event()
    def slow(context):
        entered.set()
        assert release.wait(4)
        return StageOutput(artifact_ids=[source.id])
    with TestClient(main.app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        body = {"revision": 2, "sequence_id": revision.snapshot.sequences[0].id, "idempotency_key": "http-lost-response"}
        accepted = client.post(f"/api/v1/projects/{project_id}/exports", json=body)
        assert accepted.status_code == 202 and accepted.json()["state"] == "queued"
        job_id = accepted.json()["id"]
        assert client.post(f"/api/v1/projects/{project_id}/exports", json=body).json()["id"] == job_id
        worker = Worker(repo, handler=slow)
        task = pool.submit(worker.run_once)
        try:
            assert entered.wait(2)
            started = time.monotonic()
            assert client.get("/health").status_code == 200
            assert client.get(f"/api/v1/jobs/{job_id}").json()["state"] == "running"
            assert time.monotonic() - started < 1
            capabilities = client.get("/api/v1/capabilities").json()
            assert capabilities["durable_jobs"] and capabilities["worker_running"] and capabilities["max_active_stages"] == 1
            events = client.get(f"/api/v1/jobs/{job_id}/events").json()
            assert [e["kind"] for e in events] == ["queued", "claimed"]
            assert client.get(f"/api/v1/jobs/{job_id}/events?after={events[0]['id']}").json() == events[1:]
        finally:
            release.set()
        assert task.result(timeout=3)
    with TestClient(main.app) as client:
        assert client.get(f"/api/v1/jobs/{job_id}").json()["stages"][0]["state"] == "completed"
        assert client.get(f"/api/v1/jobs/{job_id}/cancel").status_code == 405
        cancelled = client.post(f"/api/v1/jobs/{job_id}/cancel")
        assert cancelled.status_code == 200 and cancelled.json()["state"] == "cancelled"
        assert cancelled.json()["stages"][0]["state"] == "completed"
        assert client.post(f"/api/v1/jobs/{job_id}/retry").status_code == 422


def test_worker_settings_reject_nonpositive_values_and_short_leases():
    for values in ({"CLIPR_WORKER_POLL_MS": "0"}, {"CLIPR_WORKER_LEASE_SECONDS": "10"}, {"CLIPR_WORKER_RECOVERY_LIMIT": "-1"}):
        with pytest.raises(ValueError):
            load_settings({"CLIPR_ENV_FILE": "", **values})


@pytest.mark.parametrize("kind", ["preview", "export"])
def test_output_window_render_rebuilds_without_reopening_history(repo, media, kind):
    from app.storage.retention_service import RetentionService

    project, revision, source = saved(repo, media)
    clock = Clock()
    settings = replace(get_settings(), clip_output_retention_mode="enforce")
    access = RetentionService(repo, settings, clock)
    worker = Worker(repo, settings=settings)
    worker.queue.clock = clock

    def render(key, config=settings):
        service = JobService(repo, settings=config)
        service.queue.clock = clock
        job = service.submit(JobRequest(project_id=project, revision=2, kind=kind,
            sequence_id=revision.snapshot.sequences[0].id, idempotency_key=key))
        done = finish(worker, job.id)
        assert done.state == "completed", done.errors
        return repo.get_export(done.export_ids[0])

    legacy = render("legacy", get_settings())
    first = render("first")
    clock.advance(1200)
    fresh = render("fresh")
    assert len({legacy.id, first.id, fresh.id}) == len({legacy.asset_id, first.asset_id, fresh.asset_id}) == 3
    assert legacy.input_hash == first.input_hash == fresh.input_hash
    with pytest.raises(StoreError, match="expired"):
        access.acquire_download(first.asset_id, export_id=first.id)
    for aid in (source.id, legacy.asset_id, fresh.asset_id):
        access.release_download(access.acquire_download(aid))
    assert repo.find_cached_export(project, first.input_hash, kind=kind) == legacy
    access.sweep()
    assert repo.get_asset(first.asset_id).availability == "expired"
    assert repo.get_export(first.id) == first
    for aid in (source.id, legacy.asset_id, fresh.asset_id):
        assert repo.asset_path(aid)[1].exists()


@pytest.mark.parametrize("kind", ["preview", "export"])
@pytest.mark.parametrize("mode", ["off", "enforce"])
def test_crash_after_export_registration_recovers_from_cache_without_another_encode(repo, media, monkeypatch, kind, mode):
    monkeypatch.setenv("CLIPR_CLIP_OUTPUT_RETENTION_MODE", mode)
    get_settings.cache_clear()
    import app.media.render as renderer
    project_id, revision, _ = saved(repo, media)
    job = JobService(repo).submit(JobRequest(project_id=project_id, revision=2, kind=kind,
        sequence_id=revision.snapshot.sequences[0].id, idempotency_key="publication-crash"))
    clock = Clock()
    worker = Worker(repo)
    worker.queue.clock = clock
    worker.run_once()
    commands, original = [], renderer.run_process
    def observe(args, **options):
        if "libx264" in args:
            commands.append(args)
        return original(args, **options)
    monkeypatch.setattr(renderer, "run_process", observe)
    def crash(*args):
        raise KeyboardInterrupt("Simulated process exit before stage commit")
    monkeypatch.setattr(worker.queue, "complete", crash)
    with pytest.raises(KeyboardInterrupt):
        worker.run_once()
    published = repo.list_exports(project_id)
    assert len(published) == 1 and repo.get_job(job.id).state == "running"
    clock.advance(31)
    restarted = Worker(repo)
    restarted.queue.clock = clock
    completed = finish(restarted, job.id)
    assert completed.state == "completed" and completed.export_ids == [published[0].id]
    assert len(commands) == 1 and len(repo.list_exports(project_id)) == 1


@pytest.mark.parametrize("kind", ["preview", "export"])
def test_expired_render_cannot_register_an_export_or_leave_a_new_downloadable_file(repo, media, monkeypatch, kind):
    import app.storage.preview_service as previews
    project_id, revision, source = saved(repo, media)
    job = JobService(repo).submit(JobRequest(project_id=project_id, revision=2, kind=kind,
        sequence_id=revision.snapshot.sequences[0].id, idempotency_key="expired-publication"))
    clock = Clock()
    worker = Worker(repo)
    worker.queue.clock = clock
    worker.run_once()
    original = previews.render_preview
    def expire(*args, **options):
        result = original(*args, **options)
        clock.advance(31)
        return result
    monkeypatch.setattr(previews, "render_preview", expire)
    assert worker.run_once()
    assert repo.list_exports(project_id) == [] and not list(repo.store.root.joinpath("clips").glob("*.mp4"))
    assert repo.get_job(job.id).state == "running"
    assert worker.queue.reconcile() == 1
    assert repo.get_job(job.id).state == "queued"
    assert sha256_file(AssetService(repo).resolve(source.id)[1]) == source.sha256


def test_simulated_disk_full_during_registration_rolls_back_only_the_new_output(repo, media, monkeypatch):
    import errno
    project_id, revision, source = saved(repo, media)
    job = JobService(repo).submit(JobRequest(project_id=project_id, revision=2, kind="export",
        sequence_id=revision.snapshot.sequences[0].id, idempotency_key="disk-full"))
    def disk_full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "private-storage-diagnostic")
    monkeypatch.setattr(repo, "record_export", disk_full)
    failed = finish(Worker(repo), job.id)
    assert failed.state == "failed" and not failed.artifact_ids and not failed.export_ids
    assert "private-storage-diagnostic" not in failed.model_dump_json()
    assert repo.list_exports(project_id) == [] and not list(repo.store.root.joinpath("clips").glob("*.mp4"))
    assert sha256_file(AssetService(repo).resolve(source.id)[1]) == source.sha256


def test_audio_only_result_cannot_be_accepted_as_a_final_video(repo, media):
    audio = AssetService(repo).import_source_path(media / "audio_only.wav")
    project = repo.create_project(ProjectCreate(name="Invalid final video"))
    queue = JobQueue(repo)
    job = queue.submit(JobRequest(project_id=project.id, revision=1, kind="script_video", idempotency_key="audio-only"),
        WorkPlan(workflow="script_video", stages=["render"]))
    failed = finish(Worker(repo, handler=lambda context: StageOutput(artifact_ids=[audio.id])), job.id)
    assert failed.state == "failed" and failed.errors[0].code == "invalid_job_output" and not failed.artifact_ids


def test_analysis_without_audio_reports_the_persisted_outcome_and_clips_fail_explicitly(repo, media, monkeypatch):
    source = AssetService(repo).import_source_path(media / "narrow_silent.mp4")
    project = repo.create_project(ProjectCreate(name="No-audio analysis"))
    revision = repo.save(project.id, 1, EditSnapshot(asset_ids=[source.id]))
    analysis = JobService(repo).submit(JobRequest(project_id=project.id, revision=revision.revision,
        kind="analysis", idempotency_key="no-audio"))
    complete = finish(Worker(repo), analysis.id)
    assert complete.state == "completed" and len(complete.transcription_ids) == 1
    assert repo.get_speech_analysis(complete.transcription_ids[0]).outcome == "no_audio"
    monkeypatch.setattr(AssetService, "import_youtube", lambda self, url: source)
    clips = JobService(repo).submit_creation("clip_extraction", {"url": "https://www.youtube.com/watch?v=AbCdEfGhI_1"})
    failed = finish(Worker(repo), clips.id)
    assert failed.state == "failed" and failed.errors[0].code == "no_audio" and failed.artifact_ids == []
    assert failed.stages[-1].state == "skipped"


def test_export_from_another_sequence_cannot_finish_the_requested_job(repo, media):
    from app.domain.preview import PreviewRequest
    from app.storage.preview_service import PreviewService
    project_id, revision, source = saved(repo, media)
    first = revision.snapshot.sequences[0]
    second = first.model_copy(deep=True)
    second.id, second.items[0].id, second.audio[0].id = new_id(), new_id(), new_id()
    snapshot = revision.snapshot.model_copy(update={"sequences": [first, second]})
    revision = repo.save(project_id, 2, snapshot)
    unrelated = PreviewService(repo).create_export(project_id, PreviewRequest(revision=3, sequence_id=second.id))
    job = JobService(repo).submit(JobRequest(project_id=project_id, revision=3, kind="export", sequence_id=first.id, idempotency_key="wrong-sequence"))
    def handler(context):
        return StageOutput() if context.claim.stage == "prepare" else StageOutput(artifact_ids=[unrelated.asset_id], export_ids=[unrelated.id])
    failed = finish(Worker(repo, handler=handler), job.id)
    assert failed.state == "failed" and failed.errors[0].code == "invalid_job_export" and failed.artifact_ids == []
    assert AssetService(repo).resolve(unrelated.asset_id)[1].is_file()
    assert sha256_file(AssetService(repo).resolve(source.id)[1]) == source.sha256
