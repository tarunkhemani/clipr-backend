"""Expiry protects media history, live work and transfers across crashes/processes."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
import io
import os
from pathlib import Path
import threading
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
import pytest
import sqlalchemy as sa

from app.api.artifacts import LeasedFileResponse
from app.api.v1 import artifact_response, install_errors, router
from app.core.settings import get_settings, initialize_storage, load_settings
from app.domain.base import new_id, utc_now
from app.domain.retry import JobRetryRequest
from app.storage.admission_service import AdmissionService
from app.domain.cache import SceneAsset
from app.domain.hashing import digest
from app.domain.records import Asset, Export, JobRequest, MediaMetadata, ProjectCreate, Provenance, Usage
from app.domain.timeline import ClipReviewDecision, EditSnapshot, Interval, Sequence, SequenceItem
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


def output_window(repo, job_id):
    with repo.engine.connect() as connection:
        return connection.execute(sa.select(t.clip_output_windows).where(
            t.clip_output_windows.c.job_id == job_id)).mappings().one_or_none()


def test_output_window_deployment_only(tmp_path):
    key = "CLIPR_CLIP_OUTPUT_RETENTION_MODE"
    config = tmp_path / "local.env"
    config.write_text(f"{key}=enforce")
    assert load_settings({"CLIPR_ENV_FILE": str(config)}).clip_output_retention_mode == "off"
    assert load_settings({key: "dry-run"}).clip_output_retention_mode == "dry-run"
    with pytest.raises(ValueError, match=key):
        load_settings({key: "invalid"})


def video_output(repo, clock, *, retain=False):
    # Queue/storage fixture only, with no decoder or external provider.
    path = repo.store.root / "clips" / f"{new_id()}.mp4"
    path.write_bytes(b"clip-output")
    asset = Asset(id=new_id(), sha256=sha256_file(path), size_bytes=path.stat().st_size,
        media_type="video/mp4", metadata=MediaMetadata(kind="video", duration_us=1000000, width=32, height=24),
        provenance=Provenance(origin="derived"), retain_original=retain, created_at=clock(), validated_at=clock(),
        validator_version=VALIDATOR_VERSION)
    repo.register_asset(asset, path)
    return asset, path


@pytest.mark.parametrize("kind", ["download", "part", "twitch", "kick", "upload", "legacy", "shared", "no_candidates", "failed"])
def test_url_retention_owns_only_new_provider_downloads(repo, clock, kind):
    settings = replace(get_settings(), clip_output_retention_mode="enforce", expire_youtube_sources=True)
    queue = JobQueue(repo, settings=settings, clock=clock)
    service = RetentionService(repo, settings, clock)
    url = "https://www.youtube.com/watch?v=AbCdEfGhI_1" + ("#t=7200-14400" if kind == "part" else "")
    if kind == "twitch":
        url = "https://www.twitch.tv/videos/2960555530#t=7200-14400"
    if kind == "kick":
        url = "https://kick.com/xqc/videos/01a2c408-c5d8-7399-a5ae-94aa744f8f2f#t=7200-14400"

    def submit(key, **parameters):
        project = repo.create_project(ProjectCreate(name=key))
        request = JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key=key)
        return queue.submit(request, WorkPlan(workflow=request.kind, stages=["import", "render"],
                                              parameters={"url": url, **parameters}))

    job = submit("first")
    claim = queue.claim(new_id())
    with operation(repo, "import", settings=settings, job_id=job.id, owner_id=claim.attempt_id, clock=clock) as context:
        intermediate = repo.store.output(repo.store.root / "downloads" / f"{new_id()}.mp4")
        intermediate.write_bytes(b"intermediate")
        context.check(force=True)
    aid = new_id()
    path = repo.store.root / "uploads" / f"{aid}.mp4"
    path.write_bytes(b"saved source")
    provenance = (Provenance(origin="upload", source_identity=url) if kind == "upload" else
                  Provenance(origin="provider", provider=kind if kind in {"twitch", "kick"} else "youtube", source_identity=url))
    source = Asset(id=aid, sha256=sha256_file(path), size_bytes=path.stat().st_size, media_type="video/mp4",
        metadata=MediaMetadata(kind="video", duration_us=1000000, width=32, height=24), provenance=provenance,
        created_at=clock() - timedelta(seconds=int(kind == "legacy")), validated_at=clock(), validator_version=VALIDATOR_VERSION)
    repo.register_asset(source, path)
    imported = StageOutput(artifact_ids=[aid], data={"source_asset_id": aid})
    queue.complete(claim, imported)
    if kind == "failed":
        queue.fail(queue.claim(new_id()), MediaError("invalid_model_output", "Invalid review", retryable=False))
    elif kind == "no_candidates":
        queue.complete(queue.claim(new_id()), StageOutput(no_candidates=True))
    else:
        output, _ = video_output(repo, clock)
        queue.complete(queue.claim(new_id()), StageOutput(artifact_ids=[output.id]))
    assert output_window(repo, job.id)["policy_version"] == 2
    service.sweep()
    clock.advance(1199)
    service.sweep()
    assert intermediate.exists()
    if kind == "shared":
        submit("reuse", source_asset_id=aid)
        queue.complete(queue.claim(new_id()), imported)
        second, _ = video_output(repo, clock)
        queue.complete(queue.claim(new_id()), StageOutput(artifact_ids=[second.id]))
    lease = service.acquire_download(aid)
    clock.advance(1)
    service.sweep()
    assert path.exists()
    assert not intermediate.exists()
    service.release_download(lease)
    if kind in {"upload", "legacy", "shared"}:
        service.sweep()
        assert path.exists()
        if kind != "shared":
            return
        clock.advance(1199)
    with pytest.raises(StoreError) as error:
        service.acquire_download(aid)
    assert error.value.status == 410
    service.sweep()
    assert not path.exists() and repo.get_asset(aid).availability == "expired"


@pytest.mark.parametrize("code, minutes", [("provider_usage_limit", 360), ("provider_authentication", 360),
                                           ("invalid_model_output", 20)])
def test_a_download_waits_for_the_owner_and_a_retry_gets_its_full_time(repo, clock, code, minutes):
    settings = replace(get_settings(), clip_output_retention_mode="enforce", expire_youtube_sources=True, chatgpt_wait_hours=0)
    queue, service = JobQueue(repo, settings=settings, clock=clock), RetentionService(repo, settings, clock)
    url = "https://www.youtube.com/watch?v=AbCdEfGhI_1"
    project = repo.create_project(ProjectCreate(name="Limit"))
    job = queue.submit(JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key="limit"),
                       WorkPlan(workflow="clip_extraction", stages=["import", "render"], parameters={"url": url}))
    claim = queue.claim(new_id())
    aid = new_id()
    path = repo.store.root / "uploads" / f"{aid}.mp4"
    path.write_bytes(b"saved source")
    repo.register_asset(Asset(id=aid, sha256=sha256_file(path), size_bytes=path.stat().st_size, media_type="video/mp4",
        metadata=MediaMetadata(kind="video", duration_us=1000000, width=32, height=24),
        provenance=Provenance(origin="provider", provider="youtube", source_identity=url), created_at=clock(),
        validated_at=clock(), validator_version=VALIDATOR_VERSION), path)
    queue.complete(claim, StageOutput(artifact_ids=[aid], data={"source_asset_id": aid}))
    claim = queue.claim(new_id())
    assert queue.fail(claim, MediaError(code, "Stopped", retryable=True)).state in {"failed", "queued"}
    while repo.get_job(job.id).state != "failed":
        clock.advance(120)
        claim = queue.claim(new_id())
        queue.fail(claim, MediaError(code, "Stopped", retryable=True))
    window = output_window(repo, job.id)
    assert window["expires_us"] - window["completed_us"] == minutes * 60 * 1_000_000
    clock.advance(minutes * 60 - 1)
    service.sweep()
    assert path.exists()
    queue.retry(job.id, JobRetryRequest(expected_attempt_id=claim.attempt_id))
    assert output_window(repo, job.id)["expires_us"] is None
    clock.advance(60)
    output, clip = video_output(repo, clock)
    queue.complete(queue.claim(new_id()), StageOutput(artifact_ids=[output.id]))
    clock.advance(1199)
    service.sweep()
    assert clip.exists() and path.exists()
    clock.advance(1)
    service.sweep()
    service.sweep()
    assert not clip.exists() and not path.exists()


def test_expired_partial_checkpoint_requires_new_submission(repo, clock):
    queue = JobQueue(repo, settings=replace(get_settings(), clip_output_retention_mode="enforce"), clock=clock)
    project = repo.create_project(ProjectCreate(name="Partial"))
    request = JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key="partial")
    job = queue.submit(request, WorkPlan(workflow=request.kind, stages=["render"]))
    claim = queue.claim(new_id())
    asset, path = video_output(repo, clock)
    error = MediaError("clip_failed", "Retry render", stage="render", retryable=True)
    queue.complete(claim, StageOutput(artifact_ids=[asset.id], errors=[error.public()]))
    clock.advance(1200)
    with pytest.raises(StoreError, match="expired") as caught:
        queue.retry(job.id, JobRetryRequest(expected_attempt_id=claim.attempt_id))
    assert caught.value.status == 410
    assert repo.get_job(job.id).state == "partial" and path.exists()


@pytest.mark.parametrize("protection", ["none", "history", "revision", "alias", "retain"])
def test_output_window_sweep_respects_other_consumers(repo, clock, protection):
    settings = replace(get_settings(), clip_output_retention_mode="enforce")
    service = RetentionService(repo, settings, clock)
    project = repo.create_project(ProjectCreate(name="Shared"))
    asset, path = video_output(repo, clock, retain=protection == "retain")

    def publish(key, config):
        queue = JobQueue(repo, settings=config, clock=clock)
        request = JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key=key)
        job = queue.submit(request, WorkPlan(workflow=request.kind, stages=["render"]))
        queue.complete(queue.claim(new_id()), StageOutput(artifact_ids=[asset.id]))
        return job.id

    first = publish("first", settings)
    clock.advance(60)
    second = publish("second", settings)
    if protection == "history":
        publish("legacy", get_settings())
    if protection == "revision":
        repo.save(project.id, 1, EditSnapshot(asset_ids=[asset.id]))
    with repo.engine.begin() as connection:
        connection.execute(t.aliases.insert().values(kind="clip", item=1, asset_id=asset.id,
            legacy_id=new_id() if protection == "alias" else first))
    clock.advance(1140)
    service.sweep()
    assert path.exists()
    clock.advance(59)
    lease = service.acquire_download(asset.id, job_id=second)
    clock.advance(1)
    service.sweep()
    assert path.exists()
    service.release_download(lease)
    RetentionService(repo, get_settings(), clock).sweep()
    assert path.exists()
    service.sweep()
    assert path.exists() == (protection != "none")
    assert repo.get_job(first).artifact_ids == [asset.id]
    if protection != "alias":
        assert repo.resolve_alias("clip", first, 1) == asset.id


@pytest.mark.parametrize("input_media", [False, True])
def test_output_window_review_identity_is_not_a_media_input(repo, clock, input_media):
    settings = replace(get_settings(), clip_output_retention_mode="enforce", retention_interval_seconds=300)
    service = RetentionService(repo, settings, clock)
    assert service.status().interval_seconds == 60
    queue = JobQueue(repo, settings=settings, clock=clock)
    project = repo.create_project(ProjectCreate(name="Review"))
    request = JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key="review")
    job = queue.submit(request, WorkPlan(workflow=request.kind, stages=["render"]))
    asset, path = video_output(repo, clock)
    source, _ = video_output(repo, clock, retain=True)
    queue.complete(queue.claim(new_id()), StageOutput(artifact_ids=[asset.id]))
    span = Interval(start_us=0, end_us=1000000)
    review = ClipReviewDecision(job_id=job.id, output_asset_id=asset.id, source_asset_id=source.id,
        analysis_id=new_id(), cut_id=new_id(), choice="kept", source=span)
    sequence = Sequence(id=new_id(), duration_us=1000000, items=[
        SequenceItem(id=new_id(), asset_id=asset.id, source=span, timeline=span, framing="fit")])
    saved = EditSnapshot(asset_ids=[asset.id, source.id], clip_reviews=[review], sequences=[sequence] if input_media else [])
    repo.save(project.id, 1, saved)
    clock.advance(1200)
    service.sweep()
    assert path.exists() == input_media
    assert repo.save(project.id, 2, saved).snapshot == saved
    if not input_media:
        with pytest.raises(StoreError, match="expired"):
            repo.save(project.id, 3, saved.model_copy(update={"sequences": [sequence]}))


def test_shared_output_window_access(api, repo, clock, monkeypatch):
    settings = replace(get_settings(), clip_output_retention_mode="enforce")
    queue = JobQueue(repo, settings=settings, clock=clock)
    service = RetentionService(repo, settings=settings, clock=clock)
    monkeypatch.setattr("app.api.v1.RetentionService", lambda repo: service)
    asset, path = video_output(repo, clock)
    original, _ = image_asset(repo, origin="upload")
    project = repo.create_project(ProjectCreate(name="Shared"))
    def finish(key):
        request = JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key=key)
        job = queue.submit(request, WorkPlan(workflow=request.kind, stages=["render"]))
        queue.complete(queue.claim(new_id()), StageOutput(artifact_ids=[asset.id]))
        return job.id

    first = finish("first")
    clock.advance(60)
    second = finish("second")
    with repo.engine.begin() as connection:
        connection.execute(t.aliases.insert().values(kind="clip", legacy_id="shared", item=1, asset_id=asset.id))
    url = f"/api/v1/assets/{asset.id}/content"
    clock.advance(1139)
    with TestClient(api) as client:
        def read(job):
            return client.get(url, params={"inline": True, "job_id": job}, headers={"Range": "bytes=0-3"})
        assert read(first).status_code == read(second).status_code == 206
        assert read(new_id()).status_code == 404
        lease = service.acquire_download(asset.id, job_id=first)
        clock.advance(1)
        service.renew_download(lease)
        assert read(first).status_code == 410
        assert client.get(url).status_code == 410
        assert client.get("/download/clip/shared/1").status_code == 410
        assert read(second).content == path.read_bytes()[:4]
        assert service.status().active_downloads == 1
        service.release_download(lease)
        clock.advance(59)
        assert read(second).status_code == 206
        clock.advance(1)
        assert read(second).status_code == 410
        assert client.get(f"/api/v1/assets/{original.id}/content").status_code == 200
        assert service.status().active_downloads == 0 and path.exists()


@pytest.mark.parametrize("kind", ["preview", "export"])
def test_output_window_export_access(api, repo, clock, monkeypatch, kind):
    settings = replace(get_settings(), clip_output_retention_mode="enforce")
    queue = JobQueue(repo, settings=settings, clock=clock)
    service = RetentionService(repo, settings=settings, clock=clock)
    monkeypatch.setattr("app.api.v1.RetentionService", lambda repo: service)
    asset, _ = video_output(repo, clock)
    project = repo.create_project(ProjectCreate(name="Export"))
    source, _ = video_output(repo, clock)
    span = Interval(start_us=0, end_us=1000000)
    sequence = Sequence(id=new_id(), duration_us=1000000, items=[
        SequenceItem(id=new_id(), asset_id=source.id, source=span, timeline=span, framing="fit")])
    repo.save(project.id, 1, EditSnapshot(asset_ids=[source.id], sequences=[sequence]))
    request = JobRequest(project_id=project.id, revision=2, sequence_id=sequence.id, kind=kind, idempotency_key=kind)
    queue.submit(request, WorkPlan(workflow=kind, stages=["render"]))
    # Stand-in bytes exercise routing and ownership without encoding media.
    captions = {fmt: image_asset(repo)[0].id for fmt in ("ass", "srt")} if kind == "export" else {}
    export = Export(id=new_id(), project_id=project.id, revision=2, sequence_id=request.sequence_id,
        asset_id=asset.id, kind=kind, renderer_version="test", preset_version="test", input_hash="a"*64,
        created_at=clock(), caption_sidecars=captions or None)
    with repo.engine.begin() as connection:
        connection.execute(t.exports.insert().values(id=export.id, project_id=project.id, revision=2,
            asset_id=asset.id, record=export.model_dump(mode="json")))
    queue.complete(queue.claim(new_id()), StageOutput(artifact_ids=[asset.id], export_ids=[export.id]))
    base = f"/api/v1/exports/{export.id}"
    urls = [base + "/content?inline=true", *(base + "/captions/" + fmt for fmt in captions),
            *(f"/api/v1/assets/{aid}/content" for aid in captions.values())]
    with TestClient(api) as client:
        clock.advance(1199)
        for url in urls:
            assert client.get(url).status_code == 200
        clock.advance(1)
        for url in urls:
            assert client.get(url).status_code == 410


@pytest.mark.parametrize("mode", ["off", "dry-run", "enforce"])
@pytest.mark.parametrize("partial", [False, True])
def test_output_window_submission_retry_and_restart(repo, clock, mode, partial, monkeypatch):
    project = repo.create_project(ProjectCreate(name="Window"))
    request = JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key="window")
    plan = WorkPlan(workflow=request.kind, stages=["render"])
    settings = replace(get_settings(), clip_output_retention_mode=mode)
    job = JobQueue(repo, settings=settings, clock=clock).submit(request, plan)
    clock.advance(25)
    repo.database.close()
    repo.database.upgrade()
    worker = JobQueue(repo, settings=replace(settings, clip_output_retention_mode=(
        "enforce" if mode == "off" else "off")), clock=clock)
    assert worker.submit(request, plan).id == job.id
    window = output_window(repo, job.id)
    if mode == "off":
        assert window is None
    else:
        assert window["mode"] == mode and window["policy_version"] == 1
        assert window["window_seconds"] == 1200
        assert window["completed_us"] is window["expires_us"] is None
    asset, path = video_output(repo, clock)
    claim = worker.claim(new_id())
    clock.advance(1)
    error = MediaError("clip_failed", "Retry render", stage="render", retryable=True)
    output = StageOutput(artifact_ids=[asset.id], errors=[error.public()] if partial else [])
    if mode == "enforce":
        def interrupt(connection, job_id, state):
            assert connection.scalar(sa.select(t.clip_output_windows.c.completed_us)) == time_us(clock())
            raise RuntimeError("interrupted terminal transaction")

        with monkeypatch.context() as patch:
            patch.setattr(worker, "_clear_lease", interrupt)
            with pytest.raises(RuntimeError, match="interrupted terminal transaction"):
                worker.complete(claim, output)
        assert repo.get_job(job.id).state == "running"
        assert output_window(repo, job.id) == window
        clock.advance(1)
    result = worker.complete(claim, output)
    assert result.state == ("partial" if partial else "completed")
    saved = output_window(repo, job.id)
    if mode == "off":
        assert saved is None
    else:
        assert saved["completed_us"] == time_us(clock())
        assert saved["expires_us"] == time_us(clock()) + 1_200_000_000
    if partial:
        clock.advance(15)
        worker.retry(job.id, JobRetryRequest(expected_attempt_id=claim.attempt_id))
        result = worker.complete(worker.claim(new_id()), StageOutput(artifact_ids=[asset.id]))
        assert result.state == "completed"
    repo.database.close()
    repo.database.upgrade()
    assert output_window(repo, job.id) == saved
    clock.advance(1200)
    for current in ("off", "dry-run", "enforce"):
        service = RetentionService(repo, settings=replace(settings, clip_output_retention_mode=current), clock=clock)
        if mode == current == "enforce":
            with pytest.raises(StoreError, match="expired"):
                service.acquire_download(asset.id, job_id=job.id)
        else:
            service.release_download(service.acquire_download(asset.id, job_id=job.id))


@pytest.mark.parametrize("outcome", ["failed", "cancelled", "no_candidates", "analysis", "story"])
def test_output_window_exclusions(repo, clock, outcome):
    project = repo.create_project(ProjectCreate(name="Scope", kind="story" if outcome == "story" else "clips"))
    worker = JobQueue(repo, settings=replace(get_settings(), clip_output_retention_mode="enforce"), clock=clock)
    kind = "analysis" if outcome == "analysis" else "clip_extraction"
    job = worker.submit(JobRequest(project_id=project.id, revision=1, kind=kind, idempotency_key="scope"),
                        WorkPlan(workflow=kind, stages=["render"]))
    if outcome in {"analysis", "story"}:
        assert output_window(repo, job.id) is None
        return
    if outcome == "cancelled":
        worker.cancel(job.id)
    elif outcome == "failed":
        worker.fail(worker.claim(new_id()), MediaError("invalid_input", "Invalid input", retryable=False))
    else:
        worker.complete(worker.claim(new_id()), StageOutput(no_candidates=True))
    assert repo.get_job(job.id).state == ("completed" if outcome == "no_candidates" else outcome)
    window = output_window(repo, job.id)
    assert window["completed_us"] is window["expires_us"] is None


@pytest.mark.parametrize("mode", ["off", "dry-run", "enforce"])
@pytest.mark.parametrize("workflow,kind,baseline", [
    ("clip_extraction", "clips", 768), ("preview", "clips", 256), ("export", "clips", 256),
    ("export", "story", 256), ("analysis", "clips", 256),
])
def test_headroom_scope(repo, clock, mode, workflow, kind, baseline):
    settings = replace(get_settings(), clip_output_retention_mode=mode, local_job_reserve_bytes=256, reserve_by_work=False,
                       youtube_max_bytes=512, job_max_bytes=1024)
    queue = JobQueue(repo, settings=settings, clock=clock)
    project = repo.create_project(ProjectCreate(name="Scope", kind=kind))
    sequence_id = None
    if workflow in {"preview", "export"}:
        source, _ = video_output(repo, clock)
        span = Interval(start_us=0, end_us=1000000)
        sequence_id = new_id()
        sequence = Sequence(id=sequence_id, duration_us=1000000, items=[
            SequenceItem(id=new_id(), asset_id=source.id, source=span, timeline=span, framing="fit")])
        repo.save(project.id, 1, EditSnapshot(asset_ids=[source.id], sequences=[sequence]))
    request = JobRequest(project_id=project.id, revision=2 if sequence_id else 1,
                         sequence_id=sequence_id, kind=workflow, idempotency_key="scope")
    job = queue.submit(request, WorkPlan(workflow=workflow, stages=["render"]))
    enforced = mode == "enforce" and kind == "clips" and workflow != "analysis"
    assert queue.usage(job.id).admission.estimate.storage_bytes == (1024 if enforced else baseline)


@pytest.mark.parametrize("limit,code", [("disk", "job_disk_capacity"), ("quota", "job_storage_limit")])
def test_headroom_after_output_reclamation(repo, clock, monkeypatch, limit, code):
    settings = replace(get_settings(), clip_output_retention_mode="enforce", local_job_reserve_bytes=256, reserve_by_work=False,
                       youtube_max_bytes=512, job_max_bytes=1024, import_disk_reserve_bytes=100,
                       local_max_storage_bytes=1024 if limit == "quota" else 0)
    queue = JobQueue(repo, settings=settings, clock=clock)
    service = RetentionService(repo, settings, clock)
    measured = ResourceService(repo, settings)
    if limit == "disk":
        # Simulate a volume that can fit exactly one job above the free-space floor.
        monkeypatch.setattr("app.storage.admission_service.shutil.disk_usage",
                            lambda _: SimpleNamespace(free=1124 - measured.stored_media_bytes()))
    project = repo.create_project(ProjectCreate(name="Space", kind="clips"))

    def submit(key):
        request = JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key=key)
        return queue.submit(request, WorkPlan(workflow=request.kind, stages=["render"]))

    submit("old")
    claim = queue.claim(new_id())
    asset, path = video_output(repo, clock)
    queue.complete(claim, StageOutput(artifact_ids=[asset.id]))
    clock.advance(1200)
    assert measured.stored_media_bytes() == asset.size_bytes
    with pytest.raises(StoreError) as caught:
        submit("next")
    assert caught.value.code == code and caught.value.status == 429 and caught.value.retryable
    assert path.is_file() and queue.find_submission("local", project.id, "next") is None
    assert service.sweep().expired_objects == 1 and not path.exists()
    assert measured.stored_media_bytes() == 0
    accepted = submit("next")
    assert queue.usage(accepted.id).admission.estimate.storage_bytes == 1024
    assert submit("next").id == accepted.id


@pytest.mark.parametrize("first", ["job", "direct"])
def test_headroom_shared_by_direct_and_queued_work(repo, clock, monkeypatch, first):
    settings = replace(get_settings(), clip_output_retention_mode="enforce", local_job_reserve_bytes=256, reserve_by_work=False,
                       youtube_max_bytes=512, job_max_bytes=1024, import_disk_reserve_bytes=100)
    disk = SimpleNamespace(free=2147)
    monkeypatch.setattr("app.storage.admission_service.shutil.disk_usage", lambda _: disk)
    queue = JobQueue(repo, settings=settings, clock=clock)
    project = repo.create_project(ProjectCreate(name="Concurrent", kind="clips"))
    request = JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key="pending")
    plan = WorkPlan(workflow=request.kind, stages=["import"])
    if first == "job":
        pending = queue.submit(request, plan)
    with operation(repo, "youtube_import", settings=settings, clock=clock) as context:
        if first == "job":
            with pytest.raises(StoreError) as caught, context.capacity("import"):
                pytest.fail("Import started despite outstanding reservation")
            assert caught.value.code == "job_disk_capacity"
            queue.cancel(pending.id)
        with context.capacity("import"), context.capacity("render"):
            # One execution holding both slots consumes only one reservation.
            with pytest.raises(StoreError) as caught:
                queue.submit(request.model_copy(update={"idempotency_key": "next"}), plan)
            assert caught.value.code == "job_disk_capacity"
            disk.free += 1
            accepted = queue.submit(request.model_copy(update={"idempotency_key": "next"}), plan)
            assert accepted.state == "queued"
    disk.free = 1124
    claim = queue.claim(new_id())
    # The queued job already owns its reservation when it takes its import slot.
    with operation(repo, plan.workflow, settings=settings, clock=clock, job_id=claim.job.id) as context:
        with context.capacity("import"):
            assert context.service.status().active_imports == 1


def test_quota_recovers_only_after_confirmed_expiry(repo, clock):
    settings = replace(get_settings(), local_max_storage_bytes=1024, local_job_reserve_bytes=1024)
    admission = AdmissionService(repo, settings)
    estimate = admission.estimate("clip_extraction", local_only=True)
    asset, path = image_asset(repo)
    retention = RetentionService(repo, clock=clock)
    entry = due(retention, clock, path)
    assert retention.prepare(entry["id"], new_id())
    # Simulate a crash after unlink but before the journal confirms expiry.
    path.unlink()
    assert ResourceService(repo, settings).stored_media_bytes() == 0
    with repo.engine.connect() as connection, pytest.raises(StoreError) as caught:
        admission.check(connection, estimate, clock())
    assert caught.value.code == "job_storage_limit"
    clock.advance(settings.worker_lease_seconds + 1)
    assert retention.sweep().expired_objects == 1
    assert retention.asset_lifecycle(asset.id).availability == "expired" and not path.exists()
    with repo.engine.connect() as connection:
        admission.check(connection, estimate, clock())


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


def test_busy_sweep_records_expiry_without_repeated_writer_claims(repo, clock, monkeypatch):
    paths = [terminal_files(repo, clock, directory=False)[1] for _ in range(3)]
    service = RetentionService(repo, clock=clock)
    service.sweep()
    clock.advance(10)
    with operation(repo, "live-operation", settings=get_settings(), clock=clock):
        with monkeypatch.context() as patch:
            patch.setattr(service, "prepare", lambda *_: pytest.fail("took writer during active work"))
            assert service.sweep().scheduled_objects == 3
            assert all(path.exists() for path in paths)
    assert service.sweep().expired_objects == 3
    assert not any(path.exists() for path in paths)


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


def test_output_window_worker_sweeps_during_render_but_defers_unlink(repo, clock, monkeypatch):
    settings = replace(get_settings(), clip_output_retention_mode="enforce", retention_interval_seconds=1)
    queue = JobQueue(repo, settings=settings, clock=clock)
    project = repo.create_project(ProjectCreate(name="Busy"))
    request = JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key="published")
    queue.submit(request, WorkPlan(workflow=request.kind, stages=["render"]))
    asset, path = video_output(repo, clock)
    queue.complete(queue.claim(new_id()), StageOutput(artifact_ids=[asset.id]))
    clock.advance(1199)
    queue.submit(request.model_copy(update={"idempotency_key": "busy"}), WorkPlan(workflow=request.kind, stages=["render"]))
    rendering, observed, stop = threading.Event(), threading.Event(), threading.Event()

    def handler(context):
        clock.advance(1)
        rendering.set()
        try:
            assert observed.wait(10)
            assert path.exists()
            return StageOutput(artifact_ids=[video_output(repo, clock)[0].id])
        finally:
            stop.set()

    worker = Worker(repo, settings=settings, handler=handler)
    worker.queue.clock = clock
    sweep = worker.retention.sweep
    attempts = []

    def observe(owner):
        attempts.append(owner)
        if len(attempts) == 1:
            raise OSError("transient sweep failure")
        if rendering.is_set():
            result = sweep(owner)
            if result.scheduled_objects and not result.expired_objects:
                observed.set()

    monkeypatch.setattr(worker.retention, "sweep", observe)
    watchdog = threading.Timer(20, stop.set)
    watchdog.start()
    try:
        worker.run(stop)
    finally:
        watchdog.cancel()
    assert observed.is_set() and path.exists() and worker._cleaner is None
    assert sweep().expired_objects == 1 and not path.exists()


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
        assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0021"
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
