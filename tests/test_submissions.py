"""Duplicate/lost submissions, transactional capacity and truthful provider usage."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
import errno
import json
import shutil
import threading
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
import sqlalchemy as sa

from app.core.settings import get_settings, initialize_storage, load_settings
from app.domain.base import new_id, utc_now
from app.domain.hashing import digest
from app.domain.records import Job, JobRequest, ProjectCreate, Usage
from app.domain.timeline import EditSnapshot
from app.media.errors import MediaError
from app.providers.usage import provider_call, tracked_generate_content
from app.storage import tables as t
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.job_service import JobService
from app.storage.repository import Repository, StoreError
from app.worker.contracts import StageOutput, WorkPlan
from app.worker.queue import JobQueue
from app.worker.runtime import Worker

URL = "https://www.youtube.com/watch?v=AbCdEfGhI_1"
SCRIPT = " ".join(f"word{i}" for i in range(20))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPR_ENV_FILE", "")
    monkeypatch.setenv("CLIPR_DATA_DIR", str(tmp_path / "data"))
    for key in ("GEMINI_API_KEY", "GROQ_API_KEY", "PEXELS_API_KEY", "PIXABAY_API_KEY"):
        monkeypatch.setenv(key, "")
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
    directory = tmp_path_factory.mktemp("submission-originals")
    generate(directory)
    return directory


@pytest.fixture
def api(repo, monkeypatch):
    import main
    monkeypatch.setattr(main, "settings", get_settings())
    with TestClient(main.app) as client:
        yield main, client


def counts(repo):
    with repo.engine.connect() as connection:
        return {table.name: connection.execute(sa.select(sa.func.count()).select_from(table)).scalar_one()
                for table in (t.projects, t.revisions, t.jobs, t.job_queue, t.submissions, t.job_admissions, t.assets)}


def queued(repo, *, settings=None, queue=None, key="fixture"):
    queue = queue or JobQueue(repo, settings=settings)
    project = repo.create_project(ProjectCreate(name="Admission fixture"))
    return queue, queue.submit(JobRequest(project_id=project.id, revision=1, kind="analysis", idempotency_key=key),
                              WorkPlan(workflow="analysis", stages=["only"]))


def headers(key="same-input", client="browser-1"):
    return {"Idempotency-Key": key, "X-Clipr-Client-ID": client}


def test_concurrent_creation_admits_one_project_job_and_reservation_even_when_queue_full(repo):
    settings = replace(get_settings(), local_max_pending_jobs=1)
    barrier = threading.Barrier(8)
    def submit(_):
        barrier.wait(timeout=5)
        return JobService(repo, settings=settings).submit_creation("clip_extraction", {"url": URL}, client_id="browser", idempotency_key="double-click")
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = list(pool.map(submit, range(8)))
    assert len({j.id for j in jobs}) == 1
    assert counts(repo) == {"projects": 1, "revisions": 2, "jobs": 1, "job_queue": 1,
                            "submissions": 1, "job_admissions": 1, "assets": 0}
    assert len(JobQueue(repo).events(jobs[0].id)) == 1


@pytest.mark.parametrize("source", ["remote", "manual", "captioned", "automatic"])
def test_headroom_before_clip_creation(repo, media, monkeypatch, source):
    settings = replace(get_settings(), clip_output_retention_mode="enforce", local_job_reserve_bytes=256, reserve_by_work=False,
                       youtube_max_bytes=512, job_max_bytes=1024, import_disk_reserve_bytes=100)
    service = JobService(repo, settings=settings)
    parameters = {"url": URL}
    if source != "remote":
        asset = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
        parameters = {"source_asset_id": asset.id, "include_captions": source == "captioned"}
    before = counts(repo)
    disk = SimpleNamespace(free=1123)
    monkeypatch.setattr("app.storage.admission_service.shutil.disk_usage", lambda _: disk)

    def submit():
        return service.submit_creation("clip_extraction", parameters, automatic_file=source == "automatic",
                                       idempotency_key="space")

    with pytest.raises(StoreError) as caught:
        submit()
    assert caught.value.code == "job_disk_capacity" and counts(repo) == before
    disk.free += 1
    accepted = submit()
    assert service.queue.usage(accepted.id).admission.estimate.storage_bytes == 1024
    assert submit().id == accepted.id


def test_keys_are_scoped_to_client_project_and_exact_revision(repo, media):
    service = JobService(repo)
    first = service.submit_creation("script_video", {"script": SCRIPT, "voice": "guy"}, client_id="a", idempotency_key="key")
    second = service.submit_creation("script_video", {"script": SCRIPT, "voice": "guy"}, client_id="b", idempotency_key="key")
    assert first.id != second.id
    for changed in ({"script": SCRIPT + " changed", "voice": "guy"}, {"script": SCRIPT, "voice": "christopher"}):
        with pytest.raises(StoreError, match="submission key") as error:
            service.submit_creation("script_video", changed, client_id="a", idempotency_key="key")
        assert error.value.status == 409
    with pytest.raises(StoreError) as error:
        service.submit_creation("clip_extraction", {"url": URL}, client_id="a", idempotency_key="key")
    assert error.value.code == "idempotency_conflict"
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    project = repo.create_project(ProjectCreate(name="Two revision requests"))
    revision = repo.save(project.id, 1, EditSnapshot(asset_ids=[source.id]))
    request = JobRequest(project_id=project.id, revision=revision.revision, kind="analysis", client_id="a", idempotency_key="analysis")
    analysis = service.submit(request)
    assert service.submit(request).id == analysis.id
    assert service.submit(request.model_copy(update={"client_id": "b"})).id != analysis.id
    newer = repo.save(project.id, revision.revision, revision.snapshot)
    with pytest.raises(StoreError) as error:
        service.submit(request.model_copy(update={"revision": newer.revision}))
    assert error.value.code == "idempotency_conflict"


@pytest.mark.parametrize("path,options", [("/process", {"json": {"youtube_url": URL}}),
    ("/script-to-video", {"data": {"script": SCRIPT, "voice": "guy"}})])
def test_response_loss_and_api_restart_recover_without_providers_or_uploads(repo, monkeypatch, path, options):
    import main
    monkeypatch.setattr(main, "settings", get_settings())
    key = "lost-" + path.removeprefix("/")
    with TestClient(main.app) as client:
        accepted = client.post(path, headers=headers(key), **options)
        assert accepted.status_code == 200, accepted.text
        job = accepted.json()
    monkeypatch.setattr(JobService, "submit_creation", lambda *a, **k: pytest.fail("Recovery must not resubmit"))
    with TestClient(main.app) as restarted:
        recovered = restarted.get("/submissions", params={"key": key}, headers=headers(key))
        assert recovered.json()["job_id"] == job["job_id"]
        assert restarted.get("/api/v1/submissions", params={"key": key}, headers=headers(key)).json()["id"] == job["job_id"]


def test_process_style_flag_opts_in_and_keeps_legacy_requests(api, repo, monkeypatch):
    main, client = api
    assert not get_settings().style_clips
    assert "style_clips" not in client.get("/api/v1/capabilities").json()
    before = counts(repo)
    response = client.post("/process", json={"youtube_url": URL, "clip_style": "funny"})
    assert response.status_code == 422 and response.json()["error"]["code"] == "clip_style_unavailable"
    assert counts(repo) == before
    body = {"youtube_url": URL, "audience": "  Game developers  "}
    for style in ({}, {"clip_style": "best"}):
        response = client.post("/process", json={**body, **style})
        assert response.status_code == 200
        plan = JobQueue(repo).plan_for(response.json()["job_id"])
        assert plan.parameters.get("clip_style") == style.get("clip_style")
        assert ("clip_style" in plan.parameters) == bool(style)
        assert plan.parameters["audience"] == "Game developers"
        assert "effective_clip_style" not in plan.parameters
    monkeypatch.setenv("CLIPR_STYLE_CLIPS", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(main, "settings", get_settings())
    assert client.get("/api/v1/capabilities").json()["style_clips"] is True
    response = client.post("/process", json={**body, "clip_style": "funny"})
    assert response.status_code == 200, response.text
    plan = JobQueue(repo).plan_for(response.json()["job_id"])
    assert plan.parameters["effective_clip_style"] == "funny"
    assert response.json()["selection_summary"]["style"] == "funny"


def test_recovery_and_replay_do_not_revalidate_changed_completed_dependencies(repo, media):
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    project = repo.create_project(ProjectCreate(name="Lost analysis response"))
    revision = repo.save(project.id, 1, EditSnapshot(asset_ids=[source.id]))
    request = JobRequest(project_id=project.id, revision=revision.revision, kind="analysis", idempotency_key="accepted")
    original = JobService(repo).submit(request)
    _, path = repo.asset_path(source.id)
    path.write_bytes(b"damaged after admission")
    settings = replace(get_settings(), transcription_model="another-model", local_max_pending_jobs=1)
    assert JobService(repo, settings=settings).submit(request).id == original.id
    assert JobService(repo, settings=settings).recover("local", "accepted", project_id=project.id).id == original.id
    assert len(repo.list_jobs(project.id)) == 1


def test_upload_replay_reuses_asset_and_recovery_avoids_receiving_again(api, media, monkeypatch):
    main, client = api
    body = (media / "landscape_audio.mp4").read_bytes()
    options = {"headers": headers(), "data": {"topic": "Same upload", "template": "random_facts", "voice": "guy"}}
    first = client.post("/create-short", files={"background_video": ("first.mp4", body)}, **options)
    assert first.status_code == 200, first.text
    saved = first.json()
    monkeypatch.setattr(AssetService, "prepare_import", lambda *a, **k: pytest.fail("Identical accepted upload must reuse validation"))
    repeated = client.post("/create-short", files={"background_video": ("different-name.mov", body)}, **options)
    assert repeated.json()["job_id"] == saved["job_id"]
    assert repeated.json()["source_asset_id"] == saved["source_asset_id"]
    recovered = client.get("/submissions", params={"key": "same-input"}, headers=headers())
    assert recovered.json()["job_id"] == saved["job_id"]
    changed = client.post("/create-short", files={"background_video": ("first.mp4", body + b"new bytes")}, **options)
    assert changed.status_code == 409 and changed.json()["error"]["code"] == "idempotency_conflict"
    assert counts(main.app.state.repository)["assets"] == 1
    assert len(list(get_settings().directory("uploads").iterdir())) == 1
    assert not list(get_settings().directory("tmp").iterdir())


def test_concurrent_uploads_publish_one_source(api, media):
    main, client = api
    body = (media / "landscape_audio.mp4").read_bytes()
    barrier = threading.Barrier(2)
    def submit(_):
        barrier.wait(timeout=5)
        return client.post("/create-short", headers=headers(), data={"topic": "Race", "template": "custom"},
                           files={"background_video": ("original.mp4", body)})
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(submit, range(2)))
    assert [r.status_code for r in responses] == [200, 200]
    assert len({r.json()["job_id"] for r in responses}) == 1
    assert counts(main.app.state.repository)["assets"] == 1
    assert len(list(get_settings().directory("uploads").iterdir())) == 1


def test_lost_commit_acknowledgement_retains_an_accepted_upload_for_recovery(api, media, monkeypatch):
    main, client = api
    transaction = JobQueue.transaction
    @contextmanager
    def lost_ack(queue):
        with transaction(queue) as connection:
            yield connection
        raise OSError("commit acknowledgement was lost")
    monkeypatch.setattr(JobQueue, "transaction", lost_ack)
    body = (media / "landscape_audio.mp4").read_bytes()
    rejected_response = client.post("/create-short", headers=headers(), data={"topic": "Committed", "template": "custom"},
        files={"background_video": ("original.mp4", body)})
    assert rejected_response.status_code == 503
    recovered = client.get("/submissions", params={"key": "same-input"}, headers=headers()).json()
    asset, path = main.app.state.repository.asset_path(recovered["source_asset_id"])
    assert path.read_bytes() == body and asset.availability == "available"
    assert counts(main.app.state.repository)["job_admissions"] == 1


def test_v1_headers_recovery_revision_conflicts_and_usage_are_consistent(api, media):
    main, client = api
    repo = main.app.state.repository
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    project = repo.create_project(ProjectCreate(name="Header-scoped source"))
    revision = repo.save(project.id, 1, EditSnapshot(asset_ids=[source.id]))
    body = {"project_id": project.id, "revision": revision.revision, "kind": "analysis", "idempotency_key": "v1-key"}
    first = client.post("/api/v1/jobs", json=body, headers=headers("v1-key"))
    assert first.status_code == 202, first.text
    job = first.json()
    assert job["client_id"] == "browser-1"
    assert client.post("/api/v1/jobs", json=body, headers=headers("v1-key")).json()["id"] == job["id"]
    recovered = client.get("/api/v1/submissions", params={"key": "v1-key", "project_id": project.id}, headers=headers("v1-key"))
    assert recovered.json()["id"] == job["id"]
    assert client.get("/api/v1/submissions", params={"key": "v1-key", "project_id": project.id}, headers=headers("v1-key", "different-client")).status_code == 404
    usage = client.get(f"/api/v1/jobs/{job['id']}/usage").json()
    assert usage["admission"]["state"] == "reserved" and usage["calls"] == [] and not usage["cost_complete"]
    newer = repo.save(project.id, revision.revision, revision.snapshot)
    conflict = client.post("/api/v1/jobs", json={**body, "revision": newer.revision}, headers=headers("v1-key"))
    assert conflict.status_code == 409
    mismatch = client.post("/api/v1/jobs", json={**body, "client_id": "body-client"}, headers=headers("v1-key"))
    assert mismatch.status_code == 422 and mismatch.json()["error"]["code"] == "client_id_conflict"
    assert counts(repo)["job_admissions"] == 1


@pytest.mark.parametrize("failure", ["validation", "capacity", "disk_full"])
def test_rejected_uploads_leave_no_project_asset_job_or_reserved_use(api, media, monkeypatch, failure):
    main, client = api
    body = b"corrupt" if failure == "validation" else (media / "landscape_audio.mp4").read_bytes()
    if failure == "capacity":
        monkeypatch.setattr(main, "settings", replace(get_settings(), local_max_storage_bytes=1))
    if failure == "disk_full":
        def fail(*args, **kwargs):
            raise OSError(errno.ENOSPC, "private storage path")
        monkeypatch.setattr(JobQueue, "_event", fail)
    response = client.post("/create-short", headers=headers(), data={"topic": "Rejected", "template": "custom"},
                           files={"background_video": ("original.mp4", body)})
    assert response.status_code in {422, 429, 503}, response.text
    assert all(value == 0 for value in counts(main.app.state.repository).values())
    assert not list(get_settings().directory("uploads").iterdir())
    assert not list(get_settings().directory("tmp").iterdir())
    assert "private storage path" not in response.text


def test_default_daily_policy_allows_more_than_five_jobs_and_invalid_inputs_consume_none(api):
    main, client = api
    for _ in range(6):
        assert client.post("/process", headers=headers(new_id()), json={"youtube_url": "https://youtube.com.evil.invalid/"}).status_code == 400
    assert counts(main.app.state.repository)["job_admissions"] == 0
    for _ in range(6):
        response = client.post("/process", headers=headers(new_id()), json={"youtube_url": URL})
        assert response.status_code == 200, response.text
    assert client.get("/api/v1/limits").json()["daily_job_limit"] == 0
    assert counts(main.app.state.repository)["job_admissions"] == 6


@pytest.mark.parametrize("changes,code", [
    ({"local_max_pending_jobs": 1}, "jobs_busy"),
    ({"local_max_reserved_seconds": 1800}, "job_time_capacity"),
    ({"local_max_storage_bytes": 800 * 1024 * 1024}, "job_storage_limit"),
    ({"local_daily_job_limit": 1}, "daily_job_limit"),
])
def test_atomic_limits_persist_and_duplicate_recovery_uses_no_capacity(repo, changes, code):
    settings = replace(get_settings(), **changes)
    queue, first = queued(repo, settings=settings)
    other = Database(repo.store.root)
    other.upgrade()
    try:
        recovered = JobQueue(Repository(other), settings=settings)
        assert recovered.find_submission("local", first.project_id, first.idempotency_key).id == first.id
        with pytest.raises(StoreError) as error:
            queued(repo, settings=settings, key="new")
        assert error.value.code == code
        assert counts(repo)["job_admissions"] == 1
        claim = queue.claim(new_id())
        queue.complete(claim, StageOutput())
        assert queue.usage(first.id).admission.state == "released"
        if code != "daily_job_limit":
            queued(repo, settings=settings, key="after-completion")
    finally:
        other.close()


def test_source_duration_is_validated_before_reservation(repo, media):
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    project = repo.create_project(ProjectCreate(name="Too long for policy"))
    revision = repo.save(project.id, 1, EditSnapshot(asset_ids=[source.id]))
    request = JobRequest(project_id=project.id, revision=revision.revision, kind="analysis", idempotency_key="too-long")
    with pytest.raises(StoreError) as error:
        JobService(repo, settings=replace(get_settings(), import_max_duration_seconds=1)).submit(request)
    assert error.value.code == "job_duration_limit"
    assert counts(repo)["job_admissions"] == 0
    unlimited = JobService(repo, settings=replace(get_settings(), import_max_duration_seconds=0))
    job = unlimited.submit(request)
    estimate = unlimited.queue.usage(job.id).admission.estimate
    assert estimate.source_duration_us == source.metadata.duration_us and estimate.source_duration_limit_us == 0


def test_reported_provider_usage_is_not_the_admission_estimate_and_releases_capacity(repo):
    settings = replace(get_settings(), local_job_cost_reserve_microunits=100, local_spend_limit_microunits=150)
    queue, job = queued(repo, settings=settings)
    def handler(context):
        with provider_call("fixture", "priced", requested_input_units=12, input_unit="tokens") as receipt:
            receipt.report(input_units=12, output_units=3, unit="tokens", cost_microunits=40, currency="USD")
        return StageOutput()
    Worker(repo, settings=settings, handler=handler).run_once()
    usage = queue.usage(job.id)
    assert usage.admission.estimate.provider_cost_microunits == 100
    assert usage.known_cost_microunits == 40 and usage.held_cost_microunits == 0
    assert usage.cost_complete and usage.admission.state == "released"
    assert usage.calls[0].usage.input_units == 12 and usage.calls[0].outcome == "completed"
    assert len(repo.get_job(job.id).stages[0].attempts[0].usage) == 1
    queued(repo, settings=settings, key="remaining-budget")
    with pytest.raises(StoreError) as error:
        queued(repo, settings=settings, key="over-budget")
    assert error.value.code == "spending_limit"


def test_unknown_price_is_not_reported_as_zero_and_keeps_spending_hold(repo):
    settings = replace(get_settings(), local_job_cost_reserve_microunits=100, local_spend_limit_microunits=150)
    queue, job = queued(repo, settings=settings)
    def handler(context):
        with provider_call("fixture", "unpriced", requested_input_units=20, input_unit="characters"):
            pass
        return StageOutput()
    Worker(repo, settings=settings, handler=handler).run_once()
    usage = queue.usage(job.id)
    assert usage.calls[0].usage is None and usage.calls[0].outcome == "completed"
    assert not usage.cost_complete and usage.known_cost_microunits == 0 and usage.held_cost_microunits == 100
    assert usage.admission.state == "released"
    with pytest.raises(StoreError) as error:
        queued(repo, settings=settings, key="unknown-price")
    assert error.value.code == "spending_limit"


def test_crash_marks_remote_outcome_unknown_and_late_billing_cannot_change_job_success(repo):
    settings = replace(get_settings(), local_job_cost_reserve_microunits=100, local_spend_limit_microunits=150)
    now = [utc_now()]
    queue = JobQueue(repo, settings=settings, clock=lambda: now[0])
    _, job = queued(repo, queue=queue)
    old = queue.claim(new_id())
    call = queue.provider_started(old, "fixture", "price-after-timeout", 1)
    now[0] += timedelta(seconds=settings.worker_lease_seconds + 1)
    replacement = queue.claim(new_id())
    assert replacement.attempt_id != old.attempt_id
    assert queue.usage(job.id).calls[0].outcome == "unknown"
    queue.complete(replacement, StageOutput())
    assert queue.usage(job.id).held_cost_microunits == 100
    reported = Usage(provider="fixture", model="price-after-timeout", cost_microunits=30, currency="USD")
    queue.provider_finished(old, call.id, "completed", reported)
    queue.provider_finished(old, call.id, "completed", reported)
    usage = queue.usage(job.id)
    assert usage.cost_complete and usage.known_cost_microunits == 30 and usage.held_cost_microunits == 0
    saved = repo.get_job(job.id)
    assert saved.state == "completed" and saved.stages[0].attempts[0].state == "stale"
    assert len(saved.stages[0].attempts[0].usage) == 1
    assert saved.input_hash == job.input_hash


def test_billing_observation_over_estimate_is_saved_even_when_budget_exceeded(repo):
    settings = replace(get_settings(), local_job_cost_reserve_microunits=10, local_spend_limit_microunits=20)
    queue, job = queued(repo, settings=settings)
    def handler(context):
        with provider_call("fixture", "actual") as receipt:
            receipt.report(cost_microunits=35, currency="USD")
        return StageOutput()
    Worker(repo, settings=settings, handler=handler).run_once()
    assert queue.usage(job.id).known_cost_microunits == 35
    with pytest.raises(StoreError) as error:
        queued(repo, settings=settings)
    assert error.value.code == "spending_limit"


def test_spending_limit_requires_explicit_price_reservation(repo):
    settings = replace(get_settings(), local_spend_limit_microunits=100)
    with pytest.raises(StoreError) as error:
        queued(repo, settings=settings)
    assert error.value.code == "spending_estimate_required"
    assert counts(repo)["job_admissions"] == 0


def test_google_tokens_are_observed_without_inventing_a_price(repo):
    queue, job = queued(repo)
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **k: SimpleNamespace(text="offline",
        usage_metadata=SimpleNamespace(prompt_token_count=12, candidates_token_count=4))))
    def handler(context):
        assert tracked_generate_content(lambda: client, model="fixture-google", contents="prompt").text == "offline"
        return StageOutput()
    Worker(repo, handler=handler).run_once()
    call = queue.usage(job.id).calls[0]
    assert call.provider == "gemini" and call.usage.input_units == 12 and call.usage.output_units == 4
    assert call.usage.cost_microunits is None and call.usage.unit == "tokens"


def test_real_speech_service_records_a_call_and_restart_cache_does_not_bill_again(repo, media):
    from app.domain.speech import TranscriptionRequest
    from app.providers.speech import ProviderResponse, SpeechLimits
    from app.storage.speech_service import SpeechService
    class Provider:
        provider, model, version, limits = "offline-speech", "fixture", "fixture-v1", SpeechLimits()
        calls = 0
        def transcribe(self, audio):
            self.calls += 1
            return ProviderResponse(json.dumps({"text": "Go, go!", "language": "english", "words": [
                {"word": "Go,", "start": .12, "end": .3}, {"word": "go!", "start": .7, "end": .9}],
                "usage": {"input_units": audio.duration_us, "unit": "audio_us", "cost_microunits": 7, "currency": "USD"}}).encode())
    provider = Provider()
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    project = repo.create_project(ProjectCreate(name="Speech usage/cache"))
    revision = repo.save(project.id, 1, EditSnapshot(asset_ids=[source.id]))
    request = JobRequest(project_id=project.id, revision=revision.revision, kind="analysis", idempotency_key="speech-first")
    first = JobService(repo).submit(request)
    def handler(context):
        result = SpeechService(context.repository, provider).create(source.id, TranscriptionRequest())
        assert result.outcome == "speech"
        return StageOutput(transcription_ids=[result.id])
    Worker(repo, handler=handler).run_once()
    assert provider.calls == 1 and JobQueue(repo).usage(first.id).known_cost_microunits == 7
    restarted = Database(repo.store.root)
    restarted.upgrade()
    try:
        other = Repository(restarted)
        second = JobService(other).submit(request.model_copy(update={"idempotency_key": "speech-reused"}))
        Worker(other, handler=handler).run_once()
        assert other.get_job(second.id).state == "completed"
        assert provider.calls == 1 and JobQueue(other).usage(second.id).calls == []
        assert other.get_job(first.id).transcription_ids == other.get_job(second.id).transcription_ids
    finally:
        restarted.close()


def test_real_narration_service_records_actual_requests_and_retains_unpriced_cache(repo, media):
    from app.domain.narration import NarrationRequest
    from app.domain.timeline import ScriptWord
    from app.storage.narration_service import NarrationService
    class Provider:
        provider, version = "offline-narration", "fixture-v1"
        max_audio_bytes, max_timing_bytes, calls = 1024 * 1024, 1024 * 1024, 0
        def synthesize(self, request, path):
            self.calls += 1
            shutil.copyfile(media / "audio_only.wav", path)
            return json.dumps([{"type": "WordBoundary", "text": word.text, "offset": start * 10, "duration": 1_000_000}
                for word, start in zip(request.script, (100_000, 400_000))]).encode()
    request = NarrationRequest(text="Go, go!", script=[ScriptWord(id=new_id(), text=w) for w in ("Go,", "go!")])
    provider = Provider()
    def handler(context):
        narration = NarrationService(context.repository, provider).create(request)
        assert narration.outcome == "aligned"
        return StageOutput(narration_ids=[narration.id])
    queue, first = queued(repo)
    Worker(repo, handler=handler).run_once()
    _, second = queued(repo, key="reused-narration")
    Worker(repo, handler=handler).run_once()
    assert provider.calls == 1 and len(queue.usage(first.id).calls) == 1
    call = queue.usage(first.id).calls[0]
    assert call.provider == "offline-narration" and call.requested_input_units == len(request.text)
    assert call.input_unit == "characters" and call.usage is None
    assert queue.usage(second.id).calls == [] and not queue.usage(first.id).cost_complete


def test_provider_failure_preserves_unknown_price_and_redacts_private_details(repo):
    settings = replace(get_settings(), local_job_cost_reserve_microunits=100)
    queue, job = queued(repo, settings=settings)
    class Rejected(Exception):
        status_code = 401
    def handler(context):
        with provider_call("fixture", "rejected"):
            raise Rejected("private provider response")
    Worker(repo, settings=settings, handler=handler).run_once()
    assert repo.get_job(job.id).state == "failed"
    usage = queue.usage(job.id)
    assert usage.admission.state == "released" and usage.calls[0].outcome == "failed"
    assert usage.calls[0].error_code == "provider_http_401" and usage.held_cost_microunits == 100
    assert "private provider response" not in json.dumps(usage.model_dump(mode="json"))
    assert "private provider response" not in json.dumps(repo.get_job(job.id).model_dump(mode="json"))


def test_optional_daily_policy_uses_persisted_utc_days(repo):
    settings = replace(get_settings(), local_daily_job_limit=1)
    now = [utc_now()]
    queue = JobQueue(repo, settings=settings, clock=lambda: now[0])
    _, first = queued(repo, queue=queue)
    with pytest.raises(StoreError) as error:
        queued(repo, queue=queue, key="same-day")
    assert error.value.code == "daily_job_limit"
    now[0] += timedelta(days=1)
    _, next_day = queued(repo, queue=queue, key="tomorrow")
    assert first.created_at.date() != next_day.created_at.date()
    assert counts(repo)["job_admissions"] == 2


def test_free_disk_capacity_is_checked_before_admission(repo, monkeypatch):
    monkeypatch.setattr("app.storage.admission_service.shutil.disk_usage", lambda path: SimpleNamespace(free=1))
    with pytest.raises(StoreError) as error:
        queued(repo)
    assert error.value.code == "job_disk_capacity"
    assert counts(repo)["jobs"] == 0 and counts(repo)["job_admissions"] == 0


@pytest.mark.parametrize("client_id,key", [("bad client", "key"), ("client", " "), ("client", "bad\nkey"), ("client", "x" * 129)])
def test_invalid_submission_identity_creates_no_project_or_admission(repo, client_id, key):
    with pytest.raises(StoreError):
        JobService(repo).submit_creation("clip_extraction", {"url": URL}, client_id=client_id, idempotency_key=key)
    assert all(value == 0 for value in counts(repo).values())


def test_scene_pool_propagates_job_usage_context(repo, media, monkeypatch):
    import scene_video_builder as builder
    queue, job = queued(repo)
    def prepare(arg):
        with provider_call("fixture-images", "offline", requested_input_units=1):
            return {"status": "success"}
    monkeypatch.setattr(builder, "prepare_scene_parallel", prepare)
    monkeypatch.setattr(builder, "concatenate_scenes", lambda *a, **k: "offline-output")
    def handler(context):
        assert builder.build_script_video([{"duration": 1}, {"duration": 1}, {"duration": 1}],
            str(media / "audio_only.wav"), "unused", "offline-output") == "offline-output"
        return StageOutput()
    Worker(repo, handler=handler).run_once()
    assert repo.get_job(job.id).state == "completed"
    assert len(queue.usage(job.id).calls) == 3
    assert {c.attempt_id for c in queue.usage(job.id).calls} == {repo.get_job(job.id).stages[0].attempts[0].id}


def test_migration_preserves_prior_jobs_revision_hashes_and_recoverable_keys(tmp_path):
    database = Database(tmp_path / "migration")
    database.upgrade("0007")
    repo = Repository(database)
    project = repo.create_project(ProjectCreate(name="Pre-admission job"))
    now = utc_now()
    request = JobRequest(project_id=project.id, revision=1, kind="analysis", idempotency_key="old-key")
    job = Job(**request.model_dump(), id=new_id(), input_hash=digest("unchanged"), created_at=now, updated_at=now)
    record = job.model_dump(mode="json")
    record.pop("client_id")
    try:
        with database.engine.begin() as connection:
            connection.execute(t.jobs.insert().values(id=job.id, project_id=project.id, revision=1, idempotency_key="old-key", record=record))
        database.upgrade()
        assert JobService(repo).submit(request).id == job.id
        assert JobService(repo).recover("local", "old-key", project_id=project.id).input_hash == job.input_hash
        assert JobQueue(repo).usage(job.id).admission is None
        with database.engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []
            assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0021"
    finally:
        database.close()


@pytest.mark.parametrize("key,value", [("CLIPR_LOCAL_MAX_PENDING_JOBS", "0"), ("CLIPR_LOCAL_DAILY_JOB_LIMIT", "-1"),
    ("CLIPR_LOCAL_SPEND_LIMIT_MICROUNITS", "-1"), ("CLIPR_LOCAL_CURRENCY", "usd")])
def test_invalid_local_limit_configuration_is_rejected(key, value):
    with pytest.raises(ValueError):
        load_settings({"CLIPR_ENV_FILE": "", key: value})
