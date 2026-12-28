"""Publishing intent, completion and retention across disposable SQLite connections."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from threading import Barrier

from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
import sqlalchemy as sa

from app.api.v1 import install_errors, router
from app.api.publishing import PublishingAccess
from app.core.settings import get_settings, initialize_storage
from app.domain.base import new_id
from app.domain.drafts import ClipDraft, DraftSave, ProjectCreationRequest
from app.domain.hashing import digest
from app.domain.publishing import PublishingAccount, PublishingRequest, PublishingDestination, PublishingInstruction
from app.domain.records import Asset, MediaMetadata, ProjectCreate, Provenance
from app.domain.retry import JobRetryRequest
from app.media.errors import MediaError
from app.storage import tables as t
from app.storage.asset_service import VALIDATOR_VERSION, sha256_file
from app.storage.database import Database
from app.storage.draft_service import DraftService
from app.storage.job_service import JobService
from app.storage.publishing_accounts import OwnerSession
from app.storage.publishing_originals import attach_original
from app.storage.publishing_service import PublishingQueue, STAGING_HOLD, save_intent
from app.storage.repository import Repository
from app.storage.resource_service import time_us
from app.storage.retention_service import RetentionService
from app.worker.contracts import StageOutput
from app.worker.queue import JobQueue, LeaseLost
from app.worker.runtime import Worker

URL = "https://www.youtube.com/watch?v=AbCdEfGhI_1"
ACCOUNTS = (PublishingAccount(platform="youtube", account_id="fake-channel"),
            PublishingAccount(platform="instagram", account_id="fake-reels"))
NOON_IST = datetime(2026, 12, 22, 6, 30, tzinfo=timezone.utc)


class Clock:
    now = NOON_IST

    def __call__(self):
        return self.now


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPR_ENV_FILE", "")
    monkeypatch.setenv("CLIPR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CLIPR_CLIP_OUTPUT_RETENTION_MODE", "enforce")
    monkeypatch.setenv("CLIPR_EXPIRE_YOUTUBE_SOURCES", "true")
    get_settings.cache_clear()
    initialize_storage(get_settings())
    db = Database(get_settings().data_dir)
    db.upgrade()
    yield Repository(db)
    db.close()
    get_settings.cache_clear()


def client_for(repo, *, raise_server_exceptions=True, owner=False):
    app = FastAPI()
    app.state.repository = repo
    app.include_router(router)
    install_errors(app)
    if owner:
        app.state.publishing_access = PublishingAccess(origin="https://testserver", owner_id="owner",
            authenticate=lambda request: OwnerSession("owner", "fixture"))
        return TestClient(app, base_url="https://testserver", headers={"origin": "https://testserver"},
                          raise_server_exceptions=raise_server_exceptions)
    return TestClient(app, raise_server_exceptions=raise_server_exceptions)


def rows(repo, table, *order):
    with repo.engine.connect() as connection:
        return connection.execute(sa.select(table).order_by(*order)).mappings().all()


def saved_request(repo, key="submit", *, publishing=True, bind=True):
    if publishing and bind and not rows(repo, t.publishing_originals):
        source, path = media_fixture(repo, b"authorized original", provenance=Provenance(origin="upload"))
        repo.register_asset(source, path)
        attach_original(repo, "owner", source.id, rights_confirmed=True, url=URL)
    project = repo.create_project(ProjectCreate(name=key))
    draft = DraftService(repo).save(project.id, DraftSave(expected_revision=1, save_id=new_id(), name=key,
        draft=ClipDraft(url=URL, include_gameplay=False)))
    request = ProjectCreationRequest(expected_revision=draft.draft_revision, idempotency_key=key,
        client_id="browser", publishing=PublishingRequest(enabled=True, destinations=ACCOUNTS) if publishing else None)
    return project.id, request


def approved_jobs(repo, clock):
    service = JobService(repo, publishing_owner="owner", publishing_approval=lambda workspace, request: ACCOUNTS)
    service.queue.clock = clock
    return service


def legacy_download_job(repo, jobs):
    # Recreate the 0013 journal and download retention policy from before PUB05.
    project_id, request = saved_request(repo, "opt-in", bind=False)
    job = jobs.submit_saved_creation(project_id, request.model_copy(update={"publishing": None}))
    with repo.engine.begin() as connection:
        save_intent(connection, job.id, request, PublishingInstruction(enabled=True, source_eligible=True,
            destinations=tuple(PublishingDestination(account=a, authorized=True) for a in ACCOUNTS)))
    return job


def media_fixture(repo, payload, *, provenance=None):
    # Only the queue and retention are under test. Model and media processing are simulated.
    provenance = provenance or Provenance(origin="derived")
    now, asset_id = NOON_IST, new_id()
    folder = "clips" if provenance.origin == "derived" else "uploads"
    path = repo.store.root / folder / f"{asset_id}.mp4"
    path.write_bytes(payload)
    asset = Asset(id=asset_id, sha256=sha256_file(path), size_bytes=len(payload), media_type="video/mp4",
        metadata=MediaMetadata(kind="video", duration_us=1_000_000, width=24, height=32),
        provenance=provenance, retain_original=False, created_at=now, validated_at=now, validator_version=VALIDATOR_VERSION)
    return asset, path


def claim_render(queue, job_id, *, source=None):
    for name in ("import", "transcription", "selection", "render"):
        claim = queue.claim(new_id())
        assert claim and claim.job.id == job_id and claim.stage == name
        if name == "render":
            return claim
        result = StageOutput(artifact_ids=[source.id], data={"source_asset_id": source.id}) if name == "import" and source else StageOutput()
        queue.complete(claim, result)


def register_clip(queue, claim, number, payload, *, draft=False, needs_media=False, parents=()):
    asset, path = media_fixture(queue.repository, payload, provenance=Provenance(origin="derived", parent_asset_ids=parents))
    card = {"clip_number": number, "selection_method": "transcript_draft" if draft else "ranked",
            **({"needs_media": True} if needs_media else {})}
    queue.register_asset(claim, asset, path, alias=("clip", claim.job.id, number), clip_card=card)
    return asset, path


def complete_render(queue, claim, *, failed_number=None):
    output = queue.results(claim.job.id)["render"]
    if failed_number is not None:
        detail = MediaError("clip_failed", "The fixture render failed.", stage="render", retryable=True).public()
        output = StageOutput(artifact_ids=output.artifact_ids, errors=[detail],
            data={**output.data, "failures": [{"clip_number": failed_number, "error": detail}]})
    return queue.complete(claim, output)


def test_lost_http_submission_reply_and_changed_destination_conflict(repo, monkeypatch):
    project_id, request = saved_request(repo)
    path = f"/api/v1/projects/{project_id}/creations"
    body = request.model_dump(mode="json")
    original = JobQueue.transaction

    @contextmanager
    def lost_reply(queue):
        with original(queue) as connection:
            yield connection
        raise OSError("The submission reply was lost after commit")

    with client_for(repo, raise_server_exceptions=False, owner=True) as client:
        with monkeypatch.context() as patch:
            patch.setattr(JobQueue, "transaction", lost_reply)
            assert client.post(path, json=body).status_code == 503
        accepted = client.post(path, json=body)
        assert accepted.status_code == 202
        changed = {**body, "publishing": {"enabled": True,
            "destinations": [{"platform": "youtube", "account_id": "other-channel"}]}}
        conflict = client.post(path, json=changed)
        assert conflict.status_code == 409 and conflict.json()["error"]["code"] == "idempotency_conflict"
        spoofed = {**body, "publishing": {**body["publishing"], "source_eligible": True}}
        assert client.post(path, json=spoofed).status_code == 422
    intent, = rows(repo, t.publishing_intents)
    submission, = rows(repo, t.submissions)
    job = repo.get_job(accepted.json()["id"])
    assert intent["request"] == body and intent["job_id"] == submission["job_id"] == job.id
    assert (submission["client_id"], submission["scope"], submission["key"]) == ("browser", project_id, "submit")
    assert submission["request_hash"] == digest({"project_id": project_id, "request": body})
    assert job.revision == repo.get_project(project_id).current_revision == request.expected_revision + 1
    assert intent["instruction"]["source_eligible"] is True
    assert all(not destination["authorized"] for destination in intent["instruction"]["destinations"])


def test_saved_retry_records_lineage_and_requires_fresh_opt_in(repo):
    clock = Clock()
    jobs = approved_jobs(repo, clock)
    project_id, request = saved_request(repo)
    source = repo.get_asset(rows(repo, t.publishing_originals)[0]["asset_id"])
    saved = DraftService(repo).save(project_id, DraftSave(expected_revision=request.expected_revision,
        save_id=new_id(), name="upload", draft=ClipDraft(source_asset_id=source.id, file_mode="automatic", include_gameplay=False)))
    request = request.model_copy(update={"expected_revision": saved.draft_revision, "file_mode": "automatic"})
    first = jobs.submit_saved_creation(project_id, request)
    jobs.queue.complete(jobs.queue.claim(new_id()), StageOutput(artifact_ids=[source.id], data={"source_asset_id": source.id}))
    jobs.queue.fail(jobs.queue.claim(new_id()), MediaError("transcription_failed", "Test transcription failure."))
    retry = request.model_copy(update={"expected_revision": first.revision, "source_job_id": first.id,
        "idempotency_key": "retry-off", "publishing": None})
    disabled = jobs.submit_saved_creation(project_id, retry)
    explicit = retry.model_copy(update={"expected_revision": disabled.revision, "idempotency_key": "retry-on",
                                       "publishing": request.publishing})
    enabled = jobs.submit_saved_creation(project_id, explicit)
    intents = {row["job_id"]: row for row in rows(repo, t.publishing_intents)}
    assert set(intents) == {first.id, enabled.id}
    assert intents[enabled.id]["source_job_id"] == first.id
    assert intents[enabled.id]["request"] == explicit.model_dump(mode="json")
    assert jobs.submit_saved_creation(project_id, explicit).id == enabled.id


def test_completion_commit_and_restart_replay_preserve_slots_and_new_partial_outputs(repo, monkeypatch):
    clock = Clock()
    jobs = approved_jobs(repo, clock)
    project_id, request = saved_request(repo)
    job = jobs.submit_saved_creation(project_id, request)
    claim = claim_render(jobs.queue, job.id)
    first, _ = register_clip(jobs.queue, claim, 1, b"first")
    assert rows(repo, t.publishing_batches) == []
    original = jobs.queue._check_execution

    def interrupt_commit(connection, claim):
        if connection.scalar(sa.select(t.publishing_batches.c.id)):
            raise LeaseLost()
        original(connection, claim)

    with monkeypatch.context() as patch:
        patch.setattr(jobs.queue, "_check_execution", interrupt_commit)
        with pytest.raises(LeaseLost):
            complete_render(jobs.queue, claim, failed_number=2)
    assert rows(repo, t.publishing_batches) == rows(repo, t.publishing_files) == []
    assert rows(repo, t.clip_output_windows)[0]["expires_us"] is None
    barrier = Barrier(2)

    def finish(queue):
        barrier.wait(timeout=5)
        try:
            return complete_render(queue, claim, failed_number=2).state
        except LeaseLost:
            return "stale"

    with ThreadPoolExecutor(max_workers=2) as pool:
        states = list(pool.map(finish, (jobs.queue, JobQueue(repo, clock=clock))))
    assert sorted(states) == ["partial", "stale"]
    with pytest.raises(LeaseLost):
        complete_render(jobs.queue, claim, failed_number=2)
    file, = rows(repo, t.publishing_files)
    assert file["asset_id"] == first.id and file["protected_until_us"] == time_us(clock() + STAGING_HOLD)
    assert rows(repo, t.publishing_deliveries) == []

    reopened = Database(repo.store.root)
    reopened.upgrade()
    try:
        recovered = Repository(reopened)
        worker = Worker(recovered, handler=lambda _: pytest.fail("Already finished"))
        worker.queue.clock = clock
        assert worker.run_once() is False
        assert worker.publishing.expand_next() is None
        before = rows(recovered, t.publishing_reservations, t.publishing_reservations.c.delivery_id)
        assert len(before) == 2 and all(row["sha256"] == first.sha256 for row in before)
        clock.now += timedelta(minutes=1)
        retry = worker.queue.retry(job.id, JobRetryRequest(expected_attempt_id=claim.attempt_id))
        assert retry.state == "queued"
        next_claim = worker.queue.claim(new_id())
        second, _ = register_clip(worker.queue, next_claim, 2, b"second")
        assert complete_render(worker.queue, next_claim).state == "completed"
        assert worker.publishing.expand_next() == next_claim.attempt_id
        values = rows(recovered, t.publishing_reservations, t.publishing_reservations.c.delivery_id)
        assert [row for row in values if row["sha256"] == first.sha256] == [
            {**row, "scheduled_us": time_us(clock())} for row in before]
        added = [row for row in values if row["sha256"] == second.sha256]
        assert len(added) == 2 and all(row["scheduled_us"] == time_us(clock() + timedelta(hours=1)) for row in added)
        assert len(rows(recovered, t.publishing_intents)) == 1
        assert len(rows(recovered, t.publishing_batches)) == 2
        assert rows(recovered, t.clip_output_windows)[0]["expires_us"] == time_us(NOON_IST + timedelta(minutes=20))
    finally:
        reopened.close()


def test_concurrent_expanders_reserve_sequential_slots_and_skip_identical_copies(repo):
    clock = Clock()
    jobs = approved_jobs(repo, clock)
    first_id, first_request = saved_request(repo, "first")
    second_id, second_request = saved_request(repo, "second")
    first = jobs.submit_saved_creation(first_id, first_request)
    claim = claim_render(jobs.queue, first.id)
    original, _ = register_clip(jobs.queue, claim, 1, b"carried clip")
    complete_render(jobs.queue, claim)
    clock.now += timedelta(seconds=1)
    second = jobs.submit_saved_creation(second_id, second_request)
    claim = claim_render(jobs.queue, second.id)
    carried, _ = register_clip(jobs.queue, claim, 1, b"carried clip")
    new, _ = register_clip(jobs.queue, claim, 2, b"new clip")
    complete_render(jobs.queue, claim)
    assert carried.id != original.id and carried.sha256 == original.sha256

    other = Database(repo.store.root)
    other.upgrade()
    barrier = Barrier(2)

    def expand(repository):
        barrier.wait(timeout=5)
        return PublishingQueue(repository, clock=clock).expand_next()

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            expanded = list(pool.map(expand, (repo, Repository(other))))
    finally:
        other.close()
    assert len(set(expanded)) == 2 and None not in expanded
    slots = rows(repo, t.publishing_reservations, t.publishing_reservations.c.platform, t.publishing_reservations.c.scheduled_us)
    for a, b in (slots[:2], slots[2:]):
        assert a["platform"] == b["platform"] and a["sha256"] == original.sha256 and b["sha256"] == new.sha256
        assert b["scheduled_us"] - a["scheduled_us"] == 3_600_000_000
    assert next(file for file in rows(repo, t.publishing_files) if file["asset_id"] == carried.id)["protected_until_us"] is None


@pytest.mark.parametrize("outcome", ["disabled", "historical", "unapproved", "draft", "empty", "failed", "cancelled", "partial_failure"])
def test_terminal_paths_and_default_off(repo, outcome):
    clock = Clock()
    jobs = JobService(repo, publishing_owner="owner") if outcome == "unapproved" else approved_jobs(repo, clock)
    jobs.queue.clock = clock
    project_id, request = saved_request(repo, publishing=outcome != "historical")
    if outcome == "disabled":
        request = request.model_copy(update={"publishing": PublishingRequest(enabled=False, destinations=ACCOUNTS)})
    job = jobs.submit_saved_creation(project_id, request)
    if outcome == "cancelled":
        jobs.queue.cancel(job.id)
    elif outcome == "failed":
        jobs.queue.fail(jobs.queue.claim(new_id()), MediaError("import_failed", "No source."))
    elif outcome == "empty":
        for _ in range(2):
            jobs.queue.complete(jobs.queue.claim(new_id()), StageOutput())
        jobs.queue.complete(jobs.queue.claim(new_id()), StageOutput(no_candidates=True))
    else:
        claim = claim_render(jobs.queue, job.id)
        register_clip(jobs.queue, claim, 1, b"clip", draft=outcome == "draft")
        if outcome == "partial_failure":
            assert jobs.queue.fail(claim, MediaError("clip_failed", "One item finished.")).state == "partial"
        else:
            complete_render(jobs.queue, claim)
    expand = PublishingQueue(repo, clock=clock)
    if outcome in {"draft", "unapproved", "partial_failure"}:
        assert expand.expand_next()
        expected = {"draft": "draft_needs_review", "unapproved": "destination_not_authorized", "partial_failure": "render_failed"}
        batch, = rows(repo, t.publishing_batches)
        assert expected[outcome] in {hold["reason"] for hold in batch["holds"]}
    assert expand.expand_next() is None
    assert len(rows(repo, t.publishing_deliveries)) == (2 if outcome == "partial_failure" else 0)
    if outcome in {"disabled", "historical"}:
        assert rows(repo, t.publishing_intents) == rows(repo, t.publishing_files) == []


def test_staging_protects_only_final_bytes_without_extending_downloads(repo, monkeypatch):
    from app.api import v1
    clock = Clock()
    settings = get_settings()
    retention = RetentionService(repo, settings, clock)
    monkeypatch.setattr(v1, "RetentionService", lambda repo: retention)
    jobs = approved_jobs(repo, clock)
    job = legacy_download_job(repo, jobs)
    source, source_path = media_fixture(repo, b"source", provenance=Provenance(origin="provider", provider="youtube", source_identity=URL))
    repo.register_asset(source, source_path)
    claim = claim_render(jobs.queue, job.id, source=source)
    ready, ready_path = register_clip(jobs.queue, claim, 1, b"final clip", parents=[source.id])
    _, draft_path = register_clip(jobs.queue, claim, 2, b"draft", draft=True)
    complete_render(jobs.queue, claim)
    download = f"/api/v1/assets/{ready.id}/content"
    with client_for(repo) as client:
        clock.now += timedelta(seconds=1199)
        assert client.get(download, params={"job_id": job.id}).content == b"final clip"
        clock.now += timedelta(seconds=1)
        assert client.get(download, params={"job_id": job.id}).status_code == 410
        assert client.get(download).status_code == 410
    retention.sweep()
    assert ready_path.exists() and not source_path.exists() and not draft_path.exists()
    clock.now = NOON_IST + STAGING_HOLD
    assert PublishingQueue(repo, clock=clock).expand_next() == claim.attempt_id
    assert rows(repo, t.publishing_deliveries) == []
    assert "staging_hold_expired" in {hold["reason"] for hold in rows(repo, t.publishing_batches)[0]["holds"]}
    retention.sweep()
    assert not ready_path.exists()


def test_expansion_failure_leaves_render_worker_and_downloads_usable(repo, monkeypatch):
    from app.api import v1
    clock = Clock()
    jobs = approved_jobs(repo, clock)
    project_id, request = saved_request(repo)
    first = jobs.submit_saved_creation(project_id, request)
    claim = claim_render(jobs.queue, first.id)
    clip, _ = register_clip(jobs.queue, claim, 1, b"ready to download")
    complete_render(jobs.queue, claim)
    second = jobs.submit_saved_creation(*saved_request(repo, "ordinary", publishing=False))
    worker = Worker(repo, handler=lambda _: StageOutput())
    worker.queue.clock = clock

    def unavailable():
        raise OSError("Disposable publisher outage")

    monkeypatch.setattr(worker.publishing, "expand_next", unavailable)
    monkeypatch.setattr(v1, "RetentionService", lambda repo: RetentionService(repo, get_settings(), clock))
    assert worker.run_once() and worker.queue.results(second.id).get("import") is not None
    assert rows(repo, t.publishing_batches)[0]["expanded_us"] is None
    with client_for(repo) as client:
        assert client.get(f"/api/v1/assets/{clip.id}/content").content == b"ready to download"
    assert PublishingQueue(repo, clock=clock).expand_next() == claim.attempt_id


def test_upgrade_copy_and_rollback_preserve_legacy_and_publishing_records(repo, tmp_path):
    original = Database(tmp_path / "old")
    original.upgrade("0012")
    old_repo = Repository(original)
    old_project, old_request = saved_request(old_repo, publishing=False)
    legacy_service = JobService(old_repo)
    old_job = legacy_service.submit_saved_creation(old_project, old_request)
    old_job = legacy_service.queue.cancel(old_job.id)
    copy = Database(tmp_path / "copy")
    copy.path.parent.mkdir()
    with sqlite3.connect(original.path) as source, sqlite3.connect(copy.path) as target:
        source.backup(target)
    original.close()
    copy.upgrade("0013")
    try:
        copied = Repository(copy)
        assert copied.get_job(old_job.id) == old_job and rows(copied, t.publishing_intents) == []
        (copy.store.root / "clips").mkdir()
        clock = Clock()
        jobs = approved_jobs(copied, clock)
        new_job = legacy_download_job(copied, jobs)
        claim = claim_render(jobs.queue, new_job.id)
        register_clip(jobs.queue, claim, 1, b"preserved through rollback")
        new_job = complete_render(jobs.queue, claim)
        publishing = PublishingQueue(copied, clock=clock)
        assert publishing.expand_next() == claim.attempt_id
        reservations = rows(copied, t.publishing_reservations, t.publishing_reservations.c.delivery_id)
        assert len(reservations) == 2
        intent, = rows(copied, t.publishing_intents)
        with copy.engine.begin() as connection:
            assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0013"
            assert not sa.inspect(connection).has_table("publishing_media")
        copy.upgrade("0014")
        assert rows(copied, t.publishing_reservations, t.publishing_reservations.c.delivery_id) == reservations
        assert rows(copied, t.publishing_media) == rows(copied, t.publishing_transfers) == []
        file, = rows(copied, t.publishing_files)
        media_id, transfer_id = new_id(), new_id()
        staged = dict(id=media_id, batch_id=file["batch_id"], asset_id=file["asset_id"], state="ready",
                      process_after_us=time_us(clock()), retain_until_us=time_us(clock() + timedelta(hours=24)))
        transfer = dict(id=transfer_id, media_id=media_id, delivery_id=reservations[0]["delivery_id"],
                        expires_us=time_us(clock() + timedelta(minutes=15)))
        with copy.engine.begin() as connection:
            assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0014"
            connection.execute(t.publishing_media.insert().values(**staged))
            connection.execute(t.publishing_transfers.insert().values(**transfer))
            assert not sa.inspect(connection).has_table("publishing_dispatch")
        copy.upgrade()
        with copy.engine.begin() as connection:
            assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0021"
            assert connection.scalar(sa.select(t.publishing_control.c.paused)) is False
            connection.execute(t.publishing_control.update().values(paused=True))
            operation_id = new_id()
            connection.execute(t.publishing_dispatch.insert().values(
                delivery_id=reservations[0]["delivery_id"], operation_id=operation_id))
            cfg = Config()
            cfg.set_main_option("script_location", str(Path(t.__file__).with_name("migrations")))
            cfg.attributes["connection"] = connection
            command.downgrade(cfg, "0012")
            assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0012"
        assert copied.get_job(old_job.id) == old_job and copied.get_job(new_job.id) == new_job
        assert JobService(copied).submit_saved_creation(old_project, old_request) == old_job
        copy.upgrade()
        assert rows(copied, t.publishing_intents) == [intent]
        assert rows(copied, t.publishing_reservations, t.publishing_reservations.c.delivery_id) == reservations
        assert rows(copied, t.publishing_media) == [{**staged, "claim_id": None, "error_code": None}]
        assert rows(copied, t.publishing_transfers) == [transfer]
        assert rows(copied, t.publishing_control) == [{"id": 1, "paused": True}]
        assert rows(copied, t.publishing_dispatch)[0]["operation_id"] == operation_id
        assert publishing.expand_next() is None
        with copy.engine.begin() as connection:
            assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []
            with pytest.raises(sa.exc.IntegrityError, match="immutable"):
                connection.execute(t.publishing_intents.update().values(request={}))
    finally:
        copy.close()
