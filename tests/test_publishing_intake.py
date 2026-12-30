"""Intake promotion, bounded waits and migration on disposable stores."""
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
import sqlite3
from types import SimpleNamespace

from alembic import command
from alembic.config import Config
import pytest

from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.drafts import ClipDraft, DraftSave, ProjectCreationRequest
from app.domain.records import ProjectCreate, Provenance
from app.storage import publishing_intake, tables as t
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.draft_service import DraftService
from app.storage.job_service import JobService
from app.storage.publishing_intake import PublishingIntake
from app.storage.publishing_originals import attach_original
from app.storage.repository import Repository, StoreError
from app.storage.resource_service import ResourceService
from app.worker.queue import JobQueue
from test_publishing_access import IdentityFixture, connect, owner_client
from test_publishing_queue import ACCOUNTS, URL, Clock, media_fixture, repo, rows

GIB = 1024 ** 3
MISSING_URL = "https://www.youtube.com/watch?v=AbCdEfGhI_2"


def simulate(repo, key, *, url=URL):
    project = repo.create_project(ProjectCreate(name=key, kind="clips"))
    draft = DraftService(repo).save(project.id, DraftSave(expected_revision=1, save_id=new_id(), name=key,
        draft=ClipDraft(url=url, include_gameplay=False, max_clips=1)))
    request = ProjectCreationRequest.model_validate(dict(expected_revision=draft.draft_revision, idempotency_key=key,
        publishing=dict(enabled=True, destinations=[ACCOUNTS[1].model_dump()], simulation=dict(
            confirmed=True, rights_confirmed=True, reels_public=True, review_first=False, interval_minutes=60,
            metadata=dict(visibility="public", made_for_kids=False, contains_synthetic_media=True,
                          text=dict(title="Queue fixture", description="Offline queue fixture", language="en",
                                    reel_caption="Reel caption"))))))
    return project.id, request


def bind(repo):
    asset, path = media_fixture(repo, b"queue fixture", provenance=Provenance(origin="upload"))
    repo.register_asset(asset, path)
    attach_original(repo, "owner", asset.id, rights_confirmed=True, url=URL)


@pytest.fixture
def intake(repo, monkeypatch):
    clock = Clock()
    with owner_client(repo, IdentityFixture(), simulation=True) as client:
        connect(client, "instagram")
    settings = replace(get_settings(), youtube_max_bytes=6 * GIB, job_max_bytes=13 * GIB,
                       local_max_storage_bytes=20 * GIB)
    monkeypatch.setattr("app.storage.admission_service.shutil", SimpleNamespace(
        disk_usage=lambda _: SimpleNamespace(free=32 * GIB)))
    return PublishingIntake(JobQueue(repo, settings=settings, clock=clock))


def test_storage_pressure_preserves_order_and_job_clock(repo, intake, monkeypatch):
    bind(repo)
    clock = intake.queue.clock
    monkeypatch.setattr(ResourceService, "stored_media_bytes", lambda _: 20 * GIB)
    a = intake.enqueue("owner", *simulate(repo, "a"))
    b = intake.enqueue("owner", *simulate(repo, "b"))
    assert intake.promote_next() is None
    blocked = intake.get("owner", a.sequence)
    assert (blocked.state, blocked.reason) == ("waiting_storage", "job_storage_limit")
    assert intake.get("owner", b.sequence) == b
    assert rows(repo, t.jobs) == rows(repo, t.job_admissions) == rows(repo, t.executions) == []
    monkeypatch.setattr(ResourceService, "stored_media_bytes", lambda _: 6 * GIB)
    assert intake.promote_next() is None
    clock.now += timedelta(minutes=1)
    a_id = intake.promote_next()
    assert a_id and a_id == intake.get("owner", a.sequence).job_id
    assert not rows(repo, t.executions)
    claim = intake.queue.claim(new_id())
    assert claim.job.id == a_id
    assert intake.queue.usage(a_id).execution.started_at == clock.now > a.accepted_at
    assert intake.get("owner", b.sequence) == b
    assert intake.promote_next() is None


def test_missing_original_and_cancel_release_next_link(repo, intake):
    bind(repo)
    a = intake.enqueue("owner", *simulate(repo, "missing", url=MISSING_URL))
    b = intake.enqueue("owner", *simulate(repo, "cancelled"))
    c = intake.enqueue("owner", *simulate(repo, "live-next"))
    assert intake.cancel("owner", b.sequence) == intake.cancel("owner", b.sequence)
    with pytest.raises(StoreError, match="Queued link not found"):
        intake.get("another-owner", c.sequence)
    job_id = intake.promote_next()
    assert job_id and job_id == intake.get("owner", c.sequence).job_id
    assert intake.get("owner", a.sequence).state == "needs_original"
    assert intake.get("owner", b.sequence).state == "cancelled"
    assert len(rows(repo, t.jobs)) == 1


def test_intake_limit_and_changed_creation_key(repo, intake):
    constrained = PublishingIntake(JobQueue(repo, settings=replace(intake.queue.settings, local_max_pending_jobs=1)))
    project, request = simulate(repo, "retry")
    accepted = constrained.enqueue("owner", project, request)
    assert constrained.enqueue("owner", project, request) == accepted
    changed = request.model_copy(update={"expected_revision": request.expected_revision + 1})
    with pytest.raises(StoreError) as conflict:
        constrained.enqueue("owner", project, changed)
    assert conflict.value.code == "idempotency_conflict"
    with pytest.raises(StoreError) as full:
        constrained.enqueue("owner", *simulate(repo, "full"))
    assert full.value.code == "intake_full"


def test_interrupted_commit_rolls_back_job_and_recovers_after_restart(repo, intake, monkeypatch):
    bind(repo)
    a = intake.enqueue("owner", *simulate(repo, "recover"))

    def interrupted(connection, sequence, job_id):
        assert connection.scalar(t.jobs.select().where(t.jobs.c.id == job_id))
        raise RuntimeError("Interrupted before recording job ID")

    with monkeypatch.context() as patch:
        patch.setattr(publishing_intake, "record_job", interrupted)
        with pytest.raises(RuntimeError, match="Interrupted before recording job ID"):
            intake.promote_next()
    assert intake.get("owner", a.sequence) == a
    assert rows(repo, t.jobs) == rows(repo, t.job_admissions) == rows(repo, t.publishing_intents) == []
    with closing(Database(repo.store.root)) as reopened:
        reopened.upgrade()
        recovered = PublishingIntake(JobQueue(Repository(reopened), settings=intake.queue.settings, clock=intake.queue.clock))
        job_id = recovered.promote_next()
        assert job_id and recovered.get("owner", a.sequence).job_id == job_id
        assert recovered.promote_next() is None
        assert len(rows(repo, t.jobs)) == len(rows(repo, t.job_admissions)) == len(rows(repo, t.publishing_intents)) == 1


def test_cancel_during_source_validation_fences_the_job(repo, intake, monkeypatch):
    bind(repo)
    a = intake.enqueue("owner", *simulate(repo, "cancel-during-check"))
    resolve = AssetService.resolve

    def cancel_before_admission(service, *args, **kwargs):
        resolved = resolve(service, *args, **kwargs)
        assert intake.cancel("owner", a.sequence).state == "cancelled"
        return resolved

    monkeypatch.setattr(AssetService, "resolve", cancel_before_admission)
    assert intake.promote_next() is None
    assert rows(repo, t.jobs) == rows(repo, t.job_admissions) == rows(repo, t.publishing_intents) == []


def test_bounded_wait_releases_tail(repo, intake, monkeypatch):
    bind(repo)
    monkeypatch.setattr(publishing_intake, "MAX_CAPACITY_CHECKS", 1)
    monkeypatch.setattr(ResourceService, "stored_media_bytes", lambda _: 20 * GIB)
    a = intake.enqueue("owner", *simulate(repo, "first"))
    b = intake.enqueue("owner", *simulate(repo, "second"))
    assert intake.promote_next() is None
    intake.queue.clock.now += timedelta(minutes=1)
    assert intake.promote_next() is None
    assert intake.get("owner", a.sequence).state == "failed"
    assert intake.get("owner", b.sequence).state == "waiting_storage"


@pytest.mark.parametrize("cancelled", [True, False])
def test_terminal_job_releases_the_next_request(repo, intake, cancelled):
    bind(repo)
    a = intake.enqueue("owner", *simulate(repo, "a"))
    b = intake.enqueue("owner", *simulate(repo, "b"))
    a_job = intake.promote_next()
    assert a_job and intake.get("owner", a.sequence).job_id == a_job
    claim = intake.queue.claim(new_id())
    if cancelled:
        intake.queue.cancel(a_job)
        intake.queue.finish_cancelled(claim)
    else:
        intake.queue.fail(claim, StoreError("fixture_failure", "Simulated terminal failure."))
    assert repo.get_job(a_job).state == ("cancelled" if cancelled else "failed")
    b_job = intake.promote_next()
    assert b_job and b_job == intake.get("owner", b.sequence).job_id
    assert not rows(repo, t.publishing_deliveries)


def test_upgrade_copy_of_0019_keeps_jobs_and_rollback_preserves_intake(tmp_path):
    with closing(Database(tmp_path / "old")) as old, closing(Database(tmp_path / "copy")) as copied:
        old.upgrade("0019")
        repo = Repository(old)
        project, request = simulate(repo, "old")
        job = JobService(repo).submit_saved_creation(project, request.model_copy(update={"publishing": None}))
        copied.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(old.path)) as source, closing(sqlite3.connect(copied.path)) as target:
            source.backup(target)
        copied.upgrade()
        migrated = Repository(copied)
        intake = PublishingIntake(JobQueue(migrated))
        queued = intake.enqueue("owner", *simulate(migrated, "new"))
        assert migrated.get_job(job.id) == job
        with copied.engine.begin() as connection:
            assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0021"
            config = Config()
            config.set_main_option("script_location", str(Path(t.__file__).with_name("migrations")))
            config.attributes["connection"] = connection
            command.downgrade(config, "0019")
            assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0019"
        assert migrated.get_job(job.id) == job
        copied.upgrade()
        assert intake.get("owner", queued.sequence) == queued
        with copied.engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []


def test_a_link_keeps_its_place_before_links_added_later(repo, intake):
    bind(repo)
    clock, jobs = intake.queue.clock, JobService(repo, settings=intake.queue.settings)
    jobs.queue.clock = clock

    def direct(name):
        clock.now += timedelta(seconds=1)
        return jobs.submit_creation("clip_extraction", {"url": MISSING_URL}, idempotency_key=name)
    first = direct("first")
    clock.now += timedelta(seconds=1)
    link = intake.enqueue("owner", *simulate(repo, "instagram"))
    later = direct("later")
    assert intake.promote_next() is None  # The first job came before it.
    claim = intake.queue.claim(new_id())
    assert claim.job.id == first.id and intake.promote_next() is None
    intake.queue.fail(claim, StoreError("x", "x"))
    clock.now += timedelta(minutes=1)
    promoted = intake.promote_next()
    assert promoted == intake.get("owner", link.sequence).job_id
    assert intake.queue.claim(new_id()).job.id == promoted and repo.get_job(later.id).state == "queued"
