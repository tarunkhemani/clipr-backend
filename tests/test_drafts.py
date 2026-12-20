"""Draft persistence, concurrent edits and saved-project submission recovery."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest
import sqlalchemy as sa

from app.core.settings import get_settings, initialize_storage
from app.domain.base import new_id
from app.domain.drafts import ClipDraft, DraftSave, ProjectCreationRequest, StoryDraft, TemplateDraft
from app.domain.records import ProjectCreate
from app.storage import tables as t
from app.storage.database import Database
from app.storage.asset_service import AssetService, sha256_file
from app.storage.draft_service import DraftService
from app.storage.job_service import JobService
from app.storage.repository import Repository, StoreError
from app.worker.versions import STYLE_SELECTOR_VERSION

SCRIPT = " ".join(f"word{i}" for i in range(24))
URL = "https://www.youtube.com/watch?v=AbCdEfGhI_1"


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


def save_request(revision=1, *, name="My project", draft=None, save_id=None):
    return DraftSave(expected_revision=revision, save_id=save_id or new_id(), name=name,
        draft=draft or StoryDraft(script=SCRIPT))


def create_saved(repo, *, kind="story", draft=None):
    project = repo.create_project(ProjectCreate(name="My project", kind=kind))
    return DraftService(repo).save(project.id, save_request(draft=draft))


def immutable_records(repo):
    with repo.engine.connect() as connection:
        return connection.execute(sa.select(t.revisions.c.record).order_by(t.revisions.c.project_id, t.revisions.c.revision)).scalars().all()


def test_draft_restart_preserves_incomplete_text_and_existing_snapshots(repo):
    project = repo.create_project(ProjectCreate(name="Start", kind="story"))
    before = immutable_records(repo)
    draft = StoryDraft(script="A half-finished thought\n\n", voice="jenny")
    saved = DraftService(repo).save(project.id, save_request(name="Work in progress", draft=draft))
    assert saved.project.current_revision == saved.draft_revision == 2
    assert immutable_records(repo)[:1] == before
    assert repo.get_revision(project.id, 1).content_hash == repo.get_revision(project.id, 2).content_hash
    root = repo.store.root
    repo.database.close()
    database = Database(root)
    database.upgrade()
    try:
        assert DraftService(Repository(database)).get(project.id) == saved
        with database.engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []
    finally:
        database.close()


def test_custom_device_draft_defers_validation_and_manual_mode_bypasses_style(repo, media):
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    draft = ClipDraft(source_asset_id=source.id, clip_style="custom", audience="  ")
    saved = create_saved(repo, kind="clips", draft=draft)
    project_id = saved.project.id
    settings = replace(get_settings(), style_clips=True)
    jobs = JobService(repo, settings=settings)
    manual = jobs.submit_saved_creation(project_id, ProjectCreationRequest(expected_revision=saved.draft_revision,
                                        idempotency_key="prepare", file_mode=None))
    plan = jobs.queue.plan_for(manual.id)
    assert plan.stages == ["prepare_source"] and not plan.versions
    assert "clip_style" not in plan.parameters and "audience" not in plan.parameters
    assert DraftService(repo).get(project_id).draft == draft

    request = ProjectCreationRequest(expected_revision=manual.revision, idempotency_key="find", file_mode="automatic")
    with pytest.raises(StoreError) as disabled:
        JobService(repo, settings=replace(settings, style_clips=False)).submit_saved_creation(project_id, request)
    assert disabled.value.code == "clip_style_unavailable"
    with pytest.raises(StoreError) as blank:
        jobs.submit_saved_creation(project_id, request)
    assert blank.value.code == "clip_style_audience_required"
    assert len(repo.list_jobs(project_id)) == 1

    draft = draft.model_copy(update={"audience": "  Dry jokes about old cars  ", "file_mode": "automatic"})
    edited = DraftService(repo).save(project_id, save_request(manual.revision, draft=draft))
    request = request.model_copy(update={"expected_revision": edited.draft_revision})
    auto = jobs.submit_saved_creation(project_id, request)
    plan = jobs.queue.plan_for(auto.id)
    assert plan.versions["clip_selector"] == STYLE_SELECTOR_VERSION
    assert plan.parameters["source_asset_id"] == source.id
    assert plan.parameters["audience"] == plan.parameters["clip_audience"] == "Dry jokes about old cars"
    assert plan.parameters["clip_style"] == plan.parameters["effective_clip_style"] == "custom"
    assert DraftService(repo).get(project_id).draft == draft


def test_same_save_receipt_replays_after_newer_edits_and_rejects_changed_input(repo):
    project = repo.create_project(ProjectCreate(name="My project", kind="story"))
    service, request = DraftService(repo), save_request()
    saved = service.save(project.id, request)
    latest = service.save(project.id, save_request(2, draft=StoryDraft(script=SCRIPT + " later")))
    assert service.save(project.id, request) == saved
    assert service.get(project.id) == latest
    with pytest.raises(StoreError) as mismatch:
        service.save(project.id, request.model_copy(update={"name": "Different input"}))
    assert mismatch.value.code == "idempotency_conflict"
    assert len(repo.list_revisions(project.id)) == 3
    with pytest.raises(sa.exc.IntegrityError, match="immutable"):
        with repo.engine.begin() as connection:
            connection.execute(t.project_drafts.update().values(record={}))


def test_competing_draft_saves_have_one_winner_and_preserve_conflict_revision(repo):
    project = repo.create_project(ProjectCreate(name="My project", kind="story"))
    def save(name):
        try:
            return DraftService(repo).save(project.id, save_request(name=name)).project.current_revision
        except StoreError as error:
            return error.code, error.current_revision
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(save, ["First tab", "Second tab"]))
    assert 2 in results and ("revision_conflict", 2) in results
    assert len(repo.list_revisions(project.id)) == 2
    assert DraftService(repo).get(project.id).project.name in {"First tab", "Second tab"}


def test_idempotent_project_creation_is_scoped_and_atomic(repo):
    body, service = ProjectCreate(name="A draft", kind="story"), DraftService(repo)
    with ThreadPoolExecutor(max_workers=2) as pool:
        projects = list(pool.map(lambda _: service.create(body, "browser", "same-key"), range(2)))
    assert projects[0].id == projects[1].id
    assert len(repo.list_projects()) == 1
    assert service.create(body, "another-browser", "same-key").id != projects[0].id
    with pytest.raises(StoreError) as mismatch:
        service.create(ProjectCreate(name="Different", kind="clips"), "browser", "same-key")
    assert mismatch.value.code == "idempotency_conflict"


def test_recent_projects_and_jobs_sort_by_actual_time(repo):
    first = repo.create_project(ProjectCreate(name="First", kind="story"))
    second = repo.create_project(ProjectCreate(name="Second", kind="story"))
    assert [p.id for p in repo.list_projects(limit=1)] == [second.id]
    saved = DraftService(repo).save(first.id, save_request())
    assert [p.id for p in repo.list_projects(limit=1)] == [first.id]
    assert [p.id for p in repo.list_projects(limit=1, offset=1)] == [second.id]
    jobs = JobService(repo)
    old = jobs.submit_saved_creation(first.id, ProjectCreationRequest(expected_revision=2, idempotency_key="old"))
    new = jobs.submit_saved_creation(first.id, ProjectCreationRequest(expected_revision=3, idempotency_key="new"))
    assert repo.list_jobs(first.id)[0].id == new.id
    assert repo.list_jobs(first.id, limit=1, offset=1)[0].id == old.id
    assert saved.draft_revision == 2


@pytest.mark.parametrize("draft", [ClipDraft(), TemplateDraft(), StoryDraft()])
def test_empty_creation_inputs_are_valid_drafts(repo, draft):
    workspace = create_saved(repo, kind=draft.kind, draft=draft)
    assert DraftService(repo).get(workspace.project.id).draft == draft


def test_wrong_type_missing_background_and_oversized_drafts_do_not_advance(repo):
    project = repo.create_project(ProjectCreate(name="My project", kind="story"))
    for draft in [ClipDraft(url=URL), TemplateDraft()]:
        with pytest.raises(StoreError, match="another project type"):
            DraftService(repo).save(project.id, save_request(draft=draft))
    assert repo.get_project(project.id).current_revision == 1
    with pytest.raises(ValidationError):
        StoryDraft(script="x" * 20_001)
    with pytest.raises(ValidationError):
        StoryDraft(voice="unknown")
    template = repo.create_project(ProjectCreate(name="Background", kind="template"))
    with pytest.raises(StoreError, match="Asset not found"):
        DraftService(repo).save(template.id, save_request(draft=TemplateDraft(background_asset_id=new_id())))
    assert repo.get_project(template.id).current_revision == 1


@pytest.mark.parametrize("kind,draft", [("clips", ClipDraft(url=URL)), ("story", StoryDraft(script=SCRIPT))])
def test_submission_uses_open_project_and_exact_revision_without_duplicate_work(repo, kind, draft):
    workspace = create_saved(repo, kind=kind, draft=draft)
    project_id, service = workspace.project.id, JobService(repo)
    request = ProjectCreationRequest(expected_revision=2, idempotency_key="same-request", client_id="browser")
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = list(pool.map(lambda _: service.submit_saved_creation(project_id, request), range(2)))
    assert jobs[0].id == jobs[1].id
    assert jobs[0].project_id == project_id and jobs[0].revision == 3
    assert len(repo.list_projects()) == 1 and len(repo.list_jobs(project_id)) == 1
    before = immutable_records(repo)
    DraftService(repo).save(project_id, save_request(3, draft=draft, name="Later draft"))
    assert service.submit_saved_creation(project_id, request).id == jobs[0].id
    assert service.recover("browser", "same-request", project_id=project_id).revision == 3
    assert immutable_records(repo)[:len(before)] == before
    with pytest.raises(StoreError) as changed:
        service.submit_saved_creation(project_id, request.model_copy(update={"expected_revision": 4}))
    assert changed.value.code == "idempotency_conflict"


def test_competing_new_submissions_guard_revision_and_admission(repo):
    workspace = create_saved(repo)
    def submit(key):
        try:
            return JobService(repo).submit_saved_creation(workspace.project.id,
                ProjectCreationRequest(expected_revision=2, idempotency_key=key)).id
        except StoreError as error:
            return error.code
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(submit, ["first", "second"]))
    assert results.count("revision_conflict") == 1
    assert len(repo.list_jobs(workspace.project.id)) == 1
    with repo.engine.connect() as connection:
        assert connection.execute(sa.select(sa.func.count()).select_from(t.job_admissions)).scalar_one() == 1


def test_narration_occurrences_are_reused_for_unchanged_spoken_script(repo):
    workspace = create_saved(repo)
    service = JobService(repo)
    first = service.submit_saved_creation(workspace.project.id, ProjectCreationRequest(expected_revision=2, idempotency_key="first"))
    original = repo.get_revision(workspace.project.id, first.revision)
    next_job = service.submit_saved_creation(workspace.project.id, ProjectCreationRequest(expected_revision=3, idempotency_key="second"))
    assert repo.get_revision(workspace.project.id, next_job.revision).snapshot.script == original.snapshot.script


def test_legacy_creation_inputs_reopen_without_migrating_or_rewriting_jobs(repo):
    service = JobService(repo)
    job = service.submit_creation("script_video", {"script": SCRIPT, "voice": "aria"})
    original = repo.get_job(job.id)
    workspace = DraftService(repo).get(job.project_id)
    assert workspace.draft == StoryDraft(script=SCRIPT, voice="aria")
    assert workspace.draft_revision is None
    assert repo.get_job(job.id) == original


def test_upgrade_retains_raw_previous_records_and_adds_draft_history(tmp_path):
    database = Database(tmp_path / "old")
    database.upgrade("0011")
    prior = Repository(database)
    project = prior.create_project(ProjectCreate(name="Previous project", kind="story"))
    raw = immutable_records(prior)
    database.upgrade()
    try:
        assert immutable_records(prior) == raw
        assert DraftService(prior).get(project.id).project == project
        with database.engine.connect() as connection:
            assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0012"
    finally:
        database.close()


def test_checked_api_draft_save_conflict_missing_and_submission_recovery(repo, monkeypatch):
    import main
    monkeypatch.setattr(main, "settings", get_settings())
    with TestClient(main.app) as client:
        headers = {"X-Clipr-Client-ID": "review-browser", "Idempotency-Key": "project-creation"}
        body = {"name": "Browser draft", "kind": "story"}
        project = client.post("/api/v1/projects", json=body, headers=headers).json()
        assert client.post("/api/v1/projects", json=body, headers=headers).json()["id"] == project["id"]
        path = f"/api/v1/projects/{project['id']}/draft"
        request = save_request().model_dump(mode="json")
        saved = client.put(path, json=request)
        assert saved.status_code == 200 and saved.json()["project"]["current_revision"] == 2
        assert client.put(path, json=request).json() == saved.json()
        stale = client.put(path, json={**request, "save_id": new_id()})
        assert stale.status_code == 409 and stale.json()["current_revision"] == 2
        creation = {"expected_revision": 2, "idempotency_key": "creation", "client_id": "review-browser"}
        response = client.post(f"/api/v1/projects/{project['id']}/creations", json=creation)
        assert response.status_code == 202 and response.json()["revision"] == 3
        recovered = client.get(f"/api/v1/submissions?key=creation&project_id={project['id']}", headers=headers)
        assert recovered.status_code == 200 and recovered.json()["id"] == response.json()["id"]
        workspace = client.get(path).json()
        assert workspace["draft_revision"] == 2 and workspace["project"]["current_revision"] == 3
        assert client.get(f"/api/v1/projects/{new_id()}/draft").status_code == 404


def test_rejected_admission_keeps_saved_draft_and_no_extra_revision(repo):
    workspace = create_saved(repo)
    settings = replace(get_settings(), local_max_pending_jobs=1)
    service = JobService(repo, settings=settings)
    service.submit_creation("script_video", {"script": SCRIPT, "voice": "guy"})
    with pytest.raises(StoreError):
        service.submit_saved_creation(workspace.project.id, ProjectCreationRequest(expected_revision=2, idempotency_key="full"))
    assert DraftService(repo).get(workspace.project.id) == workspace
    assert repo.list_jobs(workspace.project.id) == []


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    from tools.generate_fixtures import generate
    directory = tmp_path_factory.mktemp("draft-media")
    generate(directory)
    return directory


@pytest.mark.parametrize("automatic", [False, True])
def test_file_draft_mode_reopens_and_survives_rejected_admission(repo, media, automatic):
    asset = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    service = JobService(repo, settings=replace(get_settings(), local_max_pending_jobs=1))
    prior = service.submit_creation("clip_extraction", {"source_asset_id": asset.id}, automatic_file=automatic)
    drafts = DraftService(repo)
    reconstructed = drafts.get(prior.project_id)
    assert reconstructed.draft_revision is None and reconstructed.draft.source_asset_id == asset.id
    assert ("file_mode" in reconstructed.draft.model_dump()) is automatic
    assert reconstructed.draft.file_mode == ("automatic" if automatic else None)
    saved = drafts.save(prior.project_id, save_request(prior.revision, draft=reconstructed.draft))
    creation = ProjectCreationRequest(expected_revision=saved.draft_revision, idempotency_key="file-submit",
                                      file_mode=saved.draft.file_mode)
    with pytest.raises(StoreError) as full:
        service.submit_saved_creation(prior.project_id, creation)
    assert full.value.code == "jobs_busy"
    assert DraftService(repo).get(prior.project_id) == saved
    service.queue.cancel(prior.id)
    # An older client can still choose manual editing by omitting the submission mode.
    manual = service.submit_saved_creation(prior.project_id, ProjectCreationRequest(
        expected_revision=saved.draft_revision, idempotency_key="manual-edit"))
    plan = service.queue.plan_for(manual.id)
    assert plan.parameters["manual_source"] and plan.parameters["source_asset_id"] == asset.id
    assert plan.stages[-1] == "prepare_source" and "file_mode" not in plan.parameters


def test_saved_background_survives_restart_submission_and_retention(repo, media):
    from app.storage.retention_service import RetentionService
    asset = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    workspace = create_saved(repo, kind="template", draft=TemplateDraft(topic="A quiet morning", voice="aria", background_asset_id=asset.id))
    path = repo.asset_path(asset.id)[1]
    before = sha256_file(path)
    job = JobService(repo).submit_saved_creation(workspace.project.id, ProjectCreationRequest(expected_revision=2, idempotency_key="background"))
    assert job.project_id == workspace.project.id and job.revision == 3
    assert asset.id in repo.get_revision(job.project_id, job.revision).snapshot.asset_ids
    assert DraftService(repo).get(job.project_id).draft.background_asset_id == asset.id
    RetentionService(repo).sweep()
    assert path.exists() and sha256_file(path) == before == asset.sha256
    # Recovery remains possible even if a source is later modified on disk.
    path.write_bytes(b"modified fixture")
    assert JobService(repo).submit_saved_creation(workspace.project.id,
        ProjectCreationRequest(expected_revision=2, idempotency_key="background")).id == job.id


def test_nonvideo_or_changed_background_is_rejected_before_work(repo, media):
    audio = AssetService(repo).import_source_path(media / "audio_only.wav")
    project = repo.create_project(ProjectCreate(name="Background", kind="template"))
    with pytest.raises(StoreError, match="video background"):
        DraftService(repo).save(project.id, save_request(draft=TemplateDraft(background_asset_id=audio.id)))
    video = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    saved = DraftService(repo).save(project.id, save_request(draft=TemplateDraft(topic="Topic", background_asset_id=video.id)))
    repo.asset_path(video.id)[1].write_bytes(b"changed fixture")
    with pytest.raises(StoreError) as changed:
        JobService(repo).submit_saved_creation(project.id, ProjectCreationRequest(expected_revision=2, idempotency_key="changed"))
    assert changed.value.code == "asset_changed"
    assert repo.get_project(project.id).current_revision == saved.project.current_revision
    assert repo.list_jobs(project.id) == []
