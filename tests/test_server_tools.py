"""The programs that look after the server: settings, idle check, backup, restore and alerts. Nothing here reaches AWS."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import runpy
import shutil
import sqlite3
import subprocess

import pytest

from app.domain.records import JobRequest, ProjectCreate
from app.media.errors import MediaError
from app.worker.contracts import WorkPlan
from app.worker.queue import JobQueue
from app.domain.base import new_id
from test_worker import repo

OWNER = Path(__file__).resolve().parents[1] / "deploy" / "owner"
DAY = 86_400_000_000


def tool(name):
    return runpy.run_path(str(OWNER / f"{name}.py"))


def test_the_installer_keeps_what_was_changed_on_the_server():
    settings = tool("configure")["workspace_settings"]
    secret = {"groq": "groq-key", "agentrouter": "router-key"}.__getitem__
    fresh = settings({}, {}, secret)
    assert fresh["CLIPR_CODEX_MODEL"] == "gpt-6-luna" and fresh["CLIPR_STYLE_CLIPS"] == "true"
    live = {**fresh, "CLIPR_CODEX_MODEL": "gpt-6.2-sol", "CLIPR_STYLE_CLIPS": "false", "CLIPR_POST_FINISHED_CLIPS": "false",
            "GROQ_API_KEY": "old-key"}
    again = settings(live, {}, secret)
    assert again == {**live, "GROQ_API_KEY": "groq-key"}
    assert settings(live, {"FREECLIP_CODEX_MODEL": "gpt-6-luna"}, secret)["CLIPR_CODEX_MODEL"] == "gpt-6-luna"
    routed = settings(live, {"FREECLIP_TEXT_PROVIDER": "agentrouter"}, secret)
    assert routed["AGENTROUTER_API_KEY"] == "router-key" and "CLIPR_CODEX_MODEL" not in routed
    assert "AGENTROUTER_API_KEY" not in settings(routed, {"FREECLIP_TEXT_PROVIDER": "codex"}, secret)


def submit(repo, key="first"):
    project = repo.create_project(ProjectCreate(name=key))
    queue = JobQueue(repo)
    return queue, queue.submit(JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key=key),
                               WorkPlan(workflow="clip_extraction", stages=["import", "render"]))


def test_a_release_waits_for_jobs_and_notices_a_changed_queue(repo, tmp_path, capsys):
    main = tool("release_state")["main"]
    database, copy = repo.database.path, tmp_path / "before.sqlite3"
    main("check", database=database)
    main("backup", str(copy), database=database)
    main("compare", str(copy), database=database)
    queue, job = submit(repo)
    with pytest.raises(SystemExit, match="job_queue 1"):
        main("check", database=database)
    with repo.engine.begin() as db:
        db.exec_driver_sql("INSERT INTO publishing_intake (sequence, owner_id, project_id, revision, client_id, key, request_hash,"
                           " request, state, accepted_us, next_check_us, checks) VALUES (1,'owner',?,1,'c','k','h','{}','cancelled',1,1,0)",
                           (job.project_id,))
    with pytest.raises(SystemExit, match="changed during the release: intake"):
        main("compare", str(copy), database=database)


@pytest.fixture
def keys(tmp_path):
    openssl = shutil.which("openssl")
    if not openssl:
        pytest.skip("needs OpenSSL")
    folder = tmp_path / "etc"
    folder.mkdir()
    key = tmp_path / "backup-key.pem"
    subprocess.run([openssl, "req", "-x509", "-newkey", "rsa:3072", "-nodes", "-days", "30", "-subj", "/CN=Freeclip backup",
                    "-keyout", key, "-out", folder / "backup-certificate.pem"], check=True, capture_output=True)
    (folder / "owner-session.env").write_text("CLIPR_PUBLISHING_CREDENTIAL_KEY=private-fixture\n")
    return folder, key


def test_a_backup_can_be_restored_only_whole_and_only_with_the_key(repo, tmp_path, keys):
    backup = tool("backup")
    folder, key = keys
    submit(repo)
    out = tmp_path / "out"
    out.mkdir()
    path = backup["make"](out, database=repo.database.path, settings=folder)
    data = path.read_bytes()
    assert list(out.iterdir()) == [path] and b"private-fixture" not in data and b"SQLite" not in data
    result = backup["restore"](path, key, tmp_path / "back")
    assert (result["projects"], result["jobs"], result["settings"]) == (1, 1, 1)
    assert "private-fixture" in (tmp_path / "back/settings/owner-session.env").read_text()
    with closing(sqlite3.connect(tmp_path / "back/clipr.sqlite3")) as copy, closing(sqlite3.connect(repo.database.path)) as live:
        assert copy.execute("SELECT record FROM jobs").fetchall() == live.execute("SELECT record FROM jobs").fetchall()
    with pytest.raises(ValueError, match="empty folder"):
        backup["restore"](path, key, tmp_path / "back")
    damaged = tmp_path / "damaged"
    damaged.write_bytes(data[:len(data) // 2] + bytes([data[len(data) // 2] ^ 1]) + data[len(data) // 2 + 1:])
    with pytest.raises((subprocess.CalledProcessError, ValueError)):
        backup["restore"](damaged, key, tmp_path / "from-damaged")


def test_an_email_goes_out_once_for_a_lasting_problem_and_once_when_it_is_over():
    decide = tool("watch")["decide"]
    state, sent = {}, []
    broken, both = {"worker": "Stopped."}, {"worker": "Stopped.", "disk": "Full."}
    for minute, problems in enumerate([{}, broken, {}, broken, broken, broken, both, both, broken, {}, {}]):
        state, message = decide(state, problems, 1 + minute * 300_000_000)
        sent.append(message)
    assert [bool(message) for message in sent] == [False, False, False, False, True, False, False, True, True, True, False]
    assert "Stopped." in sent[4] and "Full." in sent[7] and "works again" in sent[9]
    state, first = decide({"seen": ["disk"]}, {"disk": "Full."}, DAY)
    state, soon = decide(state, {"disk": "Full."}, DAY + DAY // 2)
    state, later = decide(state, {"disk": "Full."}, 2 * DAY)
    assert first and not soon and later


def test_the_watch_names_what_only_the_owner_can_end(repo, tmp_path):
    watch = tool("watch")
    now = int(datetime.now(timezone.utc).timestamp() * 1_000_000)
    assert watch["database_problems"](repo.database.path, now) == {}
    queue, job = submit(repo)
    queue.fail(queue.claim(new_id()), MediaError("provider_verification_required", "Verify", stage="import"))
    assert list(watch["database_problems"](repo.database.path, now)) == ["provider_verification_required"]
    assert "session.txt" in watch["database_problems"](repo.database.path, now)["provider_verification_required"]
    note = tmp_path / "last-backup.json"
    assert "no backup" in watch["backup_problems"](note, now)["backup"]
    note.write_text(json.dumps({"made_us": now - DAY}))
    assert watch["backup_problems"](note, now) == {}
    assert "3 days" in watch["backup_problems"](note, now + 2 * DAY)["backup"]
    assert "Only" in watch["disk_problems"](tmp_path, 10 ** 18)["disk"] and not watch["disk_problems"](tmp_path, 1)
    answers = iter(["running healthy", "running unhealthy", "exited", "running"])
    found = watch["container_problems"](lambda *a, **k: subprocess.CompletedProcess(a, 0, next(answers), ""))
    assert list(found) == ["container-worker", "container-publisher-live"]


def test_the_health_question_of_the_worker(repo, monkeypatch):
    from tools import healthy
    monkeypatch.setenv("CLIPR_DATA_DIR", str(repo.store.root))
    assert not healthy.worker()
    JobQueue(repo).touch_worker(new_id())
    assert healthy.worker()


def test_an_older_version_can_open_a_draft_with_a_chosen_language(tmp_path, monkeypatch):
    import uuid
    import sqlalchemy as sa
    from app.core.settings import get_settings
    from app.domain.drafts import ClipDraft, DraftSave
    from app.domain.records import ProjectCreate
    from app.storage import tables as t
    from app.storage.database import Database
    from app.storage.draft_service import DraftService
    from app.storage.repository import Repository
    from tools import ready_older_version
    monkeypatch.setenv("CLIPR_ENV_FILE", "")
    monkeypatch.setenv("CLIPR_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    database = Database(tmp_path)
    database.upgrade()
    repository = Repository(database)
    for language in ("hi-en", None):
        project = repository.create_project(ProjectCreate(name="A video", kind="clips"))
        draft = ClipDraft(kind="clips", url="https://www.youtube.com/watch?v=jNQXAc9IVRw", clip_style="funny", spoken_language=language)
        DraftService(repository).save(project.id, DraftSave(expected_revision=project.current_revision, save_id=uuid.uuid4().hex,
                                                             name="A video", draft=draft))
    assert [ready_older_version.main(), ready_older_version.main()] == [1, 0]
    with database.engine.connect() as connection:
        records = connection.execute(sa.select(t.project_drafts.c.record).order_by(t.project_drafts.c.revision)).scalars().all()
    newest = {record["project"]["id"]: record["draft"] for record in records}
    assert len(records) == 3 and len(newest) == 2  # What was chosen stays in the history.
    assert all("spoken_language" not in draft and draft["clip_style"] == "funny" for draft in newest.values())
    database.close()
    get_settings.cache_clear()
