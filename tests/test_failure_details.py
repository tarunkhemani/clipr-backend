"""A failed step leaves a private file that says why. The page, the API and the log never show it."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import io
import json
import logging
import subprocess
import sys

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
import sqlalchemy as sa

from app.api.v1 import install_errors
from app.core import failures
from app.core.observability import JsonFormatter, trace_scope
from app.core.settings import get_settings, load_settings
from app.domain.base import new_id
from app.media.errors import MediaError, public_error
from app.media.process import run_supervised
from app.worker.runtime import Worker
from test_worker import queued, repo

SECRET = "gsk_fixture0123456789abcdef"


def saved(root):
    return [json.loads(path.read_text("utf8")) for path in sorted((root / failures.FOLDER).glob("*.json"))]


def run_failing(repo, error, **changes):
    job = queued(repo, stages=("only",))

    def handler(context):
        raise error
    worker = Worker(repo, settings=replace(get_settings(), **changes), handler=handler)
    assert worker.run_once()
    return repo.get_job(job.id)


def test_unexpected_stage_error_is_saved_privately(repo):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("clipr.events")
    logger.addHandler(handler)
    try:
        job = run_failing(repo, PermissionError(13, "The file is open in another program", "clip.mp4"))
    finally:
        logger.removeHandler(handler)
    shown = job.errors[0]
    record, = saved(repo.store.root)
    assert record["job_id"] == job.id and record["stage"] == "only"
    assert record["trace_id"] == shown.trace_id
    error = record["errors"][0]
    assert error["type"] == "PermissionError" and "open in another program" in error["message"]
    assert any(line.startswith("tests/test_failure_details.py:") and line.endswith(" in handler") for line in error["at"])
    public = job.model_dump_json() + stream.getvalue()
    assert "open in another program" not in public and "test_failure_details" not in public


def test_ffmpeg_text_survives_a_friendlier_error(repo):
    def broken():
        try:
            run_supervised([sys.executable, "-c", "import sys; sys.stderr.write('moov atom not found'); sys.exit(1)"])
        except MediaError as error:
            raise MediaError("render_failed", "The clip could not be rendered.") from error
    with pytest.raises(MediaError) as caught:
        broken()
    job = run_failing(repo, caught.value)
    assert job.errors[0].code == "render_failed"
    record, = saved(repo.store.root)
    assert [error.get("code") for error in record["errors"]] == ["render_failed", "process_failed"]
    assert "moov atom not found" in record["errors"][1]["diagnostics"]
    assert "moov atom" not in job.model_dump_json()


def test_a_process_that_runs_too_long_keeps_its_last_words(repo):
    with pytest.raises(MediaError) as caught:
        run_supervised([sys.executable, "-c",
            "import sys, time; sys.stderr.write('frame=12 speed=0.1x'); sys.stderr.flush(); time.sleep(30)"], timeout=3)
    assert caught.value.code == "process_timeout" and "frame=12" in caught.value.diagnostics


def test_a_failed_clip_is_saved_while_its_siblings_are_delivered(repo):
    """clipper.py turns one clip's error into a public message, which is where the reason used to get lost."""
    with failures.failure_scope(repo.store.root, 14, job_id=new_id()), trace_scope(new_id()):
        try:
            raise ValueError("bad picture size")
        except ValueError as error:
            first, again = public_error(error, "clip_render"), public_error(error, "clip_render")
    assert first["code"] == again["code"] == "clip_render_failed" and "bad picture" not in json.dumps(first)
    record, = saved(repo.store.root)  # The same error is written once.
    assert record["stage"] == "clip_render" and record["trace_id"] == first["trace_id"]


def test_nothing_is_written_outside_a_job_or_when_switched_off(repo):
    public_error(ValueError("no job"), "clip_render")
    run_failing(repo, ValueError("off"), failure_details_days=0)
    assert not (repo.store.root / failures.FOLDER).exists()


def test_keys_values_and_transcripts_stay_out(repo, monkeypatch):
    from app.domain.records import JobRequest
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    get_settings.cache_clear()
    text = f"401 for https://user:pw@example.test/v1?key=abc123 Authorization: Bearer {SECRET} token=xyz789 Cookie: SID=secret; HSID=two"
    with failures.failure_scope(repo.store.root, 14):
        failures.record_failure(RuntimeError(text), stage="provider")
        with pytest.raises(sa.exc.StatementError) as sql:
            with repo.engine.connect() as connection:
                connection.execute(sa.text("SELECT * FROM missing WHERE words = :words"), {"words": "spoken line"})
        failures.record_failure(sql.value, stage="storage")
        with pytest.raises(ValueError) as invalid:
            JobRequest.model_validate({"project_id": "spoken line"})
        failures.record_failure(invalid.value, stage="selection")
    written = "".join(path.read_text("utf8") for path in (repo.store.root / failures.FOLDER).iterdir())
    for private in (SECRET, "abc123", "xyz789", "user:pw", "SID=secret", "HSID", "spoken line"):
        assert private not in written, private
    assert "no such table: missing" in written and "project_id" in written and "example.test" in written


def test_files_go_after_fourteen_days_and_nothing_else_does(repo):
    root = repo.store.root
    now = datetime(2027, 1, 20, tzinfo=timezone.utc)
    with failures.failure_scope(root, 14):
        for age in (15, 13):
            failures.record_failure(ValueError(str(age)), stage="render", now=now - timedelta(days=age))
    keep = root / failures.FOLDER / "notes.json"
    keep.write_text("{}", encoding="utf8")
    failures.prune(root, 14, now=now)
    messages = [record["errors"][0]["message"] for record in saved(root) if record]
    assert messages == ["13"] and keep.exists()
    failures.prune(root, 14, now=now + timedelta(days=2))
    assert [path.name for path in (root / failures.FOLDER).iterdir()] == ["notes.json"]


def test_an_idle_worker_removes_old_files(repo):
    with failures.failure_scope(repo.store.root, 14):
        failures.record_failure(ValueError("old"), stage="render", now=datetime.now(timezone.utc) - timedelta(days=15))
    assert not Worker(repo).run_once()
    assert not saved(repo.store.root)


def test_a_repeating_failure_cannot_fill_the_disk(repo, monkeypatch):
    monkeypatch.setattr(failures, "MAX_FILES", 5)
    start = datetime(2027, 1, 1, tzinfo=timezone.utc)
    with failures.failure_scope(repo.store.root, 14):
        for second in range(9):
            failures.record_failure(MediaError("process_failed", "x" * 50_000, diagnostics=f"{second}" + "y" * 50_000),
                                    stage="render", now=start + timedelta(seconds=second))
    files = sorted((repo.store.root / failures.FOLDER).iterdir())
    assert len(files) == 5 and files[0].name.startswith("20270101T000004")
    assert all(path.stat().st_size < 32_000 for path in files)


def test_a_full_disk_does_not_change_the_reported_error(repo, monkeypatch):
    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(failures.os, "open", full)
    job = run_failing(repo, MediaError("render_failed", "The clip could not be rendered."))
    assert job.errors[0].code == "render_failed"


def test_api_storage_errors_are_saved(repo):
    application = FastAPI()
    install_errors(application)

    @application.get("/broken")
    def broken():
        with failures.failure_scope(repo.store.root, 14):
            raise OSError("device not ready")

    @application.middleware("http")
    async def scope(request, call_next):
        with failures.failure_scope(repo.store.root, 14), trace_scope(new_id()):
            return await call_next(request)

    with TestClient(application) as client:
        response = client.get("/broken")
    assert response.status_code == 503 and "device not ready" not in response.text
    record, = saved(repo.store.root)
    assert record["trace_id"] == response.json()["error"]["trace_id"]
    assert "device not ready" in record["errors"][0]["message"]


def test_setting():
    assert load_settings({"CLIPR_ENV_FILE": ""}).failure_details_days == 14
    assert load_settings({"CLIPR_ENV_FILE": "", "CLIPR_FAILURE_DETAILS_DAYS": "0"}).failure_details_days == 0
