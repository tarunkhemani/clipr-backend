"""A used-up ChatGPT limit, a lost login, a database that pauses, and a worker that is restarted."""
from dataclasses import replace
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import pytest
import sqlalchemy as sa

from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.records import JobRequest, ProjectCreate
from app.domain.retry import JobRetryRequest
from app.media.process import run_process
from app.providers.retry import ProviderError
from app.storage.asset_service import AssetService
from app.storage.repository import StoreError
from app.worker.contracts import StageOutput, WorkPlan
from app.worker.queue import JobQueue
from app.worker.runtime import Worker
from app.worker.workflows import creation_status, execute
from test_dialogue_discovery import long_source, wired
from test_dialogue_ranking import saved_job
from test_retries import transient
from test_style_delivery import PREFERENCES
from test_style_review import LINES, scripted_reviews
from test_style_selection import scan_job
from test_worker import Clock, finish, queued, repo


def limit(seconds=None):
    return ProviderError("provider_usage_limit", "Your ChatGPT limit is used up.", stage="model", status=429, retryable=True,
                         retry_after_us=None if seconds is None else int(seconds * 1_000_000))


def failing(repo, error, **settings):
    clock = Clock()
    queue = JobQueue(repo, settings=replace(get_settings(), **settings), clock=clock)
    job = queued(repo, ("only",), queue=queue)
    claim = queue.claim(new_id())
    return clock, queue, job, queue.fail(claim, error), claim


# A used-up limit

def test_a_job_waits_for_the_limit_without_using_its_time_or_its_tries(repo):
    clock, queue, job, waiting, _ = failing(repo, limit(3 * 3600))
    assert get_settings().job_timeout_seconds < 3 * 3600
    assert waiting.state == "queued" and waiting.stages[0].retry_at.timestamp() == pytest.approx(clock.now.timestamp() + 3 * 3600)
    status = creation_status(queue, waiting)
    assert status["status"] == "pending" and status["chatgpt_wait"] == "reset" and "continues by itself" in status["message"]
    # Another job may work meanwhile.
    other = queued(repo, ("other",), queue=queue)
    claim = queue.claim(new_id())
    assert claim.job.id == other.id
    queue.complete(claim, StageOutput())
    clock.advance(3 * 3600 - 1)
    assert queue.claim(new_id()) is None and queue.get_job(job.id).state == "queued"
    clock.advance(1)
    # Three ordinary faults are still allowed after the wait, and the job has its full time left.
    for state in ("queued", "queued", "failed"):
        claim = queue.claim(new_id())
        assert queue.fail(claim, transient()).state == state
        clock.advance(40)


def groq_limit(message="Groq's limit for transcription is used up. 7 of 13 parts are done and saved."):
    return ProviderError("transcription_limit", message, stage="transcription", status=429, retryable=True, retry_after_us=864_000_000)


def test_a_job_also_waits_for_groq(repo):
    error = groq_limit()
    clock, queue, job, waiting, _ = failing(repo, error)
    status = creation_status(queue, waiting)
    assert status["groq_wait"] == "reset" and "chatgpt_wait" not in status and status["message"] == str(error) + " Clipr continues by itself."
    clock.advance(864)
    assert queue.claim(new_id()).job.id == job.id


def test_waiting_for_groq_can_be_switched_off(repo):
    _, queue, _, stopped, _ = failing(repo, groq_limit(), chatgpt_wait_hours=0)
    assert stopped.state == "failed" and creation_status(queue, stopped)["can_retry"]


def test_a_limit_without_a_time_is_asked_again_until_the_longest_wait(repo):
    clock, queue, job, waiting, _ = failing(repo, limit())
    assert creation_status(queue, waiting)["chatgpt_wait"] == "check"
    waits = 0
    while waiting.state == "queued":
        waits += 1
        clock.advance(30 * 60)
        waiting = queue.fail(queue.claim(new_id()), limit())
    assert waits == 12 and waiting.state == "failed"  # six hours
    status = creation_status(queue, waiting)
    assert status["can_retry"] and "Press Retry after it has reset" in status["error"]
    # Retry days later works at once: the clock stood still, and a new wait may follow.
    clock.advance(3 * 86400)
    assert creation_status(queue, repo.get_job(job.id))["can_retry"]
    queue.retry(job.id, JobRetryRequest(expected_attempt_id=waiting.stages[0].attempts[-1].id))
    claim = queue.claim(new_id())
    assert queue.fail(claim, limit()).state == "queued"


@pytest.mark.parametrize("hours,reset", [(0, 60), (6, 7 * 3600)])
def test_a_wait_that_is_off_or_too_long_stops_the_job_but_allows_retry(repo, hours, reset):
    _, queue, _, job, _ = failing(repo, limit(reset), chatgpt_wait_hours=hours)
    assert job.state == "failed" and creation_status(queue, job)["can_retry"]


@pytest.mark.usefixtures("earlier_selection")
@pytest.mark.parametrize("part", ["discovery", "viewer", "rank"])
@pytest.mark.parametrize("hours", [6, 0])
def test_a_limit_during_the_choice_of_moments(scan_job, monkeypatch, part, hours):
    """With waiting on, the clips end up ranked. With waiting off, the job behaves as before."""
    monkeypatch.setenv("CLIPR_CHATGPT_WAIT_HOURS", str(hours))
    get_settings.cache_clear()
    from test_style_review import kind_of
    from test_style_selection import payload
    used_up, refused = [True], []

    def respond(contents, manifest):
        if used_up[0] and kind_of(payload(contents)) == part:
            refused.append(contents)
            raise limit(3600)
        return scripted_reviews(contents, manifest)

    worker, job_id, calls = scan_job(respond, max_clips=3, style_review=True, speech_lines=LINES)
    # The made-up service stands in for ChatGPT.
    worker.queue.settings = replace(worker.queue.settings, chatgpt_wait_hours=hours)
    for _ in range(3):
        worker.run_once()
    job = worker.queue.repository.get_job(job_id)
    if not hours:
        assert finish(worker, job_id).state == ("failed" if part == "discovery" else "partial")
        return
    assert job.state == "queued" and job.stages[2].state == "waiting_retry", job.errors
    before = list(calls)
    used_up[0] = False
    assert not worker.run_once()
    worker.queue.clock.advance(3601)
    job = finish(worker, job_id)
    selection = worker.queue.results(job_id)["selection"].data
    assert job.state == "completed", job.errors
    assert selection["style_review"]["complete"] and selection["style_review"]["ranked"]
    answered = [call for call in before if call not in refused]
    assert len(set(calls)) == len(calls) - len(refused) and all(calls.count(call) == 1 for call in answered)


def test_a_known_limit_is_not_asked_again_by_the_same_step(monkeypatch):
    from types import SimpleNamespace
    from app.worker import style_selection
    sent = []
    context = SimpleNamespace(check=lambda: None, queue=SimpleNamespace(settings=SimpleNamespace(text_provider="codex")))

    def send(context, *args):
        if stopped := getattr(context, "chatgpt_stopped", None):
            raise stopped
        sent.append(args)
        raise limit(60)

    monkeypatch.setattr(style_selection, "send_style_text", send)
    for _ in range(3):
        with pytest.raises(ProviderError):
            style_selection.generate_style_text(context, "request")
    assert len(sent) == 1


@pytest.mark.parametrize("code,tries,slept", [("provider_unavailable", 2, 5), ("provider_rate_limited", 2, 12),
                                              ("provider_connection", 2, 0), ("provider_request_failed", 1, 0)])
def test_a_busy_chatgpt_is_asked_once_more_after_a_pause(monkeypatch, code, tries, slept):
    from types import SimpleNamespace
    from app.worker import style_selection
    sent, pauses = [], []
    context = SimpleNamespace(check=lambda: None, queue=SimpleNamespace(settings=SimpleNamespace(text_provider="codex")))

    def send(*args):
        sent.append(args)
        raise ProviderError(code, "x", retry_after_us=12_000_000 if code == "provider_rate_limited" else None)

    monkeypatch.setattr(style_selection, "send_style_text", send)
    monkeypatch.setattr(style_selection, "pause", lambda _, seconds: pauses.append(seconds))
    with pytest.raises(ProviderError):
        style_selection.generate_style_text(context, "request")
    assert len(sent) == tries and sum(pauses) == slept


# A lost login

@pytest.mark.parametrize("stage", ["import", "transcription"])
@pytest.mark.parametrize("check", [True, False])
def test_a_lost_login_stops_the_job_before_the_long_steps(repo, monkeypatch, stage, check):
    from app.providers import codex_text
    monkeypatch.setattr(codex_text, "signed_out", lambda settings: True)
    reached = []
    monkeypatch.setattr(AssetService, "import_youtube", lambda *a, **k: reached.append("import") or pytest.skip("reached"))
    monkeypatch.setattr("app.worker.workflows.speech", lambda *a, **k: reached.append("transcription") or StageOutput())
    clock = Clock()
    queue = JobQueue(repo, settings=replace(get_settings(), text_provider="codex", check_chatgpt_login=check), clock=clock)
    project = repo.create_project(ProjectCreate(name="Login"))
    job = queue.submit(JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key="login"),
        WorkPlan(workflow="clip_extraction", stages=["import", "transcription", "selection", "render"],
                 parameters={"url": "https://www.youtube.com/watch?v=abcdefghijk", "text_provider": "codex"}))
    worker = Worker(repo, settings=queue.settings)
    worker.queue = queue
    if stage == "transcription":
        queue.complete(queue.claim(new_id()), StageOutput(data={"source_asset_id": new_id()}))
    if not check:
        try:
            worker.run_once()
        except pytest.skip.Exception:
            pass
        assert reached == [stage]
        return
    worker.run_once()
    failed = repo.get_job(job.id)
    assert not reached and failed.state == "failed" and failed.errors[0].code == "provider_authentication"
    status = creation_status(queue, failed)
    assert status["can_retry"] and "signed out of ChatGPT" in status["error"]
    clock.advance(20 * 3600)  # The owner signs in the next day.
    monkeypatch.setattr(codex_text, "signed_out", lambda settings: False)
    queue.retry(job.id, JobRetryRequest(expected_attempt_id=status["retry_attempt_id"]))
    assert queue.claim(new_id()).stage == stage


def test_a_login_refused_by_chatgpt_stops_before_transcription_but_only_once(monkeypatch):
    from types import SimpleNamespace
    from app.worker.workflows import chatgpt_ready
    monkeypatch.setattr("app.providers.codex_text.signed_out", lambda settings: False)

    def context(attempts, code):
        plan = SimpleNamespace(parameters={"text_provider": "codex"}, stages=["import", "transcription", "selection"])
        job = SimpleNamespace(stages=[SimpleNamespace(name="transcription", attempts=[None] * attempts)])
        found = SimpleNamespace(data={"web_search": {"status": "failed", "error_code": code}})
        return SimpleNamespace(claim=SimpleNamespace(plan=plan, job=job, stage="transcription", results={"import": found}),
                               queue=SimpleNamespace(settings=replace(get_settings(), text_provider="codex")))
    with pytest.raises(ProviderError) as caught:
        chatgpt_ready(context(1, "provider_authentication"))
    assert caught.value.code == "provider_authentication"
    chatgpt_ready(context(2, "provider_authentication"))
    with pytest.raises(ProviderError) as caught:  # Every request would be refused, so nothing is transcribed first.
        chatgpt_ready(context(1, "provider_model_unavailable"))
    assert caught.value.code == "provider_model_unavailable" and "CLIPR_CODEX_MODEL" in str(caught.value)
    chatgpt_ready(context(2, "provider_model_unavailable"))
    chatgpt_ready(context(1, "provider_usage_limit"))  # The transcript is made while the limit resets.


# A database that pauses

@pytest.fixture
def hasty(repo):
    """Everything twenty times faster: SQLite gives up after 0.5 s, and a claim lasts 4 s."""
    repo.engine.dispose()

    @sa.event.listens_for(repo.engine, "connect")
    def hurry(connection, _):
        connection.execute("PRAGMA busy_timeout=500")
    return replace(get_settings(), worker_heartbeat_seconds=1, worker_lease_seconds=4, worker_poll_ms=50, retention_enabled=False)


def hold(repo, seconds):
    held = threading.Event()

    def writer():
        connection = sa.create_engine(repo.engine.url).connect()
        connection.exec_driver_sql("BEGIN IMMEDIATE")
        held.set()
        time.sleep(seconds)
        connection.rollback()
        connection.close()
    thread = threading.Thread(target=writer)
    thread.start()
    assert held.wait(5)
    return thread


def test_a_short_database_pause_does_not_restart_a_running_step(repo, hasty):
    runs = []

    def handler(context):
        runs.append(1)
        pause = hold(repo, 2.2)
        context.report_progress(.5)
        run_process([sys.executable, "-c", "import time; time.sleep(3)"], timeout=20)
        pause.join()
        return StageOutput()
    job = queued(repo, ("only",))
    worker = Worker(repo, settings=hasty, handler=handler)
    worker.run_once()
    assert repo.get_job(job.id).state == "completed" and runs == [1]


def test_a_step_is_given_up_once_its_claim_has_really_run_out(repo, hasty):
    def handler(context):
        hold(repo, 7)
        try:
            run_process([sys.executable, "-c", "import time; time.sleep(30)"], timeout=60)
        finally:
            ended.append(time.monotonic())
    ended, started = [], time.monotonic()
    job = queued(repo, ("only",))
    Worker(repo, settings=hasty, handler=handler).run_once()
    assert 3 < ended[0] - started < 9
    assert repo.get_job(job.id).state != "completed"


def test_an_idle_worker_survives_a_database_pause(repo, hasty):
    worker = Worker(repo, settings=hasty, handler=lambda context: StageOutput())
    thread = threading.Thread(target=worker.run, daemon=True)
    thread.start()
    try:
        time.sleep(.3)
        hold(repo, 2).join()
        job = queued(repo, ("only",))
        until = time.monotonic() + 8
        while repo.get_job(job.id).state != "completed" and time.monotonic() < until:
            time.sleep(.1)
        assert thread.is_alive() and repo.get_job(job.id).state == "completed"
    finally:
        worker.request_stop() if hasattr(worker, "request_stop") else None
        thread.join(10)
    assert not thread.is_alive()


# A worker that is restarted

def test_a_stopped_worker_hands_its_step_back_at_once(repo):
    settings = replace(get_settings(), retention_enabled=False)
    running = threading.Event()

    def slow(context):
        if context.claim.stage == "second":
            running.set()
            run_process([sys.executable, "-c", "import time; time.sleep(60)"], timeout=90)
        return StageOutput(data={"from": context.claim.stage})
    job = queued(repo)
    for restart in range(4):  # More often than a crash is allowed to happen.
        running.clear()
        worker = Worker(repo, settings=settings, handler=slow)
        thread = threading.Thread(target=worker.run, daemon=True)
        thread.start()
        assert running.wait(10)
        began = time.monotonic()
        worker.request_stop()
        thread.join(10)
        assert not thread.is_alive() and time.monotonic() - began < 5
        saved = repo.get_job(job.id)
        assert saved.state == "queued" and saved.stages[1].state == "pending"
        assert saved.stages[1].attempts[-1].error.code == "worker_stopped"
        assert saved.stages[0].state == "completed"
    following = Worker(repo, settings=settings, handler=lambda context: StageOutput())
    assert following.run_once() and repo.get_job(job.id).state == "completed"


def test_stopping_does_not_undo_a_cancelled_job(repo):
    queue = JobQueue(repo)
    job = queued(repo, queue=queue)
    claim = queue.claim(new_id())
    queue.cancel(job.id)
    assert queue.hand_back(claim).state == "cancelled"


@pytest.mark.parametrize("name", ["SIGBREAK"] if os.name == "nt" else ["SIGTERM", "SIGINT"])
def test_the_worker_program_ends_by_itself_on_a_signal(repo, name):
    process = subprocess.Popen([sys.executable, "-B", str(Path(__file__).parents[1] / "worker.py")], stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, env={**os.environ, "CLIPR_RETENTION_ENABLED": "false"},
        **({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {}))
    try:
        lines = [process.stdout.readline() for _ in range(1)]
        assert "worker_ready" in lines[0], lines
        time.sleep(1)
        process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else getattr(signal, name))
        rest = process.communicate(timeout=20)[0]
        assert process.returncode == 0 and "worker_stopped" in rest, rest
    finally:
        if process.poll() is None:
            process.kill()
    assert JobQueue(repo).status()["worker_count"] == 0
