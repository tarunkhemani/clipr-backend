"""Public stops, joined capacity, fenced late results and durable recovery."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import sys
import threading
import time

from fastapi.testclient import TestClient
import pytest
import sqlalchemy as sa

from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.records import ErrorDetail, JobRequest, Usage
from app.media.errors import JobCancelled, MediaError
from app.media.process import run_process
from app.providers.usage import provider_call
from app.storage import tables as t
from app.storage.asset_service import AssetService, sha256_file
from app.storage.database import Database
from app.storage.job_service import JobService
from app.storage.repository import Repository, StoreError
from app.storage.resource_service import ResourceService, capacity, operation
from app.worker.contracts import StageOutput
from app.worker.queue import JobQueue, LeaseLost
from app.worker.runtime import Worker
from app.worker.workflows import creation_status
from test_worker import Clock, media, narrated_job, queued, repo, saved


def wait_for(function, seconds=8):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = function()
        if value:
            return value
        time.sleep(.02)
    raise AssertionError("Cancellation fixture did not reach its expected state")


def test_queued_cancel_releases_admission_and_replay_never_starts_work(repo):
    queue = JobQueue(repo)
    job = queued(repo, queue=queue)
    before = [s.input_hash for s in job.stages]
    cancelled = queue.cancel(job.id)
    assert cancelled.state == "cancelled" and cancelled.cancel_requested_at
    assert [s.state for s in cancelled.stages] == ["cancelled", "cancelled"]
    assert [s.input_hash for s in cancelled.stages] == before
    assert not any(s.attempts for s in cancelled.stages)
    assert queue.cancel(job.id) == cancelled
    replay = queue.submit(JobRequest(project_id=job.project_id, revision=1, kind="analysis", idempotency_key="fixture"), queue.plan_for(job.id))
    assert replay == cancelled and queue.claim(new_id()) is None
    assert queue.usage(job.id).admission.state == "released"
    assert queue.usage(job.id).execution is None  # No invented execution history.
    assert [e.kind for e in queue.events(job.id)] == ["queued", "cancel_requested", "cancelled"]
    assert creation_status(queue, cancelled)["status"] == "cancelled"


def test_cancel_and_claim_are_atomic_across_independent_connections(repo):
    other = Database(repo.store.root)
    other.upgrade()
    try:
        queues = [JobQueue(repo), JobQueue(Repository(other))]
        job = queued(repo, stages=("only",))
        barrier = threading.Barrier(2)
        def claim():
            barrier.wait()
            return queues[0].claim(new_id())
        def cancel():
            barrier.wait()
            return queues[1].cancel(job.id)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.submit(claim), pool.submit(cancel)
            claimed, stopped = first.result(5), second.result(5)
        if claimed:
            assert stopped.state == "running" and stopped.cancel_requested_at
            with pytest.raises(JobCancelled):
                queues[0].complete(claimed, StageOutput())
            queues[0].finish_cancelled(claimed)
        else:
            assert stopped.state == "cancelled"
        assert queues[0].claim(new_id()) is None
        assert repo.get_job(job.id).state == "cancelled"
        assert len(repo.get_job(job.id).stages[0].attempts) <= 1
    finally:
        other.close()


@pytest.mark.parametrize("result", ["empty", "no_candidates", "failure", "partial"])
def test_checkpoint_cancellation_dominates_late_success_partial_and_failure(repo, media, result):
    queue, entered, release = JobQueue(repo), threading.Event(), threading.Event()
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    job = queued(repo, stages=("only",))
    def handler(context):
        entered.set()
        assert release.wait(8)
        if result == "failure":
            raise RuntimeError("private-provider-diagnostic")
        if result == "partial":
            detail = ErrorDetail(**MediaError("item_failed", "An item failed.").public())
            return StageOutput(artifact_ids=[source.id], errors=[detail])
        return StageOutput(no_candidates=result == "no_candidates")
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(Worker(repo, handler=handler).run_once)
        try:
            assert entered.wait(5)
            stopping = queue.cancel(job.id)
            assert stopping.state == "running" and queue.claim(new_id()) is None
            assert queue.cancel(job.id) == stopping
            assert queue.usage(job.id).admission.state == "reserved"
        finally:
            release.set()
        assert pending.result(5)
    stopped = repo.get_job(job.id)
    assert stopped.state == stopped.stages[0].state == stopped.stages[0].attempts[0].state == "cancelled"
    assert stopped.errors == stopped.artifact_ids == [] and stopped.outcome is None
    assert queue.usage(job.id).admission.state == "released"
    assert queue.usage(job.id).execution.state == "cancelled"
    assert source.sha256 == sha256_file(AssetService(repo).resolve(source.id)[1])
    assert [e.kind for e in queue.events(job.id)] == ["queued", "claimed", "cancel_requested", "cancelled"]


def test_cancellation_while_waiting_issues_no_provider_request_and_releases_stage(repo):
    settings = replace(get_settings(), provider_concurrency=1)
    queue, job = JobQueue(repo, settings=settings), queued(repo, stages=("only",))
    calls = []
    def handler(context):
        with provider_call("offline", "must-not-start"):
            calls.append(context.claim.attempt_id)
        return StageOutput()
    with operation(repo, "api-provider", settings=settings), capacity("provider"), ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(Worker(repo, settings=settings, handler=handler).run_once)
        wait_for(lambda: repo.get_job(job.id).waiting_for == "provider")
        queue.cancel(job.id)
        assert pending.result(5)
        assert ResourceService(repo).status().active_provider_calls == 1  # The API still owns this slot.
    stopped = repo.get_job(job.id)
    assert stopped.state == "cancelled" and stopped.waiting_for is None
    assert calls == queue.usage(job.id).calls == queue.usage(job.id).execution.calls == []
    assert queue.status()["active_job_id"] is None
    assert all(e.kind != "resumed" for e in queue.events(job.id))


def test_public_cancellation_stops_and_reaps_the_owned_process_tree(repo, tmp_path):
    heartbeat = tmp_path / "child-heartbeat"
    child = "import pathlib,sys,time\np=pathlib.Path(sys.argv[1])\nwhile True:\n p.write_text(str(time.monotonic()))\n time.sleep(.02)"
    parent = "import subprocess,sys,time\nsubprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]])\ntime.sleep(30)"
    queue, job = JobQueue(repo), queued(repo, stages=("only",))
    def handler(context):
        run_process([sys.executable, "-c", parent, child, str(heartbeat)], timeout=30, cancel=threading.Event())
        return StageOutput()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(Worker(repo, handler=handler).run_once)
        wait_for(heartbeat.exists)
        started = time.monotonic()
        queue.cancel(job.id)
        assert pending.result(5) and time.monotonic() - started < 4
    before = heartbeat.read_bytes()
    time.sleep(.2)
    assert heartbeat.read_bytes() == before
    assert repo.get_job(job.id).state == "cancelled"
    assert ResourceService(repo).status().active_renders == 0
    assert queue.status()["active_job_id"] is None


@pytest.mark.parametrize("priced", [False, True])
def test_running_transport_stays_joined_counted_and_preserves_uncertain_or_late_usage(repo, priced):
    entered, release = threading.Event(), threading.Event()
    settings = replace(get_settings(), worker_heartbeat_seconds=1, worker_lease_seconds=3,
        job_timeout_seconds=2, provider_concurrency=1, local_job_cost_reserve_microunits=20)
    queue = JobQueue(repo, settings=settings)
    job = queued(repo, stages=("only",), queue=queue)
    def handler(context):
        with provider_call("offline", "late-transport") as receipt:
            entered.set()
            assert release.wait(10)
            if priced:
                receipt.report(cost_microunits=7, currency="USD", request_id="offline-receipt")
            else:
                raise RuntimeError("unconfirmed-remote-result")
        return StageOutput()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(Worker(repo, settings=settings, handler=handler).run_once)
        try:
            assert entered.wait(5)
            deadline = queue.usage(job.id).execution.deadline_at
            queue.cancel(job.id)
            uncertain = queue.usage(job.id)
            assert uncertain.calls[0].outcome == uncertain.execution.calls[0].outcome == "unknown"
            assert uncertain.held_cost_microunits == 20 and uncertain.cost_complete is False
            # Both the original execution deadline and initial lease pass while
            # the joined request remains counted and its stage stays exclusive.
            time.sleep(3.3)
            assert not pending.done() and queue.claim(new_id()) is None
            assert ResourceService(repo).status().active_provider_calls == 1
            assert queue.usage(job.id).execution.deadline_at == deadline
            with operation(repo, "other-api", settings=settings):
                with pytest.raises(StoreError) as caught:
                    with provider_call("offline", "must-not-start"):
                        raise AssertionError("A second transport started")
            assert caught.value.code == "provider_busy"
        finally:
            release.set()
        assert pending.result(5)
    stopped, usage = repo.get_job(job.id), queue.usage(job.id)
    assert stopped.state == usage.execution.state == "cancelled"
    assert stopped.artifact_ids == stopped.export_ids == stopped.errors == []
    assert usage.admission.state == "released"
    assert usage.calls[0].outcome == usage.execution.calls[0].outcome == ("completed" if priced else "unknown")
    assert usage.known_cost_microunits == usage.execution.known_cost_microunits == (7 if priced else 0)
    assert usage.held_cost_microunits == (0 if priced else 20)
    assert usage.cost_complete is priced
    assert ResourceService(repo).status().active_provider_calls == 0


def test_cancelled_worker_crash_is_reconciled_without_requeue_or_resetting_deadline(repo):
    clock = Clock()
    queue = JobQueue(repo, clock=clock)
    job = queued(repo, stages=("only",), queue=queue)
    old = queue.claim(new_id())
    call = queue.provider_started(old, "offline", "crash")
    deadline = queue.usage(job.id).execution.deadline_at
    queue.cancel(job.id)
    clock.advance(31)
    other = Database(repo.store.root)
    other.upgrade()
    try:
        restarted = JobQueue(Repository(other), clock=clock)
        assert restarted.claim(new_id()) is None
        stopped = restarted.repository.get_job(job.id)
        assert stopped.state == "cancelled" and stopped.stages[0].attempts[0].state == "cancelled"
        assert len(stopped.stages[0].attempts) == 1
        assert restarted.usage(job.id).execution.deadline_at == deadline
        for action in (lambda: queue.heartbeat(old), lambda: queue.complete(old, StageOutput()), lambda: queue.fail(old, RuntimeError())):
            with pytest.raises(LeaseLost):
                action()
        queue.provider_finished(old, call.id, "completed", Usage(provider="offline", model="crash", cost_microunits=9, currency="USD"))
        assert restarted.usage(job.id).known_cost_microunits == 9
        assert restarted.repository.get_job(job.id).state == "cancelled"
        assert "recovered" not in [e.kind for e in restarted.events(job.id)]
    finally:
        other.close()


def test_repeated_cancel_reconciles_an_expired_stop_without_a_replacement_worker(repo):
    clock = Clock()
    queue = JobQueue(repo, clock=clock)
    job = queued(repo, stages=("only",), queue=queue)
    queue.claim(new_id())
    assert queue.cancel(job.id).state == "running"
    requested = repo.get_job(job.id).cancel_requested_at
    clock.advance(31)
    stopped = queue.cancel(job.id)
    assert stopped.state == "cancelled" and stopped.cancel_requested_at == requested
    assert [e.kind for e in queue.events(job.id)] == ["queued", "claimed", "cancel_requested", "cancelled"]
    assert queue.usage(job.id).admission.state == "released"


@pytest.mark.parametrize("route,field", [("/api/v1/jobs/{id}", "state"), ("/status/{id}", "status")])
def test_status_poll_reconciles_expired_cancellation_and_keeps_unknown_cost_hold(repo, monkeypatch, route, field):
    import main
    import app.api.v1 as api
    clock = Clock()
    settings = replace(get_settings(), local_job_cost_reserve_microunits=20)
    queue = JobQueue(repo, settings=settings, clock=clock)
    job = queued(repo, stages=("only",), queue=queue)
    claim = queue.claim(new_id())
    queue.provider_started(claim, "offline", "interrupted")
    stopping = queue.cancel(job.id)
    deadline = queue.usage(job.id).execution.deadline_at
    clock.advance(31)
    monkeypatch.setattr(main, "settings", get_settings())
    monkeypatch.setattr(main, "JobQueue", lambda repository, **kwargs: queue)
    monkeypatch.setattr(api, "JobQueue", lambda repository, **kwargs: queue)
    with TestClient(main.app) as client:
        reply = client.get(route.format(id=job.id))
        assert reply.status_code == 200 and reply.json()[field] == "cancelled"
    stopped = repo.get_job(job.id)
    assert stopped.cancel_requested_at == stopping.cancel_requested_at
    assert len(stopped.stages[0].attempts) == 1 and stopped.stages[0].attempts[0].state == "cancelled"
    usage = queue.usage(job.id)
    assert usage.calls[0].outcome == "unknown" and usage.held_cost_microunits == 20
    assert usage.cost_complete is False and usage.admission.state == "released"
    assert usage.execution.deadline_at == deadline
    assert [e.kind for e in queue.events(job.id)] == ["queued", "claimed", "cancel_requested", "cancelled"]


@pytest.mark.parametrize("outcome", ["completed", "partial", "failed"])
def test_cancel_of_terminal_work_preserves_valid_outputs_and_original_outcome(repo, media, outcome):
    queue = JobQueue(repo)
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    job = queued(repo, stages=("only",))
    claim = queue.claim(new_id())
    error = MediaError("item_failed", "An item failed.")
    if outcome == "failed":
        original = queue.fail(claim, error)
    else:
        original = queue.complete(claim, StageOutput(artifact_ids=[source.id], errors=[ErrorDetail(**error.public())] if outcome == "partial" else []))
    events = queue.events(job.id)
    assert queue.cancel(job.id) == original and queue.events(job.id) == events
    assert repo.get_job(job.id).cancel_requested_at is None
    assert source.sha256 == sha256_file(AssetService(repo).resolve(source.id)[1])


def test_cancel_after_narration_preserves_validated_checkpoints_original_and_restart(repo, media, monkeypatch):
    job, source, provider = narrated_job(repo, media, monkeypatch)
    worker = Worker(repo)
    assert worker.run_once() and worker.run_once()
    checkpoint = worker.queue.results(job.id)["narration"]
    before = repo.get_job(job.id)
    stopped = worker.queue.cancel(job.id)
    assert stopped.state == "cancelled" and stopped.narration_ids == before.narration_ids
    assert [s.input_hash for s in stopped.stages] == [s.input_hash for s in before.stages]
    assert [s.state for s in stopped.stages] == ["completed", "completed", "cancelled"]
    other = Database(repo.store.root)
    other.upgrade()
    try:
        restarted = Worker(Repository(other))
        assert not restarted.run_once()
        assert restarted.queue.results(job.id)["narration"] == checkpoint
        for asset_id in checkpoint.artifact_ids:
            assert AssetService(restarted.queue.repository).resolve(asset_id)[1].is_file()
        assert provider.calls == 1
        assert source.sha256 == sha256_file(AssetService(restarted.queue.repository).resolve(source.id)[1])
    finally:
        other.close()


@pytest.mark.parametrize("kind", ["preview", "export"])
@pytest.mark.parametrize("point", ["rendered", "registration"])
def test_cancelled_render_cannot_publish_late_export_or_download(repo, media, monkeypatch, kind, point):
    import app.storage.preview_service as previews
    project_id, revision, source = saved(repo, media)
    job = JobService(repo).submit(JobRequest(project_id=project_id, revision=2, kind=kind,
        sequence_id=revision.snapshot.sequences[0].id, idempotency_key="cancel-publication"))
    worker = Worker(repo)
    assert worker.run_once()
    if point == "rendered":
        original = previews.render_preview
        def stop(*args, **kwargs):
            result = original(*args, **kwargs)
            worker.queue.cancel(job.id)
            return result
        monkeypatch.setattr(previews, "render_preview", stop)
    else:
        original = worker.queue.record_export
        def stop(*args, **kwargs):
            worker.queue.cancel(job.id)
            return original(*args, **kwargs)
        monkeypatch.setattr(worker.queue, "record_export", stop)
    assert worker.run_once()
    assert repo.get_job(job.id).state == "cancelled"
    assert repo.list_exports(project_id) == []
    assert not list(repo.store.root.joinpath("clips").glob("*.mp4"))
    assert not list(repo.store.root.joinpath("tmp").iterdir())
    assert source.sha256 == sha256_file(AssetService(repo).resolve(source.id)[1])


def test_late_narration_registration_cannot_publish_a_cache_record(repo, media, monkeypatch):
    job, source, provider = narrated_job(repo, media, monkeypatch)
    worker = Worker(repo)
    assert worker.run_once()
    original = repo.register_narration
    def late(*args, **kwargs):
        worker.queue.cancel(job.id)
        return original(*args, **kwargs)
    monkeypatch.setattr(repo, "register_narration", late)
    assert worker.run_once()
    assert repo.get_job(job.id).state == "cancelled" and provider.calls == 1
    with repo.engine.connect() as connection:
        assert connection.execute(sa.select(sa.func.count()).select_from(t.narrations)).scalar_one() == 0
    assert repo.get_job(job.id).narration_ids == []
    assert not list(repo.store.root.joinpath("tmp").iterdir())
    assert source.sha256 == sha256_file(AssetService(repo).resolve(source.id)[1])


def test_generic_asset_registration_cannot_add_a_late_download_alias(repo, media):
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    job = queued(repo, stages=("only",))
    def handler(context):
        context.queue.cancel(job.id)
        context.repository.register_asset(source, AssetService(repo).resolve(source.id)[1], alias=("short", job.id, 0))
        return StageOutput(artifact_ids=[source.id])
    assert Worker(repo, handler=handler).run_once()
    assert repo.get_job(job.id).state == "cancelled"
    with pytest.raises(StoreError) as caught:
        repo.resolve_alias("short", job.id)
    assert caught.value.code == "asset_missing"
    assert source.sha256 == sha256_file(AssetService(repo).resolve(source.id)[1])


def test_public_cancel_returns_stopping_then_cancelled_and_survives_api_restart(repo, monkeypatch):
    import main
    monkeypatch.setattr(main, "settings", get_settings())
    queue, entered, release = JobQueue(repo), threading.Event(), threading.Event()
    job = queued(repo, stages=("only",))
    def handler(context):
        entered.set()
        assert release.wait(10)
        return StageOutput()
    with TestClient(main.app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        assert client.get("/api/v1/capabilities").json()["job_cancellation"] is True
        pending = pool.submit(Worker(repo, handler=handler).run_once)
        try:
            assert entered.wait(5)
            reply = client.post(f"/api/v1/jobs/{job.id}/cancel")
            assert reply.status_code == 202 and reply.json()["cancel_requested_at"]
            assert reply.json()["state"] == "running"
            assert client.post(f"/cancel/{job.id}").status_code == 202
            status = client.get(f"/status/{job.id}").json()
            assert status["status"] == "processing" and status["cancel_requested_at"]
            assert client.get("/health").status_code == 200
        finally:
            release.set()
        assert pending.result(5)
    with TestClient(main.app) as client:
        reply = client.post(f"/api/v1/jobs/{job.id}/cancel")
        assert reply.status_code == 200 and reply.json()["state"] == "cancelled"
        assert client.get(f"/status/{job.id}").json()["status"] == "cancelled"
        assert [e["kind"] for e in client.get(f"/api/v1/jobs/{job.id}/events").json()] == ["queued", "claimed", "cancel_requested", "cancelled"]
        attempt_id = client.get(f"/api/v1/jobs/{job.id}").json()["stages"][0]["attempts"][-1]["id"]
        stopped_retry = client.post(f"/api/v1/jobs/{job.id}/retry", json={"expected_attempt_id": attempt_id})
        assert stopped_retry.status_code == 409 and stopped_retry.json()["error"]["code"] == "job_cancelled"
        assert client.post(f"/api/v1/jobs/{new_id()}/cancel").status_code == 404
        assert client.get(f"/api/v1/jobs/{job.id}/cancel").status_code == 405


def test_late_execution_usage_is_idempotent_and_cannot_replace_confirmed_price(repo):
    service = ResourceService(repo)
    with operation(repo, "offline-priced-call"):
        with provider_call("offline", "confirmed-price") as receipt:
            receipt.report(cost_microunits=11, currency="USD")
        from app.storage.resource_service import current_execution
        execution_id = current_execution().id
    call = service.usage(execution_id).calls[0]
    assert service.provider_finished(call.id, call.outcome, call.usage, call.error_code) == call
    with pytest.raises(StoreError) as caught:
        service.provider_finished(call.id, "completed", Usage(provider="offline", model="confirmed-price", cost_microunits=0, currency="USD"), None)
    assert caught.value.code == "provider_usage_conflict"
    assert service.usage(execution_id).known_cost_microunits == 11
