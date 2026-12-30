"""Retry clocks/caps, truthful remote observations and strict model-output repair."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
import io
import json
from types import SimpleNamespace
import threading

from fastapi.testclient import TestClient
from PIL import Image
import pytest
import requests

from app.core.settings import get_settings, load_settings
from app.domain.base import new_id
from app.domain.records import ErrorDetail, Usage
from app.domain.retry import JobRetryRequest, RetryPolicy
from app.media.errors import JobCancelled, MediaError
from app.providers.model_output import clip_choices, scene_choices, validated_generate
from app.providers.retry import automatic, delay_us, http_status, provider_error, ProviderError, retry_guidance, run
from app.providers.usage import provider_call, request_with_retry, tracked_generate_content, usage_scope
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.narration_service import NarrationService
from app.storage.repository import Repository, StoreError
from app.storage.resource_service import operation, ResourceService
from app.worker.contracts import StageOutput
from app.worker.queue import JobQueue, LeaseLost
from app.worker.runtime import StageContext, Worker
from app.worker.workflows import creation_status, speech
from test_worker import Clock, media, queued, repo


class HTTPFailure(Exception):
    def __init__(self, status, headers=None):
        super().__init__("private response with credential and storage path")
        self.status_code = status
        self.response = SimpleNamespace(status_code=status, headers=headers or {})


def transient(seconds=0):
    return ProviderError("provider_rate_limited", "Rate limited.", status=429, retryable=True, retry_after_us=int(seconds * 1_000_000))


@pytest.mark.parametrize("status,code,retryable", [
    (400, "provider_invalid_request", False), (401, "provider_authentication", False),
    (403, "provider_authentication", False), (404, "provider_model_unavailable", False),
    (408, "provider_timeout", True), (409, "provider_invalid_request", False),
    (413, "provider_invalid_request", False), (422, "provider_invalid_request", False),
    (429, "provider_rate_limited", True), (500, "provider_unavailable", True),
    (501, "provider_request_failed", False), (502, "provider_unavailable", True),
    (503, "provider_unavailable", True), (504, "provider_unavailable", True),
    (505, "provider_request_failed", False),
])
def test_status_classification_is_explicit_and_redacted(status, code, retryable):
    error = provider_error(HTTPFailure(status, {"Retry-After": "2.5"}))
    assert (error.code, error.retryable, http_status(error)) == (code, retryable, status)
    assert error.retry_after_us == (2_500_000 if retryable else None)
    assert "private response" not in json.dumps(error.public()) and str(error) != str(HTTPFailure(status))


def test_errors_do_not_retry_based_on_message_or_local_http_status():
    assert not automatic(provider_error(RuntimeError("503 UNAVAILABLE timeout")))
    local = StoreError("job_time_limit", "Original deadline.", 408)
    assert provider_error(local) is local and http_status(local) is None
    assert not automatic(local)
    assert not provider_error(HTTPFailure(503, {"x-should-retry": "false"})).retryable
    timeout = provider_error(TimeoutError("secret"))
    assert automatic(timeout) and timeout.code == "provider_timeout" and http_status(timeout) is None


def test_typed_downloader_and_sdk_wrappers_preserve_http_guidance():
    inner = HTTPFailure(429, {"retry-after-ms": "3100"})
    wrapper = RuntimeError("untrusted wrapper message")
    wrapper.exc_info = (HTTPFailure, inner, None)
    assert http_status(wrapper) == 429
    assert retry_guidance(wrapper) == 3_100_000
    google = HTTPFailure(503)
    google.details = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "4.5s"}]
    assert retry_guidance(google) == 4_500_000


@pytest.mark.parametrize("value,expected", [("-1", None), ("NaN", None), ("Infinity", None), ("bad", None), ("0", 0), ("1e300", 604_800_000_001)])
def test_retry_after_handles_invalid_and_excessive_values(value, expected):
    assert retry_guidance(HTTPFailure(429, {"retry-after": value})) == expected


def test_http_date_and_exponential_jitter_never_shorten_guidance():
    clock = Clock()
    date = (clock.now + timedelta(seconds=12)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    guidance = retry_guidance(HTTPFailure(503, {"Retry-After": date}), now=clock.now)
    assert 11_000_000 <= guidance <= 12_000_000
    policy = RetryPolicy()
    assert delay_us(policy, 1, transient(), random_value=0) == 500_000
    assert delay_us(policy, 2, transient(), random_value=1) == 2_000_000
    assert delay_us(policy, 999, transient(), random_value=1) == 30_000_000
    assert delay_us(policy, 1, transient(40), random_value=0) == 40_000_000


def test_synchronous_retries_have_a_total_cap_and_respect_guidance():
    ticks, calls, waits = [0.0], [], []
    def wait(seconds):
        ticks[0] += seconds
        waits.append(seconds)
    def request():
        calls.append(ticks[0])
        if len(calls) < 3:
            raise HTTPFailure(503, {"retry-after": "2"})
        return "usable"
    assert run(request, clock=lambda: ticks[0], wait=wait, random_value=0) == "usable"
    assert calls == pytest.approx([0, 2, 4]) and max(waits) <= .1
    calls.clear()
    def fail():
        calls.append(ticks[0])
        raise HTTPFailure(429, {"retry-after": "1e300"})
    with pytest.raises(ProviderError):
        run(fail, clock=lambda: ticks[0], wait=wait)
    assert len(calls) == 1
    with pytest.raises(ProviderError):
        run(lambda: (_ for _ in ()).throw(HTTPFailure(500)), policy=RetryPolicy(max_attempts=2),
            clock=lambda: ticks[0], wait=wait)


def test_retry_settings_reject_unbounded_attempts_repairs_and_backoff():
    for key, value in (("CLIPR_PROVIDER_RETRY_ATTEMPTS", "6"), ("CLIPR_MODEL_REPAIR_ATTEMPTS", "3"),
            ("CLIPR_PROVIDER_RETRY_BASE_MS", "0"), ("CLIPR_PROVIDER_RETRY_MAX_DELAY_SECONDS", "301"),
            ("CLIPR_PROVIDER_RETRY_TIMEOUT_SECONDS", "1801")):
        with pytest.raises(ValueError):
            load_settings({"CLIPR_ENV_FILE": "", key: value})
    with pytest.raises(ValueError):
        load_settings({"CLIPR_ENV_FILE": "", "CLIPR_PROVIDER_RETRY_BASE_MS": "2000", "CLIPR_PROVIDER_RETRY_MAX_DELAY_SECONDS": "1"})


def test_worker_retry_releases_slot_survives_restart_and_preserves_hashes_deadline(repo):
    clock, queue = Clock(), JobQueue(repo)
    queue.clock = clock
    queue.resources.clock = clock
    job = queued(repo, queue=queue)
    first = queue.claim(new_id())
    queue.complete(first, StageOutput(data={"approved": "unchanged"}))
    second = queue.claim(new_id())
    before = repo.get_job(job.id)
    deadline = queue.usage(job.id).execution.deadline_at
    waiting = queue.fail(second, transient(8))
    assert waiting.state == "queued" and waiting.stages[1].state == "waiting_retry"
    assert waiting.stages[1].retry_at == clock.now + timedelta(seconds=8)
    assert waiting.stages[1].input_hash == before.stages[1].input_hash and waiting.input_hash == job.input_hash
    assert queue.status()["active_job_id"] is None and queue.claim(new_id()) is None
    unrelated = queued(repo, ("independent",), queue=queue)
    other = queue.claim(new_id())
    assert other.job.id == unrelated.id
    queue.complete(other, StageOutput())
    reopened = Database(repo.store.root)
    reopened.upgrade()
    try:
        restarted = JobQueue(Repository(reopened), clock=clock, settings=replace(get_settings(), provider_retry_attempts=1))
        assert restarted.claim(new_id()) is None
        clock.advance(8)
        retry = restarted.claim(new_id())
        assert retry.job.retry_policy.max_attempts == 3 and retry.attempt_id != second.attempt_id
        assert retry.results["first"].data == {"approved": "unchanged"}
        assert restarted.complete(retry, StageOutput()).state == "completed"
        assert restarted.usage(job.id).execution.deadline_at == deadline
        with pytest.raises(LeaseLost):
            queue.complete(second, StageOutput())
    finally:
        reopened.close()


def test_transient_stage_attempt_cap_includes_crash_recovery_and_manual_requests(repo):
    clock, queue = Clock(), JobQueue(repo)
    queue.clock = queue.resources.clock = clock
    job = queued(repo, ("only",), queue=queue)
    first = queue.claim(new_id())
    clock.advance(queue.settings.worker_lease_seconds + 1)
    retry = queue.claim(new_id())
    assert len(retry.job.stages[0].attempts) == 2
    assert queue.fail(retry, transient()).state == "queued"
    clock.advance(2)
    final = queue.claim(new_id())
    failed = queue.fail(final, provider_error(HTTPFailure(503)))
    assert failed.state == "failed" and len(failed.stages[0].attempts) == 3
    assert "HTTP 503" in failed.errors[0].message and not failed.errors[0].retryable
    assert failed.errors[0].trace_id == failed.stages[0].attempts[-1].error.trace_id
    assert not creation_status(queue, failed)["can_retry"]
    with pytest.raises(StoreError, match="attempt limit"):
        queue.retry(job.id, JobRetryRequest(expected_attempt_id=final.attempt_id))


def test_waiting_retry_can_cancel_or_expire_without_a_worker(repo):
    clock, queue = Clock(), JobQueue(repo)
    queue.clock = queue.resources.clock = clock
    jobs = []
    for _ in range(2):
        job = queued(repo, ("only",), queue=queue)
        claim = queue.claim(new_id())
        queue.fail(claim, transient(10))
        jobs.append((job, claim))
    deadline = queue.usage(jobs[1][0].id).execution.deadline_at
    assert queue.cancel(jobs[0][0].id).state == "cancelled"
    clock.advance(get_settings().job_timeout_seconds + 1)
    expired = queue.get_job(jobs[1][0].id)
    assert expired.state == "failed" and expired.errors[0].code == "job_time_limit"
    assert queue.usage(expired.id).execution.deadline_at == deadline
    assert queue.claim(new_id()) is None
    with pytest.raises(StoreError):
        queue.retry(jobs[0][0].id, JobRetryRequest(expected_attempt_id=new_id()))


def test_manual_retry_is_atomic_scoped_and_response_loss_does_not_repeat_a_later_failure(repo):
    settings = replace(get_settings(), local_daily_job_limit=1)
    queue = JobQueue(repo, settings=settings)
    job = queued(repo, ("only",), queue=queue)
    claim = queue.claim(new_id())
    error = StoreError("execution_disk_capacity", "Make room, then retry.", 429, retryable=True)
    queue.fail(claim, error)
    deadline = queue.usage(job.id).execution.deadline_at
    request = JobRetryRequest(expected_attempt_id=claim.attempt_id)
    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = list(pool.map(lambda _: queue.retry(job.id, request), range(2)))
    assert replies[0].id == replies[1].id and len([e for e in queue.events(job.id) if e.kind == "retry_requested"]) == 1
    assert queue.usage(job.id).admission.created_at == job.created_at
    second = queue.claim(new_id())
    queue.fail(second, error)
    assert queue.retry(job.id, request).state == "failed"  # Recover first retry, no third action.
    assert len(repo.get_job(job.id).stages[0].attempts) == 2
    assert queue.usage(job.id).execution.deadline_at == deadline
    with pytest.raises(StoreError) as mismatch:
        queue.retry(job.id, JobRetryRequest(expected_attempt_id=new_id()))
    assert mismatch.value.code == "retry_attempt_mismatch"


@pytest.mark.parametrize("error", [HTTPFailure(401), HTTPFailure(404), MediaError("invalid_model_output", "Invalid output.", stage="model"), RuntimeError("503")])
def test_permanent_failures_and_invalid_output_never_automatically_retry(repo, error):
    job = queued(repo, ("only",))
    worker = Worker(repo, handler=lambda context: request_with_retry(lambda receipt: (_ for _ in ()).throw(error), "offline", "fixture"))
    assert worker.run_once() and not worker.run_once()
    failed = repo.get_job(job.id)
    assert failed.state == "failed" and len(failed.stages[0].attempts) == 1
    assert failed.errors[0].retryable is False


def test_retry_preserves_unknown_usage_holds_and_obeys_original_request_budget(repo):
    settings = replace(get_settings(), job_max_provider_calls=1, local_job_cost_reserve_microunits=50)
    queue = JobQueue(repo, settings=settings)
    job = queued(repo, ("only",), queue=queue)
    worker = Worker(repo, settings=settings, handler=lambda context: request_with_retry(
        lambda receipt: (_ for _ in ()).throw(TimeoutError()), "offline", "fixture"))
    assert worker.run_once()
    waiting = repo.get_job(job.id)
    assert waiting.stages[0].state == "waiting_retry"
    # Deterministically make the persisted wait due without touching its deadline.
    clock = Clock()
    clock.now = waiting.stages[0].retry_at
    worker.queue.clock = worker.queue.resources.clock = clock
    assert worker.run_once()
    failed = repo.get_job(job.id)
    assert failed.state == "failed" and failed.errors[0].code == "provider_request_budget"
    usage = worker.queue.usage(job.id)
    assert len(usage.calls) == len(usage.execution.calls) == 1
    assert usage.calls[0].outcome == usage.execution.calls[0].outcome == "unknown"
    assert usage.held_cost_microunits == 50 and not usage.cost_complete


def valid_clip(**updates):
    return {"clip_number": 99, "start_time": 1.1, "end_time": 31.1, "title": "A title", "hook": "The opening.",
        "why_viral": "A clear reason.", "viral_score": 8, "content_type": "story", **updates}


CANDIDATES = [{"start": 1.123456, "end": 31.123456}]
VALID_SCENE = {"scene_id": 99, "text": "Approved words.", "visual_description": "A daylight portrait.",
    "search_queries": ["daylight portrait"], "duration": 3, "mood": "calm"}


@pytest.mark.parametrize("raw", ["{}", '[{"start_time":NaN}]', '[{"start_time":1,"start_time":2}]',
    json.dumps([valid_clip(start_time=True)]), json.dumps([valid_clip(start_time="1.1")]),
    json.dumps([valid_clip(end_time=99)]), json.dumps([valid_clip(title=" ")]),
    json.dumps([valid_clip(secret="extra")]), json.dumps([valid_clip(), valid_clip()]),
    json.dumps([valid_clip()] * 6)])
def test_invalid_selection_has_no_defaulted_coerced_or_invented_intervals(raw):
    with pytest.raises((ValueError, TypeError)):
        clip_choices(raw, CANDIDATES, 40)


@pytest.mark.parametrize("raw", ["[]", "{}", json.dumps([{**VALID_SCENE, "duration": 0}]),
    json.dumps([{**VALID_SCENE, "duration": "3"}]), json.dumps([{**VALID_SCENE, "search_queries": "nature"}]),
    json.dumps([{**VALID_SCENE, "visual_description": ""}]), json.dumps([{**VALID_SCENE, "path": "../file"}])])
def test_invalid_scene_plan_is_not_filled_with_guessed_defaults(raw):
    with pytest.raises((ValueError, TypeError)):
        scene_choices(raw, 6)


def test_strict_repair_returns_real_candidate_bounds_and_uses_one_extra_request(repo):
    calls = []
    def generate(contents):
        calls.append(contents)
        return SimpleNamespace(text="bad JSON" if len(calls) == 1 else json.dumps([valid_clip()]))
    result = validated_generate(generate, prompt="original approved candidates", stage="selection",
        validate=lambda raw: clip_choices(raw, CANDIDATES, 40))
    assert len(calls) == 2
    assert result[0]["clip_number"] == 1 and result[0]["start_time"] == CANDIDATES[0]["start"]
    assert "original approved candidates" in calls[1] and "bad JSON" in calls[1]
    assert scene_choices(json.dumps([VALID_SCENE, VALID_SCENE]), 1)[0]["duration"] == .5


@pytest.mark.parametrize("response", ["bad JSON", None, "[]"])
def test_malformed_model_output_has_a_strict_repair_cap(repo, response):
    calls = []
    def generate(contents):
        calls.append(contents)
        return SimpleNamespace(text=response)
    with pytest.raises(MediaError) as failure:
        validated_generate(generate, prompt="private prompt", stage="scene_planning", validate=lambda raw: scene_choices(raw, 6))
    assert failure.value.code == "invalid_model_output" and len(calls) == 2
    assert "private prompt" not in json.dumps(failure.value.public())


def test_excessive_model_output_and_transport_errors_do_not_trigger_repairs(repo):
    for response in ("a" * 65_537, "é" * 40_000):
        with pytest.raises(MediaError) as failure:
            validated_generate(lambda contents: SimpleNamespace(text=response), prompt="input", stage="script", validate=lambda raw: raw)
        assert failure.value.code == "model_response_too_large"
    with pytest.raises(HTTPFailure):
        validated_generate(lambda contents: (_ for _ in ()).throw(HTTPFailure(503)), prompt="input", stage="selection", validate=lambda raw: raw)


def test_model_repair_reservation_survives_crash_and_transient_retry(repo):
    clock, queue = Clock(), JobQueue(repo)
    queue.clock = queue.resources.clock = clock
    job = queued(repo, ("only",), queue=queue)
    first = queue.claim(new_id())
    context = StageContext(queue, first, threading.Event())
    assert context.reserve_model_repair()
    clock.advance(queue.settings.worker_lease_seconds + 1)
    second = queue.claim(new_id())
    assert second.job.stages[0].model_repair_count == 1
    assert not StageContext(queue, second, threading.Event()).reserve_model_repair()
    assert queue.fail(second, transient()).state == "queued"
    clock.advance(2)
    third = queue.claim(new_id())
    calls = []
    with usage_scope(StageContext(queue, third, threading.Event())):
        with pytest.raises(MediaError) as failure:
            validated_generate(lambda contents: (calls.append(contents) or SimpleNamespace(text="bad")),
                prompt="private prompt", stage="selection", validate=lambda raw: clip_choices(raw, CANDIDATES, 40))
    assert failure.value.code == "invalid_model_output" and len(calls) == 1
    assert len([e for e in queue.events(job.id) if e.kind == "model_repair"]) == 1
    assert "private prompt" not in json.dumps([e.model_dump(mode="json") for e in queue.events(job.id)])


def test_all_gemini_attempts_disable_sdk_retries_and_record_usage(repo, monkeypatch):
    settings = replace(get_settings(), provider_retry_base_ms=1)
    calls = []
    def generate(**kwargs):
        calls.append(kwargs)
        assert kwargs["config"].http_options.retry_options.attempts == 1
        if len(calls) == 1:
            raise HTTPFailure(503)
        return SimpleNamespace(text="valid", usage_metadata=SimpleNamespace(
            prompt_token_count=9, candidates_token_count=2, thoughts_token_count=3))
    with operation(repo, "model", settings=settings) as execution:
        result = tracked_generate_content(lambda: SimpleNamespace(models=SimpleNamespace(generate_content=generate)), model="offline", contents="input")
    assert result.text == "valid" and len(calls) == 2
    usage = ResourceService(repo).usage(execution.id)
    assert [c.outcome for c in usage.calls] == ["failed", "completed"]
    assert usage.calls[-1].usage.input_units == 9 and usage.calls[-1].usage.unit == "tokens"
    assert usage.calls[-1].usage.output_units == 5


def test_worker_chunk_retry_reuses_successful_immutable_windows(repo, monkeypatch):
    from test_speech_chunks import ChunkProvider
    from tools.generate_fixtures import generate
    # Use the chunk suite's precise six-second PCM fixture without live ASR.
    import wave
    path = repo.store.root / "uploads" / "owned-input.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        # Each part sounds different, or the saved reply for one would answer for another.
        stream.writeframes(b"".join((i // 100).to_bytes(2, "little") for i in range(96000)))
    source = AssetService(repo).import_source_path(path)
    provider = ChunkProvider(fail=[2_250_000])
    import app.storage.speech_service as service
    monkeypatch.setattr(service, "GroqTranscriptionProvider", lambda: provider)
    job = queued(repo, ("only",))
    worker = Worker(repo, handler=lambda context: speech(context, source.id))
    assert worker.run_once()
    waiting = repo.get_job(job.id)
    assert waiting.state == "queued" and waiting.stages[0].state == "waiting_retry"
    failed_ids = list(waiting.transcription_ids)
    assert sorted(call.source_start_us for call in provider.calls) == [0, 2_250_000, 4_500_000]  # Two at a time.
    provider.fail.clear()
    clock = Clock()
    clock.now = waiting.stages[0].retry_at
    worker.queue.clock = worker.queue.resources.clock = clock
    assert worker.run_once()
    completed = repo.get_job(job.id)
    assert completed.state == "completed" and [call.source_start_us for call in provider.calls[3:]] == [2_250_000]
    assert all(record_id in completed.transcription_ids for record_id in failed_ids)
    assert AssetService(repo).resolve(source.id)[1].read_bytes() == path.read_bytes()


def test_public_retry_requires_the_failed_attempt_and_exposes_waiting_events(repo, monkeypatch):
    import main
    monkeypatch.setattr(main, "settings", get_settings())
    queue = JobQueue(repo)
    job = queued(repo, ("only",))
    claim = queue.claim(new_id())
    queue.fail(claim, StoreError("execution_disk_capacity", "Make room, then retry.", 429, retryable=True))
    with TestClient(main.app) as client:
        assert client.get("/api/v1/capabilities").json()["job_retry"] is True
        assert client.post(f"/api/v1/jobs/{job.id}/retry").status_code == 422
        assert client.post(f"/api/v1/jobs/{job.id}/retry", json={"expected_attempt_id": new_id()}).status_code == 409
        body = {"expected_attempt_id": claim.attempt_id}
        accepted = client.post(f"/api/v1/jobs/{job.id}/retry", json=body)
        assert accepted.status_code == 202 and accepted.json()["state"] == "queued"
        status = client.post(f"/retry/{job.id}", json=body)
        assert status.status_code == 202 and status.json()["status"] == "pending" and status.json()["retry_at"]
        assert len([e for e in client.get(f"/api/v1/jobs/{job.id}/events").json() if e["kind"] == "retry_requested"]) == 1
        assert client.post(f"/cancel/{job.id}").json()["status"] == "cancelled"
        assert client.post(f"/api/v1/jobs/{job.id}/retry", json=body).json()["state"] == "cancelled"


def test_partial_narration_bytes_are_never_appended_or_published_on_retry(repo):
    from test_narration import Provider, request
    source = repo.store.root / "uploads" / "fixture.wav"
    import wave
    with wave.open(str(source), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(b"\0\0" * 16000)
    provider, paths = Provider(source), []
    original = provider.synthesize
    def synthesize(req, path):
        paths.append(path)
        if len(paths) == 1:
            path.write_bytes(b"partial, invalid media")
            raise TimeoutError("offline dropped connection")
        assert path != paths[0] and not path.exists()
        return original(req, path)
    provider.synthesize = synthesize
    with operation(repo, "narration", settings=replace(get_settings(), provider_retry_base_ms=1)) as execution:
        narration = NarrationService(repo, provider).create(request("Go, go!"))
    assert narration.outcome == "aligned" and len(paths) == 2
    assert AssetService(repo).resolve(narration.audio_asset_id)[1].read_bytes() == source.read_bytes()
    assert not any(path.exists() for path in paths)
    calls = ResourceService(repo).usage(execution.id).calls
    assert [call.outcome for call in calls] == ["unknown", "completed"]


def test_retrying_image_transport_closes_and_discards_each_response(repo, monkeypatch):
    import image_generator
    body = io.BytesIO()
    Image.new("RGB", (24, 48), "green").save(body, format="JPEG")
    frames, calls = [], []
    class Response:
        def __init__(self, status):
            self.status_code, self.headers, self.closed = status, {}, False
        def __enter__(self): return self
        def __exit__(self, *args): self.closed = True
        def raise_for_status(self):
            if self.status_code != 200:
                raise requests.HTTPError("private URL", response=self)
        def iter_content(self, chunk_size):
            yield body.getvalue()
    def get(*args, **kwargs):
        calls.append(kwargs)
        response = Response(503 if len(calls) == 1 else 200)
        frames.append(response)
        return response
    monkeypatch.setattr(image_generator.requests, "get", get)
    output = repo.store.root / "uploads" / "image.jpg"
    with operation(repo, "image", settings=replace(get_settings(), provider_retry_base_ms=1)) as execution:
        assert image_generator.generate_ai_image("green background", str(output), 24, 48)
    assert output.read_bytes() == body.getvalue() and len(calls) == 2 and all(response.closed for response in frames)
    assert [call.outcome for call in ResourceService(repo).usage(execution.id).calls] == ["failed", "completed"]


def test_cancel_during_synchronous_backoff_stops_before_another_request(repo, monkeypatch):
    from app.providers import retry
    calls = []
    cancelled = threading.Event()
    def check():
        if cancelled.is_set(): raise JobCancelled()
    monkeypatch.setattr(retry, "check_execution", check)
    def fail():
        calls.append(True)
        raise HTTPFailure(503)
    with pytest.raises(JobCancelled):
        run(fail, wait=lambda seconds: cancelled.set())
    assert len(calls) == 1


def test_cancellation_racing_retry_scheduling_never_enqueues_more_work(repo):
    queue = JobQueue(repo)
    job = queued(repo, ("only",))
    claim = queue.claim(new_id())
    barrier = threading.Barrier(2)
    def fail():
        barrier.wait(3)
        try: return queue.fail(claim, transient())
        except JobCancelled: return None
    def cancel():
        barrier.wait(3)
        return queue.cancel(job.id)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(fail), pool.submit(cancel)]
        [item.result(5) for item in pending]
    job = repo.get_job(job.id)
    if job.state == "running":
        job = queue.finish_cancelled(claim)
    assert job.state == "cancelled" and queue.claim(new_id()) is None
    assert len(job.stages[0].attempts) == 1


def test_missing_provider_configuration_is_validated_before_observing_a_request(repo):
    from app.core.providers import get_genai_client
    get_genai_client.cache_clear()
    with operation(repo, "model") as execution:
        with pytest.raises(ProviderError) as failure:
            tracked_generate_content(get_genai_client, model="unconfigured", contents="input")
    assert failure.value.code == "provider_configuration"
    assert ResourceService(repo).usage(execution.id).calls == []


def test_retry_publication_fence_checks_lease_at_commit(repo, monkeypatch):
    clock, queue = Clock(), JobQueue(repo)
    queue.clock = queue.resources.clock = clock
    job = queued(repo, ("only",), queue=queue)
    claim = queue.claim(new_id())
    previous = queue._event
    def expire(*args, **kwargs):
        previous(*args, **kwargs)
        clock.advance(queue.settings.worker_lease_seconds + 1)
    monkeypatch.setattr(queue, "_event", expire)
    with pytest.raises(LeaseLost):
        queue.fail(claim, transient())
    assert repo.get_job(job.id).state == "running"
    assert not [event for event in queue.events(job.id) if event.kind == "retry_scheduled"]


def test_manual_retry_cannot_create_a_new_deadline_when_execution_metadata_is_missing(repo):
    from app.storage import tables as tables
    queue = JobQueue(repo)
    job = queued(repo, ("only",))
    claim = queue.claim(new_id())
    queue.fail(claim, StoreError("execution_disk_capacity", "Retry after freeing space.", 429, retryable=True))
    with repo.engine.begin() as connection:
        connection.execute(tables.executions.delete().where(tables.executions.c.id == job.id))
    with pytest.raises(StoreError) as error:
        queue.retry(job.id, JobRetryRequest(expected_attempt_id=claim.attempt_id))
    assert error.value.code == "execution_missing" and repo.get_job(job.id).state == "failed"
    with repo.engine.connect() as connection:
        assert connection.execute(tables.executions.select().where(tables.executions.c.id == job.id)).first() is None


def test_failed_analysis_does_not_treat_preserved_input_as_a_partial_result_after_retries(repo, media):
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    queue, clock = JobQueue(repo), Clock()
    queue.clock = queue.resources.clock = clock
    job = queued(repo, ("only",), queue=queue)
    for _ in range(job.retry_policy.max_attempts):
        claim = queue.claim(new_id())
        current = queue.complete(claim, StageOutput(artifact_ids=[source.id], errors=[ErrorDetail(**transient().public())],
            data={"outcome": "failed"}))
        if current.state == "queued":
            clock.now = current.stages[0].retry_at
    assert current.state == "failed" and not current.artifact_ids and current.errors[0].code == "provider_retry_limit"
    assert current.stages[0].artifact_ids == [source.id]
    assert AssetService(repo).resolve(source.id)[0] == source


@pytest.mark.parametrize("change", ["image", "agentrouter", "agentrouter_transport"])
def test_model_configuration_and_response_version_are_captured_for_retry(repo, change):
    from app.providers.model_output import OUTPUT_VERSION
    from app.storage.job_service import JobService
    from app.worker.workflows import execute
    settings = get_settings()
    if change in {"agentrouter", "agentrouter_transport"}:
        settings = replace(settings, text_provider="agentrouter", agentrouter_model="first-account-model")
        changed = (replace(settings, agentrouter_model="second-account-model") if change == "agentrouter"
                   else replace(settings, agentrouter_transport="codex"))
    else:
        changed = replace(settings, image_model="changed")
    job = JobService(repo, settings=settings).submit_creation("script_video", {"script": "Go, go!", "voice": "guy"})
    plan = JobQueue(repo).plan_for(job.id)
    assert plan.parameters["image_model"] == settings.image_model
    assert (plan.parameters["text_provider"], plan.parameters["text_model"]) == (settings.text_provider, settings.text_model)
    if change == "agentrouter_transport":
        assert plan.parameters["agentrouter_transport"] == "chat"
    assert plan.parameters["model_output_version"] == OUTPUT_VERSION
    worker = Worker(repo, settings=changed, handler=execute)
    assert worker.run_once()
    assert repo.get_job(job.id).errors[0].code == "worker_configuration_changed"
    assert not worker.queue.usage(job.id).calls
