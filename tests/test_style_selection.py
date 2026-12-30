"""Style selection uses the real job queue and text usage adapter with an offline SDK."""
from contextlib import closing
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import sqlalchemy as sa

from app.core.settings import get_settings
from app.domain.clip_scan import ClipScanLimits
from app.domain.dialogue_discovery import STYLE_CUT_VERSION
from app.domain.hashing import digest
from app.media.probe import binary
from app.media.process import run_process
from app.storage import tables
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.repository import Repository
from app.worker import style_selection
from app.worker.queue import SELECTION_PARTS
from app.worker.runtime import Worker
from app.worker.versions import workflow_versions
from test_dialogue_discovery import SOURCE_LINES, long_payload, long_source, wired
from test_dialogue_ranking import saved_job
from test_retries import HTTPFailure
from test_worker import Clock, finish, repo


pytestmark = pytest.mark.usefixtures("earlier_selection")


class WorkerStopped(BaseException):
    pass


def model_reply(contents, text):
    return SimpleNamespace(text=text, usage_metadata=SimpleNamespace(prompt_token_count=len(contents) // 4,
                                                                     candidates_token_count=31))


def payload(contents):
    return json.loads(contents[contents.index("\n{") + 1:])


def stored_parts(worker, job_id):
    with worker.queue.engine.connect() as connection:
        return connection.execute(sa.select(tables.job_queue.c.results).where(
            tables.job_queue.c.job_id == job_id)).scalar_one().get(SELECTION_PARTS, {})


@pytest.mark.parametrize("mode", ["covered_transcript", "shortlist"])
def test_local_style_requests_preserve_the_single_pass_inputs(mode, repo, wired, long_source, tmp_path, monkeypatch):
    import main

    client, _, speech = wired
    if mode == "covered_transcript":
        short = tmp_path / "short.mp4"
        run_process([binary("ffmpeg"), "-v", "error", "-i", str(long_source), "-t", "23", "-c", "copy", str(short)], timeout=20)
        source = AssetService(repo).import_source_path(short)
        monkeypatch.setattr(AssetService, "import_youtube", lambda *_: source)
        speech.body = json.dumps(long_payload(SOURCE_LINES[:2])).encode()
    # Exercise the two byte-limit branches with the same deterministic speech and audio fixtures.
    monkeypatch.setattr("analyzer.PASSAGE_DATA_BYTES", 1500)
    monkeypatch.setattr(style_selection, "ClipScanLimits", lambda: ClipScanLimits(focus_bytes=420))
    monkeypatch.setenv("CLIPR_SINGLE_PASS_CLIPS", "true")
    monkeypatch.setenv("CLIPR_WHOLE_TRANSCRIPT_CLIPS", "false")
    monkeypatch.setenv("CLIPR_TEXT_PROVIDER", "gemini")
    controls, styled = [], []

    def baseline(contents, **kwargs):
        controls.append(json.loads(contents.split("\nPassages:\n", 1)[1]))
        return model_reply(contents, "[]")

    def discovery(*, contents, **kwargs):
        styled.append(payload(contents))
        return model_reply(contents, "[]")

    monkeypatch.setattr("analyzer.generate_text", baseline)
    monkeypatch.setattr("app.providers.text_generation.get_genai_client",
                        lambda: SimpleNamespace(models=SimpleNamespace(generate_content=discovery)))
    options = dict(min_duration_seconds=5, max_duration_seconds=35, include_captions=False, include_gameplay=False)
    results = []
    for enabled in (False, True):
        monkeypatch.setenv("CLIPR_STYLE_CLIPS", str(enabled).lower())
        get_settings.cache_clear()
        monkeypatch.setattr(main, "settings", get_settings())
        job = saved_job(client, **options)
        worker = Worker(repo)
        assert finish(worker, job["id"]).outcome == "no_candidates"
        results.append(worker.queue.results(job["id"])["selection"].data)

    control, candidate = results
    passages, = controls
    assert control["passage_review"]["mode"] == mode
    expected = [{"id": index, "rows": [p["lines"][0][0], p["lines"][-1][0]],
                 **({"audio": p["audio"]} if "audio" in p else {})} for index, p in enumerate(passages, 1)]
    assert bool([cue for cue in expected if "audio" in cue]) == (mode == "shortlist")
    receipt = candidate["discovery"]
    assert receipt["complete"]
    assert len(styled) == len(receipt["batches"])
    assert (len(styled) == 1) == (mode == "covered_transcript")
    offered = {}
    for request in styled:
        first, last = request["lines"][0][0], request["lines"][-1][0]
        assert request.get("passages", []) == [cue for cue in expected if cue["rows"][0] <= last and first <= cue["rows"][1]]
        offered.update({row: text for row, _, text in request["lines"]})
    assert set(offered) == set(receipt["examined_focus"]) == set(range(1, receipt["total_lines"] + 1))
    assert all(offered[row] == text for passage in passages for row, _, text in passage["lines"])
    assert candidate["passage_review"]["audio"] == control["selection_source"]["audio"]
    parts = stored_parts(worker, job["id"])
    saved_passages = parts[style_selection.PASSAGE_INPUTS_KEY]["data"]
    manifest = parts[style_selection.MANIFEST_KEY]["data"]
    assert manifest["passage_inputs_hash"] == candidate["passage_review"]["input_hash"] == digest(saved_passages)


@pytest.fixture
def scan_job(repo, wired, monkeypatch):
    client, _, speech = wired
    monkeypatch.setenv("CLIPR_STYLE_CLIPS", "true")
    monkeypatch.setenv("CLIPR_TEXT_PROVIDER", "gemini")
    get_settings.cache_clear()
    recorded = []

    def setup(respond, *, min_duration_seconds=1, max_clips=1, style_cuts=True, style_review=False,
              fan_viewer=True, speech_lines=None, focus_bytes=230, **settings):
        monkeypatch.setattr(style_selection, "ClipScanLimits", lambda: ClipScanLimits(focus_bytes=focus_bytes))
        monkeypatch.setattr("app.storage.job_service.workflow_versions", lambda workflow, settings:
                            workflow_versions(workflow, settings, style_cuts=style_cuts, style_review=style_review,
                                              fan_viewer=fan_viewer))
        if speech_lines is not None:
            speech.body = json.dumps(long_payload(speech_lines)).encode()
        for key, value in settings.items():
            monkeypatch.setenv("CLIPR_" + key.upper(), str(value))
        if settings:
            get_settings.cache_clear()
        worker = Worker(repo, settings=replace(get_settings(), **settings))
        worker.queue.clock = Clock()
        job = saved_job(client, clip_style="funny", max_clips=max_clips, min_duration_seconds=min_duration_seconds, max_duration_seconds=35,
                        include_gameplay=False, include_captions=False)
        job_id = job["id"]

        def generate_content(*, contents, config, **kwargs):
            parts = stored_parts(worker, job_id)
            manifest = parts[style_selection.MANIFEST_KEY]["data"]
            assert manifest["limits"]["output_tokens"] == config.max_output_tokens
            assert len(contents.encode("utf-8")) <= manifest["limits"]["request_bytes"]
            recorded.append(contents)
            return model_reply(contents, respond(contents, manifest))

        monkeypatch.setattr("app.providers.text_generation.get_genai_client",
                            lambda: SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
        assert worker.run_once() and worker.run_once()
        return worker, job_id, recorded

    return setup


@pytest.mark.parametrize("style_cuts", [False, True], ids=["scan-only-plan", "cut-plan"])
def test_restart_after_batch_two_restores_reply_and_occurrences(scan_job, repo, monkeypatch, style_cuts):
    def respond(contents, manifest):
        offered = payload(contents)
        if offered["focus"][0] != manifest["batches"][-1]["focus"][0]:
            return "[]"
        row, _, text = next(line for line in offered["lines"] if line[0] == offered["focus"][-1])
        proposal = {"setup": row, "anchor": row, "payoff": row, "quote": text, "reason": "A concrete reveal.",
                    "needs_media": False}
        return json.dumps([proposal])

    worker, job_id, calls = scan_job(respond, style_cuts=style_cuts)
    generate_text = style_selection.generate_text

    def kill_after_receipt(*args, **kwargs):
        response = generate_text(*args, **kwargs)
        if len(calls) == 2:
            raise WorkerStopped()
        return response

    monkeypatch.setattr(style_selection, "generate_text", kill_after_receipt)
    with pytest.raises(WorkerStopped):
        worker.run_once()
    parts = stored_parts(worker, job_id)
    original_manifest = parts[style_selection.MANIFEST_KEY]
    assert sum(key.startswith(style_selection.REQUEST_PREFIX) for key in parts) == 1
    assert sum(key.startswith(style_selection.REPLY_PREFIX) for key in parts) == 2
    assert [call.outcome for call in worker.queue.usage(job_id).calls if call.stage == "selection"] == ["completed", "completed"]

    worker.queue.clock.advance(worker.queue.settings.worker_lease_seconds + 1)
    with closing(Database(repo.store.root)) as database:
        restarted = Worker(Repository(database))
        restarted.queue.clock = worker.queue.clock
        finished = finish(restarted, job_id)
        assert finished.errors[0].code == "clip_style_review_unavailable"
        selection = restarted.queue.results(job_id)["selection"]
        discovery = selection.data["discovery"]
        manifest = original_manifest["data"]
        assert stored_parts(restarted, job_id)[style_selection.MANIFEST_KEY] == original_manifest
        assert discovery["complete"] and discovery["missing_focus"] == []
        assert discovery["examined_focus"] == manifest["eligible"]
        assert len(calls) == len(set(calls)) == manifest["minimum_discovery_requests"]
        assert discovery["batches"][0]["reused"]
        assert not discovery["batches"][1]["reused"]  # validated using its saved provider reply
        assert discovery["batches"][1]["proposal_count"] == 0
        proposal, = discovery["proposals"]
        anchor = manifest["rows"][proposal["anchor"] - 1]
        assert proposal["occurrences"]["anchor"] == anchor["occurrence_ids"]
        assert proposal["quote"] == anchor["text"]
        assert not selection.data["candidates"] and not selection.no_candidates and not finished.artifact_ids
        versions = restarted.queue.plan_for(job_id).versions
        if style_cuts:
            construction = selection.data["cut_construction"]
            assert versions["clip_cuts"] == construction["version"] == STYLE_CUT_VERSION
            assert "clip_cuts" not in manifest["versions"]
            assert selection.data["selection_input_hash"] == digest({"discovery": manifest["selection"], "cuts": STYLE_CUT_VERSION})
            cut, = construction["cuts"]
            assert (cut["start_us"], cut["end_us"]) == (370_000_000, 378_000_000)
            assert cut["occurrence_ids"] == proposal["occurrences"]["anchor"] and cut["text"] == anchor["text"]
            assert construction["proposals"][0]["cut_id"] == cut["cut_id"]
        else:
            assert "clip_cuts" not in versions and "cut_construction" not in selection.data
            assert selection.data["selection_input_hash"] == manifest["selection"]
        receipts = discovery["provider_calls"]
        assert len(receipts) == len(calls) and len({receipt["attempt_id"] for receipt in receipts}) == 2
        assert {receipt["usage"]["unit"] for receipt in receipts} == {"tokens"}
        assert sum(receipt["usage"]["input_units"] for receipt in receipts) == sum(len(call) // 4 for call in calls)
        assert sum(receipt["usage"]["output_units"] for receipt in receipts) == len(calls) * 31


@pytest.mark.parametrize("complete", [True, False], ids=["complete-scan", "limited-scan"])
def test_no_feasible_cut_preserves_the_reason_and_any_scan_failure(scan_job, complete):
    def respond(contents, manifest):
        offered = payload(contents)
        if offered["focus"][0] != manifest["eligible"][0]:
            return "[]"
        row, _, text = offered["lines"][0]
        return json.dumps([{"setup": row, "anchor": row, "payoff": row, "quote": text,
                            "reason": "A scripted detail.", "needs_media": False}])

    worker, job_id, _ = scan_job(respond, min_duration_seconds=6,
                                 **({} if complete else {"job_max_provider_calls": 3}))
    job = finish(worker, job_id)
    selection = worker.queue.results(job_id)["selection"]
    assert selection.data["discovery"]["complete"] == complete
    assert selection.data["cut_construction"]["cuts"] == []
    receipt, = selection.data["cut_construction"]["proposals"]
    assert receipt["reason"] == "below_min_duration" and receipt["resolved_edges"]["start_us"] == 8_000_000
    assert selection.no_candidates == complete and not job.artifact_ids
    if complete:
        assert job.outcome == "no_candidates" and selection.data["no_candidates_reason"] == "no_feasible_style_cut"
    else:
        assert job.errors[0].code == "provider_request_budget"
        assert "no_candidates_reason" not in selection.data


@pytest.mark.parametrize(("transport", "code"), [(HTTPFailure(429), "provider_rate_limited"),
                                                  (TimeoutError("offline"), "provider_timeout")])
def test_interrupted_repair_replays_invalid_reply_and_resumes(scan_job, transport, code, monkeypatch, repo):
    monkeypatch.setenv("CLIPR_STYLE_CLIP_TOKEN_PROFILE", "local")
    get_settings.cache_clear()
    interrupted = False

    def respond(contents, manifest):
        nonlocal interrupted
        if contents.startswith("Return a corrected response"):
            if not interrupted:
                interrupted = True
                raise transport
            return "[]"
        if payload(contents)["focus"][0] == manifest["eligible"][0]:
            return '[{"setup":1'
        return "[]"

    worker, job_id, calls = scan_job(respond)
    assert worker.run_once()
    stage = worker.queue.repository.get_job(job_id).stages[2]
    assert stage.state == "waiting_retry" and stage.attempts[0].error.code == code
    first, repair = calls
    incomplete = worker.queue.results(job_id)["selection"]
    assert incomplete.data["discovery"]["examined_focus"] == []
    assert incomplete.data["discovery"]["missing_focus"] and not incomplete.no_candidates
    assert incomplete.data["style_token_budget"]["charged"]["output_tokens"] == 3531
    worker.queue.clock.advance(40)
    with closing(Database(repo.store.root)) as database:
        reopened = Worker(Repository(database))
        reopened.queue.clock = worker.queue.clock
        assert finish(reopened, job_id).outcome == "no_candidates"
        selection = reopened.queue.results(job_id)["selection"]
        receipts = [call for call in reopened.queue.usage(job_id).calls if call.stage == "selection"]
    assert selection.data["discovery"]["complete"] and selection.no_candidates
    assert calls.count(first) == 1 and calls.count(repair) == 2
    assert worker.queue.repository.get_job(job_id).stages[2].model_repair_count == 1
    failure = next(call for call in receipts if call.outcome != "completed")
    assert failure.outcome == ("failed" if code == "provider_rate_limited" else "unknown")
    persisted = selection.data["style_token_budget"]["charged"]
    assert persisted["output_tokens"] == 3500 + (len(receipts) - 1) * 31
    assert persisted["input_tokens"] == failure.requested_input_units + sum(
        call.usage.input_units for call in receipts if call.usage is not None)


@pytest.mark.parametrize("checkpoint", ["manifest", "proposal"])
def test_changed_checkpoint_stops_before_another_request(scan_job, checkpoint, monkeypatch):
    worker, job_id, calls = scan_job(lambda contents, manifest: "[]")
    save_part = worker.queue.save_selection_part

    def stop_after_first_batch(claim, key, data):
        save_part(claim, key, data)
        if key.startswith(style_selection.REQUEST_PREFIX):
            raise WorkerStopped()

    monkeypatch.setattr(worker.queue, "save_selection_part", stop_after_first_batch)
    with pytest.raises(WorkerStopped):
        worker.run_once()
    monkeypatch.setattr(worker.queue, "save_selection_part", save_part)
    with worker.queue.transaction() as connection:
        query = tables.job_queue.c.job_id == job_id
        results = connection.execute(sa.select(tables.job_queue.c.results).where(query)).scalar_one()
        parts = results[SELECTION_PARTS]
        if checkpoint == "manifest":
            key = style_selection.MANIFEST_KEY
            data = {**parts[key]["data"], "model": "another-model"}
        else:
            key = next(key for key in parts if key.startswith(style_selection.REQUEST_PREFIX))
            data = [{"setup": 1, "anchor": 1, "payoff": 9999, "quote": "On the first day", "reason": "A reveal.",
                     "needs_media": False}]
        parts[key] = {"data": data, "hash": digest({"input": key, "data": data})}
        connection.execute(tables.job_queue.update().where(query).values(results=results))
    worker.queue.clock.advance(worker.queue.settings.worker_lease_seconds + 1)
    assert finish(worker, job_id).errors[0].code == "checkpoint_mismatch"
    assert len(calls) == 1


@pytest.mark.parametrize("limit", ["job", "planned", "attempts", "repair_bytes", "context"])
def test_request_limits_keep_unexamined_focus_visible(scan_job, limit, monkeypatch):
    if limit == "planned":
        monkeypatch.setattr(style_selection, "MAX_PLANNED_REQUESTS", 2)
    if limit == "attempts":
        monkeypatch.setattr(style_selection, "MAX_ACTUAL_ATTEMPTS", 2)

    def respond(contents, manifest):
        if limit in {"repair_bytes", "context"} and payload(contents)["focus"][0] == manifest["eligible"][0]:
            # The raw reply fits the response cap. JSON escapes make its repair
            # request exceed the independent request cap.
            return '"' * ((50 if limit == "repair_bytes" else 6) * 1024)
        return "[]"

    settings = {"job": {"job_max_provider_calls": 3}, "context": {"style_clip_context_tokens": 16 * 1024}}
    worker, job_id, calls = scan_job(respond, **settings.get(limit, {}))
    job = finish(worker, job_id)
    selection = worker.queue.results(job_id)["selection"]
    discovery = selection.data["discovery"]
    assert not selection.no_candidates and not discovery["complete"]
    assert discovery["missing_focus"] and discovery["examined_focus"]
    assert len(discovery["provider_calls"]) == len(calls)
    if limit in {"repair_bytes", "context"}:
        assert job.errors[0].code == "style_scan_request_too_large"
        assert len(calls) == len(discovery["batches"])
    else:
        assert job.errors[0].code == "provider_request_budget"
        assert len(calls) == 2
        if limit == "job":
            assert worker.queue.usage(job_id).execution.provider_call_count == 3
        assert discovery["examined_focus"][0] == 1
        assert discovery["examined_focus"][-1] == discovery["total_lines"]


def test_cancellation_between_batches_keeps_only_prior_verified_work(scan_job, monkeypatch):
    worker, job_id, calls = scan_job(lambda contents, manifest: "[]")
    save_part = worker.queue.save_selection_part

    def cancel_after_first_batch(claim, key, data):
        save_part(claim, key, data)
        if key.startswith(style_selection.REQUEST_PREFIX):
            worker.queue.cancel(job_id)

    monkeypatch.setattr(worker.queue, "save_selection_part", cancel_after_first_batch)
    assert worker.run_once()
    assert worker.queue.repository.get_job(job_id).state == "cancelled"
    assert len(calls) == 1
    assert sum(key.startswith(style_selection.REQUEST_PREFIX) for key in stored_parts(worker, job_id)) == 1
    assert "selection" not in worker.queue.results(job_id)
