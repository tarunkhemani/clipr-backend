"""One-call choices, quota drafts and incomplete request coverage."""
from contextlib import closing
import json
from types import SimpleNamespace

import pytest

from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.dialogue import (
    DialogueOptions, LEGACY_TRANSCRIPT_PROMPT_VERSION, TRANSCRIPT_PROMPT_VERSION, TRANSCRIPT_SELECTOR_VERSION,
    dialogue_boundaries,
)
from app.domain.dialogue_discovery import wire
from app.domain.speech import CoverageGap, SpeechCoverage
from app.domain.timeline import Interval
from app.media.errors import MediaError
from app.media.probe import validate_media
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.repository import Repository
from app.worker.queue import JobQueue, LeaseLost
from app.worker.runtime import Worker
from app.worker.whole_transcript import (
    EXCERPT_PROMPT, MAX_EXCERPTS, MAX_INPUT_BYTES, RESPONSE_TOKENS, TRANSCRIPT_PROMPT,
    exchange_drafts, prepare_request, resolve_choices,
)
from test_dialogue import URL, span, transcript_fixture
from test_dialogue_discovery import EARLY, LONG_ANSWER, QUALIFICATION, QUESTION, long_payload, long_source, wired
from test_dialogue_ranking import BRIEF, saved_job
from test_worker import Clock, finish, repo


DETAILS = {"title": "The warm room", "why_viral": "Visitors named the room for its warmth.",
           "viral_score": 8, "content_type": "fact"}


def segment_analysis(lines, *, duration=40):
    texts = [text for text, _, _ in lines]
    analysis = transcript_fixture(timing="segment", text=" ".join(texts), segment_texts=texts,
                                  segments=[span(start * 1_000_000, end * 1_000_000) for _, start, end in lines])
    analysis.source_interval = span(0, duration * 1_000_000)
    return analysis


@pytest.mark.parametrize("mode", ["nominal", "legacy_prompt", "repair", "abstain", "quota"])
def test_whole_transcript_through_the_saved_worker(repo, wired, monkeypatch, tmp_path, mode):
    import main

    client, source, speech = wired
    lines = [(95, 99, "The pilot began in January."), (111, 118, QUESTION), (120, 145, LONG_ANSWER),
             (147, 153, QUALIFICATION), (164, 169, "What else did visitors tell you?")]
    count = 2 if mode == "nominal" else 1
    if count == 2:
        lines.append((207, 241, "The second library put the returns bin outside the door, which let visitors bring books back after closing time."))
    payload = long_payload(lines)
    if mode == "nominal":
        # A fresh URL job receives the same empty point marker observed on long Groq recordings.
        payload["segments"].insert(0, {"start": 15.94, "end": 15.94, "text": ""})
    speech.body = wire(payload).encode()
    monkeypatch.setenv("CLIPR_WHOLE_TRANSCRIPT_CLIPS", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(main, "settings", get_settings())
    if mode == "legacy_prompt":
        from app.worker.versions import workflow_versions
        monkeypatch.setattr("app.storage.job_service.workflow_versions",
                            lambda *args: workflow_versions(*args, transcript_payoffs=False))
    calls = []

    def generate(contents, *, max_tokens, **kwargs):
        calls.append(contents)
        assert max_tokens == RESPONSE_TOKENS
        if mode == "quota":
            raise MediaError("provider_rate_limited", "Account quota reached.", stage="model")
        selection = {**DETAILS, "setup": "L2", "anchor": "L3", "payoff": "L4"}
        if contents.startswith(TRANSCRIPT_PROMPT):
            payload = json.loads(contents[len(TRANSCRIPT_PROMPT):])
            assert payload["audience"] == BRIEF and payload["duration_us"] == [30_000_000, 50_000_000]
            assert payload["max_choices"] == count
            assert payload["lines"][1][-1] == QUESTION and payload["lines"][3][-1] == QUALIFICATION
            if mode == "legacy_prompt":
                assert "allowed_payoffs_by_setup" not in payload
            else:
                assert "L4" in payload["allowed_payoffs_by_setup"]["L2"]
            if mode == "repair":
                selection["payoff"] = "L99"
        else:
            assert mode == "repair" and "Use numbered lines in source order" in contents
        choices = [selection]
        if count == 2:
            choices.append({**DETAILS, "title": "After-hours returns", "setup": "L6", "anchor": "L6", "payoff": "L6"})
        return SimpleNamespace(text=wire([] if mode == "abstain" else choices))

    monkeypatch.setattr("app.worker.dialogue_selection.generate_text", generate)
    if mode == "repair":
        response = client.post("/process", json={"youtube_url": URL, "audience": BRIEF, "min_duration_seconds": 30,
                                                  "max_duration_seconds": 50, "max_clips": 1})
        assert response.status_code == 200
        job_id = response.json()["job_id"]
    else:
        job_id = saved_job(client, audience=BRIEF, min_duration_seconds=30, max_duration_seconds=50, max_clips=count)["id"]

    monkeypatch.setenv("CLIPR_WHOLE_TRANSCRIPT_CLIPS", "false")
    get_settings.cache_clear()
    worker = Worker(repo)
    plan = worker.queue.plan_for(job_id)
    assert plan.versions["clip_selector"] == TRANSCRIPT_SELECTOR_VERSION
    assert plan.versions["clip_prompt"] == (LEGACY_TRANSCRIPT_PROMPT_VERSION if mode == "legacy_prompt"
                                            else TRANSCRIPT_PROMPT_VERSION)
    job = finish(worker, job_id)
    assert job.state == ("partial" if mode == "quota" else "completed")
    assert len(calls) == (2 if mode == "repair" else 1)
    selection = worker.queue.results(job_id)["selection"].data
    assert selection["selection_source"]["source_asset_id"] == source.id
    assert selection["one_call"]["mode"] == "whole_transcript"
    assert selection["one_call"]["input_bytes"] <= MAX_INPUT_BYTES
    status = client.get(f"/status/{job_id}").json()
    review_path = f"/api/v1/jobs/{job_id}/clip-review"
    payload = {"revision": job.revision, "expected_revision": job.revision}
    evidence = {"job_id": job.id, "project_id": job.project_id, "revision": job.revision, "source_asset_id": source.id,
                "clips": status["clips"]}
    if mode == "abstain":
        assert job.outcome == "no_candidates" and not status["clips"]
        assert status["source_asset_id"] == source.id and job.transcription_ids
        review = client.get(review_path, params={"revision": job.revision}).json()
        assert review["analysis_id"] == job.transcription_ids[0] and review["selection_method"] == "manual"
        request = {**payload, "choice": "manual", "interval": {"start_us": 111_000_000, "end_us": 500_000_000}}
        assert client.post(review_path, json=request).status_code == 422
        request["interval"]["end_us"] = 153_000_000
        saved = client.post(review_path, json=request)
        assert saved.status_code == 200 and saved.json()["decision"]["source"] == request["interval"]
        assert client.post(review_path, json=request).json()["current_revision"] == job.revision + 1
        (tmp_path / "clip-review-evidence.json").write_text(json.dumps(evidence), encoding="utf-8")
        return
    assert len(selection["candidates"]) == len(status["clips"]) == count
    candidate, clip = selection["candidates"][0], status["clips"][0]
    assert candidate["start_us"] == 111_000_000 and candidate["end_us"] == 153_000_000
    assert len(candidate["cut_id"]) == 32 and candidate["text"].endswith(QUALIFICATION)
    assert clip["selection_method"] == ("transcript_draft" if mode == "quota" else "model_transcript")
    assert client.get(clip["download_url"]).status_code == 200
    manifest = client.get(f"/api/v1/jobs/{job_id}/outputs/{clip['asset_id']}/playback?revision={job.revision}").json()
    assert manifest["sequence"]["items"][0]["source"] == {"start_us": 111_000_000, "end_us": 153_000_000}
    params = {"revision": job.revision, "output_asset_id": clip["asset_id"]}
    response = client.get(review_path, params=params)
    assert response.status_code == 200, response.json()
    view = response.json()
    assert view["cut_id"] == candidate["cut_id"] and view["selection_method"] == clip["selection_method"]
    assert view["before"]["text"] == lines[0][-1] and view["after"]["text"] == lines[4][-1]
    assert client.get(review_path, params={**params, "revision": job.revision + 1}).status_code == 409
    assert client.get(review_path, params={**params, "output_asset_id": source.id}).status_code == 409
    kept = client.post(review_path, json={**payload, **params, "choice": "kept"})
    assert kept.status_code == 200 and kept.json()["decision"]["choice"] == "kept"
    assert client.post(review_path, json={**payload, **params, "choice": "kept"}).json() == kept.json()
    assert client.post(review_path, json={**payload, **params, "choice": "skipped"}).status_code == 409
    (tmp_path / "clip-review-evidence.json").write_text(json.dumps(evidence), encoding="utf-8")

    if mode == "nominal":
        sibling = status["clips"][1]
        original = client.get(clip["download_url"]).content
        sibling_bytes = client.get(sibling["download_url"]).content
        frame_path = f"/api/v1/jobs/{job.id}/outputs/{clip['asset_id']}/framing"
        framing = client.get(frame_path, params={"revision": job.revision, "cut_id": view["cut_id"]})
        assert framing.status_code == 200, framing.json()
        frame = framing.json()
        assert frame["sequence"]["items"][0]["source"] == view["proposed"]
        edit = client.post(frame_path, json={"revision": job.revision, "expected_revision": frame["current_revision"],
            "recipe_hash": frame["recipe_hash"], "cut_id": frame["cut_id"], "item_id": frame["sequence"]["items"][0]["id"],
            "override": {"mode": "fill"}, "save_id": new_id()})
        assert edit.status_code == 200, edit.json()
        with closing(Database(repo.store.root)) as database:
            reopened = Repository(database)
            saved = client.get(frame_path, params={"revision": job.revision, "cut_id": view["cut_id"]}).json()
            assert saved["sequence"]["items"][0]["framing"] == "fill" and saved["edit_revision"] == edit.json()["edit_revision"]
            export = client.post(f"/api/v1/projects/{job.project_id}/exports", json={"revision": saved["edit_revision"],
                "sequence_id": saved["sequence"]["id"], "idempotency_key": "whole-transcript-correction"})
            assert export.status_code == 202, export.json()
            completed = finish(Worker(reopened), export.json()["id"])
            assert completed.state == "completed", completed.errors
            record = reopened.get_export(completed.export_ids[0])
            _, path = AssetService(reopened).resolve(record.asset_id)
            assert abs(validate_media(path, required=("video", "audio")).duration - 42) < .1
            assert client.get(f"/api/v1/exports/{record.id}/content").content == path.read_bytes()
            assert client.get(clip["download_url"]).content == original
            assert client.get(sibling["download_url"]).content == sibling_bytes
            assert client.get(review_path, params=params).json()["decision"] == kept.json()["decision"]

    if mode == "quota":
        # Submitting again gets a separate selection job and reuses the retained analysis.
        render = job.stages[-1]
        assert render.state == render.attempts[-1].state == "completed" and render.checkpoint_hash
        assert job.errors[0].code == "provider_rate_limited" and not status["can_retry"]
        def available(contents, **kwargs):
            calls.append(contents)
            return SimpleNamespace(text=wire([{**DETAILS, "setup": "L2", "anchor": "L3", "payoff": "L4"}]))
        def unexpected_download(*args, **kwargs):
            pytest.fail("Re-selection must use the retained source")
        monkeypatch.setattr("app.worker.dialogue_selection.generate_text", available)
        monkeypatch.setattr(AssetService, "import_youtube", unexpected_download)
        monkeypatch.setenv("CLIPR_WHOLE_TRANSCRIPT_CLIPS", "true")
        get_settings.cache_clear()
        rerun = client.post(f"/api/v1/projects/{job.project_id}/creations", json={
            "expected_revision": kept.json()["current_revision"], "idempotency_key": "after-quota", "source_job_id": job.id})
        assert rerun.status_code == 202
        next_job = Worker(repo)
        assert finish(next_job, rerun.json()["id"]).state == "completed"
        assert rerun.json()["id"] != job.id
        assert next_job.queue.results(rerun.json()["id"])["transcription"].data["analysis_id"] == job.transcription_ids[0]
        assert len(calls) == 2 and len(speech.calls) == 1 and client.get(clip["download_url"]).status_code == 200
        assert client.get(review_path, params=params).json()["decision"] == kept.json()["decision"]


def test_saved_video_retries_failed_transcription_without_downloading_or_reusing_failure(repo, wired, monkeypatch):
    client, source, speech = wired
    good_body = speech.body
    speech.body = b"{}"
    first = saved_job(client)
    worker = Worker(repo)
    failed = finish(worker, first["id"])
    assert failed.state == "failed" and failed.stages[1].state == "failed"
    assert client.get(f"/status/{failed.id}").json()["source_asset_id"] == source.id
    path = f"/api/v1/projects/{failed.project_id}/creations"
    retry = {"expected_revision": failed.revision, "idempotency_key": "retry-saved-source", "source_job_id": failed.id}
    monkeypatch.setattr(AssetService, "import_youtube", lambda *args: pytest.fail("Repeated download"))
    speech.body = good_body
    receipt = client.post(path, json=retry)
    assert receipt.status_code == 202, receipt.json()
    job_id = receipt.json()["id"]
    assert job_id != failed.id and client.post(path, json=retry).json()["id"] == job_id
    assert worker.run_once() and worker.run_once()
    recovered = repo.get_job(job_id)
    assert [stage.state for stage in recovered.stages[:2]] == ["completed", "completed"]
    assert recovered.transcription_ids and recovered.transcription_ids != failed.transcription_ids
    assert worker.queue.results(job_id)["import"].data["source_asset_id"] == source.id
    assert len(speech.calls) == 2
    assert repo.get_job(failed.id) == failed


def test_automatic_device_file_upload_is_private_and_retries_the_same_original(repo, wired, monkeypatch):
    client, same_bytes, speech = wired
    monkeypatch.setenv("CLIPR_WHOLE_TRANSCRIPT_CLIPS", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(AssetService, "import_youtube", lambda *args: pytest.fail("A device-file job requested YouTube"))
    project = client.post("/api/v1/projects", json={"name": "Device recording", "kind": "clips"}).json()
    path = f"/api/v1/projects/{project['id']}"
    submit = path + "/creations"
    request = {"idempotency_key": "find-clips", "expected_revision": 1, "file_mode": "automatic"}
    assert client.post(submit, json=request).json()["error"]["code"] == "clip_file_required"
    with repo.asset_path(same_bytes.id)[1].open("rb") as video:
        uploaded = client.post("/api/v1/assets/clip-source", files={"file": ("source.mp4", video)})
    assert uploaded.status_code == 201, uploaded.text
    source = uploaded.json()
    draft = {"kind": "clips", "url": URL, "source_asset_id": source["id"], "file_mode": "automatic", "audience": BRIEF, "max_clips": 1,
             "min_duration_seconds": 30, "max_duration_seconds": 50, "include_gameplay": False, "include_captions": False}
    def save(revision, selected):
        result = client.put(path + "/draft", json={"name": project["name"], "save_id": new_id(),
                           "expected_revision": revision, "draft": {**draft, "source_asset_id": selected}})
        assert result.status_code == 200
        return result.json()["project"]["current_revision"]
    request["expected_revision"] = save(1, source["id"])
    assert client.get(path + "/draft").json()["draft"] == draft
    first = client.post(submit, json=request)
    assert first.status_code == 202, first.text
    job_id = first.json()["id"]
    assert client.post(submit, json=request).json()["id"] == job_id
    manual = {key: value for key, value in request.items() if key != "file_mode"}
    assert client.post(submit, json=manual).json()["error"]["code"] == "idempotency_conflict"
    worker = Worker(repo)
    plan = worker.queue.plan_for(job_id)
    assert plan.stages == ["import", "transcription", "selection", "render"]
    assert plan.parameters["file_mode"] == "automatic" and plan.parameters["source_asset_id"] == source["id"]
    assert "url" not in plan.parameters and "manual_source" not in plan.parameters and plan.versions
    assert plan.parameters["clip_audience"] == BRIEF and plan.parameters["dialogue_options"]["max_choices"] == 1
    assert not plan.parameters["include_captions"] and not plan.parameters["include_gameplay"]

    speech.body = b"{}"
    failed = finish(worker, job_id)
    assert failed.state == "failed" and failed.stages[1].state == "failed"
    assert repo.saved_youtube_source_ids(URL) == []
    retry = {"source_job_id": job_id, "idempotency_key": "resume-file"}
    # Even identical media in a different asset cannot replace the selected file on a retry.
    assert source["id"] != same_bytes.id and source["sha256"] == same_bytes.sha256
    revision = save(failed.revision, same_bytes.id)
    assert client.post(submit, json={**retry, "expected_revision": revision}).json()["error"]["code"] == "clip_source_job_mismatch"
    revision = save(revision, source["id"])
    retry["expected_revision"] = revision
    assert client.post(submit, json={**retry, "replacement_asset_id": source["id"]}).status_code == 409
    speech.body = wire(long_payload([(111, 118, QUESTION), (120, 145, LONG_ANSWER), (147, 153, QUALIFICATION)])).encode()
    choice = {**DETAILS, "setup": "L1", "anchor": "L2", "payoff": "L3"}
    monkeypatch.setattr("app.worker.dialogue_selection.generate_text", lambda *args, **kw: SimpleNamespace(text=wire([choice])))
    accepted = client.post(submit, json=retry)
    assert accepted.status_code == 202, accepted.text
    retried = finish(worker, accepted.json()["id"])
    assert retried.state == "completed", retried.errors
    assert all(stage.state == "completed" for stage in retried.stages)
    assert client.post(submit, json=retry).json()["id"] == retried.id
    assert worker.queue.plan_for(retried.id).parameters["file_mode"] == "automatic"
    assert worker.queue.results(retried.id)["import"].artifact_ids == [source["id"]]
    clip, = client.get(f"/status/{retried.id}").json()["clips"]
    asset, original = AssetService(repo).resolve(clip["asset_id"])
    assert source["id"] in asset.provenance.parent_asset_ids and asset.metadata.has_audio
    assert asset.size_bytes > 0 and client.get(clip["download_url"]).content == original.read_bytes()
    assert not repo.saved_youtube_source_ids(URL)


def test_url_and_uploaded_source_each_validate_and_publish_the_same_captioned_clip(repo, wired, tmp_path, monkeypatch):
    from app.media import probe

    client, source, speech = wired
    monkeypatch.setenv("CLIPR_WHOLE_TRANSCRIPT_CLIPS", "true")
    get_settings.cache_clear()
    url_imports = []

    def import_url(service, url):
        url_imports.append(url)
        return source

    monkeypatch.setattr(AssetService, "import_youtube", import_url)
    speech.body = wire(long_payload([(111, 118, QUESTION), (120, 145, LONG_ANSWER), (147, 153, QUALIFICATION)])).encode()
    choice = {**DETAILS, "setup": "L1", "anchor": "L2", "payoff": "L3"}
    monkeypatch.setattr("app.worker.dialogue_selection.generate_text", lambda *a, **k: SimpleNamespace(text=wire([choice])))
    options = dict(audience=BRIEF, min_duration_seconds=30, max_duration_seconds=50, max_clips=1,
                   include_gameplay=False, include_captions=True)
    url_job = saved_job(client, **options)
    with repo.asset_path(source.id)[1].open("rb") as recording:
        upload = client.post("/api/v1/assets/clip-source", files={"file": ("recording.mp4", recording)})
    assert upload.status_code == 201, upload.json()
    uploaded = upload.json()
    assert uploaded["sha256"] == source.sha256 and uploaded["id"] != source.id
    project = client.post("/api/v1/projects", json={"name": "Uploaded dialogue", "kind": "clips"}).json()
    project_path = f"/api/v1/projects/{project['id']}"
    draft = {"kind": "clips", "source_asset_id": uploaded["id"], "file_mode": "automatic", **options}
    saved = client.put(f"{project_path}/draft", json={"expected_revision": 1, "save_id": new_id(),
                                                     "name": project["name"], "draft": draft})
    assert saved.status_code == 200, saved.json()
    submitted = client.post(f"{project_path}/creations", json={"expected_revision": 2, "idempotency_key": "upload",
                                                               "file_mode": "automatic"})
    assert submitted.status_code == 202, submitted.json()
    file_job = submitted.json()
    worker, receipts = Worker(repo), []
    run_process = probe.run_process
    decoded, contents = [], []

    def observe(args, **kwargs):
        if args[-3:] == ["-f", "null", "-"]:
            decoded.append(args)
        return run_process(args, **kwargs)

    for route, job, asset_id in (("url", url_job, source.id), ("device", file_job, uploaded["id"])):
        for _ in range(3):
            assert worker.run_once()
        assert repo.get_job(job["id"]).stages[-1].state == "pending"
        with monkeypatch.context() as capture:
            capture.setattr(probe, "run_process", observe)
            assert worker.run_once()
        assert len(decoded) == 1
        decoded.clear()
        assert repo.get_job(job["id"]).state == "completed"
        results = worker.queue.results(job["id"])
        assert results["import"].artifact_ids == [asset_id]
        cut, = results["selection"].data["candidates"]
        clip, = results["render"].data["clips"]
        asset, path = AssetService(repo).resolve(clip["asset_id"])
        download = client.get(clip["download_url"])
        assert download.status_code == 200 and download.headers["etag"].strip('"') == asset.sha256
        assert download.content == path.read_bytes()
        assert validate_media(path, required=("video", "audio")).duration == 42
        assert (cut["start_us"], cut["end_us"], clip["title"]) == (111_000_000, 153_000_000, DETAILS["title"])
        contents.append(download.content)
        receipts.append({"route": route, "job_id": job["id"], "source_id": asset_id, "output_sha256": asset.sha256,
                         "full_render_decodes": 1, "download_status": download.status_code})
    assert contents[0] == contents[1] and url_imports == [URL]
    (tmp_path / "validation-route-evidence.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")


@pytest.mark.parametrize("interruption", ["deadline", "restart", "partial"])
def test_render_recovery_preserves_validated_clips_and_selection(repo, wired, monkeypatch, interruption):
    import clipper

    client, source, speech = wired
    monkeypatch.setenv("CLIPR_WHOLE_TRANSCRIPT_CLIPS", "true")
    get_settings.cache_clear()
    lines = [(111, 118, QUESTION), (120, 145, LONG_ANSWER), (147, 153, QUALIFICATION),
             (207, 241, "The second library put the returns bin outside so visitors could bring books back after closing time.")]
    speech.body = wire(long_payload(lines)).encode()
    choices = [{**DETAILS, "setup": "L1", "anchor": "L2", "payoff": "L3"},
               {**DETAILS, "title": "After-hours returns", "setup": "L4", "anchor": "L4", "payoff": "L4"}]
    monkeypatch.setattr("app.worker.dialogue_selection.generate_text", lambda *a, **k: SimpleNamespace(text=wire(choices)))
    receipt = saved_job(client, min_duration_seconds=30, max_duration_seconds=50, max_clips=2, include_gameplay=False)
    worker, clock = Worker(repo), Clock()
    worker.queue = JobQueue(repo, clock=clock)
    for _ in range(3):
        assert worker.run_once()
    job_id = receipt["id"]
    selection = worker.queue.results(job_id)["selection"]
    assert len(selection.data["candidates"]) == 2
    render = clipper.iter_clips
    batches, saved = [], []

    def interrupt(*args, **kwargs):
        batches.append(kwargs["clip_numbers"])
        if len(batches) == 1:
            if interruption != "deadline":
                yield next(render(*args, **kwargs))
                # The consumer must commit both the card and the recipe before requesting item two.
                card, = worker.queue.results(job_id)["render"].data["clips"]
                assert card["clip_number"] == 1 and repo.get_job(job_id).artifact_ids == [card["asset_id"]]
                recipe = repo.resolve_alias("playback_recipe", card["asset_id"])
                saved.append((card, recipe, client.get(card["download_url"]).content))
            if interruption == "restart":
                raise LeaseLost()
            raise MediaError("job_time_limit", "Fixture render deadline expired.", stage="render")
        yield from render(*args, **kwargs)

    monkeypatch.setattr(clipper, "iter_clips", interrupt)
    def unexpected(*args, **kwargs):
        pytest.fail("Recovery repeated a completed download or selection")
    monkeypatch.setattr(AssetService, "import_youtube", unexpected)
    monkeypatch.setattr("app.worker.dialogue_selection.generate_text", unexpected)
    assert worker.run_once()
    stopped = repo.get_job(job_id)
    restarted = Worker(repo)
    if interruption == "restart":
        assert stopped.state == "running"
        clock.advance(worker.queue.settings.worker_lease_seconds + 1)
        restarted.queue = JobQueue(repo, clock=clock)
        final_id = job_id
    else:
        assert stopped.state == ("partial" if saved else "failed") and stopped.errors[0].code == "job_time_limit"
        if saved:
            card, _, content = saved[0]
            assert content and client.get(card["download_url"]).content == content
            response = client.get(f"/api/v1/jobs/{job_id}/outputs/{card['asset_id']}/playback?revision={stopped.revision}")
            assert response.status_code == 200, response.json()
        path = f"/api/v1/projects/{stopped.project_id}/creations"
        request = {"expected_revision": stopped.revision, "idempotency_key": "resume-render", "source_job_id": job_id}
        next_job = client.post(path, json=request)
        assert next_job.status_code == 202, next_job.json()
        final_id = next_job.json()["id"]
        assert final_id != job_id and client.post(path, json=request).json()["id"] == final_id
    completed = finish(restarted, final_id)
    assert completed.state == "completed", completed.errors
    results = restarted.queue.results(final_id)
    assert results["selection"] == selection and results["import"].data["source_asset_id"] == source.id
    assert completed.transcription_ids == stopped.transcription_ids and len(speech.calls) == 1
    assert batches == [[1, 2], [2] if saved else [1, 2]]
    clips = results["render"].data["clips"]
    assert [c["clip_number"] for c in clips] == [1, 2]
    if saved:
        card, recipe, content = saved[0]
        assert repo.resolve_alias("playback_recipe", card["asset_id"]) == recipe
        assert client.get(card["download_url"]).content == content
        assert client.get(clips[0]["download_url"]).content == content
    if final_id != job_id:
        assert repo.get_job(job_id) == stopped


def test_line_refs_resolve_only_inside_duration_and_coverage(monkeypatch):
    analysis = segment_analysis([("A quiet opening.", 2, 4), ("An explanation.", 6, 8), ("Another reply.", 10, 12)])
    analysis.coverage = SpeechCoverage(
        covered_intervals=[Interval(start_us=0, end_us=5_000_000), Interval(start_us=6_000_000, end_us=40_000_000)],
        gaps=[CoverageGap(interval=Interval(start_us=5_000_000, end_us=6_000_000), reason="boundary_conflict")])
    dialogue = dialogue_boundaries(analysis)
    options = DialogueOptions(min_duration_us=1_000_000, max_duration_us=6_000_000, max_choices=1)
    request = prepare_request(dialogue, options, 40_000_000, {"audience": BRIEF}, "fixture")
    guided = prepare_request(dialogue, options, 40_000_000, {"audience": BRIEF}, "fixture", include_payoffs=True)
    assert json.loads(guided.prompt[len(TRANSCRIPT_PROMPT):])["allowed_payoffs_by_setup"] == {
        "L1": ["L1"], "L2": ["L2", "L3"], "L3": ["L3"]}
    assert guided.coverage["allowed_edge_pairs"] == 4
    assert guided.coverage["input_bytes"] == len(guided.prompt.encode("utf-8"))
    # A transcript that fits by itself keeps every line when the extra guidance would overflow.
    monkeypatch.setattr("app.worker.whole_transcript.MAX_INPUT_BYTES", len(request.prompt.encode("utf-8")))
    bounded = prepare_request(dialogue, options, 40_000_000, {"audience": BRIEF}, "fixture", include_payoffs=True)
    assert bounded.prompt == request.prompt and bounded.aliases == guided.aliases
    for refs in (("L1", "L1", "L2"), ("L2", "L1", "L3"), ("L2", "L3", "L99"), ("L3", "L3", "L2")):
        choice = {**DETAILS, **dict(zip(("setup", "anchor", "payoff"), refs))}
        with pytest.raises(ValueError):
            resolve_choices(wire([choice]), request, dialogue, options, 40_000_000, "fixture")
    valid = {**DETAILS, "setup": "L2", "anchor": "L3", "payoff": "L3"}
    _, cuts = resolve_choices(wire([valid]), request, dialogue, options, 40_000_000, "fixture")
    assert (cuts[0]["start_us"], cuts[0]["end_us"]) == (6_000_000, 12_000_000)
    with pytest.raises(ValueError, match="number of clips"):
        resolve_choices(wire([valid, valid]), request, dialogue, options, 40_000_000, "fixture")


def test_an_oversized_transcript_offers_bounded_complete_excerpts_across_the_source():
    lines = [((f"Exchange {i}. " + ("Distinct evidence from this source. " * 28)).strip(), i * 5, i * 5 + 2)
             for i in range(32)]
    analysis = segment_analysis(lines, duration=160)
    dialogue = dialogue_boundaries(analysis)
    options = DialogueOptions(min_duration_us=1_000_000, max_duration_us=6_000_000, max_choices=2)
    request = prepare_request(dialogue, options, 160_000_000, {"audience": BRIEF}, "fixture")
    payload = json.loads(request.prompt[len(EXCERPT_PROMPT):])
    excerpts = payload["excerpts"]
    assert request.coverage["mode"] == "excerpts" and 3 <= len(excerpts) <= MAX_EXCERPTS
    assert request.coverage["transcript_input_bytes"] > MAX_INPUT_BYTES >= request.coverage["input_bytes"]
    assert excerpts[0]["source_us"][0] == 0 and excerpts[-1]["source_us"][0] == 155_000_000
    assert any(40_000_000 < item["source_us"][0] < 120_000_000 for item in excerpts)
    assert all(item["text"] in {line[0] for line in lines} for item in excerpts)
    choice = {**DETAILS, "cut_id": excerpts[-1]["cut_id"]}
    _, cuts = resolve_choices(wire([choice]), request, dialogue, options, 160_000_000, "fixture")
    assert cuts[0]["start_us"] == 155_000_000 and cuts[0]["selection_method"] == "model_shortlist"


def test_local_drafts_keep_quiet_conclusion_omit_repeats_and_abstain_on_filler():
    analysis = segment_analysis([
        ("What did you learn?", 1, 3), ("We heard the quiet answer.", 3, 8), ("But the result only held in winter.", 9, 12),
        ("What was the other result?", 13, 15), (EARLY, 15, 20),
        ("Can you tell the story again?", 25, 27), (EARLY, 27, 32),
    ])
    options = DialogueOptions(min_duration_us=2_000_000, max_duration_us=14_000_000)
    drafts = exchange_drafts(dialogue_boundaries(analysis), options, 40_000_000, "fixture")
    assert [(cut["start_us"], cut["end_us"]) for cut in drafts] == [(1_000_000, 12_000_000), (13_000_000, 20_000_000)]
    assert drafts[0]["text"].endswith("only held in winter.")
    assert not exchange_drafts(dialogue_boundaries(segment_analysis([("Um.", 1, 3), ("Okay.", 3, 8)])),
                               options, 40_000_000, "fixture")
