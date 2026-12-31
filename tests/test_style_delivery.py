"""Deliver scripted style selections through the normal API and media paths."""
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import os
import shutil
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import clipper
import main
from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.dialogue import DialogueOptions, dialogue_boundaries
from app.domain.dialogue_discovery import wire
from app.media.errors import MediaError
from app.media.probe import validate_media
from app.providers.usage import current_recorder
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.playback_service import PlaybackService
from app.storage.repository import Repository
from app.worker import style_selection
from app.worker.contracts import StageOutput
from app.worker.runtime import Worker
from app.worker.style_delivery import resolve_style_candidates
from app.worker.transcript_drafts import transcript_drafts
from app.worker.workflows import style_render_candidates, style_summary, visual_citations
from test_dialogue_discovery import URL, long_payload, long_source, wired
from test_dialogue_ranking import saved_job
from test_public_beta import run_phone_browser
from test_retries import HTTPFailure
from test_agentrouter import KEY, MODEL, completion, reply
from test_style_review import FILLER, LATE_PAYOFF, LINES, REPLY, kind_of, scripted_reviews
from test_style_selection import WorkerStopped, model_reply, payload, scan_job, stored_parts
from test_worker import Clock, finish, repo


pytestmark = pytest.mark.usefixtures("earlier_selection")

PREFERENCES = {"clip_style": "funny", "max_clips": 2, "min_duration_seconds": 1,
               "max_duration_seconds": 15, "include_captions": False, "include_gameplay": False}


@pytest.fixture
def enabled(repo, wired, monkeypatch):
    client, source, speech = wired
    monkeypatch.setenv("CLIPR_STYLE_CLIPS", "true")
    monkeypatch.setenv("CLIPR_SINGLE_PASS_CLIPS", "true")
    monkeypatch.setenv("CLIPR_TEXT_PROVIDER", "gemini")
    get_settings.cache_clear()
    monkeypatch.setattr(main, "settings", get_settings())
    speech.body = wire(long_payload(LINES)).encode()
    return client, source, speech


def compare_download(client, repo, card):
    asset, path = AssetService(repo).resolve(card["asset_id"])
    response = client.get(card["download_url"])
    assert response.status_code == 200
    assert sha256(response.content).hexdigest() == asset.sha256
    media = validate_media(path, required=("video", "audio"))
    return {"sha256": asset.sha256, "duration_us": media.duration_us,
            "video": [media.video.width, media.video.height], "audio": media.audio.codec}


def review_link(job, card):
    return f"/api/v1/jobs/{job.id}/clip-review", {"revision": job.revision, "output_asset_id": card["asset_id"]}


def saved_context(worker, job_id):
    """What the render stage reads from a job's saved plan and results."""
    results = worker.queue.results(job_id)
    return SimpleNamespace(claim=SimpleNamespace(plan=worker.queue.plan_for(job_id)), result=results.__getitem__)


def script_provider(monkeypatch, worker, job_id, *, invalid_sibling=False, style="funny"):
    calls = []

    def generate_content(*, contents, **kwargs):
        calls.append(contents)
        manifest = stored_parts(worker, job_id)[style_selection.MANIFEST_KEY]["data"]
        return model_reply(contents, scripted_reviews(contents, manifest, invalid_sibling=invalid_sibling, style=style))

    monkeypatch.setattr("app.providers.text_generation.get_genai_client",
                        lambda: SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    return calls


@pytest.mark.parametrize("route", ["automatic-file", "process"])
def test_style_routes_publish_reviewable_original_audio(repo, enabled, monkeypatch, route):
    client, source, speech = enabled
    if route == "automatic-file":
        _, original = AssetService(repo).resolve(source.id)
        upload = client.post("/api/v1/assets/clip-source", files={"file": ("fixture.mp4", original.read_bytes(), "video/mp4")})
        assert upload.status_code == 201, upload.text
        project = client.post("/api/v1/projects", json={"name": "File selections", "kind": "clips"}).json()
        path = f"/api/v1/projects/{project['id']}"
        draft = client.put(path + "/draft", json={"expected_revision": 1, "save_id": new_id(), "name": project["name"],
            "draft": {"kind": "clips", "source_asset_id": upload.json()["id"], "file_mode": "automatic", **PREFERENCES}})
        assert draft.status_code == 200, draft.text
        response = client.post(path + "/creations",
            json={"expected_revision": draft.json()["draft_revision"], "idempotency_key": "styled-file", "file_mode": "automatic"})
        assert response.status_code == 202, response.text
        job_id = response.json()["id"]

        def unexpected(*args, **kwargs):
            pytest.fail("An automatic upload attempted a YouTube import")

        monkeypatch.setattr(AssetService, "import_youtube", unexpected)
    else:
        response = client.post("/process", json={"youtube_url": URL, **PREFERENCES})
        assert response.status_code == 200, response.text
        job_id = response.json()["job_id"]
        assert response.json()["selection_summary"]["review_status"] == "pending"

    worker = Worker(repo)
    calls = script_provider(monkeypatch, worker, job_id)
    job = finish(worker, job_id)
    assert job.state == "completed", job.errors
    status = client.get(f"/status/{job.id}").json()
    assert status["selection_summary"] == {"style": "funny", "eligible_lines": 12, "examined_lines": 12,
        "timing_excluded_lines": 0, "timing_excluded_us": 0, "timing_gap_count": 0, "reviewed_cuts": 8,
        "review_status": "complete", "ranked_cuts": 2, "reason": None}
    for card in status["clips"]:
        path, identity = review_link(job, card)
        review = client.get(path, params=identity)
        assert review.status_code == 200, review.text
        assert review.json()["selection_method"] == "reviewed"
        assert review.json()["proposed"] == card["recommendation"]["source"]
        compare_download(client, repo, card)
    assert len(calls) == 6 and len(speech.calls) == 1


@pytest.mark.parametrize("transport", ["chat", "codex"])
def test_agentrouter_style_job_keeps_ranking_tokens_and_receipts_after_restart(repo, enabled, monkeypatch, transport):
    client, _, _ = enabled
    for name, value in {"CLIPR_TEXT_PROVIDER": "agentrouter", "AGENTROUTER_API_KEY": KEY,
                        "CLIPR_AGENTROUTER_TRANSPORT": transport, "CLIPR_CODEX_BINARY": "fixture-codex.exe",
                        "CLIPR_AGENTROUTER_MODEL": MODEL, "CLIPR_STYLE_CLIP_TOKEN_PROFILE": "local",
                        "CLIPR_STYLE_CLIP_SHORT_OUTPUT_TOKENS": "14000"}.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    monkeypatch.setattr(main, "settings", settings)
    job_id = saved_job(client, **PREFERENCES)["id"]
    worker = Worker(repo)
    worker.queue.clock = Clock()
    plan = worker.queue.plan_for(job_id)
    assert (plan.parameters["text_provider"], plan.parameters["text_model"]) == ("agentrouter", MODEL)
    assert plan.parameters["agentrouter_transport"] == transport
    assert plan.parameters["clip_token_profile"]["short_output_tokens"] == 14_000
    calls = []

    def answer(contents):
        calls.append(kind_of(payload(contents)))
        manifest = stored_parts(worker, job_id)[style_selection.MANIFEST_KEY]["data"]
        assert manifest["limits"]["request_envelope_tokens"] == (10_240 if transport == "codex" else 1024)
        # Every missing receipt has to retain the full request estimate.
        return scripted_reviews(contents, manifest, invalid_sibling=True)

    def post(url, *, headers, json, timeout, allow_redirects):
        assert transport == "chat" and headers["Authorization"] == f"Bearer {KEY}" and json["model"] == MODEL
        return reply(completion(answer(json["messages"][-1]["content"])))

    def cli(args, *, env, stdin, **kwargs):
        assert transport == "codex" and env["CODEX_GATEWAY_API_KEY"] == KEY and KEY not in repr(args)
        contents = stdin.read().decode().split("\n\n", 1)[1]
        event = {"type": "item.completed", "item": {"type": "agent_message", "text": answer(contents)}}
        return SimpleNamespace(returncode=0, stdout=wire(event) + '\n{"type":"turn.completed"}', stderr="")

    generate = style_selection.generate_text

    def stop_after_fidelity(*args, **kwargs):
        response = generate(*args, **kwargs)
        if calls == ["discovery", "viewer", "fidelity"]:
            raise WorkerStopped()
        return response

    original_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name, *a, **kw:
                        name if name == settings.codex_binary else original_which(name, *a, **kw))
    monkeypatch.setattr("app.providers.codex_text.run_supervised", cli)
    monkeypatch.setattr("app.providers.text_generation.requests.post", post)
    monkeypatch.setattr(style_selection, "generate_text", stop_after_fidelity)
    assert worker.run_once() and worker.run_once()
    with pytest.raises(WorkerStopped):
        worker.run_once()

    worker.queue.clock.advance(settings.worker_lease_seconds + 1)
    with closing(Database(repo.store.root)) as database:
        reopened = Worker(Repository(database), settings=replace(settings, style_token_profile=None))
        reopened.queue.clock = worker.queue.clock
        job = finish(reopened, job_id)
        result = reopened.queue.results(job_id)["selection"].data
        usage = [call for call in reopened.queue.usage(job_id).calls if call.stage == "selection"]
        report = result["style_token_budget"]
    assert calls == ["discovery", "viewer", "fidelity", "rank"]
    assert [call.provider for call in usage] == ["agentrouter"] * 4
    assert all(call.model == MODEL and call.usage is None and call.input_unit == "tokens" for call in usage)
    assert report["limits"]["output_tokens"] == report["charged"]["output_tokens"] == 14_000
    assert report["charged"]["input_tokens"] == sum(call.requested_input_units for call in usage)
    assert any(batch.get("error", {}).get("code") == "style_token_budget" for batch in result["style_review"]["batches"])
    assert KEY not in wire(plan.parameters) and KEY not in wire(result)
    assert job.state in {"completed", "partial"} and result["style_review"]["ranked"]
    status = client.get(f"/status/{job.id}").json()
    assert status["selection_summary"]["review_status"] == "incomplete"
    assert "token allowance" in status["selection_summary"]["reason"]
    clip = status["clips"][0]
    compare_download(client, repo, clip)
    path, query = review_link(job, clip)
    assert client.get(path, params=query).status_code == 200


def test_style_model_switch_reselects_saved_source_and_preserves_old_media(repo, enabled, monkeypatch, tmp_path):
    client, _, speech = enabled
    env_file = tmp_path / "text-provider.env"
    model_line = f"CLIPR_AGENTROUTER_MODEL={MODEL}"
    provider_line = "CLIPR_TEXT_PROVIDER=agentrouter"
    original_config = f"{provider_line}\n{model_line}\nAGENTROUTER_API_KEY={KEY}\nCLIPR_CODEX_MODEL=codex-fixture\n"
    requests = []
    lookup = Worker(repo)
    monkeypatch.setenv("CLIPR_ENV_FILE", str(env_file))
    for variable in ("CLIPR_TEXT_PROVIDER", "CLIPR_AGENTROUTER_MODEL", "AGENTROUTER_API_KEY", "CLIPR_CODEX_MODEL"):
        monkeypatch.delenv(variable, raising=False)

    def configure(config):
        env_file.write_text(config, encoding="utf-8")
        get_settings.cache_clear()
        active = get_settings()
        monkeypatch.setattr(main, "settings", active)
        return active

    def scripted(provider, model, contents):
        job = current_recorder().claim.job
        requests.append((job.id, provider, model, contents))
        manifest = stored_parts(lookup, job.id)[style_selection.MANIFEST_KEY]["data"]
        return scripted_reviews(contents, manifest)

    def post(url, *, headers, json, timeout, allow_redirects):
        assert headers["Authorization"] == f"Bearer {KEY}" and not allow_redirects
        model = json["model"]
        if model == "removed-fixture":
            requests.append((current_recorder().claim.job.id, "agentrouter", model, None))
            return reply({"error": {"code": "model_not_found"}}, status=404)
        answer = scripted("agentrouter", model, json["messages"][-1]["content"])
        return reply(completion(answer, {"prompt_tokens": 17, "completion_tokens": 5}))

    def codex_completion(active, contents, *, max_tokens, json_output, timeout, receipt, images=(), effort=None):
        assert json_output and active.codex_model == "codex-fixture"
        assert bool(images) == (kind_of(payload(contents)) == "look")
        receipt.report(input_units=19, output_units=7, unit="tokens")
        return scripted("codex", active.codex_model, contents)

    monkeypatch.setattr("app.providers.text_generation.requests.post", post)
    monkeypatch.setattr("app.providers.codex_text.codex_completion", codex_completion)
    monkeypatch.setattr("app.providers.codex_text.signed_out", lambda settings: False)
    first_settings = configure(original_config)
    first = saved_job(client, **PREFERENCES)
    path = f"/api/v1/projects/{first['project_id']}"

    def submit(key):
        revision = client.get(path + "/draft").json()["project"]["current_revision"]
        response = client.post(path + "/creations", json={
            "expected_revision": revision, "idempotency_key": key, "source_job_id": first["id"],
        })
        assert response.status_code == 202, response.text
        return response.json()["id"]

    def verify(job, worker, provider, model):
        assert job.state == "completed", job.errors
        plan = worker.queue.plan_for(job.id)
        assert (plan.parameters["text_provider"], plan.parameters["text_model"]) == (provider, model)
        calls = [call for call in worker.queue.usage(job.id).calls if call.stage == "selection"]
        # Only the Codex CLI route also shows the model stills of the cuts.
        assert len(calls) == (7 if provider == "codex" else 6) and {(call.provider, call.model) for call in calls} == {(provider, model)}
        assert all(call.usage is not None for call in calls)
        return worker.queue.results(job.id)["selection"].data

    def media_receipts(job):
        cards = client.get(f"/status/{job.id}").json()["clips"]
        assert len(cards) == 2
        for card in cards:
            review, parameters = review_link(job, card)
            assert client.get(review, params=parameters).status_code == 200
        return [compare_download(client, repo, card) for card in cards]

    original_worker = Worker(repo, settings=first_settings)
    original = finish(original_worker, first["id"])
    original_result = verify(original, original_worker, "agentrouter", MODEL)
    original_media = media_receipts(original)
    pending_id = submit("queued-with-first-model")
    assert original_worker.queue.plan_for(pending_id).parameters["text_model"] == MODEL

    second_config = original_config.replace(model_line, "CLIPR_AGENTROUTER_MODEL=second-fixture")
    second_settings = configure(second_config)
    with closing(Database(repo.store.root)) as database:
        worker = Worker(Repository(database), settings=second_settings)
        pending = finish(worker, pending_id)
        assert pending.state == "failed" and pending.errors[0].code == "worker_configuration_changed"
        assert not worker.queue.usage(pending_id).calls
        second = finish(worker, submit("second-model"))
        second_result = verify(second, worker, "agentrouter", "second-fixture")
        assert second_result["selection_source"] == original_result["selection_source"]
        assert second_result["selection_input_hash"] != original_result["selection_input_hash"]
        first_scan = next(request[3] for request in requests if request[0] == original.id)
        second_scan = next(request[3] for request in requests if request[0] == second.id)
        assert kind_of(payload(first_scan)) == "discovery" and first_scan == second_scan
        media_receipts(second)

    removed = configure(second_config.replace("second-fixture", "removed-fixture"))
    with closing(Database(repo.store.root)) as database:
        worker = Worker(Repository(database), settings=removed)
        unavailable = finish(worker, submit("removed-model"))
        assert unavailable.state == "failed" and unavailable.errors[0].code == "provider_model_unavailable"
        assert "CLIPR_AGENTROUTER_MODEL" in unavailable.errors[0].message

    codex = configure(second_config.replace(provider_line, "CLIPR_TEXT_PROVIDER=codex"))
    with closing(Database(repo.store.root)) as database:
        worker = Worker(Repository(database), settings=codex)
        fallback = finish(worker, submit("codex"))
        fallback_result = verify(fallback, worker, "codex", "codex-fixture")
        assert fallback_result["selection_source"] == original_result["selection_source"]
        assert fallback_result["selection_input_hash"] not in {
            original_result["selection_input_hash"], second_result["selection_input_hash"],
        }
        media_receipts(fallback)
        assert media_receipts(original) == original_media
        assert len(speech.calls) == 1
    assert configure(second_config).text_model == "second-fixture"


@pytest.mark.skipif(not os.getenv("CLIPR_PLAYWRIGHT_MODULE"), reason="Needs the configured Playwright and Chrome")
def test_style_controls_in_workspace(repo, enabled, long_source, monkeypatch, tmp_path):
    _, source, speech = enabled
    imports, requests, renders = [], {}, {}
    lookup = Worker(repo)

    def import_fixture(service, url):
        imports.append(url)
        if url.endswith("CaNcEl00000"):
            time.sleep(5)
        return source

    def generate_content(*, contents, **kwargs):
        job = current_recorder().claim.job
        plan = lookup.queue.plan_for(job.id)
        style = plan.parameters["effective_clip_style"]
        requests[job.id] = requests.get(job.id, 0) + 1
        manifest = stored_parts(lookup, job.id)[style_selection.MANIFEST_KEY]["data"]
        return model_reply(contents, scripted_reviews(contents, manifest,
            invalid_sibling=style == "funny" and "url" in plan.parameters, style=style))

    extract = clipper.extract_clip

    def render_fixture(path, start, end, output, **kwargs):
        job = current_recorder().claim.job
        plan = lookup.queue.plan_for(job.id)
        rendered = renders.setdefault(job.id, [])
        rendered.append((start, end))
        if plan.parameters.get("url") == URL and plan.parameters["effective_clip_style"] == "funny" and rendered == [(20, 25), (370, 378)]:
            raise MediaError("fixture_render_timeout", "The second clip stopped during rendering.", stage="clip_render", retryable=True)
        return extract(path, start, end, output, **kwargs)

    monkeypatch.setattr(AssetService, "import_youtube", import_fixture)
    monkeypatch.setattr(clipper, "extract_clip", render_fixture)
    monkeypatch.setattr("app.providers.text_generation.get_genai_client",
                        lambda: SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    (tmp_path / "fixture.json").write_text(wire({"file": str(long_source), "url": URL}), encoding="utf-8")
    run_phone_browser(repo, main.app, "p07/selection/S09/browser.mjs", tmp_path)

    receipt_path = tmp_path / "browser.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    funny, motivational = (repo.get_job(receipt[key]["id"]) for key in ("funny", "motivational"))
    plans = [lookup.queue.plan_for(job.id) for job in (funny, motivational)]
    assert [plan.parameters["effective_clip_style"] for plan in plans] == ["funny", "motivational"]
    assert funny.project_id == motivational.project_id and funny.id != motivational.id
    assert len(repo.list_jobs(funny.project_id, kind="clip_extraction")) == 2
    assert funny.transcription_ids == motivational.transcription_ids and len(funny.transcription_ids) == 1
    data = [lookup.queue.results(job.id) for job in (funny, motivational)]
    assert all(result["import"].artifact_ids == [source.id] for result in data)
    assert plans[1].parameters["retained_analysis_id"] == funny.transcription_ids[0]
    assert "retained_selection_job_id" not in plans[1].parameters
    assert data[0]["selection"].data["selection_input_hash"] != data[1]["selection"].data["selection_input_hash"]
    assert imports == [URL, "https://www.youtube.com/watch?v=CaNcEl00000"]
    assert len(speech.calls) == 2  # One URL source and one automatic upload.
    assert renders[funny.id] == [(20, 25), (370, 378), (370, 378)] and requests[funny.id] == 7
    assert renders[motivational.id] == [(54, 61)] and requests[motivational.id] == 6
    old_card = data[0]["render"].data["clips"][0]
    asset, path = AssetService(repo).resolve(old_card["asset_id"])
    assert sha256(path.read_bytes()).hexdigest() == asset.sha256 == receipt["original_sha256"]
    validate_media(path, required=("video", "audio"))
    receipt.update({"youtube_imports": imports, "speech_calls": len(speech.calls), "selection_requests": requests,
                    "renders": renders, "shared_source": source.id, "shared_analysis": funny.transcription_ids[0]})
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


@pytest.mark.parametrize("retry_mode", ["same-job", "saved-video", "legacy-saved-video", "new-style"])
def test_style_sparse_retry_preserves_rank_media_and_saved_edit(repo, enabled, monkeypatch, tmp_path, retry_mode):
    client, _, speech = enabled
    legacy_copy = retry_mode == "legacy-saved-video"
    job_id = saved_job(client, **PREFERENCES)["id"]
    worker = Worker(repo)
    calls = script_provider(monkeypatch, worker, job_id, invalid_sibling=True)
    extract = clipper.extract_clip
    rendered = []

    def fail_second(path, start, end, output, **kwargs):
        rendered.append((start, end))
        if rendered == [(20, 25), (370, 378)]:
            raise MediaError("fixture_render_timeout", "The second clip stopped during rendering.", stage="clip_render", retryable=True)
        return extract(path, start, end, output, **kwargs)

    monkeypatch.setattr(clipper, "extract_clip", fail_second)
    job = finish(worker, job_id)
    assert job.state == "partial", job.errors
    status = client.get(f"/status/{job.id}").json()
    assert status["selection_summary"]["review_status"] == "incomplete"
    assert status["selection_summary"]["examined_lines"] == 12
    assert [failure["clip_number"] for failure in status["failures"]] == [2]
    first, = status["clips"]
    original = compare_download(client, repo, first)
    assert first["recommendation"]["evidence_quote"] == REPLY
    path, identity = review_link(job, first)
    before = client.get(path, params=identity).json()
    assert before["selection_method"] == "reviewed" and not before["include_captions"] and not before["include_gameplay"]
    interval = {"start_us": 20_000_000, "end_us": 25_500_000}
    edited = client.post(path + "/sequence", json={**identity, "expected_revision": before["current_revision"],
        "interval": interval, "include_captions": True, "include_gameplay": True, "clip_rate": "5/4", "gameplay_rate": "3/2"})
    assert edited.status_code == 200, edited.text
    edit = edited.json()
    assert edit["sequence"]["audio"][0]["source"] == interval and edit["captions"]["groups"]
    assert edit["include_gameplay"] and edit["clip_rate"] == "5/4" and edit["gameplay_rate"] == "3/2"
    export = client.post("/api/v1/jobs", json={"kind": "export", "project_id": job.project_id,
        "revision": edit["current_revision"], "sequence_id": edit["sequence"]["id"], "idempotency_key": "style-edit"})
    assert export.status_code == 202, export.text
    exported = finish(worker, export.json()["id"])
    assert exported.state == "completed", exported.errors
    record = repo.get_export(exported.export_ids[0])
    edited_download = compare_download(client, repo, {"asset_id": record.asset_id,
        "download_url": f"/api/v1/exports/{record.id}/content"})
    assert abs(edited_download["duration_us"] - 4_400_000) < 90_000

    initial_calls = len(calls)
    # Details that turn up later must not make the accepted choice look like another one.
    monkeypatch.setattr(Repository, "video_background", lambda *_: {"title": "Found later"})
    if retry_mode == "same-job":
        response = client.post(f"/retry/{job.id}", json={"expected_attempt_id": status["retry_attempt_id"]})
        retry_id = job.id
    else:
        project = f"/api/v1/projects/{job.project_id}"
        restyle = retry_mode == "new-style"
        changed = client.put(project + "/draft", json={"expected_revision": edit["current_revision"], "save_id": new_id(),
            "name": "Changed after delivery", "draft": {"kind": "clips", "url": URL,
            "clip_style": "motivational" if restyle else "story", "max_clips": 1, "include_gameplay": not restyle}})
        assert changed.status_code == 200, changed.text
        if not restyle:
            monkeypatch.setenv("CLIPR_STYLE_CLIPS", "false")
            get_settings.cache_clear()
        response = client.post(project + "/creations", json={"expected_revision": changed.json()["draft_revision"],
            "source_job_id": job.id, "idempotency_key": "style-render-retry",
            **({"selection_mode": "new_style"} if restyle else {})})
        retry_id = response.json().get("id")
    assert response.status_code == 202, response.text
    with closing(Database(repo.store.root)) as database:
        reopened = Worker(Repository(database))
        retry_at = repo.get_job(retry_id).stages[-1].retry_at
        if retry_at:
            reopened.queue.clock = lambda: retry_at
        if retry_mode == "new-style":
            new_calls = script_provider(monkeypatch, reopened, retry_id, style="motivational")
        with monkeypatch.context() as previous:
            if legacy_copy:
                previous.setattr("app.storage.playback_service.clip_sequence_for_output", lambda sequence, _: sequence)
            retried = finish(reopened, retry_id)
        if retry_mode == "new-style":
            assert retried.state == "completed" and retried.transcription_ids == job.transcription_ids
            assert len(new_calls) == 6 and len(speech.calls) == 1
            assert rendered == [(20, 25), (370, 378), (54, 61)]
            latest = client.get(f"/status/{retry_id}").json()
            assert latest["selection_summary"]["style"] == "motivational"
            compare_download(client, repo, latest["clips"][0])
            assert compare_download(client, repo, first) == original
            assert client.get(path, params=identity).json()["sequence"] == edit["sequence"]
            return
        assert retried.state == "partial" and [error.code for error in retried.errors] == ["style_review_incomplete"]
    assert len(calls) == initial_calls and len(speech.calls) == 1
    assert rendered == [(20, 25), (370, 378), (370, 378)]
    final = client.get(f"/status/{retry_id}").json()
    assert [card["clip_number"] for card in final["clips"]] == [1, 2] and not final["failures"]
    assert final["clips"][0]["recommendation"] == first["recommendation"]
    assert compare_download(client, repo, final["clips"][0]) == original
    recovered = compare_download(client, repo, final["clips"][1])
    assert final["clips"][1]["recommendation"]["source"] == {"start_us": 370_000_000, "end_us": 378_000_000}
    after = client.get(path, params=identity).json()
    assert after["sequence"] == edit["sequence"] and after["clip_rate"] == edit["clip_rate"]
    assert compare_download(client, repo, first) == original
    if retry_mode in {"saved-video", "legacy-saved-video"}:
        playback = PlaybackService(repo)
        original_recipe = playback._recipe(job, first["asset_id"])
        copied_recipe = playback._recipe(retried, final["clips"][0]["asset_id"])
        assert (copied_recipe.sequence.id == original_recipe.sequence.id) is legacy_copy
        assert copied_recipe.captions == original_recipe.captions
        sequence_ids = {edit["sequence"]["id"]}
        retry_edits = []
        for card in final["clips"]:
            retry_path, retry_identity = review_link(retried, card)
            response = client.get(retry_path, params=retry_identity)
            assert response.status_code == 200, response.text
            review = response.json()
            assert review["proposed"] == card["recommendation"]["source"] and review["sequence"] is None
            edited_retry = client.post(retry_path + "/sequence", json={**retry_identity,
                "expected_revision": review["current_revision"], "interval": review["proposed"],
                "include_captions": True, "clip_rate": "3/2"})
            assert edited_retry.status_code == 200, edited_retry.text
            saved = edited_retry.json()
            assert saved["sequence"]["captured_clip"]["output_asset_id"] == card["asset_id"]
            assert saved["sequence"]["id"] not in sequence_ids and saved["captions"]["groups"]
            assert saved["clip_rate"] == "3/2"
            sequence_ids.add(saved["sequence"]["id"])
            retry_edits.append((retry_path, retry_identity, saved))
        with TestClient(main.app) as restarted:
            for retry_path, retry_identity, saved in retry_edits:
                restored = restarted.get(retry_path, params=retry_identity).json()
                assert restored["sequence"] == saved["sequence"] and restored["captions"] == saved["captions"]
                assert restored["clip_rate"] == saved["clip_rate"]
            latest_original = restarted.get(path, params=identity).json()
            assert latest_original["sequence"] == edit["sequence"] and latest_original["captions"] == edit["captions"]
            assert (latest_original["clip_rate"], latest_original["gameplay_rate"]) == ("5/4", "3/2")
            assert compare_download(restarted, repo, first) == original
            assert compare_download(restarted, repo, final["clips"][0]) == original
            assert compare_download(restarted, repo, final["clips"][1]) == recovered
            assert compare_download(restarted, repo, {"asset_id": record.asset_id,
                "download_url": f"/api/v1/exports/{record.id}/content"}) == edited_download
    (tmp_path / "delivery.json").write_text(wire({"retry": retry_mode, "calls_before_and_after": [initial_calls, len(calls)],
        "render_intervals_seconds": rendered, "selection_summary": final["selection_summary"], "original_clip": original,
        "recovered_clip": recovered, "saved_edit_revision": edit["current_revision"], "edited_export": edited_download}),
        encoding="utf-8")


def test_style_render_validation_rejects_changed_rank_evidence_and_revised_bounds(scan_job):
    worker, job_id, _ = scan_job(scripted_reviews, max_clips=3, style_review=True, speech_lines=LINES)
    assert worker.run_once()  # Save the selection before any media is rendered.
    plan = worker.queue.plan_for(job_id)
    analysis_id, = worker.queue.repository.get_job(job_id).transcription_ids
    analysis = worker.queue.repository.get_speech_analysis(analysis_id)
    data = worker.queue.results(job_id)["selection"].data
    dialogue = dialogue_boundaries(analysis, phrase_edges=True)
    options = DialogueOptions.model_validate(plan.parameters["dialogue_options"])
    source = worker.queue.repository.get_asset(analysis.source_asset_id)
    duration = source.metadata.duration_us
    candidates = resolve_style_candidates(data, dialogue, options, duration, plan.versions)
    first = candidates[0]
    assert visual_citations(first, data) and all(citation["source"]["end_us"] <= first["end_us"]
                                                for citation in visual_citations(first, data))
    for change in ("rank", "fidelity", "quote", "bounds", "version"):
        corrupt = deepcopy(data)
        report = corrupt["style_review"]
        if change == "rank":
            report["ranked"].reverse()
        elif change == "fidelity":
            report["reviews"][first["cut_id"]]["fidelity"]["evidence_refs"] = [new_id()]
        elif change == "quote":
            report["ranked"][0]["evidence_quote"] = "An invented quote."
            next(entry for entry in report["batches"] if entry["kind"] == "rank")["choices"][0]["evidence_quote"] = "An invented quote."
        elif change == "bounds":
            report["revised_cuts"][0]["end_us"] -= 1
        else:
            report["version"] = "unavailable-version"
        with pytest.raises(MediaError, match="no longer matches"):
            resolve_style_candidates(corrupt, dialogue, options, duration, plan.versions)
    context = saved_context(worker, job_id)
    assert style_render_candidates(context, data, source, analysis) == candidates
    with pytest.raises(MediaError, match="captured source and preferences"):
        style_render_candidates(context, data, source.model_copy(update={"sha256": "0" * 64}), analysis)
    context.claim.plan = plan.model_copy(update={"parameters": {**plan.parameters, "effective_clip_style": "story"}})
    with pytest.raises(MediaError, match="captured source and preferences"):
        style_render_candidates(context, data, source, analysis)


def test_empty_rank_after_exhausted_revision_delivers_only_faithful_drafts(scan_job):
    def respond(contents, manifest):
        reply = scripted_reviews(contents, manifest, abstain=True)
        request = payload(contents)
        if kind_of(request) == "fidelity":
            decisions = json.loads(reply)
            for cut, decision in zip(request["cuts"], decisions, strict=True):
                if cut["viewer"]["takeaway"].startswith("Attendance doubled. Only"):
                    ref = cut["before"][-1]["ref"]
                    decision.update(verdict="revise", extend_start_to=ref, evidence_refs=[ref])
            return wire(decisions)
        return reply

    worker, job_id, _ = scan_job(respond, style_review=True, speech_lines=LINES, max_clips=3)
    job = finish(worker, job_id)
    assert job.state == "partial" and job.artifact_ids, job.errors
    data = worker.queue.results(job_id)["selection"].data
    report = data["style_review"]
    assert report["outcomes"]["repair_limit"] and not report["ranked"] and not report["complete"]
    assert data["selection_warning"]["code"] == "style_review_incomplete"
    assert report["batches"][-1]["choices"] == []
    cuts = data["cut_construction"]["cuts"] + report["revised_cuts"]
    verified = {(c["start_us"], c["end_us"]) for c in cuts if c["cut_id"] in report["verified_cut_ids"]}
    for draft in data["candidates"]:
        assert draft["selection_method"] == "transcript_draft" and "recommendation" not in draft
        assert (draft["start_us"], draft["end_us"]) in verified and draft["draft_review"] == "checked"
    analysis = worker.queue.repository.get_speech_analysis(job.transcription_ids[0])
    source = worker.queue.repository.get_asset(analysis.source_asset_id)
    report["reviews"][report["verified_cut_ids"][0]]["viewer"]["payoff_quote"] = "Invented payoff"
    with pytest.raises(MediaError, match="reviewed source cuts"):
        style_render_candidates(saved_context(worker, job_id), data, source, analysis)


def test_style_timeout_retries_then_fails_without_inventing_clips(scan_job):
    def timeout(contents, manifest):
        raise TimeoutError("offline")

    worker, job_id, calls = scan_job(timeout, style_review=True, speech_lines=LINES)
    attempts = worker.queue.repository.get_job(job_id).retry_policy.max_attempts
    for _ in range(attempts - 1):
        assert worker.run_once()
        assert worker.queue.repository.get_job(job_id).stages[2].state == "waiting_retry"
        worker.queue.clock.advance(40)
    job = finish(worker, job_id)
    assert len(calls) == attempts and job.state == "failed" and not job.artifact_ids
    assert job.errors[0].code == "provider_retry_limit" and "no picks" in job.errors[0].message
    data = worker.queue.results(job_id)["selection"].data
    assert not data["discovery"]["examined_focus"] and not data["candidates"] and "selection_method" not in data


@pytest.mark.parametrize("stopped", ["viewer", "fidelity", "rank"])
def test_unfinished_review_delivers_the_models_own_picks_in_its_order(scan_job, stopped):
    def respond(contents, manifest):
        if kind_of(payload(contents)) == stopped:
            raise TimeoutError("offline")
        return scripted_reviews(contents, manifest)

    worker, job_id, calls = scan_job(respond, style_review=True, speech_lines=LINES, max_clips=5)
    for _ in range(worker.queue.repository.get_job(job_id).retry_policy.max_attempts - 1):
        assert worker.run_once()
        worker.queue.clock.advance(40)
    job = finish(worker, job_id)
    assert job.state == "partial" and job.artifact_ids, job.errors
    data = worker.queue.results(job_id)["selection"].data
    report, proposals = data["style_review"], data["discovery"]["proposals"]
    assert data["selection_warning"]["code"] == "provider_timeout" and "Watch each one" in data["selection_warning"]["message"]
    cuts = {(cut["start_us"], cut["end_us"]): cut["cut_id"] for cut in data["cut_construction"]["cuts"] + report["revised_cuts"]}
    picked = [cuts[draft["start_us"], draft["end_us"]] for draft in data["candidates"]]
    if stopped == "rank":
        assert set(picked) == set(report["verified_cut_ids"])
    else:
        assert picked == report["finalist_cut_ids"][:len(picked)] and len(picked) == 5
    reasons = {proposal["reason"] for proposal in proposals}
    for draft in data["candidates"]:
        # Publishing holds every transcript draft, so an unreviewed pick is never posted by itself.
        assert draft["selection_method"] == "transcript_draft" and "recommendation" not in draft
        assert draft["draft_review"] == ("checked" if stopped == "rank" else "unfinished")
        assert draft["why_viral"] in reasons
    cards = worker.queue.results(job_id)["render"].data["clips"]
    assert [card["draft_review"] for card in cards] == [draft["draft_review"] for draft in data["candidates"]]

    plan = worker.queue.plan_for(job_id)
    analysis = worker.queue.repository.get_speech_analysis(job.transcription_ids[0])
    source = worker.queue.repository.get_asset(analysis.source_asset_id)
    context = saved_context(worker, job_id)
    assert style_render_candidates(context, data, source, analysis) == data["candidates"]
    with pytest.raises(MediaError, match="different version"):
        style_render_candidates(context, {**data, "draft_policy": "picked-drafts-v0"}, source, analysis)

    # A project saved before this policy still checks against the excerpts it delivered.
    options = DialogueOptions.model_validate(plan.parameters["dialogue_options"])
    dialogue = dialogue_boundaries(analysis, phrase_edges=True)
    earlier = {key: value for key, value in data.items() if key != "draft_policy"}
    earlier["candidates"] = transcript_drafts(dialogue, options, source.metadata.duration_us, [])
    assert earlier["candidates"] != data["candidates"]
    assert style_render_candidates(context, earlier, source, analysis) == earlier["candidates"]


def test_picks_leave_out_rejected_cuts_and_put_media_dependent_cuts_last(scan_job):
    def respond(contents, manifest):
        request = payload(contents)
        reply = json.loads(scripted_reviews(contents, manifest)) if kind_of(request) != "rank" else None
        if kind_of(request) == "discovery":
            return wire([{**item, "needs_media": item["quote"] == FILLER} for item in reply])
        if kind_of(request) == "fidelity":
            # Leave the first proposal and the last one unchecked. Everything else gets a verdict.
            kept = [item for item, cut in zip(reply, request["cuts"], strict=True)
                    if FILLER not in cut["viewer"]["takeaway"] and LATE_PAYOFF not in cut["viewer"]["takeaway"]]
            return wire([{**item, "verdict": "drop", "extend_start_to": None, "extend_end_to": None} for item in kept])
        if kind_of(request) == "repair":
            return "[]"
        return wire(reply)

    worker, job_id, _ = scan_job(respond, style_review=True, speech_lines=LINES, max_clips=5)
    job = finish(worker, job_id)
    assert job.state == "partial", job.errors
    drafts = worker.queue.results(job_id)["selection"].data["candidates"]
    assert [draft["title"] for draft in drafts] == [" ".join(LATE_PAYOFF.split()[:12]), FILLER]


def test_timed_out_review_is_retried_after_a_scan_that_cannot_be_used(scan_job):
    timeouts = []

    def respond(contents, manifest):
        request = payload(contents)
        kind = kind_of(request)
        if kind == "repair" or kind == "discovery" and request["focus"][0] == manifest["batches"][-1]["focus"][0]:
            return "{}"
        if kind == "fidelity" and not timeouts:
            timeouts.append(kind)
            raise TimeoutError("offline")
        return scripted_reviews(contents, manifest)

    worker, job_id, _ = scan_job(respond, style_review=True, speech_lines=LINES, max_clips=3)
    assert worker.run_once()
    assert worker.queue.repository.get_job(job_id).stages[2].state == "waiting_retry"
    worker.queue.clock.advance(40)
    job = finish(worker, job_id)
    assert job.state == "partial", job.errors
    data = worker.queue.results(job_id)["selection"].data
    assert data["style_review"]["ranked"] and "selection_method" not in data
    assert data["discovery"]["missing_focus"]


def test_style_quota_failure_makes_no_clips_and_retains_source(scan_job, monkeypatch):
    monkeypatch.setenv("CLIPR_PROVIDER_RETRY_ATTEMPTS", "1")
    get_settings.cache_clear()

    def rate_limited(contents, manifest):
        raise HTTPFailure(429)

    worker, job_id, calls = scan_job(rate_limited, style_review=True, speech_lines=LINES)
    job = finish(worker, job_id)
    assert job.state == "failed" and not job.artifact_ids and len(calls) == 1
    assert job.errors[0].code == "provider_retry_limit"
    assert "usage limit. There were no picks" in job.errors[0].message
    results = worker.queue.results(job_id)
    assert not results["selection"].data["candidates"]
    # The page offers "Retry from saved video" while the source is available.
    assert worker.queue.repository.get_asset(results["import"].data["source_asset_id"]).availability == "available"


def test_style_model_requests_leave_time_for_rendering():
    plan = SimpleNamespace(versions={"clip_style_review": "dialogue-style-review-v1"},
        parameters={"dialogue_options": {"max_choices": 2, "max_duration_us": 15_000_000}, "arcade_loop": None})
    policy = SimpleNamespace(synchronous_timeout_us=60_000_000)
    execution = SimpleNamespace(record=SimpleNamespace(timeout_seconds=300), remaining=lambda: 155)
    assert style_selection.style_request_timeout(plan, execution, policy) == 15
    execution.remaining = lambda: 139
    with pytest.raises(MediaError, match="time reserved for rendering"):
        style_selection.style_request_timeout(plan, execution, policy)


def test_style_summary_discloses_timing_gaps_with_successful_review():
    plan = SimpleNamespace(parameters={"effective_clip_style": "funny"})
    selection = StageOutput(data={"discovery": {"eligible_lines": 2, "examined_focus": [1, 3], "excluded_timing": [2],
        "excluded_timing_us": 2_500_000}, "selection_source": {"coverage": {"gaps": [{"reason": "boundary_conflict"}]}},
        "style_review": {"complete": True, "ranked": [{"rank": 1}], "reviews": {"cut": {"fidelity": {}}}}})
    assert style_summary(plan, selection, True, None) == {"style": "funny", "eligible_lines": 2, "examined_lines": 2,
        "timing_excluded_lines": 1, "timing_excluded_us": 2_500_000, "timing_gap_count": 1, "reviewed_cuts": 1,
        "ranked_cuts": 1, "review_status": "complete", "reason": "Excluded 2.5 seconds with uncertain transcript timing."}
