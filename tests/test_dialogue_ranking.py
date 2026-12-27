"""Captured audience preferences and ranked cuts through the real API and worker."""
from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

import clipper
from app.core.settings import DEFAULT_OPENROUTER_MODEL, get_settings
from app.domain.base import new_id
from app.domain.dialogue import DialogueOptions
from app.domain.dialogue_discovery import RANK_VERSION, wire
from app.media.errors import MediaError
from app.media.probe import validate_media
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.repository import Repository
from app.worker import dialogue_selection as selection
from app.worker.dialogue_review import AUDIENCE, FIDELITY, VIEWER
from app.worker.runtime import Worker
from test_dialogue import URL
from test_dialogue_discovery import long_payload, long_source, wired
from test_dialogue_review import CLAIM, NEIGHBOR, REPAIRED, SOURCE, reviewed_model
from test_worker import Clock, finish, media, repo

BRIEF = "Library operators looking for specific service changes"
SETTINGS = {"audience": BRIEF, "min_duration_seconds": 2, "max_duration_seconds": 8, "max_clips": 2}


def saved_job(client, **options):
    project = client.post("/api/v1/projects", json={"name": "Ranked dialogue", "kind": "clips"}).json()
    path = f"/api/v1/projects/{project['id']}"
    draft = {"kind": "clips", "url": URL, **options}
    response = client.put(f"{path}/draft", json={"expected_revision": 1, "save_id": new_id(),
        "name": project["name"], "draft": draft})
    assert response.status_code == 200 and response.json()["draft"] == draft
    assert client.get(f"{path}/draft").json()["draft"] == draft
    receipt = client.post(f"{path}/creations", json={"expected_revision": 2, "idempotency_key": "ranked-fixture"})
    assert receipt.status_code == 202
    return receipt.json()


def ranked_model(calls, *, audience=BRIEF, timeout_at_second_pick=False, invalid_evidence=False, abstain=False):
    legacy = reviewed_model([])()

    def generate_content(*, model, contents, config):
        kind, prefix = next((kind, prompt) for kind, prompt in (
            ("scan", selection.AUDIENCE_DISCOVERY), ("viewer", VIEWER), ("fidelity", FIDELITY),
            ("shortlist", selection.AUDIENCE_SHORTLIST), ("rank", selection.COMPARE)) if contents.startswith(prompt))
        payload = json.loads(contents[len(prefix):])
        calls.append({"kind": kind, "payload": payload})
        assert payload["audience"] == audience
        if kind == "rank":
            if timeout_at_second_pick and payload["already_selected"] and sum(
                    call["kind"] == "rank" and bool(call["payload"]["already_selected"]) for call in calls) == 1:
                raise TimeoutError("ranking comparison interrupted")
            wanted = NEIGHBOR if audience == BRIEF else REPAIRED
            cut = next((cut for cut in payload["contenders"] if cut["text"] == wanted), payload["contenders"][0])
            result = ({"cut_id": None, "reason": "The cuts add no useful information for this audience.",
                       "evidence_quote": None} if abstain else
                      {"cut_id": cut["cut_id"], "reason": f"Next for {audience}: {cut['text']}",
                       "evidence_quote": "Words from another cut." if invalid_evidence else cut["text"]})
            return SimpleNamespace(text=wire(result), usage_metadata=None)
        if kind == "shortlist":
            result = [{"cut_id": cut["cut_id"], "title": "Outdoor returns" if cut["text"] == NEIGHBOR else "Weekend wait times",
                       "why_viral": "Preliminary assessment", "viral_score": 8 if cut["text"] == NEIGHBOR else 9,
                       "content_type": "fact"} for cut in payload["cuts"]]
            return SimpleNamespace(text=wire(result), usage_metadata=None)
        old_prompt = {"viewer": VIEWER, "fidelity": FIDELITY, "scan": selection.DISCOVER}[kind]
        payload.pop("audience")
        if kind == "viewer":
            payload["audience"] = AUDIENCE
        return legacy.models.generate_content(model=model, contents=old_prompt + wire(payload), config=config)

    return lambda: SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))


def collect(client, worker, job_id):
    status = client.get(f"/status/{job_id}").json()
    report = worker.queue.results(job_id)["selection"].data
    playback = []
    for candidate, clip in zip(report["candidates"], status["clips"], strict=True):
        number = candidate["clip_number"]
        assert clip["clip_number"] == number
        assert clip["recommendation"] == candidate["recommendation"]
        assert clip["download_url"] == f"/download/clip/{job_id}/{number}"
        assert worker.queue.repository.resolve_alias("clip", job_id, number) == clip["asset_id"]
        asset, path = AssetService(worker.queue.repository).resolve(clip["asset_id"])
        media = validate_media(path, required=("video", "audio"))
        assert abs(media.duration - candidate["duration"]) < .1
        download = client.get(clip["download_url"])
        assert download.status_code == 200 and download.content == path.read_bytes()
        recipe = client.get(f"/api/v1/jobs/{job_id}/outputs/{asset.id}/playback?revision={status['revision']}").json()
        assert recipe["sequence"]["items"][0]["source"] == candidate["recommendation"]["source"]
        playback.append({"title": clip["title"], "validated_duration_seconds": media.duration,
                         "output_sha256": asset.sha256, "download_url": clip["download_url"]})
    return {"job_id": job_id, "project_id": status["project_id"], "revision": status["revision"],
            "report": report, "playback": playback}


def test_ranked_form_options_and_sparse_retry_keep_published_clip(repo, wired, tmp_path, monkeypatch):
    client, source, speech = wired
    speech.body = wire(long_payload(SOURCE)).encode()
    calls, rendered = [], []
    monkeypatch.setattr("app.providers.text_generation.get_genai_client", ranked_model(calls, timeout_at_second_pick=True))
    extract = clipper.extract_clip

    def interrupted_render(path, start, end, output, **kwargs):
        rendered.append((start, end))
        if (start, end) == (8, 15) and rendered.count((8, 15)) == 1:
            raise MediaError("fixture_render_timeout", "The second clip did not finish rendering.",
                             stage="clip_render", retryable=True)
        return extract(path, start, end, output, **kwargs)

    monkeypatch.setattr(clipper, "extract_clip", interrupted_render)
    saved = saved_job(client, **SETTINGS)
    job_id, project = saved["id"], saved["project_id"]
    draft = client.put(f"/api/v1/projects/{project}/draft", json={"expected_revision": saved["revision"],
        "save_id": new_id(), "name": "Changed after submission",
        "draft": {"kind": "clips", "url": URL, "audience": "Another audience", "max_clips": 1}})
    assert draft.status_code == 200
    worker = Worker(repo)
    clock = Clock()
    worker.queue.clock = clock
    plan = worker.queue.plan_for(job_id)
    assert plan.versions["clip_selector"] == RANK_VERSION
    assert plan.parameters["clip_profile"] == "dialogue" and plan.parameters["clip_audience"] == BRIEF
    assert plan.parameters["dialogue_options"] == {"min_duration_us": 2_000_000, "max_duration_us": 8_000_000, "max_choices": 2}
    for _ in range(3):
        assert worker.run_once()
    interrupted = worker.queue.results(job_id)["selection"]
    assert interrupted.errors[0].code == "provider_timeout"
    assert not interrupted.no_candidates and not interrupted.data["discovery"]["complete"]
    assert [part["status"] for part in interrupted.data["discovery"]["ranking"]] == ["completed", "failed"]
    clock.advance(5)
    with_reopened = Database(repo.store.root)
    try:
        worker = Worker(Repository(with_reopened))
        worker.queue.clock = clock
        assert finish(worker, job_id).state == "partial"
        assert rendered == [(15.5, 19), (8, 15)]
        partial = client.get(f"/status/{job_id}").json()
        assert partial["can_retry"] and [clip["clip_number"] for clip in partial["clips"]] == [1]
        assert [failure["clip_number"] for failure in partial["failures"]] == [2]
        first = partial["clips"][0]
        original = client.get(first["download_url"]).content
        report = worker.queue.results(job_id)["selection"].data
        assert report["discovery"]["ranking"][0]["reused"]
        assert partial["failures"][0]["recommendation"] == report["candidates"][1]["recommendation"]
        assert [item["text"] for item in report["candidates"]] == [NEIGHBOR, REPAIRED]
        assert len([call for call in calls if call["kind"] == "rank" and not call["payload"]["already_selected"]]) == 1
        assert any(call["kind"] == "fidelity" and call["payload"]["viewer"]["takeaway"] == CLAIM for call in calls)
        assert client.get(f"/download/clip/{job_id}/2").status_code == 404
        response = client.post(f"/retry/{job_id}", json={"expected_attempt_id": partial["retry_attempt_id"]})
        assert response.status_code == 202 and response.json()["status"] == "pending"
        clock.now = max(clock.now, repo.get_job(job_id).stages[-1].retry_at)
    finally:
        with_reopened.close()

    reopened = Database(repo.store.root)
    try:
        worker = Worker(Repository(reopened))
        worker.queue.clock = clock
        assert finish(worker, job_id).state == "completed"
        assert rendered == [(15.5, 19), (8, 15), (8, 15)]
        final = client.get(f"/status/{job_id}").json()
        assert final["clips"][0] == first and client.get(first["download_url"]).content == original
        assert not final["failures"] and len(final["clips"]) == 2
        assert len(speech.calls) == 1
        reports = [collect(client, worker, job_id)]

        calls_default = []
        monkeypatch.setattr("app.providers.text_generation.get_genai_client", ranked_model(calls_default, audience=AUDIENCE))
        request = client.post("/process", json={"youtube_url": URL})
        assert request.status_code == 200
        compatible = request.json()["job_id"]
        assert finish(worker, compatible).state == "completed"
        reports.append(collect(client, worker, compatible))
        assert [candidate["text"] for candidate in reports[-1]["report"]["candidates"]] == [REPAIRED, NEIGHBOR]
        assert report["selection_source"]["input_hash"] == reports[-1]["report"]["selection_source"]["input_hash"]
        assert report["selection_input_hash"] != reports[-1]["report"]["selection_input_hash"]
        assert {candidate["cut_id"] for candidate in report["candidates"]} == {
            candidate["cut_id"] for candidate in reports[-1]["report"]["candidates"]}
        assert len(speech.calls) == 1
        (tmp_path / "ranking-evidence.json").write_text(json.dumps({"jobs": reports, "calls": calls,
            "default_calls": calls_default, "partial": partial, "rendered": rendered},
            indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    finally:
        reopened.close()

    changed = deepcopy(report)
    changed["candidates"][0]["recommendation"]["evidence_quote"] = CLAIM
    with pytest.raises(MediaError, match="recommendation does not match"):
        selection.reviewed_render_candidates(changed, source, DialogueOptions(min_duration_us=2_000_000,
            max_duration_us=8_000_000, max_choices=2), ranking_settings={"audience": BRIEF, "profile": "dialogue"})


@pytest.mark.parametrize(("change_captions", "upgrade_renderer", "expired"),
                         [(False, False, False), (True, False, False), (False, True, False), (False, False, True)])
def test_saved_render_retry_reuses_only_matching_published_clips(repo, wired, monkeypatch, change_captions, upgrade_renderer, expired):
    from app.media.export import LEGACY_EXPORT_VERSION
    from app.storage.retention_service import RetentionService

    if expired:
        monkeypatch.setenv("CLIPR_CLIP_OUTPUT_RETENTION_MODE", "enforce")
        get_settings.cache_clear()
        clock = Clock()
        access = RetentionService(repo, clock=clock)
        monkeypatch.setattr("app.api.v1.RetentionService", lambda repo: access)

    if upgrade_renderer:
        monkeypatch.setattr("app.worker.workflows.shot_evidence", lambda *args: {})
    client, _, speech = wired
    speech.body = wire(long_payload(SOURCE)).encode()
    calls, renders = [], []
    monkeypatch.setattr("app.providers.text_generation.get_genai_client", ranked_model(calls))
    extract = clipper.extract_clip

    def interrupted(path, start, end, output, **kwargs):
        renders.append((start, end))
        if len(renders) == 2:
            raise MediaError("job_time_limit", "The render reached its deadline.", stage="render")
        return extract(path, start, end, output, **kwargs)

    monkeypatch.setattr(clipper, "extract_clip", interrupted)
    worker = Worker(repo)
    if expired:
        worker.queue.clock = clock
    with monkeypatch.context() as previous:
        if upgrade_renderer:
            previous.setattr("app.worker.versions.EXPORT_VERSION", LEGACY_EXPORT_VERSION)
            previous.setattr("app.storage.playback_service.EXPORT_VERSION", LEGACY_EXPORT_VERSION)
        saved = saved_job(client, **SETTINGS, include_gameplay=False, include_captions=False)
        first = finish(worker, saved["id"])
    assert first.state == "partial" and first.stages[-1].state == "failed"
    status = client.get("/status/" + first.id).json()
    old, = status["clips"]
    original = client.get(old["download_url"]).content
    if expired:
        clock.advance(1200)
        assert client.get(old["download_url"]).status_code == 410
    count = len(calls)
    project = "/api/v1/projects/" + first.project_id
    revision = first.revision
    if change_captions:
        workspace = client.get(project + "/draft").json()
        updated = client.put(project + "/draft", json={"expected_revision": revision, "save_id": new_id(),
            "name": workspace["project"]["name"], "draft": {**workspace["draft"], "include_captions": True}})
        assert updated.status_code == 200
        revision = updated.json()["project"]["current_revision"]
    retry = client.post(project + "/creations", json={"expected_revision": revision,
        "source_job_id": first.id, "idempotency_key": "resume-render"})
    assert retry.status_code == 202, retry.json()
    second = finish(worker, retry.json()["id"])
    assert second.state == "completed" and second.transcription_ids == first.transcription_ids
    assert len(speech.calls) == 1 and len(calls) == count
    first_cut, second_cut = renders[:2]
    assert renders[2:] == ([first_cut, second_cut] if change_captions or upgrade_renderer or expired else [second_cut])
    cards = client.get("/status/" + second.id).json()["clips"]
    assert [card["clip_number"] for card in cards] == [1, 2]
    assert cards[0]["asset_id"] != old["asset_id"]
    if expired:
        assert client.get(old["download_url"]).status_code == 410
        assert client.get(cards[0]["download_url"]).content == original
        access.sweep()
        assert repo.get_asset(old["asset_id"]).availability == "expired"
        from app.domain.clip_review import ClipOutputOptions
        from app.storage.clip_output_service import ClipOutputService
        from app.storage.job_service import JobService
        jobs = JobService(repo)
        jobs.queue.clock = clock
        service = ClipOutputService(jobs)
        late = service.read(first, old["asset_id"])
        assert late.state == "unscheduled" and late.server_time_us >= late.expires_us

        def recreate():
            current = repo.get_revision(first.project_id).revision
            queued = service.change(first, old["asset_id"], ClipOutputOptions(expected_revision=current, clip_rate="1/1"))
            assert queued.state == "queued"
            render = repo.list_jobs(first.project_id, kind="export")[0]
            assert finish(worker, render.id).state == "completed"
            return service.read(first, old["asset_id"])

        edited = recreate()
        assert edited.state == "ready" and edited.export_id
        assert edited.expires_us - edited.server_time_us == 1200 * 1_000_000
        clock.advance(1200)
        access.sweep()
        assert repo.get_asset(edited.media_asset_id).availability == "expired"
        recreated = recreate()
        assert recreated.export_id and recreated.export_id != edited.export_id
        assert recreated.expires_us > edited.expires_us
        assert client.get(old["download_url"]).status_code == 410
        assert client.get(f"/api/v1/exports/{edited.export_id}/content").status_code == 410
        assert client.get(f"/api/v1/exports/{recreated.export_id}/content").status_code == 200
        assert len(speech.calls) == 1 and len(calls) == count
        return
    assert client.get(old["download_url"]).content == original
    current = client.get(cards[0]["download_url"]).content
    assert (current == original) is (not change_captions)
    for job, card in ((first, old), (second, cards[0])):
        response = client.get(f"/api/v1/jobs/{job.id}/outputs/{card['asset_id']}/playback?revision={job.revision}")
        assert response.status_code == 200 and response.json()["job_id"] == job.id
    if change_captions or upgrade_renderer:
        return

    copied, sibling = cards
    original_path = f"/api/v1/jobs/{first.id}/clip-review"
    original_query = {"revision": first.revision, "output_asset_id": old["asset_id"]}
    retry_path = f"/api/v1/jobs/{second.id}/clip-review"
    copied_query = {"revision": second.revision, "output_asset_id": copied["asset_id"]}
    wrong_output = client.get(retry_path, params={**copied_query, "output_asset_id": old["asset_id"]})
    assert wrong_output.status_code == 409 and wrong_output.json()["error"]["code"] == "playback_output_mismatch"

    copied_review = client.get(retry_path, params=copied_query).json()
    output_path = f"/api/v1/jobs/{second.id}/outputs/{copied['asset_id']}"
    framing = client.get(output_path + "/framing", params={"revision": second.revision, "cut_id": copied_review["cut_id"]}).json()
    corrected = client.post(output_path + "/framing", json={"revision": second.revision,
        "expected_revision": framing["current_revision"], "cut_id": framing["cut_id"], "recipe_hash": framing["recipe_hash"],
        "item_id": framing["sequence"]["items"][0]["id"], "override": {"mode": "fill"}, "save_id": new_id()})
    assert corrected.status_code == 200, corrected.text
    changed = client.post(output_path + "/options", json={"expected_revision": corrected.json()["current_revision"],
        "clip_rate": "3/2"})
    assert changed.status_code == 200 and changed.json()["state"] == "queued", changed.text
    edited = client.get(retry_path, params=copied_query).json()
    assert edited["sequence"]["id"] == framing["sequence"]["id"] and edited["clip_rate"] == "3/2"
    assert edited["sequence"]["items"][0]["framing"] == "fill"

    original_review = client.get(original_path, params=original_query).json()
    original_edit = client.post(original_path + "/sequence", json={**original_query,
        "expected_revision": original_review["current_revision"], "interval": original_review["proposed"], "clip_rate": "5/4"})
    assert original_edit.status_code == 200, original_edit.text
    assert original_edit.json()["sequence"]["id"] != edited["sequence"]["id"]
    assert client.get(retry_path, params=copied_query).json()["sequence"] == edited["sequence"]
    sibling_review = client.get(retry_path, params={**copied_query, "output_asset_id": sibling["asset_id"]})
    assert sibling_review.status_code == 200 and sibling_review.json()["sequence"] is None

    queued, = repo.list_jobs(first.project_id, kind="export", sequence_id=edited["sequence"]["id"])
    exported = finish(worker, queued.id)
    assert exported.state == "completed", exported.errors
    output = client.get(output_path + "/options").json()
    assert output["state"] == "ready" and output["media_job_id"] == exported.id and output["clip_rate"] == "3/2"
    media, exported_path = AssetService(repo).resolve(output["media_asset_id"])
    assert media.id != copied["asset_id"]
    validate_media(exported_path, required=("video", "audio"))
    assert client.get(old["download_url"]).content == client.get(copied["download_url"]).content == original


def test_compatibility_options_reopen_and_count_is_an_upper_bound(repo, wired, monkeypatch):
    client, _, speech = wired
    speech.body = wire(long_payload(SOURCE)).encode()
    calls = []
    monkeypatch.setattr("app.providers.text_generation.get_genai_client", ranked_model(calls))
    headers = {"Idempotency-Key": "explicit-options"}
    body = {"youtube_url": URL, **SETTINGS, "max_clips": 1}
    accepted = client.post("/process", json=body, headers=headers)
    assert accepted.status_code == 200
    job_id, project_id = (accepted.json()[key] for key in ("job_id", "project_id"))
    assert client.post("/process", json=body, headers=headers).json()["job_id"] == job_id
    assert client.post("/process", json={**body, "max_clips": 2}, headers=headers).status_code == 409
    invalid = client.post("/process", json={**body, "min_duration_seconds": 9})
    assert invalid.status_code == 422 and invalid.json()["error"]["code"] == "invalid_clip_preferences"
    for changes in ({"max_clips": 6}, {"max_duration_seconds": True}, {"audience": "a" * 501}):
        assert client.post("/process", json={**body, **changes}).status_code == 422
    draft = client.get(f"/api/v1/projects/{project_id}/draft").json()["draft"]
    assert draft == {"kind": "clips", "url": URL, **SETTINGS, "max_clips": 1,
                     "include_gameplay": True, "include_captions": True}
    worker = Worker(repo)
    assert finish(worker, job_id).state == "completed"
    report = collect(client, worker, job_id)["report"]
    assert [item["text"] for item in report["candidates"]] == [NEIGHBOR]


@pytest.mark.parametrize("limited,expire_source", [(False, False), (True, False), (False, True)])
def test_single_pass_uses_captured_preferences_and_delivers_a_clip(repo, wired, monkeypatch, limited, expire_source):
    import main
    client, upload, speech = wired
    if expire_source:
        from app.domain.records import Provenance
        import shutil
        def download(service, url):
            with repo.store.attempt() as attempt:
                path = attempt.path(".mp4")
                shutil.copyfile(repo.asset_path(upload.id)[1], path)
                return service.import_owned(attempt, path, provenance=Provenance(
                    origin="provider", provider="youtube", source_identity=url))
        monkeypatch.setattr(AssetService, "import_youtube", download)
        monkeypatch.setenv("CLIPR_CLIP_OUTPUT_RETENTION_MODE", "enforce")
        monkeypatch.setenv("CLIPR_EXPIRE_YOUTUBE_SOURCES", "true")
    speech.body = wire(long_payload(SOURCE)).encode()
    monkeypatch.setenv("CLIPR_SINGLE_PASS_CLIPS", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(main, "settings", get_settings())
    calls = []

    def generate(contents, **kwargs):
        calls.append(contents)
        assert BRIEF in contents and "Choose up to 1 distinct clips" in contents
        if limited:
            raise MediaError("provider_rate_limited", "Account quota reached.", stage="model")
        passage = json.loads(contents.split("\nPassages:\n", 1)[1])[0]["lines"]
        start, bounds, _ = next(line for line in passage if line[1])
        return SimpleNamespace(text=wire([{"start_line": start, "end_line": bounds[0],
            "title": "Shortlist pick", "why_viral": "A specific change", "viral_score": 8, "content_type": "fact"}]))

    monkeypatch.setattr("analyzer.generate_text", generate)
    saved = saved_job(client, **{**SETTINGS, "max_clips": 1})
    # A restarted worker still uses the selection mode captured at submission.
    monkeypatch.setenv("CLIPR_SINGLE_PASS_CLIPS", "false")
    get_settings.cache_clear()
    worker = Worker(repo)
    plan = worker.queue.plan_for(saved["id"])
    assert plan.parameters["single_pass_clips"] and plan.parameters["dialogue_options"]["max_choices"] == 1
    assert finish(worker, saved["id"]).state == ("failed" if limited else "completed")
    status = client.get(f"/status/{saved['id']}").json()
    clips = status["clips"]
    assert "language" in plan.parameters and plan.parameters["language"] is speech.calls[0].language is None
    assert len(calls) == 1
    if limited:  # A usage limit leaves nothing the model picked, so no clip is made up in its place.
        assert not clips and status["error_detail"]["code"] == "provider_rate_limited" and status["source_asset_id"]
        return
    assert len(clips) == 1 and clips[0]["selection_method"] == "model_shortlist"
    assert client.get(clips[0]["download_url"]).status_code == 200
    review = client.get(f"/api/v1/jobs/{saved['id']}/clip-review",
        params={"revision": saved["revision"], "output_asset_id": clips[0]["asset_id"]})
    assert review.status_code == 200, review.json()
    assert review.json()["selection_method"] == clips[0]["selection_method"] and len(review.json()["cut_id"]) == 32
    if expire_source:
        from datetime import timedelta
        from app.storage.retention_service import RetentionService
        job = repo.get_job(saved["id"])
        source = worker.queue.results(job.id)["import"].data["source_asset_id"]
        edit = client.post(f"/api/v1/jobs/{job.id}/clip-review/sequence", json={
            "revision": job.revision, "expected_revision": job.revision, "output_asset_id": clips[0]["asset_id"],
            "interval": review.json()["proposed"], "include_captions": False})
        assert edit.status_code == 200, edit.json()
        now = job.updated_at + timedelta(seconds=1199)
        service = RetentionService(repo, clock=lambda: now)
        service.sweep()
        assert repo.asset_path(source)[1].exists()
        now += timedelta(seconds=1)
        service.sweep()
        assert repo.get_asset(source).availability == "expired"
        assert list((repo.store.root / "uploads").iterdir()) == [repo.asset_path(upload.id)[1]]
        assert not any(p.is_file() for p in (repo.store.root / "clips").rglob("*"))
        fresh = client.post(f"/api/v1/projects/{job.project_id}/creations", json={
            "expected_revision": edit.json()["current_revision"], "idempotency_key": "new-download"})
        assert fresh.status_code == 202, fresh.json()


@pytest.mark.parametrize("first_result", ["abstain", "provider_failure", "implicit_english_failure"])
def test_partial_shortlist_result_and_saved_selection_retry(repo, wired, monkeypatch, first_result):
    from app.worker.queue import JobQueue

    client, source, speech = wired
    monkeypatch.setenv("CLIPR_SINGLE_PASS_CLIPS", "true")
    get_settings.cache_clear()
    lines = [
        (8, 11, "The chair called the meeting to order and read the announcements."),
        (12, 15, "Why were library visitors repeatedly leaving the warm room early?"),
        (15, 19, "The heating timer stopped at noon, so we changed its schedule."),
        (20, 23, "On another subject the car park repairs will start next month."),
        (29, 30, "Thank you."),
    ]
    payload = long_payload(lines)
    payload["segments"].insert(4, {"start": 24, "end": 26, "text": ""})
    payload["words"] = [{"start": 24, "end": 25, "word": "unverified"}]
    speech.body = wire(payload).encode()
    calls = []

    def generate(contents, **kwargs):
        calls.append(contents)
        passage, following = json.loads(contents.split("\nPassages:\n", 1)[1])
        assert [line[2] for line in passage["lines"]] == [line[2] for line in lines[:4]]
        assert following["lines"][0][2] == lines[4][2]
        if len(calls) == 1:
            if first_result != "abstain":
                raise MediaError("provider_unavailable", "Provider unavailable.", stage="selection")
            return SimpleNamespace(text="[]")
        return SimpleNamespace(text=wire([{"start_line": passage["lines"][1][0], "end_line": passage["lines"][2][0],
            "title": "Why the room went cold", "why_viral": "Visitors explain what changed.",
            "viral_score": 7, "content_type": "fact"}]))

    monkeypatch.setattr("analyzer.generate_text", generate)
    with monkeypatch.context() as initial:
        if first_result == "implicit_english_failure":
            submit = JobQueue.submit
            def old_submission(self, request, plan, **kwargs):
                plan.parameters.pop("language")
                return submit(self, request, plan, **kwargs)
            initial.setattr(JobQueue, "submit", old_submission)
        saved = saved_job(client, min_duration_seconds=2, max_duration_seconds=18, max_clips=1, include_gameplay=False)
    worker = Worker(repo)
    first = finish(worker, saved["id"])
    status = client.get(f"/status/{first.id}").json()
    if first_result == "abstain":
        assert first.state == "completed" and first.outcome == "no_candidates" and not first.errors
        assert first.stages[2].state == "completed" and first.stages[3].state == "skipped"
        assert status["clips"] == [] and "6.0 seconds" in status["message"]
        assert client.get(f"/api/v1/jobs/{first.id}/clip-review", params={"revision": first.revision}).status_code == 200
    else:
        assert first.state == "failed" and first.errors[0].code == "provider_unavailable"
    monkeypatch.setattr(AssetService, "import_youtube", lambda *a: pytest.fail("Repeated download"))
    path = f"/api/v1/projects/{first.project_id}/creations"
    body = {"expected_revision": first.revision, "source_job_id": first.id, "idempotency_key": "rerank-verified-speech"}
    retry = client.post(path, json=body)
    assert retry.status_code == 202, retry.json()
    job_id = retry.json()["id"]
    assert client.post(path, json=body).json()["id"] == job_id
    job = finish(worker, job_id)
    assert job.state == "partial" and [e.code for e in job.errors] == ["dialogue_coverage_incomplete"]
    if first_result == "implicit_english_failure":
        assert job.transcription_ids != first.transcription_ids and [a.language for a in speech.calls] == ["en", None]
    else:
        assert job.transcription_ids == first.transcription_ids and [a.language for a in speech.calls] == [None]
    assert len(calls) == 2
    cut, = worker.queue.results(job_id)["selection"].data["candidates"]
    assert (cut["start_us"], cut["end_us"]) == (12_000_000, 19_000_000)
    assert [u["text"] for u in cut["units"]] == [lines[1][2], lines[2][2]]
    card, = client.get(f"/status/{job_id}").json()["clips"]
    assert card["selection_method"] == "model_shortlist" and client.get(card["download_url"]).status_code == 200
    assert repo.get_job(first.id) == first


def test_fresh_bilingual_url_renders_and_downloads_in_one_job_with_a_disputed_overlap(repo, wired, monkeypatch):
    client, _, speech = wired
    monkeypatch.setenv("CLIPR_SINGLE_PASS_CLIPS", "true")
    get_settings.cache_clear()
    speech.limits = replace(speech.limits, max_duration_us=200_000_000, overlap_us=5_000_000)
    transcribe = speech.transcribe
    question, answer = "लोग क्यों रुके", "दरवाज़ा बंद था"

    def bilingual_chunk(audio):
        if audio.source_start_us == 0:
            language = "en"
            lines = [(24, 28, "The entrance was closed."), (197, 199, "Nobody arrived.")]
        else:
            assert audio.source_start_us == 195_000_000
            language = "hi"
            lines = [(2, 4, "सभी लोग आए"), (10, 13, question), (13, 17, answer)]
        speech.body = wire({"language": language, "text": " ".join(text for _, _, text in lines),
            "segments": [{"start": a, "end": b, "text": text} for a, b, text in lines]}).encode()
        return transcribe(audio)

    monkeypatch.setattr(speech, "transcribe", bilingual_chunk)
    requests = []
    def rank(contents, **kwargs):
        requests.append(contents)
        passages = json.loads(contents.split("\nPassages:\n", 1)[1])
        offered = [row[2] for passage in passages for row in passage["lines"]]
        assert offered == ["The entrance was closed.", question, answer]
        refs = {text: number for passage in passages for number, _, text in passage["lines"]}
        return SimpleNamespace(text=wire([{"start_line": refs[question], "end_line": refs[answer],
            "title": "The closed door", "why_viral": "A direct answer to the question.",
            "viral_score": 7, "content_type": "fact"}]))

    monkeypatch.setattr("analyzer.generate_text", rank)
    saved = saved_job(client, min_duration_seconds=4, max_duration_seconds=12, max_clips=1, include_gameplay=True)
    job = finish(Worker(repo), saved["id"])
    assert job.state == "partial" and all(stage.state == "completed" for stage in job.stages)
    assert [error.code for error in job.errors] == ["dialogue_coverage_incomplete"]
    analysis = repo.get_speech_analysis(job.transcription_ids[0])
    assert analysis.transcript.language == "mul" and [call.language for call in speech.calls] == [None, None]
    assert len(requests) == 1 and len(analysis.coverage.gaps) == 1
    status = client.get(f"/status/{job.id}").json()
    card, = status["clips"]
    assert card["selection_method"] == "model_shortlist" and status["failures"] == []
    asset, path = AssetService(repo).resolve(card["asset_id"])
    assert abs(validate_media(path, required=("video", "audio")).duration - 7) < .1
    assert client.get(card["download_url"]).content == path.read_bytes()
    recipe = client.get(f"/api/v1/jobs/{job.id}/outputs/{asset.id}/playback?revision={job.revision}").json()
    assert recipe["sequence"]["arcade_loop"] and recipe["sequence"]["audio"][0]["source"] == {
        "start_us": 205_000_000, "end_us": 212_000_000}
    assert [group["text"] for group in recipe["captions"]["groups"]] == [question, answer]


@pytest.mark.parametrize("correction", ["fixed", "mixed", "malformed", "none"])
def test_saved_timestamp_failure_recovers_verified_comedy_choices(repo, wired, monkeypatch, correction):
    from app.domain.dialogue import LEGACY_PASSAGE_PROMPT_VERSION, PASSAGE_PROMPT_VERSION
    from app.worker.versions import workflow_versions

    client, _, speech = wired
    audience = "Viewers looking for quick comebacks and funny exchanges"
    lines = [(8.125003, 11.250007, "Did you finally fix the clock?"),
             (12.250013, 15.775121, "Twice a day it works perfectly."),
             (21.000017, 24.125023, "Why bring two umbrellas?"),
             (25.250033, 27.300041, "The first one was under the weather.")]
    speech.body = wire({"language": "en", "text": " ".join(line[2] for line in lines),
                        "segments": [{"start": start, "end": end, "text": text} for start, end, text in lines]}).encode()
    monkeypatch.setenv("CLIPR_SINGLE_PASS_CLIPS", "true")
    monkeypatch.setenv("CLIPR_MODEL_REPAIR_ATTEMPTS", "1")
    get_settings.cache_clear()
    details = {"title": "The clock", "why_viral": "The reply turns a broken clock into a success.",
               "viral_score": 8, "content_type": "humor"}
    calls = []

    def choose(contents, **kwargs):
        repair = contents.startswith("Return a corrected response")
        request = json.loads(contents.split("\n", 1)[1]) if repair else {}
        original = request.get("original_request", contents)
        assert audience in original
        if "allowed ending range" not in original:
            calls.append("seconds")
            return SimpleNamespace(text=wire([{**details, "clip_number": 1, "hook": lines[0][2],
                                               "start_time": 8.12, "end_time": 15.78}]))
        calls.append("lines")
        rows = json.loads(original.split("\nPassages:\n", 1)[1])[0]["lines"]
        assert [row[2] for row in rows] == [line[2] for line in lines]
        good = {**details, "start_line": rows[0][0], "end_line": rows[1][0]}
        bad = {**details, "start_line": rows[2][0], "end_line": 987654}
        if repair:
            assert "Choice" in request["validation_issue"] and "through" in request["validation_issue"]
            if correction == "fixed":
                return SimpleNamespace(text=wire([{**bad, "title": "Two umbrellas", "end_line": rows[3][0]}]))
            if correction == "malformed":
                return SimpleNamespace(text="[")
            return SimpleNamespace(text=wire([bad]))
        return SimpleNamespace(text=wire([bad] if correction == "none" else [good, bad]))

    monkeypatch.setattr("analyzer.generate_text", choose)
    with monkeypatch.context() as before:
        before.setattr("app.storage.job_service.workflow_versions", lambda workflow, settings:
            workflow_versions(workflow, settings, passage_prompt=LEGACY_PASSAGE_PROMPT_VERSION))
        old = saved_job(client, audience=audience, min_duration_seconds=2, max_duration_seconds=12, max_clips=2,
                        include_gameplay=False, include_captions=False)
    worker = Worker(repo)
    failed = finish(worker, old["id"])
    assert failed.state == "failed" and failed.errors[0].code == "invalid_model_output"
    assert "offered line start" in failed.errors[0].message
    monkeypatch.setattr(AssetService, "import_youtube", lambda *a: pytest.fail("Downloaded the source again"))
    retry = client.post(f"/api/v1/projects/{failed.project_id}/creations", json={"expected_revision": failed.revision,
        "source_job_id": failed.id, "idempotency_key": "line-reference-recovery"})
    assert retry.status_code == 202
    job = finish(worker, retry.json()["id"])
    plan = worker.queue.plan_for(job.id)
    assert plan.versions["clip_prompt"] == PASSAGE_PROMPT_VERSION and plan.parameters["clip_audience"] == audience
    assert job.transcription_ids == failed.transcription_ids and len(speech.calls) == 1
    assert calls == ["seconds", "seconds", "lines", "lines"] and repo.get_job(failed.id) == failed
    cuts = worker.queue.results(job.id)["selection"].data["candidates"]
    status = client.get(f"/status/{job.id}").json()
    if correction == "none":
        assert not cuts and job.state == "completed" and job.outcome == "no_candidates"
        assert "proposed clips" in status["message"] and "manual interval" in status["message"]
        return
    clock = next(cut for cut in cuts if cut["title"] == "The clock")
    assert (clock["start_us"], clock["end_us"], clock["hook"]) == (8_125_003, 15_775_121, lines[0][2])
    if correction == "fixed":
        assert len(cuts) == 2 and job.state == "completed"
        other = next(cut for cut in cuts if cut["title"] == "Two umbrellas")
        assert (other["start_us"], other["end_us"]) == (21_000_017, 27_300_041)
    else:
        assert len(cuts) == 1 and job.state == "partial" and job.errors[0].code == "unverified_clip_suggestions"
    for card in status["clips"]:
        assert card["selection_method"] == "model_shortlist" and client.get(card["download_url"]).status_code == 200


@pytest.mark.parametrize(("provider", "model"), [("openrouter", DEFAULT_OPENROUTER_MODEL),
                                                 ("agentrouter", "deepseek-account-fixture")])
def test_chat_completions_selects_and_renders_a_clip(repo, wired, monkeypatch, provider, model):
    import main
    client, _, speech = wired
    speech.body = wire(long_payload(SOURCE)).encode()
    monkeypatch.setenv("CLIPR_TEXT_PROVIDER", provider)
    monkeypatch.setenv(f"{provider.upper()}_API_KEY", "offline-test-key")
    if provider == "agentrouter":
        monkeypatch.setenv("CLIPR_AGENTROUTER_MODEL", model)
    get_settings.cache_clear()
    monkeypatch.setattr(main, "settings", get_settings())
    calls = []
    fixture = ranked_model(calls)().models

    def post(url, *, headers, json, timeout, allow_redirects):
        host = "https://openrouter.ai/api" if provider == "openrouter" else "https://co.agentrouter.org"
        assert url == f"{host}/v1/chat/completions"
        assert headers["Authorization"] == "Bearer offline-test-key"
        assert json["model"] == model
        assert json.get("reasoning") == ({"enabled": False} if provider == "openrouter" else None)
        assert "response_format" not in json and not allow_redirects and 0 < timeout <= 120
        messages = json["messages"]
        assert [msg["role"] for msg in messages] == ["system", "user"]
        contents = messages[1]["content"]
        if contents.startswith(selection.AUDIENCE_DISCOVERY):
            payload = contents.split("\n{", 1)[1]
            assert '"ref":"F' in payload
            contents = selection.AUDIENCE_DISCOVERY + "{" + payload
        elif contents.startswith(FIDELITY):
            assert '"cut_id":"clip"' in contents and '"ref":"C1"' in contents
        elif contents.startswith((selection.AUDIENCE_SHORTLIST, selection.COMPARE)):
            assert '"cut_id":"K1"' in contents
        result = fixture.generate_content(model=json["model"], contents=contents,
                                          config=SimpleNamespace(max_output_tokens=json["max_tokens"]))
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {
            "choices": [{"message": {"content": result.text}}], "usage": {"prompt_tokens": 14, "completion_tokens": 7}})

    monkeypatch.setattr("app.providers.text_generation.requests.post", post)
    saved = saved_job(client, **{**SETTINGS, "max_clips": 1})
    worker = Worker(repo)
    plan = worker.queue.plan_for(saved["id"])
    assert (plan.parameters["text_provider"], plan.parameters["text_model"]) == (provider, model)
    assert finish(worker, saved["id"]).state == "completed"
    assert len(collect(client, worker, saved["id"])["playback"]) == 1
    observed = [call for call in worker.queue.usage(saved["id"]).calls if call.provider == provider]
    assert len(observed) == len(calls) > 1
    assert all(call.model == model and call.usage.output_units == 7 for call in observed)


def test_url_only_saved_draft_can_abstain_and_keep_the_input(repo, wired, monkeypatch):
    client, _, speech = wired
    speech.body = wire(long_payload(SOURCE)).encode()
    monkeypatch.setattr("app.providers.text_generation.get_genai_client", ranked_model([], audience=AUDIENCE, abstain=True))
    saved = saved_job(client)
    worker = Worker(repo)
    job = finish(worker, saved["id"])
    assert job.state == "completed" and job.outcome == "no_candidates"
    status = client.get(f"/status/{job.id}").json()
    assert status["clips"] == [] and status["outcome"] == "no_candidates"
    assert client.get(f"/api/v1/projects/{job.project_id}/draft").json()["draft"] == {"kind": "clips", "url": URL}
    plan = worker.queue.plan_for(job.id)
    assert plan.parameters["clip_audience"] == AUDIENCE
    assert plan.parameters["dialogue_options"] == {"min_duration_us": 1_000_000, "max_duration_us": 88_000_000, "max_choices": 5}


@pytest.mark.parametrize("retryable", [False, True], ids=["account-quota", "transient-limit"])
@pytest.mark.parametrize("found", [True, False], ids=["after-scan", "before-scan"])
def test_rate_limited_selection_delivers_only_cuts_the_model_proposed(repo, wired, monkeypatch, retryable, found):
    client, _, speech = wired
    speech.body = wire(long_payload(SOURCE)).encode()
    monkeypatch.setattr("app.providers.text_generation.get_genai_client", ranked_model([], audience=AUDIENCE))
    generate = selection.generate_text

    def limited(contents, **kwargs):
        if found and contents.startswith(selection.AUDIENCE_DISCOVERY):
            return generate(contents, **kwargs)
        raise MediaError("provider_rate_limited", "Rate limited.", stage="model", retryable=retryable)
    monkeypatch.setattr(selection, "generate_text", limited)
    job_id = saved_job(client, min_duration_seconds=2, max_duration_seconds=8, max_clips=2)["id"]
    worker = Worker(repo)
    worker.queue.clock = Clock()
    for _ in range(5 if retryable else 3):  # Import, transcribe, then selection attempts.
        assert worker.run_once()
        worker.queue.clock.advance(5)
    assert finish(worker, job_id).state == ("partial" if found else "failed")
    status = client.get(f"/status/{job_id}").json()
    # A job that fails after its automatic retries names the limit and keeps the cause in its message.
    exhausted = retryable and not found
    assert status["error_detail"]["code"] == ("provider_retry_limit" if exhausted else "provider_rate_limited")
    assert not status["can_retry"] and bool(status["clips"]) == found
    for clip in status["clips"]:
        assert clip["selection_method"] == "transcript_draft" and "recommendation" not in clip
        assert 2 <= clip["duration"] <= 8 and client.get(clip["download_url"]).status_code == 200


def test_short_source_cannot_meet_minimum_duration(repo, wired, media, monkeypatch):
    client, _, speech = wired
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    monkeypatch.setattr(AssetService, "import_youtube", lambda self, url: source)
    speech.body = wire(long_payload([(0.2, 1, CLAIM)])).encode()
    calls = []

    def generate_content(**kwargs):
        contents = kwargs["contents"]
        assert contents.startswith(selection.AUDIENCE_DISCOVERY)
        payload = json.loads(contents[len(selection.AUDIENCE_DISCOVERY):])
        calls.append(payload)
        ref = payload["lines"][0]["ref"]
        return SimpleNamespace(text=wire([{"setup": ref, "anchor": ref, "payoff": ref, "summary": CLAIM}]),
                               usage_metadata=None)

    monkeypatch.setattr("app.providers.text_generation.get_genai_client",
                        lambda: SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    request = client.post("/process", json={"youtube_url": URL, "audience": BRIEF, "min_duration_seconds": 10})
    assert request.status_code == 200 and source.metadata.duration_us < 10_000_000
    worker = Worker(repo)
    job = finish(worker, request.json()["job_id"])
    assert job.state == "completed" and job.outcome == "no_candidates"
    assert len(calls) == 1 and calls[0]["duration_us"][0] == 10_000_000


def test_missing_ranking_evidence_is_a_failure(repo, wired, monkeypatch):
    client, _, speech = wired
    speech.body = wire(long_payload(SOURCE)).encode()
    client_factory = ranked_model([], invalid_evidence=True)
    prompts = []

    def responses(**kwargs):
        contents = kwargs["contents"]
        prompts.append(contents)
        if contents.startswith("Return a corrected response"):
            return SimpleNamespace(text=wire({"cut_id": new_id(), "reason": "Unverified", "evidence_quote": CLAIM}),
                                   usage_metadata=None)
        return client_factory().models.generate_content(**kwargs)

    monkeypatch.setattr("app.providers.text_generation.get_genai_client", lambda: SimpleNamespace(models=SimpleNamespace(generate_content=responses)))
    worker = Worker(repo)
    job = finish(worker, saved_job(client, **SETTINGS)["id"])
    assert job.state == "failed" and job.errors[0].code == "invalid_model_output"
    result = worker.queue.results(job.id)["selection"]
    assert not result.no_candidates and not result.data["discovery"]["complete"]
    assert result.data["discovery"]["ranking"][-1]["status"] == "failed"
    assert result.data["candidates"] == [] and job.artifact_ids == []
    assert any(prompt.startswith("Return a corrected response") for prompt in prompts)
