"""Exercise style plans through real submissions and offline worker recovery."""
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.clip_scan import TIMED_SCAN_VERSION
from app.domain.dialogue import PASSAGE_PROMPT_VERSION, TRANSCRIPT_SELECTOR_VERSION
from app.domain.dialogue_discovery import wire
from app.domain.drafts import FAN_CLIP_AUDIENCE
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.repository import Repository
from app.worker.clip_prompts import StylePrompts
from app.worker.runtime import Worker
from app.worker.versions import STYLE_PROMPT_VERSION, STYLE_RESPONSE_VERSION, STYLE_SELECTOR_VERSION, workflow_versions
from app.worker.whole_transcript import TRANSCRIPT_PROMPT
from test_dialogue import URL
from test_dialogue_discovery import long_source, wired
from test_dialogue_ranking import saved_job
from test_worker import finish, repo


@pytest.mark.parametrize("single_pass", [False, True])
@pytest.mark.parametrize("shot_composition", [False, True])
def test_style_plan_analyses_the_whole_video_only_when_asked(single_pass, shot_composition):
    settings = replace(get_settings(), single_pass_clips=single_pass, whole_transcript_clips=False,
                       shot_framing_enabled=shot_composition)
    candidate = workflow_versions("clip_extraction", settings, style_clips=True)
    assert ("shot_detection" in candidate) == ("shot_composition" in candidate) == shot_composition
    assert "clip_shot_crop" in candidate
    # A job submitted earlier keeps the analysis it was planned with.
    earlier = workflow_versions("clip_extraction", settings, style_clips=True, shot_analysis=True, shot_composition=False)
    assert "shot_detection" in earlier and "shot_composition" not in earlier
    if shot_composition:
        control = workflow_versions("clip_extraction", replace(settings, single_pass_clips=True), style_clips=False)
        framing = {key: value for key, value in control.items()
                   if key.startswith("shot_") or key in {"subject_tracking", "transcript_framing"}}
        assert framing.items() <= candidate.items()


def test_local_style_plan_captures_passages_and_audio():
    settings = replace(get_settings(), single_pass_clips=True, whole_transcript_clips=False)
    control = workflow_versions("clip_extraction", settings, style_clips=False)
    styled = workflow_versions("clip_extraction", settings, style_clips=True)
    assert styled["clip_selector"] == STYLE_SELECTOR_VERSION
    assert styled["clip_passages"] == control["clip_prompt"] == PASSAGE_PROMPT_VERSION
    assert styled["clip_audio"] == control["clip_audio"]
    assert styled["clip_prompt"] != STYLE_PROMPT_VERSION


def test_style_changes_selection_identity_and_restart_uses_each_captured_strategy(repo, wired, monkeypatch):
    import main

    client, source, speech = wired
    monkeypatch.setenv("CLIPR_SINGLE_PASS_CLIPS", "true")
    monkeypatch.setenv("CLIPR_WHOLE_TRANSCRIPT_CLIPS", "true")
    monkeypatch.setenv("CLIPR_TEXT_PROVIDER", "gemini")
    monkeypatch.setenv("CLIPR_STYLE_CLIPS", "false")
    get_settings.cache_clear()
    monkeypatch.setattr(main, "settings", get_settings())
    legacy = client.post("/process", json={"youtube_url": URL})
    assert legacy.status_code == 200
    legacy_id = legacy.json()["job_id"]

    monkeypatch.setenv("CLIPR_STYLE_CLIPS", "true")
    monkeypatch.setenv("CLIPR_SHOT_FRAMING_ENABLED", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(main, "settings", get_settings())
    assert client.get("/api/v1/capabilities").json()["style_clips"] is True
    omitted = client.post("/process", json={"youtube_url": URL})
    assert omitted.status_code == 200
    omitted_id = omitted.json()["job_id"]
    first = saved_job(client, clip_style="funny", audience="New viewers", min_duration_seconds=5,
                      max_duration_seconds=35, max_clips=2, include_gameplay=False, include_captions=False)
    path = f"/api/v1/projects/{first['project_id']}"
    model_requests = []

    def legacy_model(contents, **kwargs):
        assert contents.startswith(TRANSCRIPT_PROMPT)
        model_requests.append(contents)
        return SimpleNamespace(text=wire([]))

    monkeypatch.setattr("app.worker.dialogue_selection.generate_text", legacy_model)
    style_requests = []

    def style_model(*, contents, **kwargs):
        style_requests.append(contents)
        return SimpleNamespace(text="[]")

    monkeypatch.setattr("app.providers.text_generation.get_genai_client",
                        lambda: SimpleNamespace(models=SimpleNamespace(generate_content=style_model)))
    with closing(Database(repo.store.root)) as restarted:
        worker = Worker(Repository(restarted))
        assert worker.queue.plan_for(legacy_id).versions["clip_selector"] == TRANSCRIPT_SELECTOR_VERSION
        assert finish(worker, legacy_id).outcome == "no_candidates"
        assert len(model_requests) == 1

    with closing(Database(repo.store.root)) as restarted:
        worker = Worker(Repository(restarted))
        default = worker.queue.plan_for(omitted_id)
        assert "clip_style" not in default.parameters
        assert default.parameters["effective_clip_style"] == "best"
        assert default.parameters["clip_audience"] == FAN_CLIP_AUDIENCE
        assert finish(worker, omitted_id).outcome == "no_candidates"
        plan = worker.queue.plan_for(first["id"])
        assert plan.versions["clip_selector"] == STYLE_SELECTOR_VERSION
        assert plan.versions["clip_scan"] == TIMED_SCAN_VERSION
        assert plan.parameters["clip_scan_context_tokens"] == 96 * 1024
        assert plan.versions["clip_prompt"] == STYLE_PROMPT_VERSION and plan.versions["clip_response"] == STYLE_RESPONSE_VERSION
        assert plan.versions["clip_phrase_review"] == "covered-phrases-v1" and "shot_composition" in plan.versions
        assert "single_pass_clips" not in plan.parameters and plan.parameters["language"] is None
        assert plan.parameters["clip_profile"] == "dialogue" and plan.parameters["text_model"] == get_settings().text_model
        assert plan.parameters["dialogue_options"] == {"min_duration_us": 5_000_000, "max_duration_us": 35_000_000, "max_choices": 2}
        prompts = StylePrompts.from_plan(plan)
        assert prompts.style == "funny" and prompts.audience == "New viewers"
        assert prompts.options.model_dump(mode="json") == plan.parameters["dialogue_options"]
        obsolete = plan.model_copy(update={"versions": {**plan.versions, "clip_prompt": "retired-style-prompt"}})
        with pytest.raises(ValueError, match="Unsupported style prompt or response version"):
            StylePrompts.from_plan(obsolete)
        for _ in range(2):
            assert worker.run_once()
        assert repo.get_job(first["id"]).stages[1].state == "completed"

    monkeypatch.setenv("CLIPR_STYLE_CLIPS", "false")
    monkeypatch.setenv("CLIPR_STYLE_CLIP_CONTEXT_TOKENS", "16384")
    monkeypatch.setenv("CLIPR_SHOT_FRAMING_ENABLED", "false")
    get_settings.cache_clear()
    assert "style_clips" not in client.get("/api/v1/capabilities").json()
    with closing(Database(repo.store.root)) as restarted:
        worker = Worker(Repository(restarted))
        assert finish(worker, first["id"]).outcome == "no_candidates"
        original = worker.queue.results(first["id"])["selection"].data
        assert original["discovery"]["complete"]
    replay = {"expected_revision": first["revision"] - 1, "idempotency_key": "ranked-fixture"}
    assert client.post(path + "/creations", json=replay).json()["id"] == first["id"]
    assert len(repo.list_jobs(first["project_id"])) == 1

    workspace = client.get(path + "/draft").json()
    assert workspace["draft"]["clip_style"] == "funny"
    saved = client.put(path + "/draft", json={"expected_revision": first["revision"], "save_id": new_id(),
                       "name": workspace["project"]["name"], "draft": {**workspace["draft"], "clip_style": "story"}})
    assert saved.status_code == 200
    monkeypatch.setenv("CLIPR_STYLE_CLIPS", "true")
    monkeypatch.setenv("CLIPR_STYLE_CLIP_CONTEXT_TOKENS", "98304")
    monkeypatch.setenv("CLIPR_SHOT_FRAMING_ENABLED", "true")
    get_settings.cache_clear()
    request = {"expected_revision": saved.json()["draft_revision"], "idempotency_key": "story", "source_job_id": first["id"]}
    second = client.post(path + "/creations", json=request)
    assert second.status_code == 202, second.text
    story_id = second.json()["id"]
    assert client.post(path + "/creations", json=request).json()["id"] == story_id
    assert len(repo.list_jobs(first["project_id"])) == 2
    monkeypatch.setattr(AssetService, "import_youtube", lambda *args: pytest.fail("Original must be reused"))
    worker = Worker(repo)
    assert worker.queue.plan_for(story_id).versions == plan.versions
    assert worker.queue.plan_for(story_id).parameters["clip_scan_context_tokens"] == plan.parameters["clip_scan_context_tokens"]
    assert finish(worker, story_id).outcome == "no_candidates"
    story = worker.queue.results(story_id)["selection"].data
    assert story["selection_source"] == original["selection_source"]
    assert story["selection_source"]["source_asset_id"] == source.id and len(speech.calls) == 1
    assert story["dialogue_options"] == original["dialogue_options"]
    assert original["ranking_settings"] == {"profile": "dialogue", "audience": "New viewers", "style": "funny"}
    assert story["ranking_settings"] == {**original["ranking_settings"], "style": "story"}
    assert story["selection_input_hash"] != original["selection_input_hash"]
    assert len(model_requests) == 1
    assert len(style_requests) == 3

    monkeypatch.setenv("CLIPR_STYLE_CLIPS", "false")
    get_settings.cache_clear()
    monkeypatch.setattr(main, "settings", get_settings())
    fallback = client.post("/process", json={"youtube_url": URL}, headers={"Idempotency-Key": "after-style-switch-off"})
    assert fallback.status_code == 200, fallback.text
    fallback_id = fallback.json()["job_id"]
    # Use the same fixture original for this new URL job after checking saved-video reuse.
    monkeypatch.setattr(AssetService, "import_youtube", lambda *_: source)
    with closing(Database(repo.store.root)) as restarted:
        worker = Worker(Repository(restarted))
        assert worker.queue.plan_for(fallback_id).versions["clip_selector"] == TRANSCRIPT_SELECTOR_VERSION
        assert finish(worker, fallback_id).outcome == "no_candidates"
        assert worker.queue.results(story_id)["selection"].data == story
    assert client.get(path + "/draft").json()["draft"]["clip_style"] == "story"
    assert len(model_requests) == 2 and len(style_requests) == 3 and len(speech.calls) == 1
