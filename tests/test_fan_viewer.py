"""The viewer who follows the creator: what gets rejected, what gets a label, and what the web search may add."""
from dataclasses import replace
import json
import shutil
from types import SimpleNamespace

import pytest

import main
from app.core.settings import get_settings
from app.domain.dialogue_discovery import wire
from app.domain.drafts import DEFAULT_CLIP_AUDIENCE, FAN_CLIP_AUDIENCE
from app.media.errors import MediaError
from app.providers.text_generation import generate_text
from app.storage.asset_service import AssetService
from app.worker import style_selection
from app.worker.clip_prompts import (
    BACKGROUND_RULES, FAN_DISCOVERY, FAN_FIDELITY, FAN_VIEWER, STYLE_RULES_V1, STYLE_RULES_V2, WEB_RULES,
)
from app.worker.runtime import Worker
from app.worker.workflows import clip_web_notes, style_render_candidates
from test_agentrouter import KEY, MODEL, cli, settings
from test_dialogue_discovery import long_source, wired
from test_dialogue_ranking import saved_job
from test_style_delivery import PREFERENCES, enabled, saved_context
from test_style_review import LATE_PAYOFF, LINES, REPLY, UNCLEAR, VISUAL, kind_of, scripted_reviews
from test_style_selection import payload, scan_job, stored_parts
from test_worker import finish, repo


pytestmark = pytest.mark.usefixtures("earlier_selection")


def judge(contents, manifest, *, ranking=True):
    """A review in which one cut depends on the picture and has no quotable payoff, and one changes the meaning."""
    request = payload(contents)
    kind = kind_of(request)
    if kind == "rank":
        if not ranking:
            raise MediaError("provider_timeout", "The ranking timed out.", stage="model", retryable=True)
        cuts = {cut["text"]: cut for cut in request["cuts"]}
        assert UNCLEAR not in cuts
        return wire([{"cut_id": cuts[text]["cut_id"], "evidence_quote": text, "reason": "It lands."}
                     for text in (VISUAL, LATE_PAYOFF, REPLY) if text in cuts])
    reply = json.loads(scripted_reviews(contents, manifest))
    if kind == "discovery":
        return wire([{**item, "needs_media": item["quote"] == VISUAL} for item in reply])
    if kind == "viewer":
        return wire([{**item, "payoff_quote": None if item["takeaway"] == VISUAL else item["payoff_quote"]} for item in reply])
    return wire(reply)


def outcomes(data):
    cuts = {cut["cut_id"]: cut["text"] for cut in data["cut_construction"]["cuts"]}
    return {cuts[cut_id]: review["outcome"] for cut_id, review in data["style_review"]["reviews"].items() if cut_id in cuts}


def test_a_moment_that_needs_the_picture_is_delivered_with_a_label(scan_job, repo):
    worker, job_id, calls = scan_job(judge, max_clips=5, style_review=True, speech_lines=LINES)
    job = finish(worker, job_id)
    assert job.state == "completed", job.errors
    plan = worker.queue.plan_for(job_id)
    assert plan.versions["clip_viewer"] == "fan-viewer-v1" and plan.parameters["clip_audience"] == FAN_CLIP_AUDIENCE
    data = worker.queue.results(job_id)["selection"].data
    found = outcomes(data)
    assert found[VISUAL] == "faithful" and found[UNCLEAR] == "drop"
    labelled = [candidate for candidate in data["candidates"] if candidate["needs_media"]]
    assert [candidate["units"][0]["text"] for candidate in labelled] == [VISUAL]
    assert data["style_review"]["needs_media"] == [labelled[0]["cut_id"]] and data["style_review"]["complete"]
    ranked = next(payload(contents) for contents in calls if kind_of(payload(contents)) == "rank")
    assert [cut["text"] for cut in ranked["cuts"] if cut.get("needs_media")] == [VISUAL]
    cards = worker.queue.results(job_id)["render"].data["clips"]
    assert [card.get("needs_media") for card in cards] == [True] + [None] * (len(cards) - 1)

    results = worker.queue.results(job_id)
    source = repo.get_asset(results["import"].data["source_asset_id"])
    analysis = repo.get_speech_analysis(results["transcription"].data["analysis_id"])
    context = saved_context(worker, job_id)
    assert style_render_candidates(context, data, source, analysis) == data["candidates"]
    with pytest.raises(MediaError):  # The label cannot be taken off a saved selection.
        style_render_candidates(context, {**data, "style_review": {**data["style_review"], "needs_media": []}}, source, analysis)


def test_jobs_planned_before_the_fan_viewer_keep_their_rules(scan_job):
    worker, job_id, calls = scan_job(judge, max_clips=5, style_review=True, fan_viewer=False, speech_lines=LINES)
    job = finish(worker, job_id)
    assert job.state == "partial", job.errors
    plan, data = worker.queue.plan_for(job_id), worker.queue.results(job_id)["selection"].data
    assert "clip_viewer" not in plan.versions and plan.parameters["clip_audience"] == DEFAULT_CLIP_AUDIENCE
    assert outcomes(data)[VISUAL] == "needs_media"
    assert VISUAL not in [candidate["hook"] for candidate in data["candidates"]]
    assert not any(text in contents for contents in calls for text in (FAN_VIEWER, FAN_FIDELITY, FAN_DISCOVERY))


def test_fan_rules_reach_each_request(scan_job):
    worker, job_id, calls = scan_job(judge, max_clips=5, style_review=True, speech_lines=LINES)
    finish(worker, job_id)
    by_kind = {}
    for contents in calls:
        by_kind.setdefault(kind_of(payload(contents)), contents)
    assert FAN_DISCOVERY in by_kind["discovery"] and STYLE_RULES_V2["funny"][0] in by_kind["discovery"]
    assert "follows this creator" in by_kind["viewer"] and "fresh viewer" not in by_kind["viewer"]
    assert "A cut may end on its best line" in by_kind["fidelity"]
    assert STYLE_RULES_V2["funny"][1] in by_kind["rank"] and STYLE_RULES_V1["funny"][1] not in by_kind["rank"]


def test_checked_picks_keep_the_label_when_ranking_stops(scan_job):
    worker, job_id, _ = scan_job(lambda contents, manifest: judge(contents, manifest, ranking=False),
                                 max_clips=5, style_review=True, speech_lines=LINES)
    for _ in range(worker.queue.repository.get_job(job_id).retry_policy.max_attempts - 1):
        assert worker.run_once()
        worker.queue.clock.advance(40)
    job = finish(worker, job_id)
    assert job.state == "partial" and job.artifact_ids, job.errors
    drafts = worker.queue.results(job_id)["selection"].data["candidates"]
    assert {draft["draft_review"] for draft in drafts} == {"checked"}
    assert [draft["hook"] for draft in drafts if draft.get("needs_media")] == [VISUAL]


def events(*items):
    return SimpleNamespace(returncode=0, stderr="", stdout="\n".join(map(json.dumps, [
        *({"type": "item.completed", "item": item} for item in items), {"type": "turn.completed"}])))


def test_an_answer_counts_only_when_the_web_was_searched(cli, monkeypatch):
    message = {"type": "agent_message", "text": '{"notes":[]}'}
    seen = []

    def run(args, **_):
        seen.append(args)
        return events(*([{"type": "web_search", "query": "x"}] if len(seen) == 1 else []), message)

    monkeypatch.setattr("app.providers.codex_text.run_supervised", run)
    options = dict(temperature=0, max_tokens=64, json_output=True, settings=cli)
    assert generate_text("Look it up", **options, web_search=True).text == '{"notes":[]}'
    with pytest.raises(MediaError) as error:
        generate_text("Look it up", **options, web_search=True)
    assert error.value.code == "provider_web_search_unused"
    generate_text("Edit this", **options)
    assert ["web_search=live" in args for args in seen] == [True, True, False]
    assert "web_search=disabled" in seen[2] and any("Never use tools" in arg for arg in seen[2])
    with pytest.raises(MediaError):
        generate_text("Look it up", **{**options, "settings": replace(cli, agentrouter_transport="chat")}, web_search=True)


@pytest.mark.parametrize("found", [True, False])
def test_web_notes_reach_every_request_and_a_failed_search_is_harmless(repo, enabled, monkeypatch, found):
    client, source, _ = enabled
    for name, value in {"CLIPR_TEXT_PROVIDER": "agentrouter", "AGENTROUTER_API_KEY": KEY, "CLIPR_AGENTROUTER_TRANSPORT": "codex",
                        "CLIPR_CODEX_BINARY": "fixture-codex.exe", "CLIPR_AGENTROUTER_MODEL": MODEL}.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    active = get_settings()
    monkeypatch.setattr(main, "settings", active)
    video = {"title": "Office party", "channel": "Maya Live"}

    def download(assets, url):
        assets.video_details = video
        return source

    monkeypatch.setattr(AssetService, "import_youtube", download)
    job_id = saved_job(client, **PREFERENCES, about="Private: my cousin Leo is the host")["id"]
    worker = Worker(repo)
    searches, calls = [], []

    def run(args, *, stdin, **_):
        contents = stdin.read().decode().split("\n\n", 1)[1]
        if "web_search=live" in args:
            searches.append(contents)
            notes = {"notes": ["Maya Live is a weekly office show.", "See https://example.com for more."]}
            return events(*([{"type": "web_search", "query": "x"}] if found else []), {"type": "agent_message", "text": json.dumps(notes)})
        calls.append(contents)
        manifest = stored_parts(worker, job_id)[style_selection.MANIFEST_KEY]["data"]
        return events({"type": "agent_message", "text": scripted_reviews(contents, manifest)})

    which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name, *a, **kw: name if name == active.codex_binary else which(name, *a, **kw))
    monkeypatch.setattr("app.providers.codex_text.run_supervised", run)
    job = finish(worker, job_id)
    assert job.state in {"completed", "partial"} and client.get(f"/status/{job_id}").json()["clips"]
    # An answer given without searching is asked for twice more.
    assert len(searches) == (1 if found else 3)
    assert all("Office party" in search and "Leo" not in search for search in searches)
    saved = worker.queue.results(job_id)["import"].data
    assert saved["web_search"]["status"] == ("found" if found else "failed")
    expected = {**video, "note": "Private: my cousin Leo is the host", **({"web": ["Maya Live is a weekly office show."]} if found else {})}
    assert calls and all(payload(contents)["background"] == expected and BACKGROUND_RULES in contents for contents in calls)
    assert all((WEB_RULES in contents) is found for contents in calls)

    # Rendering the accepted clips again must not search again, or the saved selection would stop matching.
    plan = worker.queue.plan_for(job_id)
    retry = plan.model_copy(update={"parameters": {**plan.parameters, "retained_selection_job_id": job_id}})
    context = SimpleNamespace(claim=SimpleNamespace(plan=retry), queue=worker.queue)
    assert clip_web_notes(context, video) == {key: saved[key] for key in ("web_notes", "web_search") if key in saved}
    assert len(searches) == (1 if found else 3)
