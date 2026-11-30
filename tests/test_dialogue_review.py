"""Exact-cut review and evidence through both clip submission routes."""
from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

import analyzer
from app.domain.base import new_id
from app.core.settings import get_settings
from app.domain.dialogue import DialogueOptions, dialogue_boundaries
from app.domain.dialogue_discovery import REVIEW_VERSION, contiguous_cut
from app.media.errors import MediaError
from app.media.probe import validate_media
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.repository import Repository
from app.worker import dialogue_selection as selection
from app.worker.dialogue_review import AUDIENCE, FIDELITY, MEDIA, VIEWER, fidelity_decision, viewer_account
from app.worker.runtime import Worker
from app.worker.versions import workflow_versions
from test_dialogue import URL, span, transcript_fixture
from test_dialogue_discovery import long_payload, long_source, saved_job, wired
from test_worker import Clock, finish, repo

BEFORE = "The board met to discuss winter hours."
CLAIM = "The clinic cut wait times in half."
QUALIFIER = "Only during the weekend pilot."
NEIGHBOR = "The library moved its returns slot outdoors."
VISUAL = "The second chart tells the real story."
AFTER = "The trial ended after four weeks."
REPAIRED = f"{CLAIM} {QUALIFIER}"
SOURCE = [(5, 7, BEFORE), (8, 11, CLAIM), (12, 15, QUALIFIER), (15.5, 19, NEIGHBOR),
          (21, 23, VISUAL), (25, 27, AFTER)]


@pytest.fixture(autouse=True)
def captured_review_version(monkeypatch):
    monkeypatch.setattr("app.storage.job_service.workflow_versions", lambda workflow, settings:
                        workflow_versions(workflow, settings, audience_ranking=False))


def reviewed_model(calls, *, timeout=False, claim_only=False):
    def generate_content(*, model, contents, config):
        kind, prefix = next((kind, prompt) for kind, prompt in (
            ("scan", selection.DISCOVER), ("viewer", VIEWER), ("fidelity", FIDELITY), ("shortlist", selection.SHORTLIST))
                            if contents.startswith(prompt))
        payload = json.loads(contents[len(prefix):])
        calls.append({"kind": kind, "payload": payload, "input_bytes": len(contents.encode("utf-8")),
                      "max_output_tokens": config.max_output_tokens})
        if kind == "scan":
            refs = {line["text"]: line["ref"] for line in payload["lines"]}
            proposals = (CLAIM,) if claim_only else (CLAIM, NEIGHBOR, VISUAL)
            result = [{"setup": refs[text], "anchor": refs[text], "payoff": refs[text], "summary": f"Proposal {i}"}
                      for i, text in enumerate(proposals)]
        elif kind == "viewer":
            text = payload["cut"]
            assert payload == {"audience": AUDIENCE, "cut": text}
            assert text in {CLAIM, REPAIRED, NEIGHBOR, VISUAL}
            assert not any(label in contents for label in ("Proposal", BEFORE, AFTER))
            result = {"takeaway": text, "opening_promise": "An explanation of the result",
                      "payoff_quote": text if text != VISUAL else None,
                      "guesses": ["What the chart showed"] if text == VISUAL else []}
        elif kind == "fidelity":
            cut = payload["cut"]
            text = " ".join(line["text"] for line in cut)
            assert payload["viewer"]["takeaway"] == text
            assert all(line["speaker_uncertain"] for line in cut)
            after = {line["text"]: line["ref"] for line in payload["after"]}
            if timeout and text == CLAIM and sum(call["kind"] == kind for call in calls) == 1:
                assert after[QUALIFIER]
                raise TimeoutError("offline interruption during source review")
            result = {"cut_id": payload["cut_id"], "verdict": "faithful", "reason": "Transcript supports the account.",
                      "evidence_refs": [line["ref"] for line in cut]}
            if text == CLAIM:
                result.update(verdict="revise", reason="The claim applies only during the weekend pilot.",
                              extend_end_to=after[QUALIFIER], evidence_refs=[cut[0]["ref"], after[QUALIFIER]])
            if text == VISUAL:
                result.update(verdict="drop", reason="The words do not explain what the chart showed.")
        else:
            assert {item["text"] for item in payload} == {REPAIRED, NEIGHBOR}
            result = [{"cut_id": item["cut_id"], "title": title, "why_viral": item["text"],
                       "viral_score": score, "content_type": "fact"} for item in payload
                      for title, score in [("Weekend wait times", 9) if item["text"] == REPAIRED else ("Outdoor returns", 7)]]
        return SimpleNamespace(text=json.dumps(result), usage_metadata=SimpleNamespace(
            prompt_token_count=max(1, len(contents) // 4), candidates_token_count=80))
    return lambda: SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))


def test_reviews_repair_exact_cut_and_resume_both_routes(repo, wired, tmp_path, monkeypatch):
    client, source, speech = wired
    speech.body = json.dumps(long_payload(SOURCE)).encode()
    calls = []
    monkeypatch.setattr("app.providers.text_generation.get_genai_client", reviewed_model(calls, timeout=True))
    saved = saved_job(client)
    worker = Worker(repo)
    clock = Clock()
    worker.queue.clock = clock
    for _ in range(3):
        assert worker.run_once()
    interrupted = worker.queue.results(saved)["selection"]
    assert repo.get_job(saved).stages[2].state == "waiting_retry"
    assert interrupted.errors[0].code == "provider_timeout"
    assert not interrupted.no_candidates and not interrupted.data["discovery"]["complete"]
    assert len(interrupted.data["discovery"]["unreviewed_cut_ids"]) == 3
    assert interrupted.data["finalists"][0]["review"]["viewer"]["account"]["takeaway"] == CLAIM
    clock.advance(3)

    reopened = Database(repo.store.root)
    reports = []
    try:
        worker = Worker(Repository(reopened))
        worker.queue.clock = clock
        assert finish(worker, saved).state == "completed"
        restart_calls = len(calls)
        assert sum(call["kind"] == "viewer" and call["payload"]["cut"] == CLAIM for call in calls) == 1
        worker = Worker(Repository(reopened))
        response = client.post("/process", json={"youtube_url": URL})
        assert response.status_code == 200
        compatible = response.json()["job_id"]
        assert finish(worker, compatible).state == "completed"

        for job_id, expected_calls in [(saved, restart_calls + 1), (compatible, len(calls) - restart_calls)]:
            assert worker.queue.plan_for(job_id).versions["clip_selector"] == REVIEW_VERSION
            report = worker.queue.results(job_id)["selection"].data
            assert report["discovery"]["complete"] and not report["discovery"]["unreviewed_cut_ids"]
            assert worker.queue.usage(job_id).execution.provider_call_count == expected_calls
            cuts = {cut["text"]: cut for cut in report["finalists"]}
            original, repaired, neighbor, dropped = [cuts[text] for text in (CLAIM, REPAIRED, NEIGHBOR, VISUAL)]
            assert original["review"]["outcome"] == "repair_requested"
            assert original["review"]["repair_cut_id"] == repaired["cut_id"] != original["cut_id"]
            assert original["review"]["viewer"]["reused"] is (job_id == saved)
            assert repaired["review"]["viewer"]["key"] != original["review"]["viewer"]["key"]
            assert repaired["review"]["fidelity"]["key"] != original["review"]["fidelity"]["key"]
            assert repaired["review"]["media"] == MEDIA
            assert repaired["review"]["fidelity"]["decision"]["verdict"] == "faithful"
            assert dropped["review"]["outcome"] == "dropped"
            assert original["moment_id"] == repaired["moment_id"] != neighbor["moment_id"]
            assert original["review"]["fidelity"]["decision"]["extend_end_to"] == repaired["review"]["fidelity"]["decision"]["evidence_refs"][-1]
            assert repaired["review"]["outcome"] == neighbor["review"]["outcome"] == "faithful"
            assert [item["cut_id"] for item in report["candidates"]] == [repaired["cut_id"], neighbor["cut_id"]]
            first, second = report["candidates"]
            assert (first["start_us"], first["end_us"], first["viral_score"]) == (8_000_000, 15_000_000, 9)
            assert (second["start_us"], second["end_us"], second["viral_score"]) == (15_500_000, 19_000_000, 7)
            assert first["why_viral"] == REPAIRED and second["why_viral"] == NEIGHBOR
            assert first["review"]["viewer"]["account"]["payoff_quote"] == REPAIRED
            assert second["review"]["viewer"]["account"]["payoff_quote"] == NEIGHBOR
            assert first["review"]["fidelity"]["decision"]["evidence_refs"] == [u["occurrence_ids"][0] for u in first["units"]]
            assert second["review"]["fidelity"]["decision"]["evidence_refs"] == [second["units"][0]["occurrence_ids"][0]]

            status = client.get(f"/status/{job_id}").json()
            assert status["status"] == "done" and len(status["clips"]) == 2
            playback = []
            for candidate, clip in zip(report["candidates"], status["clips"]):
                asset, path = AssetService(repo).resolve(clip["asset_id"])
                media = validate_media(path, required=("video", "audio"))
                assert abs(media.duration - candidate["duration"]) < .1
                download = client.get(clip["download_url"], headers={"Range": "bytes=0-31"})
                assert download.status_code == 206 and download.content == path.read_bytes()[:32]
                playback.append({"title": clip["title"], "validated_duration_seconds": media.duration,
                                 "output_sha256": asset.sha256, "download_url": clip["download_url"]})
            reports.append({"job_id": job_id, "project_id": status["project_id"], "revision": status["revision"],
                            "report": report, "playback": playback, "provider_calls": expected_calls})
    finally:
        reopened.close()
    assert len(speech.calls) == 1
    assert [item["cut_id"] for item in reports[0]["report"]["candidates"]] == [
        item["cut_id"] for item in reports[1]["report"]["candidates"]]
    (tmp_path / "review-evidence.json").write_text(json.dumps({"jobs": reports, "calls": calls},
        indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report = reports[0]["report"]
    for changes in ({"end_us": source.metadata.duration_us + 1}, {"start_time": float("nan")}, {"cut_id": new_id()}):
        damaged = deepcopy(report)
        damaged["candidates"][0].update(changes)
        with pytest.raises(MediaError, match="reviewed cut"):
            selection.reviewed_render_candidates(damaged, source, DialogueOptions(min_duration_us=1_000_000))
    foreign = source.model_copy(update={"id": new_id()})
    with pytest.raises(MediaError, match="captured source"):
        selection.reviewed_render_candidates(report, foreign, DialogueOptions(min_duration_us=1_000_000))


def test_boundary_repair_respects_captured_duration_and_incomplete_review_budget(repo, wired, monkeypatch):
    import main

    client, _, speech = wired
    speech.body = json.dumps(long_payload(SOURCE)).encode()
    settings = replace(get_settings(), job_max_provider_calls=4)
    monkeypatch.setattr(main, "settings", settings)
    monkeypatch.setattr("app.storage.job_service.get_settings", lambda: settings)
    calls = []
    monkeypatch.setattr("app.providers.text_generation.get_genai_client", reviewed_model(calls, claim_only=True))
    worker = Worker(repo, settings=settings)
    job_id = saved_job(client)
    job = finish(worker, job_id)
    result = worker.queue.results(job_id)["selection"]
    assert job.state == "failed" and job.errors[0].code == "provider_request_budget"
    assert not result.no_candidates and not result.data["discovery"]["complete"] and not result.data["candidates"]
    original, repaired = result.data["finalists"]
    assert original["review"]["repair_cut_id"] == repaired["cut_id"]
    assert result.data["discovery"]["unreviewed_cut_ids"] == [repaired["cut_id"]]
    assert [call["kind"] for call in calls] == ["scan", "viewer", "fidelity"]

    # The cited continuation would exceed a separate four-second captured limit.
    dialogue = dialogue_boundaries(transcript_fixture(timing="segment", text=REPAIRED,
        segments=[span(8_000_000, 11_000_000), span(12_000_000, 15_000_000)], segment_texts=[CLAIM, QUALIFIER]))
    options = DialogueOptions(min_duration_us=1_000_000, max_duration_us=4_000_000)
    cut = contiguous_cut(dialogue, options, new_id(), 0, 0, 25_000_000)
    refs = {unit.occurrence_ids[0]: i for i, unit in enumerate(dialogue.units)}
    claim_ref, qualifier_ref = refs

    def request(kind, prompt, validate, *, cut_id):
        response = ({"takeaway": CLAIM, "opening_promise": None, "payoff_quote": CLAIM, "guesses": []}
                    if kind == "viewer" else {"cut_id": cut_id, "verdict": "revise", "reason": QUALIFIER,
                        "evidence_refs": [claim_ref, qualifier_ref], "extend_end_to": qualifier_ref})
        return kind, validate(json.dumps(response)), False

    cuts = [cut]
    assert selection.review_finalists(request, dialogue, options, 25_000_000, None, cuts, refs, set()) == []
    assert cuts == [cut] and cut["review"]["outcome"] == "repair_unavailable"


def test_unusable_model_review_preserves_independently_verified_cut():
    dialogue = dialogue_boundaries(transcript_fixture(timing="segment", text=f"{CLAIM} {NEIGHBOR}",
        segments=[span(0, 3_000_000), span(4_000_000, 8_000_000)], segment_texts=[CLAIM, NEIGHBOR]))
    options = DialogueOptions(min_duration_us=1_000_000)
    positions = {unit.occurrence_ids[0]: i for i, unit in enumerate(dialogue.units)}
    cuts = [contiguous_cut(dialogue, options, new_id(), i, i, 8_000_000) for i in range(2)]

    def request(kind, prompt, validate, *, cut_id):
        if cut_id == cuts[1]["cut_id"]:
            raise MediaError("invalid_model_output", "Invalid viewer account.", stage="selection")
        response = ({"takeaway": CLAIM, "opening_promise": None, "payoff_quote": CLAIM, "guesses": []}
                    if kind == "viewer" else {"cut_id": "clip", "verdict": "faithful", "reason": CLAIM,
                                              "evidence_refs": ["C1"]})
        # A resumed review validates the stored canonical IDs a second time.
        data = validate(json.dumps(response))
        return kind, validate(json.dumps(data)), True

    reviewed = set()
    eligible = selection.review_finalists(request, dialogue, options, 8_000_000, None, cuts, positions,
                                          reviewed, short_refs=True)
    assert eligible == cuts[:1] and reviewed == {cuts[0]["cut_id"]}
    assert cuts[1]["review"]["outcome"] == "invalid_review"
    assert cuts[0]["review"]["fidelity"]["decision"]["evidence_refs"] == list(positions)[:1]


def test_review_rejects_invented_evidence_ids_duplicates_and_nonfinite_scores():
    cut_id, own, adjacent, foreign = [new_id() for _ in range(4)]
    payload = {"cut_id": cut_id, "cut": [{"ref": own}], "before": [], "after": [{"ref": adjacent}]}
    decision = {"cut_id": cut_id, "verdict": "revise", "reason": "Adds a qualification.",
                "evidence_refs": [own, adjacent], "extend_end_to": adjacent}
    assert fidelity_decision(json.dumps(decision), payload)["extend_end_to"] == adjacent
    for changes in ({"cut_id": foreign}, {"extend_start_to": adjacent}, {"evidence_refs": [own, own]},
                    {"evidence_refs": [own, foreign]}, {"verdict": "faithful"}):
        with pytest.raises(ValueError):
            fidelity_decision(json.dumps({**decision, **changes}), payload)
    with pytest.raises(ValueError, match="quote the exact cut"):
        viewer_account(json.dumps({"takeaway": CLAIM, "opening_promise": None, "payoff_quote": QUALIFIER, "guesses": []}), CLAIM)
    choice = {"cut_id": cut_id, "title": "Example", "why_viral": "Example", "viral_score": 8, "content_type": "fact"}
    for choices in ([choice, choice], [{**choice, "cut_id": foreign}], [{**choice, "viral_score": float("inf")}]):
        with pytest.raises(ValueError):
            selection.review_choices(json.dumps(choices), {cut_id})


def test_legacy_analyzer_attaches_signal_evidence_to_the_exact_validated_interval(monkeypatch):
    earlier = {"start": 46, "end": 72, "duration": 26, "combined_score": 9, "energy_score": 4,
               "hook_score": 2, "ending_score": 3, "keyword_score": 1, "keywords_found": ["earlier"]}
    chosen = {"start": 8, "end": 78, "duration": 70, "combined_score": 7, "energy_score": 8,
              "hook_score": 6, "ending_score": 9, "keyword_score": 7, "keywords_found": ["chosen"]}
    # The earlier window's end is close to the chosen end for the old join,
    # while their overlap is small enough for both to reach the model.
    monkeypatch.setattr(analyzer, "create_sentence_boundary_windows", lambda *args, **kwargs: [earlier, chosen])
    monkeypatch.setattr(analyzer, "score_window", lambda window, *args: window)
    monkeypatch.setattr(analyzer, "format_candidates", lambda candidates, dialogue, *, full_cuts: "two windows")
    response = {"clip_number": 9, "start_time": 8, "end_time": 78, "title": "Chosen", "why_viral": "Example",
                "hook": "First line", "viral_score": 7, "content_type": "fact"}
    monkeypatch.setattr(analyzer, "generate_text", lambda *args, **kwargs:
                        SimpleNamespace(text=json.dumps([response])))
    result, = analyzer.find_viral_clips([{"start": 1, "end": 78, "text": "Source"}], 80, "")
    assert (result["start_time"], result["end_time"]) == (8, 78)
    for field in ("energy_score", "hook_score", "ending_score", "keyword_score", "keywords_found"):
        assert result[field] == chosen[field]
