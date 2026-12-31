"""Source-wide coverage and recovery through the ordinary clip worker."""
from dataclasses import replace
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from app.core.settings import get_settings
from app.domain.base import Rational, new_id
from app.domain.dialogue import DialogueOptions, dialogue_boundaries
from app.domain.dialogue_discovery import (
    MAX_BATCH_CUTS, SCAN_VERSION, Proposal, cuts_for_moment, scan_blocks, scan_line,
)
from app.domain.export import ExportSpec
from app.media.probe import binary, validate_media
from app.media.process import run_process
from app.storage.asset_service import AssetService, sha256_file
from app.storage.database import Database
from app.storage.repository import Repository
from app.worker import dialogue_selection as selection
from app.worker.runtime import Worker
from app.worker.versions import workflow_versions
from test_dialogue import URL, span, transcript_fixture
from test_speech import FakeProvider
from test_worker import Clock, finish, repo


EARLY_SETUP = "On the first day of the library trial, the volunteers counted how often visitors asked for help."
EARLY = "We moved the return shelf beside the front door and half the missing books came back the next morning."
QUESTION = "What did the library trial teach you about asking for feedback?"
LONG_ANSWER = (
    "During the trial we asked visitors to write down the name of the room they were looking for before we walked "
    "with them through the building and watched them try the signs the same way that they would on an ordinary day "
    "where nobody at the desk happened to be free to help them find what they came for in the first place, and after "
    "we sorted the cards and compared them with the list of the names that were already printed on our maps in the "
    "back office, the quiet discovery was that everyone called the shared workspace the warm room."
)
QUALIFICATION = "That was only true in winter, when the shared workspace was the only room with working heat."
SAME_TOPIC = "Our first accessible map was a list of where the elevators actually stopped."
RETOLD_SETUP = "I keep thinking about the pilot in the library and the change we made near the entrance."
END = "The last thing we learned was to ask the night shift which changes held up without supervision."
SOURCE_LINES = [
    (8, 13, EARLY_SETUP), (14, 20, EARLY), (65, 68, "The first volunteers had already signed in."),
    (111, 118, QUESTION), (120, 145, LONG_ANSWER), (147, 153, QUALIFICATION), (164, 169, SAME_TOPIC),
    (210, 215, "The participants filled in the calendar for the second week."),
    (290, 296, RETOLD_SETUP), (297, 304, EARLY),
    (336, 339, "We had another meeting after lunch."),
    (370, 378, END),
]


def long_payload(lines=SOURCE_LINES):
    words = []
    segments = []
    for start, end, line in lines:
        tokens = line.split()
        step = (end - start) / len(tokens)
        words.extend({"word": token, "start": round(start + step * i, 6),
                      "end": end if i == len(tokens) - 1 else round(start + step * (i + .9), 6)}
                     for i, token in enumerate(tokens))
        segments.append({"start": start, "end": end, "text": line})
    return {"text": " ".join(line for _, _, line in lines), "language": "en", "words": words, "segments": segments}


@pytest.fixture(scope="module")
def long_source(tmp_path_factory):
    path = tmp_path_factory.mktemp("discovery-original") / "dialogue.mp4"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=c=navy:s=160x90:r=6",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000", "-t", "380",
        "-af", "volume='if(between(t,111,153),0.02,1)':eval=frame", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", str(path)], timeout=90)
    return path


def fixture_model(calls, *, fail_second=False, empty=False):
    def generate_content(*, model, contents, config):
        kind, prompt = next((kind, prefix) for kind, prefix in (("scan", selection.DISCOVER), ("review", selection.REVIEW))
                            if contents.startswith(prefix))
        payload = json.loads(contents[len(prompt):])
        calls.append({"kind": kind, "payload": payload, "input_bytes": len(contents.encode("utf-8")),
                      "max_output_tokens": config.max_output_tokens})
        results = []
        if fail_second and len(calls) == 2:
            raise TimeoutError("offline injection after first block")
        if kind == "scan" and not empty:
            lines = payload["lines"]
            ids = {line["ref"]: i for i, line in enumerate(lines)}
            left, right = [ids[ref] for ref in payload["focus"]]
            refs = {line["text"]: line["ref"] for line in lines}
            for start, anchor, finish, alt, summary in (
                (EARLY_SETUP, EARLY, EARLY, None, "The return shelf"),
                (RETOLD_SETUP, EARLY, EARLY, None, "The return shelf retold"),
                (QUESTION, LONG_ANSWER, QUALIFICATION, LONG_ANSWER, "The warm room"),
                (SAME_TOPIC, SAME_TOPIC, SAME_TOPIC, None, "An accessible map"),
                (END, END, END, None, "Check with the night shift"),
            ):
                if {start, anchor, finish}.issubset(refs) and any(left <= ids[refs[text]] <= right for text in (anchor, finish)):
                    results.append({"setup": refs[start], "anchor": refs[anchor], "payoff": refs[finish], "summary": summary,
                                    "alternate_opening": refs[alt] if alt else None})
        if kind == "review":
            assert len(payload) <= MAX_BATCH_CUTS
            for item in payload:
                if LONG_ANSWER in item["text"]:
                    assert "the quiet discovery" in item["text"][400:] and item["text"].endswith(QUALIFICATION)
                    title, score = "The warm room", 9 if item["text"].startswith(QUESTION) else 7
                else:
                    title, score = "The return shelf", 8
                    if SAME_TOPIC == item["text"]:
                        title, score = "An accessible map", 8
                    if END == item["text"]:
                        title, score = "Check with the night shift", 6
                results.append({"cut_id": item["cut_id"], "title": title, "why_viral": f"Explains {title.lower()}.",
                                "viral_score": score, "content_type": "story"})
        return SimpleNamespace(text=json.dumps(results), usage_metadata=SimpleNamespace(
            prompt_token_count=max(1, len(contents) // 4), candidates_token_count=80))
    return lambda: SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))


@pytest.fixture
def wired(repo, long_source, monkeypatch):
    import clipper
    import main

    source = AssetService(repo).import_source_path(long_source)
    monkeypatch.setattr(AssetService, "import_youtube", lambda self, url: source)
    speech = FakeProvider(long_payload())
    monkeypatch.setattr("app.storage.speech_service.GroqTranscriptionProvider", lambda: speech)
    monkeypatch.setattr(main, "settings", get_settings())
    extract = clipper.extract_clip

    def small_render(video_path, start_time, end_time, output_path, **kwargs):
        return extract(video_path, start_time, end_time, output_path,
                       **{**kwargs, "framing": "fit", "spec": ExportSpec(width=90, height=160, frame_rate=Rational(numerator=12, denominator=1),
                                                                         duration_us=round((end_time - start_time) * 1_000_000))})

    monkeypatch.setattr(clipper, "extract_clip", small_render)
    with TestClient(main.app) as client:
        yield client, source, speech


@pytest.fixture(autouse=True)
def captured_discovery_version(monkeypatch):
    monkeypatch.setattr("app.storage.job_service.workflow_versions", lambda workflow, settings:
                        workflow_versions(workflow, settings, independent_review=False))


def saved_job(client):
    project = client.post("/api/v1/projects", json={"name": "Source-wide dialogue", "kind": "clips"}).json()
    path = f"/api/v1/projects/{project['id']}"
    draft = client.put(f"{path}/draft", json={"expected_revision": 1, "save_id": new_id(),
        "name": project["name"], "draft": {"kind": "clips", "url": URL}})
    assert draft.status_code == 200
    saved = client.post(f"{path}/creations", json={"expected_revision": 2, "idempotency_key": "discovery-fixture"})
    assert saved.status_code == 202
    return saved.json()["id"]


def test_source_wide_discovery_restarts_and_renders_both_routes(repo, wired, long_source, tmp_path, monkeypatch):
    client, source, speech = wired
    calls = []
    monkeypatch.setattr("app.providers.text_generation.get_genai_client", fixture_model(calls, fail_second=True))
    saved = saved_job(client)
    worker = Worker(repo)
    clock = Clock()
    worker.queue.clock = clock
    for _ in range(3):
        assert worker.run_once()
    waiting = repo.get_job(saved)
    assert waiting.state == "queued" and waiting.stages[2].state == "waiting_retry"
    incomplete = worker.queue.results(saved)["selection"]
    assert incomplete.errors[0].code == "provider_timeout"
    assert [block["status"] for block in incomplete.data["discovery"]["blocks"]][:3] == ["completed", "failed", "pending"]
    assert incomplete.data["discovery"]["unexamined_units"]
    assert not incomplete.no_candidates and not incomplete.data["candidates"]

    clock.advance(3)
    reopened = Database(repo.store.root)
    exported = []
    try:
        worker = Worker(Repository(reopened))
        worker.queue.clock = clock
        assert finish(worker, saved).state == "completed"
        restart_calls = len(calls)
        assert sum(call["payload"] == calls[0]["payload"] for call in calls) == 1
        worker = Worker(Repository(reopened))
        response = client.post("/process", json={"youtube_url": URL})
        assert response.status_code == 200
        compatibility = response.json()["job_id"]
        assert finish(worker, compatibility).state == "completed"

        for job_id in (saved, compatibility):
            assert worker.queue.plan_for(job_id).versions["clip_selector"] == SCAN_VERSION
            result = worker.queue.results(job_id)["selection"]
            report = result.data
            coverage = report["discovery"]
            assert coverage["complete"] and not coverage["unexamined_units"] and not coverage["unreviewed_cut_ids"]
            assert coverage["blocks"][-1]["interval"]["end_us"] == 378_000_000
            assert coverage["blocks"][0]["focus"]["end_us"] == 118_000_000
            assert coverage["blocks"][0]["interval"]["end_us"] == 153_000_000
            assert coverage["blocks"][1]["interval"]["start_us"] <= 111_000_000
            assert coverage["blocks"][0]["reused"] is (job_id == saved)
            assert coverage["blocks"][2]["proposal_count"] == 2

            moments = {item["summary"]: item for item in report["moments"]}
            assert set(moments) == {"The warm room", "The return shelf", "An accessible map", "Check with the night shift"}
            assert [telling["anchor_evidence"]["source"]["start_us"] for telling in moments["The return shelf"]["tellings"]] == [
                14_000_000, 297_000_000]
            warm = moments["The warm room"]["tellings"][0]
            transcript = repo.get_speech_analysis(report["selection_source"]["analysis_id"]).transcript
            assert warm["anchor_evidence"]["text"] == LONG_ANSWER
            assert warm["anchor_evidence"]["occurrence_ids"] == [word.id for word in transcript.words
                if 120_000_000 <= word.source.start_us < 145_000_000]
            assert warm["payoff_evidence"]["text"] == QUALIFICATION
            assert len(moments["The warm room"]["cut_ids"]) == 2
            cut = report["candidates"][0]
            assert cut["moment_id"] == moments["The warm room"]["moment_id"]
            assert (cut["start_us"], cut["end_us"]) == (111_000_000, 153_000_000)
            assert cut["text"] == f"{QUESTION} {LONG_ANSWER} {QUALIFICATION}"
            assert cut["hook"] == QUESTION
            assert cut["audio_evidence"]["relative_db"] < -20
            assert len(report["candidates"]) == 4
            usage = worker.queue.usage(job_id).execution
            assert usage.provider_call_count == (restart_calls + 1 if job_id == saved else len(calls) - restart_calls)

            playback = []
            status = client.get(f"/status/{job_id}").json()
            assert status["status"] == "done" and len(status["clips"]) == 4
            for clip, candidate in zip(status["clips"], report["candidates"]):
                asset, path = AssetService(repo).resolve(clip["asset_id"])
                media = validate_media(path, required=("video", "audio"))
                assert abs(media.duration - candidate["duration"]) < .1
                download = client.get(clip["download_url"], headers={"Range": "bytes=0-31"})
                assert download.status_code == 206 and download.content == path.read_bytes()[:32]
                playback.append({"title": clip["title"], "validated_duration_seconds": media.duration,
                                 "output_sha256": asset.sha256, "download_url": clip["download_url"]})
            exported.append({"job_id": job_id, "project_id": status["project_id"], "revision": status["revision"],
                             "report": report, "playback": playback, "provider_calls": usage.provider_call_count})
    finally:
        reopened.close()
    assert len(speech.calls) == 1
    assert sha256_file(long_source) == sha256_file(AssetService(repo).resolve(source.id)[1]) == source.sha256
    assert [item["cut_id"] for item in exported[0]["report"]["candidates"]] == [
        item["cut_id"] for item in exported[1]["report"]["candidates"]]
    for group in (calls[:restart_calls], calls[restart_calls:]):
        last_scan = max(i for i, call in enumerate(group) if call["kind"] == "scan")
        assert all(call["kind"] == "review" for call in group[last_scan + 1:])
    (tmp_path / "discovery-evidence.json").write_text(json.dumps({"jobs": exported, "calls": calls},
        indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@pytest.mark.parametrize("budget", [2, 256])
def test_budget_gap_is_distinct_from_complete_empty_analysis(repo, wired, monkeypatch, budget):
    import main

    client, _, _ = wired
    settings = replace(get_settings(), job_max_provider_calls=budget)
    monkeypatch.setattr(main, "settings", settings)
    monkeypatch.setattr("app.storage.job_service.get_settings", lambda: settings)
    calls = []
    monkeypatch.setattr("app.providers.text_generation.get_genai_client", fixture_model(calls, empty=True))
    worker = Worker(repo, settings=settings)
    job_id = saved_job(client)
    job = finish(worker, job_id)
    result = worker.queue.results(job_id)["selection"]
    if budget == 2:
        assert job.state == "failed" and job.errors[0].code == "provider_request_budget"
        assert not result.no_candidates and not result.data["discovery"]["complete"]
        assert result.data["discovery"]["unexamined_units"]
        assert not result.data["discovery"]["review_batches"] and len(calls) == 1
    else:
        assert job.state == "completed" and result.no_candidates and job.outcome == "no_candidates"
        assert result.data["discovery"]["complete"] and not result.data["discovery"]["unexamined_units"]
        assert len(calls) == len(result.data["discovery"]["blocks"])


def test_bounded_complete_units_and_strict_source_references():
    long_line = "x" * 17_000 + "."
    dialogue = dialogue_boundaries(transcript_fixture(timing="segment", text=f"First. {long_line} Last.",
        segments=[span(0, 1_000_000), span(2_000_000, 5_000_000), span(6_000_000, 7_000_000)],
        segment_texts=["First.", long_line, "Last."]))
    lines = [scan_line(unit) for unit in dialogue.units]
    blocks, omitted = scan_blocks(dialogue, lines)
    assert omitted == [1] and [(block.start, block.stop) for block in blocks] == [(0, 1), (2, 3)]
    first, last = lines[0]["ref"], lines[2]["ref"]
    proposal = {"setup": first, "anchor": first, "payoff": last, "summary": "Example"}
    with pytest.raises(ValueError, match="outside this scan"):
        selection.discovery_choices(json.dumps([proposal]), {first: 0}, range(1))
    with pytest.raises(ValueError, match="source order"):
        selection.discovery_choices(json.dumps([{**proposal, "setup": last, "payoff": first}]),
                                    {first: 0, last: 2}, range(1))
    with pytest.raises(ValueError, match="cut IDs"):
        selection.review_choices(json.dumps([{"cut_id": last, "title": "Example", "why_viral": "Example",
            "viral_score": 8, "content_type": "story"}]), {first})


def test_optional_opening_after_anchor_does_not_discard_primary_or_sibling():
    aliases = {f"F{i}": new_id() for i in range(12, 16)}
    positions = {ref: i for i, ref in enumerate(aliases.values(), 12)}
    first = {"setup": "F12", "anchor": "F12", "payoff": "F14", "alternate_opening": "F13", "summary": "First"}
    second = {**first, "anchor": "F14", "payoff": "F15", "summary": "Second"}
    def validate(items):
        return selection.discovery_choices(json.dumps(items), positions, range(12, 16), aliases)
    primary, sibling = validate([first, second])
    assert (primary["setup"], primary["anchor"], primary["payoff"], primary["alternate_opening"]) == (
        aliases["F12"], aliases["F12"], aliases["F14"], None)
    assert sibling["alternate_opening"] == aliases["F13"]
    assert validate([primary, sibling]) == [primary, sibling]
    with pytest.raises(ValueError, match="source order"):
        validate([{**first, "setup": "F15"}])
    with pytest.raises(ValueError, match="outside this scan"):
        validate([{**first, "alternate_opening": new_id()}])


def test_contiguous_cut_keeps_pause_and_applies_both_duration_edges():
    dialogue = dialogue_boundaries(transcript_fixture(timing="segment", text="How? It broke. Only in winter.",
        segments=[span(0, 3_000_000), span(5_000_000, 7_000_000), span(8_000_000, 10_000_000)],
        segment_texts=["How?", "It broke.", "Only in winter."]))
    refs = [unit.occurrence_ids[0] for unit in dialogue.units]
    positions = {ref: index for index, ref in enumerate(refs)}
    proposal = Proposal(setup=refs[0], anchor=refs[1], payoff=refs[2], summary="An example")

    def cuts(minimum, maximum):
        options = DialogueOptions(min_duration_us=minimum, max_duration_us=maximum)
        return cuts_for_moment(dialogue, options, new_id(), [proposal], positions, 10_000_000)

    cut, = cuts(10_000_000, 10_000_000)
    assert (cut["start_us"], cut["end_us"], cut["text"]) == (0, 10_000_000, "How? It broke. Only in winter.")
    assert cuts(10_000_001, 20_000_000) == []
    assert cuts(1_000_000, 9_999_999) == []
