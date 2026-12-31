"""Dialogue timing and selection through the saved job/worker path."""
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from analyzer import create_dialogue_windows
from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.dialogue import DialogueOptions, dialogue_boundaries
from app.domain.export import ExportSpec
from app.domain.speech import CoverageGap, SpeechCoverage
from app.domain.timeline import Interval, Transcript, Word
from app.media.errors import MediaError
from app.media.probe import binary, validate_media
from app.media.process import run_process
from app.providers.model_output import clip_choices
from app.storage.asset_service import AssetService, sha256_file
from app.storage.database import Database
from app.storage.repository import Repository
from app.worker.runtime import Worker
from app.worker.versions import workflow_versions
from audio_analyzer import AUDIO_EVIDENCE_VERSION
from test_speech import FakeProvider
from test_worker import finish, repo


QUESTION = "When did you realize the launch was in trouble?"
ANSWER = (
    "When everyone said they loved it. Twelve people asked for the demo and three people even brought their team "
    "along to watch it with us that morning but nobody wanted the invoice. That was the pilot and after we listened "
    "to their feedback three bought the next version."
)
NEXT_TOPIC = "How is your garden?"
URL = "https://www.youtube.com/watch?v=AbCdEfGhI_1"


def span(start, end):
    return Interval(start_us=start, end_us=end)


def fixture_payload():
    words = []
    for text, start, end in ((QUESTION, 2, 5.2), (ANSWER, 6, 36), (NEXT_TOPIC, 38, 39.9)):
        tokens = text.split()
        step = (end - start) / len(tokens)
        for i, token in enumerate(tokens):
            words.append({"word": token.rstrip("?."),
                          "start": round(start + step * i, 6),
                          "end": end if i == len(tokens) - 1 else round(start + step * (i + .94), 6)})
    first, second = len(QUESTION.split()) + 8, len(QUESTION.split()) + 30
    texts = f"{QUESTION} {ANSWER} {NEXT_TOPIC}".split()
    segments = [{"text": " ".join(texts[i:j]), "start": words[i]["start"], "end": words[j - 1]["end"]}
                for i, j in ((0, first), (first, second), (second, len(words)))]
    return {"language": "en", "text": " ".join(texts), "words": words, "segments": segments}


def transcript_fixture(*, words=(), segments=(), segment_texts=(), text, timing):
    transcript = Transcript(id=new_id(), asset_id=new_id(), timing_granularity=timing, text=text, words=words,
                            segments=segments, segment_texts=segment_texts)
    return SimpleNamespace(transcript=transcript, coverage=None, source_interval=span(0, 40_500_000))


def test_punctuation_free_overlapping_speaker_turns_and_repeated_occurrences():
    words = [Word(id=new_id(), text=text, source=span(start, end), speaker_id=speaker, confidence=confidence)
             for text, start, end, speaker, confidence in (
                 ("go", 2_000_000, 2_800_000, "host", .95),
                 ("go", 2_850_000, 3_400_000, "host", None),
                 ("yes", 3_200_000, 3_700_000, "guest", .8),
                 ("again", 5_000_000, 5_500_000, None, None))]
    analysis = transcript_fixture(words=words, text="go go yes again", timing="word")
    result = dialogue_boundaries(analysis)
    assert result == dialogue_boundaries(analysis)
    host, guest, last = result.units
    assert host.occurrence_ids == [words[0].id, words[1].id]
    assert host.speaker_ids == ["host"] and not host.end_clear and not host.speaker_uncertain
    assert guest.boundary_before == ["speaker_change"] and guest.speaker_ids == ["guest"]
    assert guest.overlapping_timing and not guest.start_clear and guest.min_confidence == .8
    assert last.boundary_before == ["pause"] and last.pause_before_us == 1_300_000
    assert last.speaker_uncertain and last.speaker_ids == []
    assert analysis.transcript.words == words


def test_single_pass_reviews_unpunctuated_timed_phrases_and_rejects_unoffered_edges(monkeypatch):
    import analyzer

    segments = [span(i * 2_000_000, (i + 1) * 2_000_000) for i in range(64)]
    texts = [f"यह मापा हुआ वाक्य है {i}" for i in range(64)]
    analysis = transcript_fixture(timing="segment", text=" ".join(texts), segments=segments, segment_texts=texts)
    analysis.source_interval = span(0, segments[-1].end_us)
    analysis.coverage = SpeechCoverage(covered_intervals=[span(0, segments[10].start_us),
        span(segments[10].end_us, analysis.source_interval.end_us)],
        gaps=[CoverageGap(interval=segments[10], reason="boundary_conflict")])
    options = DialogueOptions(min_duration_us=4_000_000, max_duration_us=8_000_000, max_choices=1)
    dialogue = dialogue_boundaries(analysis, phrase_edges=True)
    passages = analyzer.covered_passages(dialogue)
    assert len(dialogue_boundaries(analysis).units) < len(dialogue.units) == 64
    assert len(passages) == 2 and analyzer.has_eligible_cut(dialogue, passages, options)
    for start, end in [(18, 24), (23, 28), (22, 24), (22, 36)]:
        with pytest.raises(ValueError, match="offered line"):
            analyzer.cut_from_passages(start, end, passages, dialogue, options, analysis.source_interval.end_us)
    coverage = {}
    def model(contents, **kwargs):
        offered = json.loads(contents.split("\nPassages:\n", 1)[1])
        assert [line[2] for p in offered for line in p["lines"]] == texts[:10] + texts[11:]
        assert all(p["context_before"] is p["context_after"] is None for p in offered)
        return SimpleNamespace(text=json.dumps([{"clip_number": 1, "start_time": 112, "end_time": 118,
            "title": "Late exchange", "why_viral": "The question is answered", "hook": texts[56],
            "viral_score": 8, "content_type": "fact"}]))
    monkeypatch.setattr(analyzer, "generate_text", model)
    monkeypatch.setattr(analyzer, "create_dialogue_windows", lambda *a, **kw: pytest.fail("Enumerated a fitting transcript"))
    cut, = analyzer.find_viral_clips([], 128, dialogue=dialogue, options=options, audience="Newcomers",
                                     passage_shortlist=True, review_coverage=coverage)
    assert coverage["mode"] == "covered_transcript" and coverage["offered_lines"] == 63
    assert (cut["start_us"], cut["end_us"]) == (112_000_000, 118_000_000)
    assert [u["text"] for u in cut["units"]] == texts[56:59]


@pytest.mark.parametrize("all_disputed", [True, False], ids=["no-covered-lines", "oversized-short-passage"])
def test_no_eligible_passage_reports_why_before_ranking(monkeypatch, all_disputed):
    import analyzer

    phrase = span(1_000_000, 3_000_000)
    analysis = transcript_fixture(timing="segment", text=QUESTION, segments=[phrase], segment_texts=[QUESTION])
    if all_disputed:
        analysis.coverage = SpeechCoverage(covered_intervals=[span(0, phrase.start_us),
            span(phrase.end_us, analysis.source_interval.end_us)],
            gaps=[CoverageGap(interval=phrase, reason="boundary_conflict")])
    monkeypatch.setattr(analyzer, "PASSAGE_DATA_BYTES", 16)
    monkeypatch.setattr(analyzer, "generate_text", lambda *a, **kw: pytest.fail("No eligible cut to rank"))
    coverage = {}
    cuts = analyzer.find_viral_clips([], 40.5, dialogue=dialogue_boundaries(analysis, phrase_edges=True),
        options=DialogueOptions(), audience="Newcomers", passage_shortlist=True, review_coverage=coverage)
    assert cuts == [] and coverage == {"mode": "no_eligible_interval", "source_lines": 1,
        "offered_lines": 0, "offered_intervals_us": [], "input_data_bytes": 0}


def test_numbered_menu_matches_every_permitted_pair_even_with_internal_unclear_edges():
    from analyzer import covered_passages, passage_text
    from app.domain.dialogue_discovery import valid_cut_edges

    segments = [span(*pair) for pair in [(100_003, 1_300_007), (1_400_009, 2_900_011),
        (2_600_017, 4_100_021), (4_700_003, 6_000_007), (6_300_001, 7_900_023),
        (8_500_019, 10_000_011), (11_000_013, 13_100_033), (13_500_001, 14_500_013)]]
    lines = ["setup", "overlap", "reply", "punchline", "disputed", "setup", "other reply", "ending"]
    analysis = transcript_fixture(timing="segment", text=" ".join(lines), segments=segments, segment_texts=lines)
    analysis.coverage = SpeechCoverage(covered_intervals=[span(0, segments[4].start_us),
        span(segments[4].end_us, analysis.source_interval.end_us)],
        gaps=[CoverageGap(interval=segments[4], reason="boundary_conflict")])
    dialogue = dialogue_boundaries(analysis, phrase_edges=True)
    options = DialogueOptions(min_duration_us=1_200_004, max_duration_us=5_900_004)
    duration = analysis.source_interval.end_us
    menu = json.loads(passage_text(covered_passages(dialogue), dialogue, numbered_options=options, duration_us=duration))
    assert [row[0] for passage in menu for row in passage["lines"]] == [1, 2, 3, 4, 6, 7, 8]
    assert menu[0]["unusable_ends"] == [2] and menu[0]["lines"][2][1] is None
    for passage in menu:
        for first, ending_range, _ in passage["lines"]:
            for last in range(1, len(lines) + 1):
                offered = bool(ending_range and ending_range[0] <= last <= ending_range[1]
                               and last not in passage.get("unusable_ends", []))
                assert offered == valid_cut_edges(dialogue, options, first - 1, last - 1, duration)


@pytest.mark.parametrize("numbered", [False, True], ids=["captured-timestamps", "numbered-lines"])
def test_oversized_shortlist_spans_the_recording_and_respects_the_byte_limit(monkeypatch, numbered):
    import analyzer

    texts = [f"Topic {i} " + "अलग चर्चा " * 12 for i in range(60)]
    segments = [span(i * 4_000_000, (i + 1) * 4_000_000) for i in range(60)]
    analysis = transcript_fixture(timing="segment", text=" ".join(texts), segments=segments, segment_texts=texts)
    analysis.source_interval = span(0, segments[-1].end_us)
    dialogue = dialogue_boundaries(analysis, phrase_edges=True)
    options = DialogueOptions(min_duration_us=4_000_000, max_duration_us=8_000_000)
    coverage = {}
    monkeypatch.setattr(analyzer, "PASSAGE_DATA_BYTES", 18_000)
    monkeypatch.setattr(analyzer, "generate_text", lambda *a, **kw: SimpleNamespace(text="[]"))
    assert not analyzer.find_viral_clips([], 240, dialogue=dialogue, options=options, audience="Newcomers",
                                         passage_shortlist=True, review_coverage=coverage, numbered_passages=numbered)
    assert coverage["mode"] == "shortlist" and 0 < coverage["input_data_bytes"] <= 18_000
    spans = sorted(coverage["offered_intervals_us"])
    assert 1 < len(spans) <= 15 and all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert spans[0][0] < 20_000_000 and spans[-1][1] > 220_000_000


@pytest.mark.parametrize("repair", ["overlap", "abstain", "provider_error"])
def test_numbered_repair_respects_shortlist_overlap_count_and_provider_errors(repair):
    from app.worker.passage_choices import numbered_lines, select_passage_choices

    texts = [f"Joke {i}." for i in range(8)]
    segments = [span(i * 1_000_000, (i + 1) * 1_000_000) for i in range(8)]
    analysis = transcript_fixture(timing="segment", text=" ".join(texts), segments=segments, segment_texts=texts)
    dialogue = dialogue_boundaries(analysis, phrase_edges=True)
    options = DialogueOptions(min_duration_us=1_000_000, max_duration_us=4_000_000, max_choices=2)
    offered = [numbered_lines(dialogue.units[:3], 0, options, 8_000_000),
               numbered_lines(dialogue.units[5:], 5, options, 8_000_000)]
    def pick(first, last, score):
        return {"start_line": first, "end_line": last, "title": "Setup and payoff", "why_viral": "An unexpected reply",
                "viral_score": score, "content_type": "humor"}
    first_reply = [pick(1, 2, 7), pick(2, 3, 8), pick(6, 7, 9), pick(4, 4, 10)]
    responses = iter([first_reply, [] if repair == "abstain" else first_reply])
    def generate(contents):
        if repair == "provider_error" and contents.startswith("Return a corrected response"):
            raise MediaError("provider_unavailable", "Provider unavailable.", stage="selection")
        return SimpleNamespace(text=json.dumps(next(responses)))
    review = {}
    if repair == "provider_error":
        with pytest.raises(MediaError) as raised:
            select_passage_choices(generate, "Choose the jokes.", offered, dialogue, options, 8_000_000, review)
        assert raised.value.code == "provider_unavailable" and not review
    else:
        choices = select_passage_choices(generate, "Choose the jokes.", offered, dialogue, options, 8_000_000, review)
        assert [(c.start_line, c.end_line) for c in choices] == ([] if repair == "abstain" else [(6, 7), (2, 3)])
        assert bool(review.get("unverified_choices")) == (repair == "overlap")


def test_coarse_segment_refs_stay_whole_and_transcription_gaps_partition_cuts():
    analysis = transcript_fixture(timing="segment", text=f"{QUESTION} {ANSWER} {NEXT_TOPIC}",
        segments=[span(2_000_000, 5_200_000), span(6_000_000, 18_000_000),
                  span(18_000_000, 36_000_000), span(38_000_000, 39_900_000)],
        segment_texts=[QUESTION, ANSWER.split(" and ", 1)[0], "and " + ANSWER.split(" and ", 1)[1], NEXT_TOPIC])
    first = dialogue_boundaries(analysis)
    assert first == dialogue_boundaries(analysis)
    question, answer, topic = first.units
    assert first.timing == "segment" and len(answer.occurrence_ids) == 2 and answer.source == span(6_000_000, 36_000_000)
    assert answer.speaker_uncertain and len({*question.occurrence_ids, *answer.occurrence_ids, *topic.occurrence_ids}) == 4
    options = DialogueOptions(min_duration_us=30_000_000, max_duration_us=30_000_000, max_choices=1)
    windows = create_dialogue_windows(first, options)
    assert [(item["start_us"], item["end_us"]) for item in windows] == [(6_000_000, 36_000_000)]
    analysis.coverage = SpeechCoverage(covered_intervals=[span(0, 36_000_000), span(38_000_000, 40_500_000)],
        gaps=[CoverageGap(interval=span(36_000_000, 38_000_000), reason="untranscribed")])
    partial = dialogue_boundaries(analysis)
    assert partial.coverage.gaps == analysis.coverage.gaps
    assert partial.coverage_sections == [0, 0, 1]
    assert "transcription_gap" in partial.units[-1].boundary_before
    assert create_dialogue_windows(partial, DialogueOptions(min_duration_us=35_000_000)) == []


def test_untimed_text_within_a_passage_has_no_invented_source_edges():
    word = Word(id=new_id(), text="Hello.", source=span(2_000_000, 2_500_000))
    analysis = transcript_fixture(words=[word], timing="word", text="Hello. This passage has no timed words.")
    result = dialogue_boundaries(analysis)
    assert result.untimed_text == analysis.transcript.text
    assert result.units[0].source == word.source
    assert create_dialogue_windows(result, DialogueOptions()) == []
    untimed = dialogue_boundaries(transcript_fixture(text=analysis.transcript.text, timing="none"))
    assert untimed.timing == "none" and untimed.units == [] and untimed.untimed_text == analysis.transcript.text


def test_abbreviation_and_exact_model_bounds():
    words = [Word(id=new_id(), text=text, source=span(i * 250_000, (i + 1) * 250_000))
             for i, text in enumerate(("Ask", "Dr.", "Singh.", "Okay."))]
    analysis = transcript_fixture(words=words, text="Ask Dr. Singh. Okay.", timing="word")
    assert [u.text for u in dialogue_boundaries(analysis).units] == ["Ask Dr. Singh.", "Okay."]

    candidates = [{"start": 2.000001, "end": 36.0, "start_us": 2_000_001, "end_us": 36_000_000},
                  {"start": 2.000002, "end": 36.0, "start_us": 2_000_002, "end_us": 36_000_000}]
    choice = {"clip_number": 1, "start_time": 2.000001, "end_time": 36.0, "title": "Title", "hook": "Line",
              "why_viral": "A specific reason", "viral_score": 7, "content_type": "story"}
    assert clip_choices(json.dumps([choice]), candidates, 40.5, duration_bounds_us=(1, 34_000_000))[0]["start_time"] == 2.000001
    with pytest.raises(ValueError, match="does not identify"):
        clip_choices(json.dumps([{**choice, "start_time": 2.0}]), candidates, 40.5, duration_bounds_us=(1, 34_000_000))
    with pytest.raises(ValueError, match="requested count"):
        clip_choices(json.dumps([choice, {**choice, "start_time": 2.000002}]), candidates, 40.5,
                     duration_bounds_us=(1, 34_000_000), max_choices=1)


@pytest.mark.parametrize("audio_mode", ["measured", "unavailable", "captured-v1"])
def test_saved_dialogue_and_compatibility_worker_cuts_share_resolved_occurrences(repo, tmp_path, monkeypatch, audio_mode):
    import analyzer
    import audio_analyzer
    import clipper
    import main

    monkeypatch.setattr("app.storage.job_service.workflow_versions", lambda workflow, settings:
                        workflow_versions(workflow, settings, audio_evidence=audio_mode != "captured-v1",
                                          source_scan=False))
    if audio_mode == "unavailable":
        def missing_measurements(*args, **kwargs):
            raise MediaError("process_failed", "The audio measurement could not be decoded.")
        monkeypatch.setattr(audio_analyzer, "run_process", missing_measurements)
        monkeypatch.setattr("app.media.speech_audio.SourceSound.energy", lambda self: None)  # Nor from the transcription.

    original = tmp_path / "dialogue.mp4"
    volume = [] if audio_mode == "captured-v1" else ["-af", "volume='if(between(t,2,36),0.02,1)':eval=frame"]
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=c=navy:s=320x180:r=12",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100", "-t", "40.5", *volume, "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-c:a", "aac", str(original)], timeout=90)
    source = AssetService(repo).import_source_path(original)
    monkeypatch.setattr(AssetService, "import_youtube", lambda self, url: source)
    provider = FakeProvider(fixture_payload())
    monkeypatch.setattr("app.storage.speech_service.GroqTranscriptionProvider", lambda: provider)
    offered, selected = [], []

    def model(contents, **kwargs):
        offered.append(contents)
        assert "2.000000s → 36.000000s" in contents
        assert "6.000000s → 36.000000s" in contents
        assert 'OUTSIDE CUT (AFTER): "How is your garden?"' in contents
        assert 'OUTSIDE CUT (BEFORE): "When did you realize the launch was in trouble?"' in contents
        if audio_mode == "captured-v1":
            assert "Energy:" in contents and "Mixed audio level:" not in contents
        else:
            assert "Quiet speech can carry the moment." in contents and "Energy:" not in contents
            assert "words/s (timed word onsets)" in contents
            level = "RMS" if audio_mode == "measured" else "unavailable."
            assert f"Mixed audio level: {level}" in contents
        return SimpleNamespace(text=json.dumps([{
            "clip_number": 42, "start_time": selected[-1], "end_time": 36,
            "title": "The pilot", "hook": "When everyone said they loved it", "why_viral": "Customer feedback",
            "viral_score": 8, "content_type": "story"}]))

    monkeypatch.setattr(analyzer, "generate_text", model)
    extract = clipper.extract_clip

    def small_render(video_path, start_time, end_time, output_path, **kwargs):
        duration = round((end_time - start_time) * 1_000_000)
        kwargs.setdefault("framing", "fit")
        return extract(video_path, start_time, end_time, output_path,
                       **{**kwargs, "spec": ExportSpec(width=270, height=480, duration_us=duration)})

    monkeypatch.setattr(clipper, "extract_clip", small_render)
    monkeypatch.setattr(main, "settings", get_settings())
    evidence = []
    with TestClient(main.app) as client:
        project = client.post("/api/v1/projects", json={"name": "Dialogue fixture", "kind": "clips"}).json()
        project_id = project["id"]
        draft = client.put(f"/api/v1/projects/{project_id}/draft", json={"expected_revision": 1,
            "save_id": new_id(), "name": project["name"], "draft": {"kind": "clips", "url": URL}})
        assert draft.status_code == 200
        saved = client.post(f"/api/v1/projects/{project_id}/creations",
            json={"expected_revision": 2, "idempotency_key": "dialogue-cut"})
        legacy = client.post("/process", json={"youtube_url": URL})
        assert saved.status_code == 202 and legacy.status_code == 200
        for start, response in ((2, saved), (6, legacy)):
            selected.append(start)
            job_id = response.json().get("job_id") or response.json()["id"]
            # Both submissions are already queued. The oldest job owns the
            # stage, and render resumes in a separate repository instance.
            worker = Worker(repo)
            while "selection" not in worker.queue.results(job_id):
                job = repo.get_job(job_id)
                assert job.state != "failed", job.errors
                assert worker.run_once()
            before = worker.queue.results(job_id)["selection"].data
            reopened = Database(repo.store.root)
            try:
                worker = Worker(Repository(reopened))
                assert finish(worker, job_id).state == "completed"
                assert worker.queue.results(job_id)["selection"].data == before
            finally:
                reopened.close()
            result = client.get(f"/status/{job_id}").json()
            assert result["status"] == "done" and len(result["clips"]) == 1
            clip = result["clips"][0]
            assert clip["clip_number"] == 1
            published, path = AssetService(repo).resolve(clip["asset_id"])
            validated = validate_media(path, required=("video", "audio"))
            assert abs(validated.duration - (36 - start)) < .1
            download = client.get(clip["download_url"], headers={"Range": "bytes=0-31"})
            assert download.status_code == 206 and download.content == path.read_bytes()[:32]
            candidate = before["candidates"][0]
            assert (candidate["start_us"], candidate["end_us"]) == (start * 1_000_000, 36_000_000)
            assert candidate["context_after"]["source"]["start_us"] == 38_000_000
            assert candidate["context_after"]["text"] == NEXT_TOPIC
            in_cut = " ".join(unit["text"] for unit in candidate["units"])
            assert in_cut == (f"{QUESTION} {ANSWER}" if start == 2 else ANSWER)
            if start == 6:
                assert candidate["context_before"]["text"] == QUESTION
            speech = repo.get_speech_analysis(before["selection_source"]["analysis_id"])
            cut_ids = [wid for unit in candidate["units"] for wid in unit["occurrence_ids"]]
            assert cut_ids == [w.id for w in speech.transcript.words
                               if start * 1_000_000 <= w.source.start_us < 36_000_000]
            if audio_mode == "captured-v1":
                assert "audio" not in before["selection_source"] and "audio_evidence" not in candidate
                assert "energy_score" in candidate
            else:
                source_audio = before["selection_source"]["audio"]
                assert source_audio["version"] == AUDIO_EVIDENCE_VERSION
                audio = candidate["audio_evidence"]
                assert audio["speech_pace"] == {"timing": "word_onsets", "covered_us": (36 - start) * 1_000_000,
                    "word_count": len(cut_ids), "words_per_second": len(cut_ids) / (36 - start)}
                if audio_mode == "measured":
                    assert source_audio["state"] == "available"
                    assert audio["mix"]["state"] == "measured" and audio["mix"]["covered_us"] == (36 - start) * 1_000_000
                    assert audio["relative_db"] < -20
                    assert audio["surroundings"]["rms"] > 10 * audio["mix"]["rms"]
                else:
                    assert source_audio["state"] == "unavailable" and source_audio["reason"] == "process_failed"
                    assert audio["mix"] == {"state": "unavailable", "covered_us": 0, "rms": None}
            evidence.append({"job_id": job_id, "project_id": result["project_id"], "revision": result["revision"],
                **before, "output_asset_id": published.id, "output_sha256": published.sha256,
                "download_url": clip["download_url"], "validated_duration_seconds": validated.duration})
    assert len(provider.calls) == 1 and len(offered) == 2 and offered[0] == offered[1]
    assert evidence[0]["selection_input_hash"] == evidence[1]["selection_input_hash"]
    assert sha256_file(original) == sha256_file(AssetService(repo).resolve(source.id)[1]) == source.sha256
    (tmp_path / "dialogue-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
