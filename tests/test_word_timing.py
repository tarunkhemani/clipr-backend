"""Word repair, seams between chunks, line breaks and second readings. Offline."""
import json
import wave

import numpy as np
import pytest

from app.domain.dialogue import LEGACY_BOUNDARY_VERSION, planned_boundaries
from app.domain.speech import SpeechAnalysis, SpeechCoverage, text_key
from app.domain.base import utc_now
from app.domain.timeline import CaptionStyle, Interval, Transcript, Word
from app.media.captions import fit_clip_phrases, track_from_entries
from app.media.ass_captions import render_ass
from app.media.errors import MediaError
from app.media.speech_chunks import coverage_for, merge_chunks
from app.media.speech_retry import Stretch, fill_stretches, plan_retries
from app.providers.speech import ProviderResponse, SpeechLimits
from app.providers.speech_normalization import ProviderWord, normalize_response
from app.providers.word_timing import SHORTEST_WORD_US, repair_words
from app.storage.speech_service import SpeechService
from test_speech import environment, repo, imported  # shared isolated DB/settings fixtures

S = 1_000_000


def spoken(text, start=0.0, length=0.3):
    """Words one after another."""
    return [ProviderWord(word=w, start=round(start + i * length, 3), end=round(start + (i + 1) * length, 3))
            for i, w in enumerate(text.split())]


FILLER = "so this is the part where everyone in the room starts to laugh at once"


def repair(words, text=None, seconds=60):
    track = repair_words(words, text if text is not None else " ".join(w.word for w in words), seconds * S)
    if track:
        assert all(w.end_us - w.start_us >= SHORTEST_WORD_US for w in track.words)
        assert all(b.start_us >= a.end_us for a, b in zip(track.words, track.words[1:]))
        assert track.words[0].start_us >= 0 and track.words[-1].end_us <= seconds * S
    return track


def texts(track):
    return " ".join(w.text for w in track.words)


def test_good_times_are_untouched():
    words = spoken(FILLER)
    track = repair(words)
    assert (track.adjusted, track.estimated, track.omitted) == (0, 0, 0)
    assert [(w.start_us, w.end_us) for w in track.words] == [(round(w.start * S), round(w.end * S)) for w in words]


def test_endings_lost_from_the_text_come_from_the_word_track():
    words = spoken("I'm gonna say it's what y'all wanted, " + FILLER)
    track = repair(words, "I gonna say it what y wanted " + FILLER)
    assert texts(track).startswith("I'm gonna say it's what y'all wanted,") and not track.estimated


def test_early_onset_of_a_phrase_moves_and_keeps_its_end():
    words = spoken(FILLER) + spoken("I was just curious.", 4.5)
    words[15] = words[15].model_copy(update={"start": 3.9})
    track = repair(words)
    assert track.adjusted == 1 and not track.estimated
    assert (track.words[15].start_us, track.words[15].end_us) == (4_500_000, 4_800_000)


def test_overlapping_phrases_keep_every_word():
    # Measured on a saved reply: the last word of one phrase ends after two words of the next.
    words = spoken(FILLER, 0) + [ProviderWord(word=w, start=a, end=b) for w, a, b in [
        ("the", 4.8, 4.9), ("ball", 4.9, 5.06), ("once", 5.06, 5.26), ("again.", 5.26, 5.62), ("It", 5.1, 5.3),
        ("doesn't", 5.3, 5.34), ("make", 5.34, 5.56), ("any", 5.56, 5.64), ("difference,", 5.64, 5.92)]]
    track = repair(words)
    assert texts(track).endswith("the ball once again. It doesn't make any difference,") and track.omitted == 0


def test_passage_missing_from_the_text_is_kept():
    words = spoken(FILLER) + spoken("nobody saw that coming", 5) + spoken(FILLER, 7)
    assert texts(repair(words, f"{FILLER} {FILLER}")).count("nobody saw that coming") == 1


def test_second_reading_of_the_same_seconds_is_left_out():
    words = spoken(FILLER) + spoken("that is not my dog", 5) + spoken("dat is nut me dawg", 5.02) + spoken(FILLER, 8)
    track = repair(words, f"{FILLER} that is not my dog {FILLER}")
    assert "that is not my dog" in texts(track) and "dawg" not in texts(track) and track.omitted == 5


def test_overlong_words_lose_the_silence_beside_them():
    words = spoken(FILLER + ".") + [ProviderWord(word="All", start=6, end=20), ProviderWord(word="right", start=20, end=20.3),
                                    ProviderWord(word="then.", start=20.3, end=34.0)] + spoken(FILLER, 35)
    track = {w.text: w for w in repair(words).words}
    assert (track["All"].start_us, track["All"].end_us) == (18_500_000, 20 * S)
    assert (track["then."].start_us, track["then."].end_us) == (20_300_000, 21_800_000)
    assert not track["All"].measured


def test_phrase_entries_are_divided_inside_their_own_time():
    words = spoken(FILLER) + [ProviderWord(word="paid $42.", start=5, end=6)]
    track = repair(words)
    assert [(w.text, w.measured) for w in track.words[-2:]] == [("paid", False), ("$42.", False)]
    assert track.words[-2].start_us == 5 * S and track.words[-1].end_us == 6 * S


def test_untrustworthy_tracks_are_refused():
    words = spoken(FILLER)
    assert repair(words, "completely different words " * 6) is None
    assert repair([w.model_copy(update={"start": 1.0, "end": 1.1}) for w in words]) is None
    assert repair([], FILLER) is None
    assert repair([ProviderWord(word="tail", start=59.999, end=62)]) is None


def test_repaired_reply_needs_no_phrase_track():
    words = spoken("I'm " + FILLER)
    payload = {"text": "I " + FILLER, "language": "English", "words": [w.model_dump() for w in words],
               "segments": [{"text": "I " + FILLER, "start": 4.0, "end": 3.0}]}
    gaps = []
    transcript, warnings = normalize_response(json.dumps(payload).encode(), analysis_id="1" * 32, source_asset_id="2" * 32,
        raw_asset_id="3" * 32, duration_us=10 * S, source_start_us=100 * S, timing_conflicts=gaps)
    assert transcript.timing_granularity == "word" and transcript.text == "I'm " + FILLER and not gaps
    assert transcript.words[0].source.start_us == 100 * S and any("repaired" in w for w in warnings)


def analysis(number, start, end, words=(), phrases=()):
    transcript = Transcript(id=f"{number + 50:032x}", asset_id="2" * 32, raw_asr_asset_id=f"{number + 90:032x}",
        timing_granularity="segment" if phrases else "word", text=" ".join(w[2] for w in words or phrases),
        words=[Word(id=f"{number * 1000 + i:032x}", text=t, source=Interval(start_us=round(a * S), end_us=round(b * S)))
               for i, (a, b, t) in enumerate(words)],
        segments=[Interval(start_us=round(a * S), end_us=round(b * S)) for a, b, _ in phrases],
        segment_texts=[t for _, _, t in phrases])
    return SpeechAnalysis(id=f"{number:032x}", source_asset_id="2" * 32, source_interval=Interval(start_us=start * S, end_us=end * S),
        provider="offline", model="m", adapter_version="v1", input_hash="0" * 64, request={}, outcome="speech",
        raw_response_asset_id=f"{number + 90:032x}", transcript=transcript, created_at=utc_now())


def timed(text, start, length=0.3):
    return [(start + i * length, start + (i + 1) * length, w) for i, w in enumerate(text.split())]


def merge(*chunks):
    return merge_chunks(chunks, analysis_id="1" * 32, source_asset_id="2" * 32)


def test_seam_with_different_readings_is_read_once_without_a_gap():
    left = analysis(1, 0, 100, timed("welcome back", 80) + timed("this is the famous Singh brothers show to", 96))
    right = analysis(2, 95, 200, timed("is the famous sing brother show tonight everyone", 96.32))
    transcript, conflicts, _ = merge(left, right)
    assert not conflicts and not coverage_for(Interval(start_us=0, end_us=200 * S), [left, right], conflicts).gaps
    keys = [text_key(w.text) for w in transcript.words]
    assert keys[:5] == ["welcome", "back", "this", "is", "the"] and keys[-2:] == ["tonight", "everyone"]
    assert all(keys.count(k) == 1 for k in ("famous", "show")) and len(keys) == 11
    assert all(b.source.start_us >= a.source.end_us for a, b in zip(transcript.words, transcript.words[1:]))


def test_seam_without_shared_words_stays_a_marked_gap():
    left = analysis(1, 0, 100, timed("one two three", 96))
    right = analysis(2, 95, 200, timed("red green blue", 96.1))
    assert merge(left, right)[1]


def test_words_that_only_touch_at_a_seam_are_not_a_gap():
    left = analysis(1, 0, 100, timed("one two", 96))
    right = analysis(2, 95, 200, timed("red green", 96.5))
    transcript, conflicts, _ = merge(left, right)
    assert not conflicts and transcript.text == "one two red green"
    assert transcript.words[1].source.end_us == transcript.words[2].source.start_us == 96_500_000


@pytest.mark.parametrize("many", [True, False])
def test_small_phrase_only_chunk_does_not_cost_the_rest_its_word_times(many):
    left = analysis(1, 0, 100, timed(FILLER, 10) if many else timed("hello", 10))
    right = analysis(2, 95, 200, phrases=[(120, 121, "Dr. Singh")])
    transcript, conflicts, warnings = merge(left, right)
    assert not conflicts and transcript.timing_granularity == ("word" if many else "segment")
    if many:
        last = transcript.words[-2:]
        assert [w.text for w in last] == ["Dr.", "Singh"] and last[0].source.start_us == 120 * S and last[1].source.end_us == 121 * S
        assert any("estimated" in w for w in warnings)


def test_long_unpunctuated_speech_gets_lines_only_in_new_jobs():
    words = []
    for index in range(100):
        start = index * 0.4 + (index // 12) * 0.3  # A short breath every twelve words.
        words.append((start, start + 0.4, "word"))
    record = analysis(1, 0, 100, words)
    new = planned_boundaries(record, {"clip_phrase_review": "x", "dialogue_boundaries": "dialogue-boundaries-v2"})
    old = planned_boundaries(record, {"clip_phrase_review": "x", "dialogue_boundaries": LEGACY_BOUNDARY_VERSION})
    assert len(old.units) == 1
    assert [len(u.occurrence_ids) for u in new.units] == [12] * 8 + [4]
    assert new.units[1].boundary_before == ["line_length"] and all(u.start_clear and u.end_clear for u in new.units)


def test_wide_timed_words_shrink_to_fit_and_keep_their_times():
    entries = [{"id": f"{i:032x}", "text": w, "start_us": i * 500_000, "end_us": (i + 1) * 500_000, "timing_granularity": "word"}
               for i, w in enumerate(["Internationalization", "responsibilities", "misunderstandings", "uncharacteristically"])]
    track = track_from_entries(entries, 2 * S, style=CaptionStyle())
    with pytest.raises(MediaError, match="more lines"):
        render_ass(track, 1080, 1920)
    fitted = fit_clip_phrases(track)
    assert render_ass(fitted, 1080, 1920) and fitted.groups == track.groups


def test_a_cut_through_a_word_leaves_nothing_too_short_to_draw():
    entries = [{"id": "1" * 32, "text": "gone", "start_us": 0, "end_us": 1_005_000, "timing_granularity": "word"},
               {"id": "2" * 32, "text": "kept", "start_us": 1_200_000, "end_us": 1_600_000, "timing_granularity": "word"}]
    track = track_from_entries(entries, S, source_start_us=S)
    assert [w.text for g in track.groups for w in g.words] == ["kept"] and render_ass(track, 1080, 1920)


def test_retries_are_few_short_and_prefer_disputed_seams():
    source = Interval(start_us=0, end_us=6000 * S)
    stretches = [Stretch(Interval(start_us=at * S, end_us=(at + 6) * S), 4 * S, at == 4900) for at in range(100, 5400, 300)]
    stretches.append(Stretch(Interval(start_us=5520 * S, end_us=5530 * S), 9 * S))
    stretches[0:1] = [stretches[0], Stretch(Interval(start_us=112 * S, end_us=118 * S), 4 * S)]
    windows = plan_retries(sorted(stretches, key=lambda s: s.interval.start_us), source, 6)
    assert len(windows) == 6
    assert len(windows[0].stretches) == 2 and windows[0].interval == Interval(start_us=95 * S, end_us=123 * S)
    assert any(s.disputed for w in windows for s in w.stretches) and any(s.audible_us == 9 * S for w in windows for s in w.stretches)
    assert plan_retries(stretches, source, 0) == []


@pytest.mark.parametrize("reading,accepted", [("this is the award", True), ("Thank you.", False), ("right right right right", False)])
def test_only_real_speech_fills_a_silent_stretch(reading, accepted):
    first = analysis(1, 0, 100, timed("before", 10) + timed("after", 30)).transcript
    retry = analysis(2, 5, 40, timed("before", 10) + timed(reading, 15) + timed("after", 30)).transcript
    result, filled = fill_stretches(first, retry, [Stretch(Interval(start_us=round(10.3 * S), end_us=30 * S), 5 * S)], analysis_id="1" * 32)
    assert bool(filled) == accepted
    assert result.text == (f"before {reading} after" if accepted else "before after")


@pytest.fixture(scope="module")
def loud_source(tmp_path_factory):
    path = tmp_path_factory.mktemp("retry-audio") / "source.wav"
    clock = np.arange(40 * 16000) / 16000
    samples = (np.sin(clock * 2 * np.pi * 220) * 8000).astype(np.int16)
    samples[25 * 16000:] = 0  # Fifteen silent seconds are never worth a request.
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(samples.tobytes())
    return path


class MissingProvider:
    """Misses 8-20 s on the first reading. A request that starts nearer to it hears those words."""
    provider, model, version, limits = "offline", "missing-fixture", "v1", SpeechLimits(retry_pause_seconds=0)

    def __init__(self, busy=False):
        self.busy, self.calls = busy, []

    def transcribe(self, audio):
        start = audio.source_start_us / S
        self.calls.append((start, start + audio.duration_us / S))
        if start and self.busy:
            raise MediaError("provider_rate_limited", "Busy.", stage="transcription", retryable=True)
        words = timed(FILLER + " again and we go on now ok", 1) + timed(FILLER, 20) + (timed("nobody saw that coming", 12) if start else [])
        words = [{"word": w, "start": a - start, "end": b - start} for a, b, w in sorted(words)
                 if a >= start and b <= start + audio.duration_us / S]
        return ProviderResponse(json.dumps({"text": " ".join(w["word"] for w in words), "language": "english", "words": words}).encode())


def test_missing_speech_is_asked_for_once_more_and_saved(repo, loud_source):
    source, provider = imported(repo, loud_source), MissingProvider()
    result = SpeechService(repo, provider).create(source.id)
    assert provider.calls[0] == (0, 40) and len(provider.calls) == 2
    assert provider.calls[1][0] > 0 and provider.calls[1][1] < 30
    assert result.outcome == "speech" and "ok nobody saw that coming so" in result.transcript.text
    assert len(result.chunk_analysis_ids) == 2 and not result.coverage.gaps
    assert any("recovered" in w for w in result.warnings)
    again = MissingProvider()
    assert SpeechService(repo, again).create(source.id).id == result.id and not again.calls


def test_busy_provider_keeps_the_first_reading(repo, loud_source):
    source, provider = imported(repo, loud_source), MissingProvider(busy=True)
    result = SpeechService(repo, provider).create(source.id)
    assert result.outcome == "speech" and result.error is None and "nobody" not in result.transcript.text
    assert not result.chunk_analysis_ids


def test_retries_leave_the_request_budget_to_clip_review(repo, loud_source, monkeypatch):
    from types import SimpleNamespace
    from app.storage import speech_service

    left = SimpleNamespace(service=SimpleNamespace(remaining_provider_requests=lambda _: 59), record=SimpleNamespace(id="job"))
    monkeypatch.setattr(speech_service, "current_execution", lambda: left)
    source, provider = imported(repo, loud_source), MissingProvider()
    assert SpeechService(repo, provider).create(source.id).outcome == "speech"
    assert len(provider.calls) == 1
