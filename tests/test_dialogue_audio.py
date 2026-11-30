"""Source-time arithmetic and decoded audio evidence for dialogue selection."""
import math
import struct
import wave

import pytest

from app.domain.base import new_id
from app.domain.speech import CoverageGap, SpeechCoverage
from app.domain.timeline import Interval, Transcript, Word
from app.media.assets import AssetStore
from app.media.probe import binary
from app.media.process import run_process
from audio_analyzer import (
    DialogueAudioEvidence, EnergyWindow, SourceEnergy, measure_source_energy, read_energy_windows, speech_pace,
)


def span(start_us, end_us):
    return Interval(start_us=start_us, end_us=end_us)


def test_adjacent_cuts_count_each_timed_onset_once_even_when_words_overlap_edges():
    starts = [999_999, 1_000_000, 1_999_999, 2_000_000, 2_500_000]
    words = [Word(id=new_id(), text="again", source=span(start, start + 300_000)) for start in starts]
    words.insert(2, Word(id=new_id(), text="—", source=span(1_250_000, 1_300_000)))
    transcript = Transcript(id=new_id(), asset_id=new_id(), timing_granularity="word", words=words,
                            text="again again again again again")
    coverage = SpeechCoverage(covered_intervals=[span(0, 3_000_000)])
    first = speech_pace(transcript, coverage, span(1_000_000, 2_000_000))
    second = speech_pace(transcript, coverage, span(2_000_000, 2_500_000))
    both = speech_pace(transcript, coverage, span(1_000_000, 2_500_000))
    assert first == {"timing": "word_onsets", "covered_us": 1_000_000, "word_count": 2, "words_per_second": 2}
    assert second["word_count"] == 1 and second["words_per_second"] == 2
    assert both["word_count"] == first["word_count"] + second["word_count"]
    assert both["words_per_second"] == 2


def test_coarse_pace_estimates_both_edges_and_excludes_missing_coverage():
    segments = [span(0, 2_000_000), span(2_000_000, 3_000_000), span(3_000_000, 5_000_000)]
    texts = ["one two three", "unknown", "four five … six seven eight"]
    transcript = Transcript(id=new_id(), asset_id=new_id(), timing_granularity="segment", segments=segments,
                            segment_texts=texts, text=" ".join(texts))
    coverage = SpeechCoverage(covered_intervals=[segments[0], segments[2]],
                              gaps=[CoverageGap(interval=segments[1], reason="untranscribed")])
    result = speech_pace(transcript, coverage, span(1_500_000, 4_000_000))
    assert result["timing"] == "segment_estimate"
    assert result["covered_us"] == 1_500_000
    assert result["word_count"] == 3 * .25 + 5 * .5
    assert result["words_per_second"] == pytest.approx(3.25 / 1.5)
    unknown = speech_pace(transcript, coverage, segments[1])
    assert unknown["timing"] == "unavailable" and unknown["word_count"] is None


def test_energy_weights_both_edges_and_the_partial_tail_on_the_source_clock(tmp_path):
    path = tmp_path / "levels.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        for value, count in ((8192, 16_000), (16384, 16_000), (0, 4000)):
            wav.writeframes(struct.pack("<h", value) * count)
    windows = read_energy_windows(path, 1_000_000, 4_000_000)
    assert [(w.start_us, w.end_us) for w in windows] == [
        (1_000_000, 2_000_000), (2_000_000, 3_000_000), (3_000_000, 3_250_000)]

    transcript = Transcript(id=new_id(), asset_id=new_id(), timing_granularity="none", text="")
    evidence = DialogueAudioEvidence(SourceEnergy(windows), transcript, SpeechCoverage())
    result = evidence.for_interval(span(1_750_000, 2_500_000))
    expected_mix = math.sqrt((.25 * .25**2 + .5 * .5**2) / .75)
    expected_surroundings = math.sqrt((.75 * .25**2 + .5 * .5**2 + .25 * 0**2) / 1.5)
    assert result["mix"] == {"state": "measured", "covered_us": 750_000, "rms": pytest.approx(expected_mix)}
    assert result["surroundings"]["rms"] == pytest.approx(expected_surroundings)
    assert result["relative_db"] == pytest.approx(20 * math.log10(expected_mix / expected_surroundings))
    silence = evidence.for_interval(span(3_000_000, 3_500_000))
    assert silence["mix"] == {"state": "silence", "covered_us": 250_000, "rms": 0}
    assert silence["relative_db"] is None
    missing = evidence.for_interval(span(3_250_000, 4_000_000))
    assert missing["mix"] == {"state": "unavailable", "covered_us": 0, "rms": None}


def test_decoded_track_offsets_and_missing_audio_are_explicit(tmp_path):
    store = AssetStore(tmp_path / "store")
    delayed = tmp_path / "delayed.mov"
    missing = tmp_path / "video-only.mov"
    video = ["-f", "lavfi", "-i", "color=c=navy:s=32x32:r=4:d=3"]
    run_process([binary("ffmpeg"), "-v", "error", *video, "-itsoffset", "0.75",
                 "-f", "lavfi", "-i", "sine=r=16000:d=1.25", "-c:v", "libx264", "-c:a", "pcm_s16le", str(delayed)])
    run_process([binary("ffmpeg"), "-v", "error", *video, "-c:v", "libx264", str(missing)])
    result = measure_source_energy(delayed, store)
    assert result.summary() == {"state": "available", "start_us": 750_000, "end_us": 2_000_000}
    assert all(window.mean_square > 0 for window in result.windows)
    assert measure_source_energy(missing, store).summary() == {"state": "unavailable", "reason": "no_audio"}
    assert list((store.root / "tmp").iterdir()) == []


def test_sustained_loud_background_is_compared_locally():
    # A loud background sustains an RMS of 0.4. An unrelated peak lies outside
    # the nearby comparison range. The cut sits 0.5 s inside a sample window.
    windows = tuple(EnergyWindow(i * 1_000_000, (i + 1) * 1_000_000, .16 if i else .81) for i in range(60))
    transcript = Transcript(id=new_id(), asset_id=new_id(), timing_granularity="none", text="")
    evidence = DialogueAudioEvidence(SourceEnergy(windows), transcript, SpeechCoverage())
    result = evidence.for_interval(span(20_500_000, 30_500_000))
    assert result["mix"]["rms"] == pytest.approx(.4)
    assert result["surroundings"]["rms"] == pytest.approx(.4)
    assert result["surroundings"]["covered_us"] == 20_000_000
    assert result["relative_db"] == pytest.approx(0)
