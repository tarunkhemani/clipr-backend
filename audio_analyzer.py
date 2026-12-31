from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import math
import re
import struct
import wave

import numpy as np

from app.core.observability import log_event
from app.domain.speech import SpeechCoverage, text_key
from app.domain.timeline import Interval, Transcript
from app.media.assets import AssetStore
from app.media.errors import MediaError, public_error
from app.media.import_limits import ImportLimits
from app.media.probe import binary as media_binary, probe_media
from app.media.process import run_process
from app.media.render import render_media
from app.media.speech_audio import measured_audio_origin
from app.storage.resource_service import check_execution


AUDIO_EVIDENCE_VERSION = "dialogue-audio-v1"
SECOND_US = 1_000_000
SURROUNDING_US = 10 * SECOND_US
PCM_RATE = 16_000


@dataclass(frozen=True)
class EnergyWindow:
    start_us: int
    end_us: int
    mean_square: float  # Relative to full-scale PCM.


@dataclass(frozen=True)
class SourceEnergy:
    windows: tuple[EnergyWindow, ...] = ()
    unavailable_reason: str | None = None

    def summary(self) -> dict:
        if not self.windows:
            return {"state": "unavailable", "reason": self.unavailable_reason}
        return {"state": "available", "start_us": self.windows[0].start_us, "end_us": self.windows[-1].end_us}


def read_energy_windows(wav_path, start_us: int, end_us: int, *, skip_us: int = 0) -> tuple[EnergyWindow, ...]:
    """Read one-second audio windows and retain the fractional last window."""
    windows = []
    with wave.open(str(wav_path), "rb") as wav:
        rate = wav.getframerate()
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or rate != PCM_RATE:
            raise wave.Error("Expected mono 16 kHz signed 16-bit PCM")
        skipped = min(wav.getnframes(), round(skip_us * rate / SECOND_US))
        wav.setpos(skipped)
        remaining = wav.getnframes() - skipped
        while remaining:
            if len(windows) % 30 == 0:
                check_execution()
            count = min(remaining, rate)
            samples = np.frombuffer(wav.readframes(count), dtype="<i2").astype(np.float64)
            if samples.size != count:
                raise wave.Error("Audio samples ended before the declared WAV duration")
            window_start = start_us + len(windows) * SECOND_US
            window_end = min(end_us, window_start + round(count * SECOND_US / rate))
            if window_end <= window_start:
                break
            mean_square = float(np.sum(samples * samples)) / (count * 32768**2)
            windows.append(EnergyWindow(window_start, window_end, mean_square))
            remaining -= count
    return tuple(windows)


def measure_source_energy(path, store: AssetStore) -> SourceEnergy:
    """Measure the first audio stream on the same source clock as transcription."""
    limits = ImportLimits.configured()
    try:
        source = probe_media(path, required=("audio",))
        limits.check_duration(source.duration_us)
        origin = measured_audio_origin(path, source)
        stream = source.audio
        start_us = max(0, (stream.start_us if stream.start_us is not None else origin) - origin)
        duration_us = source.duration_us - start_us
        if duration_us <= 0:
            return SourceEnergy(unavailable_reason="no_audio_samples")
        with store.attempt() as attempt:
            limits.check_disk(attempt.directory)
            wav_path = attempt.path(".wav")
            # Align discontinuities to the source clock. Decoding ends with
            # the audio stream, even when the video continues.
            filters = (f"asetpts=PTS-({origin + start_us})/1000000/TB,"
                       f"aresample={PCM_RATE}:async=1:first_pts=0,"
                       f"atrim=end={duration_us / SECOND_US:.6f}")
            run_process([media_binary("ffmpeg"), "-v", "error", "-xerror", "-nostdin", "-threads", "2",
                         "-copyts", "-i", str(path), "-map", f"0:{stream.index}", "-vn", "-filter_threads", "2",
                         "-af", filters, "-ac", "1", "-c:a", "pcm_s16le", wav_path], timeout=limits.timeout_seconds)
            windows = read_energy_windows(wav_path, start_us, source.duration_us)
        if windows:
            return SourceEnergy(windows)
        return SourceEnergy(unavailable_reason="no_audio_samples")
    except (wave.Error, EOFError, OSError) as error:
        log_event("audio_energy_failed", cause=type(error).__name__, outcome="failed")
        return SourceEnergy(unavailable_reason="audio_read_failed")
    except MediaError as error:
        if error.code not in {"no_audio", "media_missing", "ffprobe_unavailable", "ffmpeg_unavailable",
                             "invalid_media", "invalid_media_metadata", "missing_time_origin", "binary_unavailable",
                             "process_start_failed", "process_failed", "process_timeout"}:
            raise
        log_event("audio_energy_failed", code=error.code, outcome="failed")
        return SourceEnergy(unavailable_reason=error.code)


def energy_for_intervals(windows: tuple[EnergyWindow, ...], intervals: tuple[tuple[int, int], ...]) -> dict:
    covered_us = 0
    weighted_power = 0.0
    for start_us, end_us in intervals:
        first = bisect_right(windows, start_us, key=lambda w: w.end_us)
        for index in range(first, len(windows)):
            window = windows[index]
            if window.start_us >= end_us:
                break
            overlap_us = min(end_us, window.end_us) - max(start_us, window.start_us)
            covered_us += overlap_us
            weighted_power += window.mean_square * overlap_us
    if not covered_us:
        return {"state": "unavailable", "covered_us": 0, "rms": None}
    rms = math.sqrt(weighted_power / covered_us)
    return {"state": "measured" if rms else "silence", "covered_us": covered_us, "rms": rms}


def speech_pace(transcript: Transcript, coverage: SpeechCoverage, interval: Interval) -> dict:
    covered = [(max(interval.start_us, part.start_us), min(interval.end_us, part.end_us))
               for part in coverage.covered_intervals if part.start_us < interval.end_us and interval.start_us < part.end_us]
    covered_us = sum(end - start for start, end in covered)
    if not covered_us:
        return {"timing": "unavailable", "covered_us": 0, "word_count": None, "words_per_second": None}

    if transcript.timing_granularity == "word" and transcript.words:
        timing = "word_onsets"
        words = transcript.words
        count = 0
        for start, end in covered:
            first = bisect_left(words, start, key=lambda word: word.source.start_us)
            past_last = bisect_left(words, end, key=lambda word: word.source.start_us)
            count += sum(bool(text_key(word.text)) for word in words[first:past_last])
    elif transcript.timing_granularity == "segment" and transcript.segment_texts:
        timing = "segment_estimate"
        count = 0.0
        for segment, text in zip(transcript.segments, transcript.segment_texts):
            if segment.start_us >= interval.end_us:
                break
            overlap_us = sum(max(0, min(end, segment.end_us) - max(start, segment.start_us)) for start, end in covered)
            if overlap_us:
                word_count = sum(bool(text_key(token)) for token in text.split())
                count += word_count * overlap_us / (segment.end_us - segment.start_us)
    else:
        return {"timing": "unavailable", "covered_us": 0, "word_count": None, "words_per_second": None}
    return {"timing": timing, "covered_us": covered_us, "word_count": count,
            "words_per_second": count * SECOND_US / covered_us}


@dataclass(frozen=True)
class DialogueAudioEvidence:
    source: SourceEnergy
    transcript: Transcript
    coverage: SpeechCoverage

    def for_interval(self, interval: Interval) -> dict:
        start, end = interval.start_us, interval.end_us
        mixed = energy_for_intervals(self.source.windows, ((start, end),))
        surrounding = energy_for_intervals(self.source.windows, ((max(0, start - SURROUNDING_US), start),
                                                                  (end, end + SURROUNDING_US)))
        relative_db = 20 * math.log10(mixed["rms"] / surrounding["rms"]) if mixed["rms"] and surrounding["rms"] else None
        return {"mix": mixed, "surroundings": surrounding, "relative_db": relative_db,
                "speech_pace": speech_pace(self.transcript, self.coverage, interval)}


# The following audio measurements support selector versions captured before P07.2.
def extract_audio_wav(video_path: str, output_path: str) -> str:
    """Extract audio as 16kHz mono WAV for analysis."""
    command = [
        media_binary('ffmpeg'), "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        "-y", output_path
    ]
    probe_media(video_path, required=("audio",))
    render_media(command[1:-2], output_path, inputs=(video_path,), required=("audio",), timeout=120)
    return output_path


def compute_energy_timeline(wav_path: str) -> list:
    """
    Computes RMS energy for every second of audio.
    Returns list of { second, energy, normalized }
    """
    try:
        with wave.open(wav_path, "rb") as wav:
            framerate  = wav.getframerate()
            n_frames   = wav.getnframes()
            total_secs = int(n_frames / framerate)

            energy_per_second = []

            for second in range(total_secs):
                wav.setpos(second * framerate)
                frames = wav.readframes(framerate)

                if len(frames) < 2:
                    energy_per_second.append({"second": second, "energy": 0})
                    continue

                # Parse 16-bit signed samples
                sample_count = len(frames) // 2
                samples = struct.unpack(f"{sample_count}h", frames[:sample_count * 2])

                # RMS energy
                rms = math.sqrt(sum(s * s for s in samples) / len(samples))
                energy_per_second.append({"second": second, "energy": rms})

        # Normalize 0-1
        max_e = max((e["energy"] for e in energy_per_second), default=1)
        max_e = max(max_e, 1)
        for e in energy_per_second:
            e["normalized"] = round(e["energy"] / max_e, 3)

        return energy_per_second

    except Exception as ex:
        log_event("audio_energy_failed", cause=type(ex).__name__, outcome="failed")
        return []


def score_window_energy(energy_timeline: list, start: int, end: int) -> float:
    """Average normalized energy for a time window."""
    window = [e["normalized"] for e in energy_timeline if start <= e["second"] < end]
    return round(sum(window) / len(window), 3) if window else 0.0


def compute_speech_rate_windows(segments: list, window_size: int = 10) -> list:
    """
    Computes words-per-second in sliding windows.
    High WPS = excited, fast-talking = potentially viral.
    """
    if not segments:
        return []

    total_duration = segments[-1]["end"]
    windows = []

    step = window_size // 2
    for start in range(0, int(total_duration) - window_size + 1, step):
        end = start + window_size
        word_count = 0
        for seg in segments:
            if seg["start"] >= start and seg["end"] <= end:
                word_count += len(seg["text"].split())
        windows.append({
            "start":      start,
            "end":        end,
            "wps":        round(word_count / window_size, 2),
            "word_count": word_count,
        })

    # Normalize WPS
    max_wps = max((w["wps"] for w in windows), default=1)
    max_wps = max(max_wps, 0.1)
    for w in windows:
        w["normalized_wps"] = round(w["wps"] / max_wps, 3)

    return windows


def score_window_speech_rate(speech_windows: list, start: int, end: int) -> float:
    """Average normalized speech rate for a time window."""
    matching = [w["normalized_wps"] for w in speech_windows
                if w["start"] >= start and w["end"] <= end]
    return round(sum(matching) / len(matching), 3) if matching else 0.0


# ─────────────────────────────────────────────
# KEYWORD SCORING
# ─────────────────────────────────────────────

# Weighted viral trigger words/patterns
VIRAL_KEYWORDS = {
    # Very high weight — these almost always signal viral moments
    "nobody talks about":   10,
    "the truth is":         10,
    "they don't want you":  10,
    "secret":               8,
    "i was wrong":          9,
    "biggest mistake":      9,
    "changed my life":      8,
    "can't believe":        8,
    "blew my mind":         8,
    "what nobody tells":    9,
    "honest truth":         8,

    # High weight
    "actually":             4,
    "honestly":             5,
    "the problem is":       5,
    "here's the thing":     5,
    "let me tell you":      4,
    "real reason":          6,
    "dark side":            6,
    "shocking":             6,
    "unbelievable":         6,
    "insane":               5,
    "you need to know":     6,
    "most people don't":    7,
    "stop doing":           5,
    "don't make this":      5,

    # Medium weight — stats and numbers signal credibility
    "percent":              3,
    "million":              3,
    "billion":              4,
    "study shows":          4,
    "research":             3,
    "scientists":           3,
    "proven":               3,

    # Story markers
    "and then":             2,
    "suddenly":             4,
    "i never":              3,
    "that's when":          4,
    "everything changed":   5,
    "turning point":        4,

    # Question hooks
    "did you know":         5,
    "what if i told you":   6,
    "have you ever":        4,
    "why does":             3,
    "how is it possible":   4,
}


NUMBER = re.compile(r'\b\d+(?:\.\d+)?(?:%|x|times|million|billion|thousand)?\b')
DIGIT = re.compile(r'\d')


def score_window_keywords(segments: list, start: float, end: float) -> tuple[float, list]:
    """
    Scores a time window based on viral keyword presence.
    Returns (score, matched_keywords)
    """
    # Collect all text in this window
    window_text = " ".join(
        seg["text"].lower() for seg in segments
        if seg["start"] >= start and seg["end"] <= end
    )

    total_score   = 0
    matched       = []

    for keyword, weight in VIRAL_KEYWORDS.items():
        if keyword in window_text:
            total_score += weight
            matched.append(keyword)

    # Bonus: detect numbers/statistics
    number_matches = NUMBER.findall(window_text) if DIGIT.search(window_text) else []
    if number_matches:
        total_score += min(len(number_matches) * 2, 8)

    # Normalize to 0-10
    normalized = min(total_score / 2, 10)
    return round(normalized, 2), matched


def detect_pauses(segments: list) -> list:
    """
    Detects significant pauses (>0.8s) between segments.
    A pause before a statement signals importance.
    Returns list of { pause_after_second, duration }
    """
    pauses = []
    for i in range(1, len(segments)):
        gap = segments[i]["start"] - segments[i - 1]["end"]
        if gap >= 0.8:
            pauses.append({
                "at_second":  segments[i]["start"],
                "duration":   round(gap, 2),
                "next_text":  segments[i]["text"][:80],
            })
    return pauses


def pause_score_for_window(pauses: list, start: float, end: float) -> float:
    """Bonus score for pauses within a window (signals important statements)."""
    window_pauses = [p for p in pauses if start <= p["at_second"] <= end]
    if not window_pauses:
        return 0.0
    # Longer pauses = higher score, max 3 bonus points
    return min(sum(min(p["duration"], 2) for p in window_pauses), 3.0)


def analyze_audio(video_path: str, segments: list) -> dict:
    """
    Full audio analysis pipeline.
    Returns energy timeline, speech rate windows, and pauses.
    """
    try:
        with AssetStore().attempt() as attempt:
            audio_path = attempt.path(".wav")
            extract_audio_wav(video_path, audio_path)
            energy_timeline = compute_energy_timeline(audio_path)
        speech_windows   = compute_speech_rate_windows(segments, window_size=10)
        pauses           = detect_pauses(segments)

        log_event("audio_features_completed", sample_count=len(energy_timeline), pause_count=len(pauses))

        return {
            "energy_timeline": energy_timeline,
            "speech_windows":  speech_windows,
            "pauses":          pauses,
            "available":       True,
        }

    except Exception as e:
        return {"energy_timeline": [], "speech_windows": [], "pauses": [], "available": False, "error": public_error(e, "audio_analysis")}
