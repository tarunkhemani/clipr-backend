"""Find speech the first pass missed, and fit a second reading of just those seconds into the transcript.

Two kinds of stretch are worth asking about again: a seam whose two readings could not be lined up,
and several seconds with sound as loud as the surrounding speech but not one word.
"""
from bisect import bisect_left
from dataclasses import dataclass, field
from uuid import UUID, uuid5

from app.domain.speech import text_key
from app.domain.timeline import Interval, Transcript
from app.providers.word_timing import SHORTEST_WORD_US

RETRY_VERSION = "speech-retry-v1"
# Later stages of a job share its request budget and need it more.
MIN_REQUESTS_LEFT = 40
# Whisper often misses the same words again in a long window and hears them in a short one.
MAX_WINDOW_US = 40_000_000
CONTEXT_US = 5_000_000
MIN_HOLE_US = 4_000_000
MIN_AUDIBLE_US = 2_000_000
QUIETER_THAN_SPEECH = 10 ** -0.8  # 8 dB below the median second of speech.
MIN_NEW_WORDS = 3  # Noise tends to come back as "Thank you." or one word over and over.


@dataclass(frozen=True)
class Stretch:
    interval: Interval
    audible_us: int
    disputed: bool = False


@dataclass
class RetryWindow:
    interval: Interval
    stretches: list[Stretch] = field(default_factory=list)


def _spoken_level(words, windows):
    """The median power of the seconds that are mostly speech."""
    levels, first = [], 0
    for window in windows:
        while first < len(words) and words[first].source.end_us <= window.start_us:
            first += 1
        spoken, index = 0, first
        while index < len(words) and words[index].source.start_us < window.end_us:
            source = words[index].source
            spoken += min(source.end_us, window.end_us) - max(source.start_us, window.start_us)
            index += 1
        if spoken * 10 >= 7 * (window.end_us - window.start_us):
            levels.append(window.mean_square)
    return sorted(levels)[len(levels) // 2] if levels else None


def missing_stretches(transcript, conflicts, interval, windows=()):
    """`windows` holds the measured loudness of the source, second by second."""
    if transcript is None or transcript.timing_granularity != "word":
        return []
    output = []
    for part in conflicts:
        if output and part.start_us - output[-1].interval.end_us <= MIN_AUDIBLE_US:
            part = Interval(start_us=output.pop().interval.start_us, end_us=part.end_us)
        output.append(Stretch(part, part.end_us - part.start_us, True))
    level = _spoken_level(transcript.words, windows)
    if level:
        cursor = interval.start_us
        for start, end in [*((w.source.start_us, w.source.end_us) for w in transcript.words), (interval.end_us, interval.end_us)]:
            if start - cursor >= MIN_HOLE_US and not any(s.disputed and s.interval.start_us < start and cursor < s.interval.end_us
                                                         for s in output):
                index, audible = bisect_left(windows, cursor, key=lambda w: w.start_us), 0
                while index < len(windows) and windows[index].end_us <= start:
                    if windows[index].mean_square >= level * QUIETER_THAN_SPEECH:
                        audible += windows[index].end_us - windows[index].start_us
                    index += 1
                if audible >= MIN_AUDIBLE_US:
                    output.append(Stretch(Interval(start_us=cursor, end_us=start), audible))
            cursor = max(cursor, end)
    return sorted(output, key=lambda s: s.interval.start_us)


def plan_retries(stretches, interval, limit):
    """Group stretches into a few short requests, and keep the ones with the most to recover."""
    windows = []
    for stretch in stretches:
        start = max(interval.start_us, stretch.interval.start_us - CONTEXT_US)
        end = min(interval.end_us, stretch.interval.end_us + CONTEXT_US)
        if end - start > MAX_WINDOW_US:
            continue
        if windows and end - windows[-1].interval.start_us <= MAX_WINDOW_US:
            previous = windows[-1]
            previous.interval = Interval(start_us=previous.interval.start_us, end_us=max(end, previous.interval.end_us))
            previous.stretches.append(stretch)
        else:
            windows.append(RetryWindow(Interval(start_us=start, end_us=end), [stretch]))
    windows.sort(key=lambda w: (not any(s.disputed for s in w.stretches), -sum(s.audible_us for s in w.stretches)))
    return sorted(windows[:max(0, limit)], key=lambda w: w.interval.start_us)


def _middle(word):
    return (word.source.start_us + word.source.end_us) // 2


def fill_stretches(transcript, retry, stretches, *, analysis_id):
    """Return the transcript with the retry's words in place, and the stretches they filled."""
    if retry is None or retry.timing_granularity != "word":
        return transcript, []
    words, filled = list(transcript.words), []
    for stretch in stretches:
        start, end = stretch.interval.start_us, stretch.interval.end_us
        fresh = [word for word in retry.words if start <= _middle(word) < end]
        if not fresh or not stretch.disputed and len({text_key(word.text) for word in fresh}) < MIN_NEW_WORDS:
            continue
        before = [word for word in words if _middle(word) < start]
        after = [word for word in words if _middle(word) >= end]
        # The same word can fall on either side of an edge in the two readings.
        while fresh and before and text_key(fresh[0].text) == text_key(before[-1].text) and fresh[0].source.start_us < before[-1].source.end_us:
            fresh.pop(0)
        while fresh and after and text_key(fresh[-1].text) == text_key(after[0].text) and fresh[-1].source.end_us > after[0].source.start_us:
            fresh.pop()
        placed = []
        ceiling = after[0].source.start_us if after else None
        for word in fresh:
            floor = placed[-1].source.end_us if placed else before[-1].source.end_us if before else 0
            left, right = max(floor, word.source.start_us), word.source.end_us if ceiling is None else min(ceiling, word.source.end_us)
            if right - left >= SHORTEST_WORD_US:
                placed.append(word.model_copy(update={"source": Interval(start_us=left, end_us=right)}))
        if placed:
            words = [*before, *placed, *after]
            filled.append(stretch)
    if not filled:
        return transcript, []
    return Transcript(id=uuid5(UUID(analysis_id), "transcript").hex, asset_id=transcript.asset_id, language=transcript.language,
                      timing_granularity="word", text=" ".join(word.text for word in words), words=words), filled
