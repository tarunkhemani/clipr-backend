"""Find passages of a Hindi-English recording that were probably heard in the wrong language, and fit in a second reading.

Whisper decides on one language for about 30 seconds at a time. When it takes Hindi for English it does not write
nonsense: it translates, and the caption shows English sentences that nobody said. It is mostly much less sure of itself
there than in real English, so those passages are read again as Hindi and the surer reading stays.

Measured on 55 minutes of a Hindi-English stream: every weak passage was at least 0.37 surer as Hindi (mean log
probability). In ten minutes of an English stream every passage was at least 0.47 less sure as Hindi.
"""
from dataclasses import dataclass
import math
import re

from app.domain.speech import text_key
from app.domain.timeline import Interval
from app.media.speech_retry import Stretch, fill_stretches

LANGUAGE_RETRY_VERSION = "hindi-second-reading-v2"  # v2 also fills gaps, and leaves out an invented "subscribe".
SECOND_LANGUAGE = "hi"
UNSURE = math.exp(-.6)  # Whisper's mean log probability. English videos have 0 to 4% of their speech below it.
SURER = 1.25  # The second reading of a weak passage has to be this much surer.
SURER_WHEN_SAID = 1.05  # Enough for any passage in Latin letters when the owner said that Hindi is spoken.
MIN_WEAK_US = 3_000_000
MIN_ENGLISH_WORDS, MIN_ENGLISH = 5, .3  # Of a passage that sounded sure. A few English words are normal in Hindi talk.
MIN_WORDS_KEPT = .4  # A reading that skips most of the talk is no improvement.
MIN_DIFFERENT = .25  # One word over and over is what Whisper writes when it is lost, and it is very sure of it.
MIN_HINDI = .03  # The share of words that shows that Hindi is spoken in a recording.
SUBSCRIBE = re.compile("s[au]bscri|सब्स्?क्राइब", re.I)
NEAR_US = 5_000_000
DEVANAGARI, LATIN = re.compile("[\u0900-\u097f]"), re.compile("[A-Za-z]")


def in_hindi(text):
    return len(DEVANAGARI.findall(text)) > len(LATIN.findall(text))


def speaks_hindi(transcripts):
    """Whether any part was recognized as Hindi, or enough words are written in its script."""
    transcripts = [t for t in transcripts if t is not None]
    words = [text for t in transcripts for text in t.text.split()]
    return (any(t.language.split("-")[0] == SECOND_LANGUAGE for t in transcripts)
            or bool(words) and sum(map(in_hindi, words)) >= MIN_HINDI * len(words))


@dataclass(frozen=True)
class WeakPassage:
    interval: Interval
    confidence: float
    words: int

    @property
    def wanted(self):
        """How sure another reading has to be. An unsure one is never an improvement worth having."""
        return max(UNSURE, self.confidence * (SURER if self.confidence < UNSURE else SURER_WHEN_SAID))


def _length(word):
    return word.source.end_us - word.source.start_us


def _surety(words):
    words = [word for word in words if word.confidence is not None]
    total = sum(map(_length, words))
    return sum(word.confidence * _length(word) for word in words) / total if total else 0


def weak_passages(words, *, said=False):
    """The passages that the provider was unsure of. It scores what it heard in one go, so a passage ends where the score changes.

    When the owner `said` that Hindi is spoken, sure passages with English count too, because a translation can sound sure.
    """
    groups = []
    for word in words:
        if groups and word.confidence in (None, groups[-1][0].confidence):
            groups[-1].append(word)
        elif word.confidence is not None:
            groups.append([word])
    return [WeakPassage(Interval(start_us=group[0].source.start_us, end_us=max(w.source.end_us for w in group)), group[0].confidence, len(group))
            for group in groups if group[0].confidence < UNSURE
            or said and sum(not in_hindi(word.text) for word in group) >= max(MIN_ENGLISH_WORDS, MIN_ENGLISH * len(group))]


def worth_a_second_reading(passages):
    return sum(p.interval.end_us - p.interval.start_us for p in passages) >= MIN_WEAK_US


def without_inventions(second, first):
    """Drop each "subscribe" that the first reading did not hear nearby. Whisper writes it where a Hindi speaker pauses."""
    if second is None or second.timing_granularity != "word":
        return second
    heard = [word.source.start_us for word in first.words if SUBSCRIBE.search(word.text)]
    words = [word for word in second.words if not SUBSCRIBE.search(word.text) or any(abs(word.source.start_us - at) <= NEAR_US for at in heard)]
    return second if len(words) == len(second.words) else second.model_copy(update={"words": words, "text": " ".join(w.text for w in words)})


def fill_gaps(transcript, second, stretches, *, analysis_id):
    """Put the sure words of the second reading into stretches where the first one has none."""
    sure = [word for word in second.words if word.confidence is None or word.confidence >= UNSURE]
    transcript, filled = fill_stretches(transcript, second.model_copy(update={"words": sure}), stretches, analysis_id=analysis_id)
    return (transcript.model_copy(update={"language": spoken_language(transcript)}) if filled else transcript), filled


def surer_passages(passages, second):
    """The passages that the second reading heard better."""
    if second is None or second.timing_granularity != "word":
        return []
    better = []
    for passage in passages:
        start, end = passage.interval.start_us, passage.interval.end_us
        heard = [w for w in second.words if start <= (w.source.start_us + w.source.end_us) // 2 < end and w.confidence is not None]
        different = {text_key(w.text) for w in heard}
        if (heard and len(heard) >= MIN_WORDS_KEPT * passage.words and len(different) >= MIN_DIFFERENT * len(heard)
                and _surety(heard) >= passage.wanted):
            better.append(passage)
    return better


def spoken_language(transcript):
    words = [in_hindi(word.text) for word in transcript.words if text_key(word.text)]
    share = sum(words) / len(words) if words else 0
    return SECOND_LANGUAGE if share >= .9 else "mul" if share else transcript.language


def keep_surer(transcript, passages, second, *, analysis_id):
    """Return the transcript with the better passages of the second reading, and those passages."""
    better = surer_passages(passages, second)
    if not better:
        return transcript, []
    transcript, filled = fill_stretches(transcript, second, [Stretch(p.interval, 0, True) for p in better], analysis_id=analysis_id)
    if not filled:
        return transcript, []
    return transcript.model_copy(update={"language": spoken_language(transcript)}), [s.interval for s in filled]
