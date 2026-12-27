"""Source-time dialogue boundaries derived from an immutable speech analysis."""
from bisect import bisect_right
from dataclasses import dataclass
from uuid import UUID, uuid5

from app.domain.base import Contract, Id, TimeUs
from app.domain.speech import SpeechAnalysis, SpeechCoverage, text_key
from app.domain.timeline import Interval
from pydantic import Field, model_validator


LEGACY_BOUNDARY_VERSION = "dialogue-boundaries-v1"
BOUNDARY_VERSION = "dialogue-boundaries-v2"
SELECTOR_VERSION = "dialogue-selector-v1"
PROMPT_VERSION = "dialogue-selection-prompt-v1"
LEGACY_PASSAGE_PROMPT_VERSION = "dialogue-shortlist-passages-v2"
PASSAGE_PROMPT_VERSION = "dialogue-shortlist-lines-v3"
PASSAGE_PROMPTS = {LEGACY_PASSAGE_PROMPT_VERSION, PASSAGE_PROMPT_VERSION}
TRANSCRIPT_SELECTOR_VERSION = "dialogue-whole-transcript-v1"
LEGACY_TRANSCRIPT_PROMPT_VERSION = "dialogue-whole-transcript-prompts-v1"
TRANSCRIPT_PROMPT_VERSION = "dialogue-whole-transcript-prompts-v2"
PAUSE_US = 700_000
# Speech without punctuation still needs lines a cut can start or end on. The longer a line runs,
# the shorter the pause that ends it.
LINE_BREAKS = ((4_000_000, 250_000), (8_000_000, 60_000), (14_000_000, 0))
SENTENCE_END = ".?!…。！？؟"
CLOSING_MARKS = "\"'”’»)]}」』 "
COMMON_ABBREVIATIONS = {"dr.", "mr.", "mrs.", "ms.", "prof.", "e.g.", "i.e."}


class DialogueOptions(Contract):
    # These defaults also describe the captured pre-discovery selector.
    min_duration_us: TimeUs = 25_000_000
    max_duration_us: TimeUs = Field(default=88_000_000, le=95_000_000)
    max_choices: int = Field(default=5, strict=True, ge=1, le=5)

    @model_validator(mode="after")
    def duration_order(self):
        if not 0 < self.min_duration_us <= self.max_duration_us:
            raise ValueError("Dialogue duration limits must be positive and ordered")
        return self


@dataclass(frozen=True)
class Occurrence:
    id: Id
    text: str
    source: Interval
    speaker_id: str | None = None
    confidence: float | None = None


class DialogueUnit(Contract):
    source: Interval
    text: str
    occurrence_ids: list[Id]
    speaker_ids: list[str]
    speaker_uncertain: bool
    min_confidence: float | None
    boundary_before: list[str]
    pause_before_us: TimeUs | None
    start_clear: bool
    end_clear: bool
    overlapping_timing: bool


@dataclass(frozen=True)
class DialogueBoundaries:
    timing: str
    units: list[DialogueUnit]
    # A window can only use units in one uninterrupted coverage section.
    coverage_sections: list[int | None]
    coverage: SpeechCoverage
    untimed_text: str | None


def ending(text: str) -> str:
    trimmed = text.rstrip().rstrip(CLOSING_MARKS)
    return trimmed[-1] if trimmed else ""


def ends_sentence(text: str) -> bool:
    terminal = ending(text)
    if not terminal or terminal not in SENTENCE_END:
        return False
    return terminal != "." or text.rstrip().rstrip(CLOSING_MARKS).split()[-1].lower() not in COMMON_ABBREVIATIONS


def punctuated_words(transcript):
    """Recover punctuation when canonical text maps to individual occurrences."""
    tokens = []
    prefix = []
    for token in transcript.text.split():
        if text_key(token):
            tokens.append(" ".join([*prefix, token]))
            prefix = []
        elif tokens:
            tokens[-1] += " " + token
        else:
            prefix.append(token)
    word_texts = [word.text for word in transcript.words]
    token_keys = [text_key(token) for token in tokens]
    word_keys = [text_key(word) for word in word_texts]
    if token_keys == word_keys:
        return tokens, None
    # Some languages/providers tokenize differently. Use the timing track's
    # own punctuation when it still accounts for all lexical text.
    if "".join(token_keys) == "".join(word_keys):
        return word_texts, None
    return word_texts, transcript.text


def breaks_line(length_us, pause_us):
    return any(length_us >= length and pause_us >= pause for length, pause in LINE_BREAKS)


def planned_boundaries(analysis: SpeechAnalysis, versions) -> DialogueBoundaries:
    """Divide the transcript the way the job's captured versions did."""
    phrases = "clip_phrase_review" in versions
    return dialogue_boundaries(analysis, phrase_edges=phrases,
        word_lines=phrases and versions.get("dialogue_boundaries") != LEGACY_BOUNDARY_VERSION)


def dialogue_boundaries(analysis: SpeechAnalysis, *, phrase_edges=False, word_lines=False) -> DialogueBoundaries:
    transcript = analysis.transcript
    coverage = analysis.coverage or SpeechCoverage(covered_intervals=[analysis.source_interval])
    timing = transcript.timing_granularity
    untimed_text = None
    if timing == "word" and transcript.words:
        texts, untimed_text = punctuated_words(transcript)
        occurrences = [Occurrence(word.id, text, word.source, word.speaker_id, word.confidence)
                       for word, text in zip(transcript.words, texts)]
    elif timing == "segment" and transcript.segment_texts:
        occurrences = [Occurrence(uuid5(UUID(transcript.id), f"segment:{i}").hex, text, source)
                       for i, (text, source) in enumerate(zip(transcript.segment_texts, transcript.segments))]
        if text_key(" ".join(transcript.segment_texts)) != text_key(transcript.text):
            untimed_text = transcript.text
    else:
        return DialogueBoundaries("none", [], [], coverage, transcript.text)

    units, sections = [], []
    gaps = sorted(coverage.gaps, key=lambda gap: gap.interval.start_us)
    gap_ends = [gap.interval.end_us for gap in gaps]
    group = []
    group_start, group_end, prior_end, active_end = 0, 0, 0, 0
    reasons, pause, overlap = ["source_start"], None, False

    def finish(next_start):
        source = Interval(start_us=group_start, end_us=group_end)
        section = bisect_right(gap_ends, group_start)
        covered = section == len(gaps) or group_end <= gaps[section].interval.start_us
        sections.append(section if covered else None)
        speaker_ids = list(dict.fromkeys(item.speaker_id for item in group if item.speaker_id is not None))
        confidence = [item.confidence for item in group if item.confidence is not None]
        units.append(DialogueUnit(source=source, text=" ".join(item.text for item in group),
            occurrence_ids=[item.id for item in group], speaker_ids=speaker_ids,
            speaker_uncertain=any(item.speaker_id is None for item in group),
            min_confidence=min(confidence, default=None), boundary_before=reasons, pause_before_us=pause,
            start_clear=prior_end <= group_start, end_clear=active_end <= group_end and next_start >= group_end,
            overlapping_timing=overlap))

    for i, item in enumerate(occurrences):
        start, end = item.source.start_us, item.source.end_us
        if i:
            previous = occurrences[i - 1]
            separation = start - active_end
            boundaries = []
            if phrase_edges and timing == "segment":
                boundaries.append("timed_phrase")
            if ends_sentence(previous.text):
                boundaries.append("punctuation")
            elif word_lines and timing == "word" and separation < PAUSE_US and breaks_line(group_end - group_start, separation):
                boundaries.append("line_length")
            if separation >= PAUSE_US:
                boundaries.append("pause")
            if previous.speaker_id is not None and item.speaker_id is not None and previous.speaker_id != item.speaker_id:
                boundaries.append("speaker_change")
            gap_index = bisect_right(gap_ends, group_start)
            if gap_index < len(gaps) and start >= gap_ends[gap_index]:
                boundaries.append("transcription_gap")
            if boundaries:
                finish(start)
                group = []
                reasons, pause = boundaries, max(0, separation)
        if not group:
            group_start, group_end, prior_end, overlap = start, end, active_end, False
        group.append(item)
        overlap = overlap or start < active_end
        group_end = max(group_end, end)
        active_end = max(active_end, end)
    finish(analysis.source_interval.end_us)
    return DialogueBoundaries(timing, units, sections, coverage, untimed_text)
