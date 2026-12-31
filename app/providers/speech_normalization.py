"""Verbose-JSON normalization. Whole phrases are never timed word by word.

`word_timing` repairs the few bad entries of a word track whose other entries are good.
"""
from bisect import bisect_right
from decimal import Decimal, ROUND_HALF_UP
import json
import math
from uuid import UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.domain.base import Id
from app.domain.speech import Language, text_key
from app.domain.timeline import Interval, Transcript, Word
from app.media.errors import MediaError
from app.providers.word_timing import repair_words

NORMALIZER_VERSION = "speech-normalizer-v12"  # v12 keeps how sure the provider was of each word.

# Whisper reports English language names, whereas the shared contract uses codes.
LANGUAGES = dict(pair.split(":") for pair in (
    "english:en chinese:zh german:de spanish:es russian:ru korean:ko french:fr japanese:ja portuguese:pt turkish:tr "
    "polish:pl catalan:ca dutch:nl arabic:ar swedish:sv italian:it indonesian:id hindi:hi finnish:fi vietnamese:vi "
    "hebrew:he ukrainian:uk greek:el malay:ms czech:cs romanian:ro danish:da hungarian:hu tamil:ta norwegian:no "
    "thai:th urdu:ur croatian:hr bulgarian:bg lithuanian:lt latin:la maori:mi malayalam:ml welsh:cy slovak:sk "
    "telugu:te persian:fa latvian:lv bengali:bn serbian:sr azerbaijani:az slovenian:sl kannada:kn estonian:et "
    "macedonian:mk breton:br basque:eu icelandic:is armenian:hy nepali:ne mongolian:mn bosnian:bs kazakh:kk "
    "albanian:sq swahili:sw galician:gl marathi:mr punjabi:pa sinhala:si khmer:km shona:sn yoruba:yo somali:so "
    "afrikaans:af occitan:oc georgian:ka belarusian:be tajik:tg sindhi:sd gujarati:gu amharic:am yiddish:yi "
    "lao:lo uzbek:uz faroese:fo haitian:ht pashto:ps turkmen:tk nynorsk:nn maltese:mt sanskrit:sa luxembourgish:lb "
    "myanmar:my tibetan:bo tagalog:tl malagasy:mg assamese:as tatar:tt hawaiian:haw lingala:ln hausa:ha "
    "bashkir:ba javanese:jw sundanese:su cantonese:yue"
).split())
# Groq can emit the ISO 639 language name instead of Whisper's "Greek".
LANGUAGES["modern greek (1453-)"] = "el"


class ProviderModel(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True, allow_inf_nan=False)


class TimedText(ProviderModel):
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    confidence: float | None = Field(default=None, ge=0, le=1)


class ProviderWord(TimedText):
    word: str = Field(min_length=1, max_length=10_000)
    probability: float | None = Field(default=None, ge=0, le=1)


class ProviderSegment(TimedText):
    end: float = Field(ge=0)
    text: str = Field(max_length=100_000)
    avg_logprob: float | None = None


class VerboseTranscript(ProviderModel):
    text: str = Field(max_length=2_000_000)
    language: str | None = Field(default=None, max_length=100)
    words: list[ProviderWord] | None = Field(default=None, max_length=100_000)
    segments: list[ProviderSegment] | None = Field(default=None, max_length=100_000)


def surety(words, segments):
    """How sure the provider was of the passage each word belongs to, from 0 to 1.

    Whisper scores about 30 seconds at a time, so all words of such a passage share one value.
    """
    spans = sorted((s.start, s.end, math.exp(min(0, s.avg_logprob))) for s in segments if s.avg_logprob is not None and s.end >= s.start)
    if not spans:
        return words
    starts, output = [span[0] for span in spans], []
    for word in words:
        middle, own = (word.start + word.end) / 2, word.confidence if word.confidence is not None else word.probability
        at = bisect_right(starts, middle) - 1
        near = [span for span in spans[max(0, at):at + 2] if span[0] - 1 <= middle <= span[1] + 1]
        best = min(near, key=lambda span: max(span[0] - middle, middle - span[1], 0), default=None)
        output.append(word if own is not None or best is None else word.model_copy(update={"confidence": round(best[2], 3)}))
    return output


class ValidLanguage(BaseModel):
    language: Language


def fail(code="invalid_transcription", message="The provider returned invalid transcript text or timing."):
    return MediaError(code, message, stage="transcription")


def intervals(items, source_start_us, duration_us):
    output = []
    for item in items:
        # Check bounds before rounding: do not hide a provider overrun at sub-us precision.
        start, end = Decimal(str(item.start)), Decimal(str(item.end))
        if end <= start:
            raise fail("transcription_bounds", "A provider timestamp ends at or before its start.")
        if end * 1_000_000 > duration_us:
            raise fail("transcription_bounds", "Provider timing lies outside the analyzed source interval.")
        interval = Interval(start_us=source_start_us + int((start * 1_000_000).quantize(Decimal(1), rounding=ROUND_HALF_UP)),
                            end_us=source_start_us + int((end * 1_000_000).quantize(Decimal(1), rounding=ROUND_HALF_UP)))
        if output and (interval.start_us < output[-1].start_us or interval.end_us < output[-1].end_us):
            raise fail("transcription_order", "Provider timing is not in source order.")
        output.append(interval)
    return output


def segment_intervals_for(segments, words, source_start_us, duration_us, warnings):
    if segments and Decimal(str(segments[-1].end)) * 1_000_000 > duration_us:
        # Whisper can extend the final segment through the end of its decoding
        # window. Use a measured endpoint only if the word suffix identifies
        # that exact occurrence, including its onset, and is itself valid.
        last = segments[-1]
        first = next((i for i, word in enumerate(words) if word.end > last.start), len(words))
        suffix = words[first:]
        if (suffix and suffix[0].start == last.start and text_key(last.text)
                and text_key(" ".join(word.word for word in suffix)) == text_key(last.text)):
            intervals(suffix, source_start_us, duration_us)
            segments = [*segments[:-1], last.model_copy(update={"end": suffix[-1].end})]
            warnings.append("The final segment exceeded the audio duration. Its end was recovered from matching word timestamps.")
    return intervals(segments, source_start_us, duration_us)


def isolate_uncertain_segments(segments, duration_us):
    """Bound blank spans and reversed phrases by their intact neighbours."""
    kept, breaks = [], []
    i = 0
    while i < len(segments):
        segment = segments[i]
        if segment.text.strip() and segment.end >= segment.start:
            kept.append(segment)
            i += 1
            continue
        begin = i
        while i < len(segments) and (not segments[i].text.strip() or segments[i].end < segments[i].start):
            i += 1
        before, after = (kept[-1] if kept else None), (segments[i] if i < len(segments) else None)
        lower, upper = (before.end if before else 0), (after.start if after else duration_us / 1_000_000)
        for item in segments[begin:i]:
            if (not before and not after or not lower <= min(item.start, item.end) <= max(item.start, item.end) <= upper
                    or (item.text.strip() and (not before or not after))):
                raise fail("transcription_bounds", "A transcript passage cannot be bounded by verified speech or the measured audio.")
        breaks.append(len(kept))
    return kept, breaks


def normalize_response(body: bytes, *, analysis_id: Id, source_asset_id: Id, raw_asset_id: Id,
                       duration_us: int, source_start_us: int = 0, requested_language=None,
                       timing_conflicts: list[Interval] | None = None):
    """Return (transcript | None, warnings). Opt into partial text by collecting its source gaps."""
    try:
        def reject_constant(_):
            raise ValueError("Nonfinite JSON")
        def unique_keys(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("Duplicate JSON key")
                result[key] = value
            return result
        payload = json.loads(body, parse_constant=reject_constant, object_pairs_hook=unique_keys)
        result = VerboseTranscript.model_validate(payload)
        words, segments, warnings = surety(result.words or [], result.segments or []), [], []
        for segment in result.segments or []:
            if segment.text.strip():
                segments.append(segment)
            elif segment.end < segment.start or Decimal(str(segment.end)) * 1_000_000 > duration_us:
                raise fail("invalid_transcription", "An empty transcript segment has invalid source timing.")
            elif segment.start < segment.end:
                if timing_conflicts is None:
                    raise fail("invalid_transcription", "An empty transcript span has no verified text.")
                segments.append(segment)
        if len(segments) != len(result.segments or []):
            warnings.append("Ignored empty, zero-duration provider segments.")
        if not result.text.strip():
            if words or segments:
                raise fail()
            return None, warnings
        language = LANGUAGES.get((result.language or "").casefold(), (result.language or "").lower())
        language = ValidLanguage(language=language).language
        if language == "und":
            raise fail("invalid_language", "The provider did not identify the language of the speech.")
        if requested_language and language.split("-")[0] != requested_language.split("-")[0]:
            warnings.append("The detected language differs from the requested language.")
        if not words and not segments:
            raise fail("missing_timing", "The provider returned speech without usable timing.")
        if any(not w.word.strip() for w in words):
            raise fail("invalid_word_timing", "A timing entry must contain nonblank text.")
        full_text = text_key(result.text)
        if segments and text_key(" ".join(s.text for s in segments)) != full_text:
            raise fail("transcription_coverage", "The timed segments disagree with the provider's complete text.")
        repaired = repair_words(words, result.text, duration_us) if words else None
        if repaired and (repaired.adjusted or repaired.estimated or repaired.omitted
                         or text_key(" ".join(word.text for word in repaired.words)) != full_text):
            # The word track carries the wording here, so the phrase track and its faults no longer matter.
            warnings.append("Some word times were repaired from the words on either side.")
            return Transcript(id=uuid5(UUID(analysis_id), "transcript").hex, asset_id=source_asset_id,
                language=language, timing_granularity="word", text=" ".join(word.text for word in repaired.words),
                words=[Word(id=uuid5(UUID(analysis_id), f"word:{index}").hex, text=word.text, confidence=word.confidence,
                            source=Interval(start_us=source_start_us + word.start_us, end_us=source_start_us + word.end_us))
                       for index, word in enumerate(repaired.words)], raw_asr_asset_id=raw_asset_id), warnings
        breaks = []
        if timing_conflicts is not None:
            segments, breaks = isolate_uncertain_segments(segments, duration_us)
        tail_gap = None
        try:
            segment_intervals = segment_intervals_for(segments, words, source_start_us, duration_us, warnings)
        except MediaError as error:
            # Keep the verified prefix when only the last phrase crosses the
            # measured audio boundary. Never clamp that phrase into the file.
            if (timing_conflicts is None or error.code != "transcription_bounds" or len(segments) < 2
                    or not segments[-2].end <= segments[-1].start
                    or not Decimal(str(segments[-1].start)) * 1_000_000 < duration_us < Decimal(str(segments[-1].end)) * 1_000_000):
                raise
            segments = segments[:-1]
            segment_intervals = intervals(segments, source_start_us, duration_us)
            tail_gap = Interval(start_us=segment_intervals[-1].end_us, end_us=source_start_us + duration_us)
        if words and text_key(" ".join(w.word for w in words)) != full_text:
            if not segments:
                raise fail("transcription_coverage", "The timed words disagree with the transcript and there are no timed segments.")
            words = []
            warnings.append("The word track disagrees with the transcript. Using segment timing without word highlighting.")
        elif not words:
            warnings.append("Only segment timing is available; word highlighting is unavailable.")
        try:
            word_intervals = intervals(words, source_start_us, duration_us)
        except MediaError as error:
            if not segment_intervals:
                raise
            if error.code == "transcription_order":
                warnings.append("Word timestamps are out of order. Using segment timing without word highlighting.")
            elif error.code == "transcription_bounds":
                if tail_gap is None:
                    # Groq's word alignment can extend its final word beyond the
                    # request even when its separate phrase track stays in bounds.
                    last = words[-1]
                    if not Decimal(str(last.start)) * 1_000_000 < duration_us < Decimal(str(last.end)) * 1_000_000:
                        raise
                    intervals(words[:-1], source_start_us, duration_us)
                warnings.append("Word timestamps exceed the audio duration. Using measured segment timing.")
            else:
                raise
            words, word_intervals = [], []
        conflicts = []
        text = result.text.strip()
        if breaks or tail_gap:
            if words:
                # The complete word track passed text, bounds and order checks.
                segments, segment_intervals = [], []
                warnings.append("Segment timing is invalid. Using the complete word track.")
            else:
                for i in breaks:
                    if tail_gap and i >= len(segment_intervals):
                        continue  # The unverified final phrase is already in the tail gap.
                    left = segment_intervals[i - 1].end_us if i else source_start_us
                    right = segment_intervals[i].start_us if i < len(segment_intervals) else source_start_us + duration_us
                    conflicts.append(Interval(start_us=left, end_us=right))
                if tail_gap:
                    conflicts.append(tail_gap)
                    warnings.append("The last phrase extends beyond the audio. Its unverified ending is marked in coverage.")
                text = " ".join(segment.text.strip() for segment in segments)
                if breaks:
                    warnings.append("Excluded passages with empty text or reversed segment timestamps. The original readings are in the saved provider response.")
        phrase_words = any(len(w.word.split()) != 1 for w in words)
        if phrase_words:
            warnings.append("The provider returned phrases in its word track; only coarse phrase timing is available, without word highlighting.")
        if any(b.start_us < a.end_us for track in (word_intervals, segment_intervals) for a, b in zip(track, track[1:])):
            warnings.append("Provider timing contains overlapping speech intervals.")
        transcript = Transcript(id=uuid5(UUID(analysis_id), "transcript").hex, asset_id=source_asset_id,
            language=language, timing_granularity="word" if words and not phrase_words else "segment", text=text,
            words=[Word(id=uuid5(UUID(analysis_id), f"word:{index}").hex, text=word.word.strip(), source=interval,
                        confidence=word.confidence if word.confidence is not None else word.probability)
                   for index, (word, interval) in enumerate(zip(words, word_intervals))] if not phrase_words else [],
            segments=word_intervals if phrase_words else segment_intervals,
            segment_texts=[w.word.strip() for w in words] if phrase_words else [s.text.strip() for s in segments], raw_asr_asset_id=raw_asset_id)
        if timing_conflicts is not None:
            timing_conflicts.extend(conflicts)
        return transcript, warnings
    except MediaError:
        raise
    except (ValidationError, ValueError, TypeError, UnicodeError, RecursionError, OverflowError) as error:
        raise fail() from error
