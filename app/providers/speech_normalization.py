"""Strict verbose-JSON normalization. Never sort, clamp, or fabricate word timing."""
from decimal import Decimal, ROUND_HALF_UP
import json
from uuid import UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.domain.base import Id
from app.domain.speech import Language, text_key
from app.domain.timeline import Interval, Transcript, Word
from app.media.errors import MediaError

NORMALIZER_VERSION = "speech-normalizer-v6"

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


class VerboseTranscript(ProviderModel):
    text: str = Field(max_length=2_000_000)
    language: str | None = Field(default=None, max_length=100)
    words: list[ProviderWord] | None = Field(default=None, max_length=100_000)
    segments: list[ProviderSegment] | None = Field(default=None, max_length=100_000)


class ValidLanguage(BaseModel):
    language: Language


def fail(code="invalid_transcription", message="The provider returned invalid transcript text or timing."):
    return MediaError(code, message, stage="transcription")


def intervals(items, source_start_us, duration_us):
    output = []
    for item in items:
        # Check bounds before rounding: do not hide a provider overrun at sub-us precision.
        start, end = Decimal(str(item.start)), Decimal(str(item.end))
        if end <= start or end * 1_000_000 > duration_us:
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


def normalize_response(body: bytes, *, analysis_id: Id, source_asset_id: Id, raw_asset_id: Id,
                       duration_us: int, source_start_us: int = 0, requested_language=None):
    """Return (transcript | None, warnings); None means an explicit empty ASR response."""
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
        words, segments, warnings = result.words or [], [], []
        for segment in result.segments or []:
            if segment.text.strip():
                segments.append(segment)
            elif segment.start != segment.end or Decimal(str(segment.end)) * 1_000_000 > duration_us:
                raise fail("invalid_transcription", "An empty transcript segment has invalid source timing.")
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
        segment_intervals = segment_intervals_for(segments, words, source_start_us, duration_us, warnings)
        if words and text_key(" ".join(w.word for w in words)) != full_text:
            if not segments:
                raise fail("transcription_coverage", "The timed words disagree with the transcript and there are no timed segments.")
            words = []
            warnings.append("The word track disagrees with the transcript. Using complete segment timing without word highlighting.")
        elif not words:
            warnings.append("Only segment timing is available; word highlighting is unavailable.")
        try:
            word_intervals = intervals(words, source_start_us, duration_us)
        except MediaError as error:
            if error.code != "transcription_order" or not segment_intervals:
                raise
            words, word_intervals = [], []
            warnings.append("Word timestamps are out of order. Using complete segment timing without word highlighting.")
        phrase_words = any(len(w.word.split()) != 1 for w in words)
        if phrase_words:
            warnings.append("The provider returned phrases in its word track; only coarse phrase timing is available, without word highlighting.")
        if any(b.start_us < a.end_us for track in (word_intervals, segment_intervals) for a, b in zip(track, track[1:])):
            warnings.append("Provider timing contains overlapping speech intervals.")
        transcript = Transcript(id=uuid5(UUID(analysis_id), "transcript").hex, asset_id=source_asset_id,
            language=language, timing_granularity="word" if words and not phrase_words else "segment", text=result.text.strip(),
            words=[Word(id=uuid5(UUID(analysis_id), f"word:{index}").hex, text=word.word.strip(), source=interval,
                        confidence=word.confidence if word.confidence is not None else word.probability)
                   for index, (word, interval) in enumerate(zip(words, word_intervals))] if not phrase_words else [],
            segments=word_intervals if phrase_words else segment_intervals,
            segment_texts=[w.word.strip() for w in words] if phrase_words else [s.text.strip() for s in segments], raw_asr_asset_id=raw_asset_id)
        return transcript, warnings
    except MediaError:
        raise
    except (ValidationError, ValueError, TypeError, UnicodeError, RecursionError, OverflowError) as error:
        raise fail() from error
