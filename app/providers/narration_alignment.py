"""Monotone alignment of provider boundaries to approved occurrences, never ASR guesses."""
import json

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from typing import Literal

from app.domain.narration import AlignedPhrase, NarrationAlignment
from app.domain.timeline import Interval, Word
from app.media.errors import MediaError
from app.providers.speech_normalization import text_key

ALIGNMENT_VERSION = "approved-boundaries-v1"


class Boundary(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    type: Literal["WordBoundary", "SentenceBoundary"]
    offset: int = Field(ge=0, le=90_071_992_547_409_910)
    duration: int = Field(gt=0, le=90_071_992_547_409_910)
    text: str = Field(min_length=1, max_length=20_000)


def fail(code, message):
    return MediaError(code, message, stage="alignment")


def align_boundaries(body, script, duration_us):
    try:
        def unique_keys(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("Duplicate key")
                result[key] = value
            return result
        payload = json.loads(body, object_pairs_hook=unique_keys)
        if not isinstance(payload, list) or not 1 <= len(payload) <= 10_000:
            raise fail("missing_narration_timing", "Narration has no usable provider timing.")
        events = [Boundary.model_validate(item) for item in payload]
        intervals = []
        for event in events:
            end_ticks = event.offset + event.duration
            if end_ticks > duration_us * 10:
                raise fail("alignment_bounds", "Narration timing exceeds the measured audio duration.")
            interval = Interval(start_us=(event.offset + 5) // 10, end_us=(end_ticks + 5) // 10)
            if intervals and interval.start_us < intervals[-1].end_us:
                raise fail("alignment_order", "Narration boundaries overlap or are out of order.")
            intervals.append(interval)
        canonical = [text_key(w.text) for w in script]
        observed = [text_key(e.text) for e in events]
        if not any(canonical) or "".join(canonical) != "".join(observed):
            raise fail("alignment_text_mismatch", "Provider timing does not cover the approved wording. The script was preserved; review narration timing.")
        if not all(canonical) or not all(observed):
            # Standalone punctuation has no spoken onset. Keep every canonical
            # occurrence in an explicitly coarse phrase instead of timing it as a word.
            return NarrationAlignment(timing_granularity="segment", phrases=[AlignedPhrase(
                script_word_ids=[w.id for w in script], text=" ".join(w.text for w in script),
                source=Interval(start_us=intervals[0].start_us, end_us=intervals[-1].end_us))])
        phrases, exact_words = [], []
        i = j = 0
        precise = True
        while i < len(script):
            start_i, start_j = i, j
            a, b = canonical[i], observed[j]
            i += 1
            j += 1
            while a != b:
                if len(a) < len(b):
                    a += canonical[i]
                    i += 1
                else:
                    b += observed[j]
                    j += 1
            interval = Interval(start_us=intervals[start_j].start_us, end_us=intervals[j - 1].end_us)
            group = script[start_i:i]
            phrases.append(AlignedPhrase(script_word_ids=[w.id for w in group], text=" ".join(w.text for w in group), source=interval))
            if i - start_i == j - start_j == 1 and events[start_j].type == "WordBoundary":
                exact_words.append(Word(id=group[0].id, text=group[0].text, source=interval))
            else:
                precise = False
        return NarrationAlignment(timing_granularity="word" if precise else "segment", words=exact_words if precise else [], phrases=phrases)
    except MediaError:
        raise
    except (ValidationError, ValueError, TypeError, IndexError, UnicodeError, RecursionError) as error:
        raise fail("invalid_narration_timing", "The provider returned invalid narration timing.") from error
