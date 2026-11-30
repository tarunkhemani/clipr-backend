"""Approved script and narration timing are distinct from recognized speech."""
from datetime import datetime
from typing import Literal

from pydantic import Field, model_validator

from app.domain.base import Contract, Digest, Id, Versioned, unique
from app.domain.records import ErrorDetail
from app.domain.timeline import Interval, ScriptWord, Word

VOICES = {
    "christopher": ("en-US-ChristopherNeural", "Christopher (Deep Male, US)", "male"),
    "guy": ("en-US-GuyNeural", "Guy (Casual Male, US)", "male"),
    "ryan": ("en-GB-RyanNeural", "Ryan (British Male)", "male"),
    "jenny": ("en-US-JennyNeural", "Jenny (Female, US)", "female"),
    "aria": ("en-US-AriaNeural", "Aria (Expressive Female, US)", "female"),
    "sonia": ("en-GB-SoniaNeural", "Sonia (British Female)", "female"),
}


class NarrationRequest(Versioned):
    text: str = Field(min_length=1, max_length=20_000)
    script: list[ScriptWord] = Field(min_length=1, max_length=2000)
    voice: Literal["christopher", "guy", "ryan", "jenny", "aria", "sonia"] = "christopher"
    rate_percent: int = Field(default=0, strict=True, ge=-50, le=100)

    @model_validator(mode="after")
    def canonical(self):
        unique((word.id for word in self.script), "script word IDs")
        if self.text.split() != [w.text for w in self.script]:
            raise ValueError("Approved text must match its canonical word occurrences")
        return self


class AlignedPhrase(Contract):
    script_word_ids: list[Id] = Field(min_length=1)
    text: str = Field(min_length=1)
    source: Interval


class NarrationAlignment(Versioned):
    timing_granularity: Literal["word", "segment"]
    words: list[Word] = Field(default_factory=list)
    phrases: list[AlignedPhrase] = Field(min_length=1)


class Narration(Versioned):
    id: Id
    request: NarrationRequest
    provider: str
    adapter_version: str
    input_hash: Digest
    synthesis_hash: Digest | None = None
    outcome: Literal["aligned", "coarse", "failed"]
    audio_asset_id: Id | None = None
    raw_timing_asset_id: Id | None = None
    duration_us: int | None = Field(default=None, strict=True, gt=0)
    alignment: NarrationAlignment | None = None
    error: ErrorDetail | None = None
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime

    @model_validator(mode="after")
    def result(self):
        if (self.outcome == "failed") != (self.error is not None):
            raise ValueError("Failed narration requires an error")
        if (self.alignment is None) != (self.outcome == "failed"):
            raise ValueError("Successful narration requires validated alignment")
        if bool(self.audio_asset_id) != bool(self.duration_us):
            raise ValueError("Narration audio requires measured duration")
        if self.alignment:
            if not self.audio_asset_id or not self.raw_timing_asset_id:
                raise ValueError("Alignment requires audio and retained timing")
            script = self.request.script
            phrases = self.alignment.phrases
            if [i for p in phrases for i in p.script_word_ids] != [w.id for w in script]:
                raise ValueError("Phrases must cover approved occurrences once in order")
            by_id = {w.id: w.text for w in script}
            if any(p.text != " ".join(by_id[i] for i in p.script_word_ids) for p in phrases):
                raise ValueError("Phrase text must retain the approved wording")
            intervals = [p.source for p in phrases]
            if any(i.end_us > self.duration_us for i in intervals) or any(b.start_us < a.end_us for a, b in zip(intervals, intervals[1:])):
                raise ValueError("Narration timing must be ordered and bounded")
            exact = self.outcome == "aligned"
            if (self.alignment.timing_granularity == "word") != exact:
                raise ValueError("Coarse timing cannot be presented as exact word timing")
            if exact:
                if [(w.id, w.text) for w in self.alignment.words] != [(w.id, w.text) for w in script]:
                    raise ValueError("Aligned words must retain approved IDs and text")
                if len(phrases) != len(script) or [w.source for w in self.alignment.words] != intervals:
                    raise ValueError("Exact words must match their measured boundaries")
            elif self.alignment.words:
                raise ValueError("Coarse alignment must not invent timed words")
        return self
