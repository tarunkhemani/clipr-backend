"""Persisted speech analysis, independent of project edits and raw provider bytes."""
from datetime import datetime
from typing import Annotated, Literal
import unicodedata

from pydantic import Field, StringConstraints, model_validator

from app.domain.base import Contract, Digest, Id, Versioned, unique
from app.domain.records import ErrorDetail
from app.domain.timeline import Interval, Transcript

Language = Annotated[str, StringConstraints(pattern=r"^[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$", max_length=35)]


def text_key(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


class TranscriptionRequest(Versioned):
    proxy_id: Id | None = None
    language: Language | None = None


class CoverageGap(Contract):
    interval: Interval
    # A boundary conflict can occur within a provider segment or between overlapping chunks.
    reason: Literal["untranscribed", "boundary_conflict"]


class SpeechCoverage(Contract):
    # Coverage describes validated analysis, including provider-reported silence,
    # not continuous speech or a measured ASR accuracy score.
    covered_intervals: list[Interval] = Field(default_factory=list)
    gaps: list[CoverageGap] = Field(default_factory=list)


class SpeechAnalysis(Versioned):
    id: Id
    source_asset_id: Id
    proxy_id: Id | None = None
    source_interval: Interval
    provider: str
    model: str
    adapter_version: str
    input_hash: Digest
    request: TranscriptionRequest
    outcome: Literal["speech", "no_speech", "no_audio", "failed", "partial"]
    raw_response_asset_id: Id | None = None
    transcript: Transcript | None = None
    error: ErrorDetail | None = None
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime
    chunk_analysis_ids: list[Id] = Field(default_factory=list, max_length=128)
    coverage: SpeechCoverage | None = None

    @property
    def has_only_boundary_conflicts(self):
        return bool(self.outcome == "partial" and self.transcript and self.coverage
                    and self.coverage.covered_intervals and self.coverage.gaps
                    and all(gap.reason == "boundary_conflict" for gap in self.coverage.gaps))

    def is_second_reading_for(self, whole):
        """A part that was read once more in a named language. The first reading let the provider find the language."""
        return (whole.request.language is None and self.request.language is not None
                and self.request.model_copy(update={"language": None}) == whole.request)

    @model_validator(mode="after")
    def result(self):
        if (self.outcome in {"failed", "partial"}) != (self.error is not None):
            raise ValueError("Failed/partial analysis requires an error")
        if self.outcome == "speech" and self.transcript is None:
            raise ValueError("Speech analysis requires a transcript")
        if self.transcript and self.outcome not in {"speech", "partial"}:
            raise ValueError("Only speech/partial analysis has a transcript")
        if self.outcome in {"speech", "no_speech"} and not (self.raw_response_asset_id or self.chunk_analysis_ids):
            raise ValueError("Provider outcomes require a retained raw response")
        if self.outcome == "no_audio" and self.raw_response_asset_id:
            raise ValueError("No audio cannot have a provider response")
        if self.request.proxy_id != self.proxy_id:
            raise ValueError("Analysis must identify the requested proxy")
        unique(self.chunk_analysis_ids, "chunk analysis IDs")
        if self.chunk_analysis_ids and (len(self.chunk_analysis_ids) < 2 or self.id in self.chunk_analysis_ids
                                        or self.raw_response_asset_id or self.coverage is None or self.outcome == "no_audio"):
            raise ValueError("Combined analysis requires distinct chunks, coverage and separate raw bodies")
        if self.outcome == "partial":
            if not self.coverage or not self.coverage.gaps:
                raise ValueError("Partial analysis requires explicit coverage gaps")
            if not self.chunk_analysis_ids:
                if not (self.raw_response_asset_id and self.has_only_boundary_conflicts):
                    raise ValueError("A partial provider response requires retained bytes, timed speech and bounded conflicts")
                segments = self.transcript.segments
                between = {(before.end_us, after.start_us) for before, after in zip(segments, segments[1:])}
                if segments:
                    between.add((self.source_interval.start_us, segments[0].start_us))
                    between.add((segments[-1].end_us, self.source_interval.end_us))
                if any((gap.interval.start_us, gap.interval.end_us) not in between for gap in self.coverage.gaps):
                    raise ValueError("Each gap in a provider response must be bounded by consecutive timed segments or the measured audio boundary")
        if self.coverage:
            if self.outcome in {"speech", "no_speech"} and self.coverage.gaps:
                raise ValueError("Complete provider outcomes cannot hide coverage gaps")
            intervals = self.coverage.covered_intervals + [gap.interval for gap in self.coverage.gaps]
            cursor = self.source_interval.start_us
            for interval in sorted(intervals, key=lambda i: i.start_us):
                if interval.start_us != cursor:
                    raise ValueError("Coverage and gaps must partition the analyzed source interval")
                cursor = interval.end_us
            if cursor != self.source_interval.end_us:
                raise ValueError("Coverage must include the complete analyzed source interval")
        if self.transcript:
            transcript = self.transcript
            if transcript.asset_id != self.source_asset_id or transcript.raw_asr_asset_id != self.raw_response_asset_id:
                raise ValueError("Transcript must identify its source and raw response")
            if not transcript.text.strip() or transcript.language == "und":
                raise ValueError("Speech requires text and an identified language")
            intervals = transcript.segments + [word.source for word in transcript.words if word.source]
            if any(i.start_us < self.source_interval.start_us or i.end_us > self.source_interval.end_us for i in intervals):
                raise ValueError("Transcript must remain within the analyzed source interval")
        return self
