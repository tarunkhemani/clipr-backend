"""Captured source-context review and creator decisions."""
from typing import Literal

from pydantic import Field, model_validator

from app.domain.base import Contract, Id, PositiveInt, Text, TimeUs, Versioned
from app.domain.captions import CaptionTrack
from app.domain.dialogue import DialogueUnit
from app.domain.hashing import digest
from app.domain.records import Asset
from app.domain.timeline import CaptionStyle, ClipReviewDecision, FramingOverride, Interval, Sequence


def transcript_cut_id(source_id, analysis_id, interval):
    return digest({"source": source_id, "analysis": analysis_id, "interval": interval.model_dump()})[:32]


class ClipReview(Versioned):
    project_id: Id
    job_id: Id
    job_revision: PositiveInt
    current_revision: PositiveInt
    source_asset: Asset
    analysis_id: Id | None
    output_asset_id: Id | None = None
    cut_id: Id | None = None
    selection_method: Literal["reviewed", "model_transcript", "model_shortlist", "transcript_draft", "legacy", "manual"]
    proposed: Interval | None = None
    before: DialogueUnit | None = None
    after: DialogueUnit | None = None
    decision: ClipReviewDecision | None = None
    sequence: Sequence | None = None
    captions: CaptionTrack | None = None


class ClipReviewSave(Versioned):
    revision: PositiveInt
    expected_revision: PositiveInt
    output_asset_id: Id | None = None
    choice: Literal["kept", "skipped", "manual"]
    interval: Interval | None = None

    @model_validator(mode="after")
    def choice_target(self):
        if self.choice == "manual":
            if self.output_asset_id is not None or self.interval is None:
                raise ValueError("Choose an interval from the retained source")
        elif self.output_asset_id is None or self.interval is not None:
            raise ValueError("Keep or skip a captured clip output")
        return self


class ClipReviewEdit(Versioned):
    revision: PositiveInt
    expected_revision: PositiveInt
    output_asset_id: Id | None = None
    interval: Interval
    caption_text: dict[Id, Text] = Field(default_factory=dict, max_length=10_000)
    caption_style: CaptionStyle | None = None
    manual_framing: FramingOverride | None = None

    @model_validator(mode="after")
    def framing_target(self):
        if self.manual_framing and (self.output_asset_id or self.manual_framing.mode not in {"fit", "fill", "manual"}
                                    or self.manual_framing.regions):
            raise ValueError("Use the captured framing editor for shot corrections. Manual cuts accept fit, fill or crop keys.")
        return self


class ClipReviewFrames(Contract):
    source_asset_id: Id
    at_us: TimeUs
    previous_us: TimeUs | None = None
    next_us: TimeUs | None = None
