"""Captured source-context review and creator decisions."""
from typing import Literal

from pydantic import Field, model_validator

from app.domain.base import Contract, Id, PositiveInt, Text, TimeUs, Versioned
from app.domain.captions import CaptionTrack
from app.domain.dialogue import DialogueUnit
from app.domain.hashing import digest
from app.domain.drafts import Gameplay
from app.domain.output_transform import NORMAL_RATE, SpeedRate
from app.domain.records import Asset
from app.domain.timeline import CaptionLook, CaptionStyle, ClipReviewDecision, FramingOverride, Interval, Sequence


def transcript_cut_id(source_id, analysis_id, interval):
    return digest({"source": source_id, "analysis": analysis_id, "interval": interval.model_dump()})[:32]


def clip_picture_and_sound_hash(sequence):
    """Identify the visible edit across project revisions and caption toggles."""
    values = sequence.model_dump(mode="json", exclude={"captured_clip", "reviewed_cut", "captions_required"})
    if not sequence.captions or (sequence.reviewed_cut and not sequence.reviewed_cut.captions_enabled):
        for field in ("captions", "caption_style", "protected_areas"):
            values.pop(field, None)
    return digest(values)


class ClipOutputOptions(Contract):
    expected_revision: PositiveInt
    include_captions: bool | None = Field(default=None, strict=True)
    include_gameplay: bool | None = Field(default=None, strict=True)
    clip_rate: SpeedRate | None = None
    gameplay_rate: SpeedRate | None = None

    @model_validator(mode="after")
    def has_choice(self):
        if all(value is None for value in (self.include_captions, self.include_gameplay, self.clip_rate, self.gameplay_rate)):
            raise ValueError("Choose captions, gameplay or speed for this clip")
        return self


class ClipOutput(Versioned):
    server_time_us: TimeUs | None = Field(default=None, exclude_if=lambda value: value is None)
    expires_us: TimeUs | None = Field(default=None, exclude_if=lambda value: value is None)
    project_id: Id
    job_id: Id
    output_asset_id: Id
    current_revision: PositiveInt
    editable: bool
    include_captions: bool
    include_gameplay: bool
    clip_rate: SpeedRate = Field(default=NORMAL_RATE, exclude_if=lambda rate: rate == NORMAL_RATE)
    gameplay_rate: SpeedRate = Field(default=NORMAL_RATE, exclude_if=lambda rate: rate == NORMAL_RATE)
    state: Literal["ready", "unscheduled", "queued", "running", "failed", "partial", "cancelled"]
    media_job_id: Id
    media_revision: PositiveInt
    media_asset_id: Id
    media_duration_us: TimeUs | None = Field(default=None, exclude_if=lambda value: value is None)
    export_id: Id | None = None


class ClipReview(Versioned):
    gameplay: Gameplay | None = Field(default=None, exclude_if=lambda value: value is None)
    project_id: Id
    job_id: Id
    job_revision: PositiveInt
    current_revision: PositiveInt
    source_asset: Asset
    analysis_id: Id | None
    output_asset_id: Id | None = None
    cut_id: Id | None = None
    selection_method: Literal["reviewed", "model_transcript", "model_shortlist", "transcript_draft", "legacy", "manual"]
    include_gameplay: bool
    clip_rate: SpeedRate = Field(default=NORMAL_RATE, exclude_if=lambda rate: rate == NORMAL_RATE)
    gameplay_rate: SpeedRate = Field(default=NORMAL_RATE, exclude_if=lambda rate: rate == NORMAL_RATE)
    include_captions: bool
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
    gameplay: Gameplay | None = Field(default=None, exclude_if=lambda value: value is None)
    revision: PositiveInt
    expected_revision: PositiveInt
    output_asset_id: Id | None = None
    interval: Interval
    include_gameplay: bool | None = Field(default=None, strict=True)
    clip_rate: SpeedRate | None = None
    gameplay_rate: SpeedRate | None = None
    include_captions: bool | None = Field(default=None, strict=True)
    caption_text: dict[Id, Text] = Field(default_factory=dict, max_length=10_000)
    caption_style: CaptionStyle | None = None
    # Switches the whole clip to the starting style of a look.
    caption_look: CaptionLook | None = None
    manual_framing: FramingOverride | None = None

    @model_validator(mode="after")
    def framing_target(self):
        if self.manual_framing and (self.output_asset_id or self.manual_framing.mode not in {"fit", "fill", "manual"}
                                    or self.manual_framing.regions):
            raise ValueError("Use the captured framing editor for shot corrections. Manual cuts accept fit, fill or crop keys.")
        if self.caption_style and self.caption_look:
            raise ValueError("Choose a caption look or edit the current style, not both.")
        return self


class ClipReviewFrames(Contract):
    source_asset_id: Id
    at_us: TimeUs
    previous_us: TimeUs | None = None
    next_us: TimeUs | None = None
