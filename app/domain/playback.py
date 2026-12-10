"""Saved output clocks and caption tracks. Public records contain only asset IDs."""
from typing import Literal

from pydantic import Field, model_validator

from app.domain.base import Contract, Digest, Id, PositiveInt, TimeUs, Versioned, unique
from app.domain.captions import CaptionTrack, TimedCaptionArea
from app.domain.export import ExportSpec
from app.domain.timeline import Sequence

PLAYBACK_VERSION = "result-playback-v1"


class PlaybackRequest(Versioned):
    revision: PositiveInt


class PlaybackSource(Contract):
    asset_id: Id
    kind: Literal["video", "audio", "image"]
    duration_us: TimeUs | None = None
    availability: Literal["available", "missing", "expiring", "expired"] = "available"


class PlaybackThumbnail(Contract):
    asset_id: Id
    time_us: TimeUs


class PlaybackManifest(Versioned):
    version: Literal["result-playback-v1"] = PLAYBACK_VERSION
    job_id: Id
    project_id: Id
    revision: PositiveInt
    output_asset_id: Id
    recipe_hash: Digest
    sequence: Sequence
    captions: CaptionTrack | None = None
    captions_burned: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    sources: list[PlaybackSource] = Field(max_length=128)
    loop_asset_ids: list[Id] = Field(default_factory=list, max_length=64)
    clean_asset_id: Id | None = None
    captioned_asset_id: Id | None = Field(default=None, exclude_if=lambda value: value is None)
    thumbnails: list[PlaybackThumbnail] = Field(default_factory=list, max_length=8)
    warnings: list[str] = Field(default_factory=list, max_length=32)

    @model_validator(mode="after")
    def references(self):
        unique((s.asset_id for s in self.sources), "playback sources")
        unique(self.loop_asset_ids, "loop sources")
        ids = {s.asset_id for s in self.sources}
        needed = {i.asset_id for i in self.sequence.items if i.asset_id} | {a.asset_id for a in self.sequence.audio}
        if not needed <= ids or not set(self.loop_asset_ids) <= ids:
            raise ValueError("Playback references missing source metadata")
        if self.captions and self.captions.duration_us != self.sequence.duration_us:
            raise ValueError("Caption and playback clocks must match")
        if any(t.time_us >= self.sequence.duration_us for t in self.thumbnails):
            raise ValueError("Thumbnail lies outside the sequence")
        if any(b.time_us <= a.time_us for a, b in zip(self.thumbnails, self.thumbnails[1:])):
            raise ValueError("Thumbnails must follow sequence time")
        if self.thumbnails and not self.clean_asset_id:
            raise ValueError("Thumbnails require a clean preview")
        if self.captioned_asset_id and (not self.captions or not self.clean_asset_id
                or self.captioned_asset_id in ids | {self.output_asset_id, self.clean_asset_id}):
            raise ValueError("Captioned preview requires its own asset, clean preview and timed captions")
        return self


class RenderRecipe(Versioned):
    """Private, trusted render decisions; never accept this as an API request."""
    version: Literal["result-playback-v1"] = PLAYBACK_VERSION
    job_id: Id
    project_id: Id
    revision: PositiveInt
    output_asset_id: Id
    sequence: Sequence
    spec: ExportSpec
    captions: CaptionTrack | None = None
    caption_exclusions: list[TimedCaptionArea] = Field(default_factory=list, max_length=10_000, exclude_if=lambda areas: not areas)
    fit: Literal["fit", "fill", "manual", "contain", "cover"] = "contain"
    loop_asset_ids: list[Id] = Field(default_factory=list, max_length=64)
    image_asset_ids: list[Id] = Field(default_factory=list, max_length=64)
    crop_x: str | None = Field(default=None, max_length=16000, pattern=r"^[a-z0-9.,()+*/ -]+$")
    renderer_version: str
    dependency_versions: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def clocks(self):
        if (self.sequence.width, self.sequence.height, self.sequence.frame_rate.fraction(), self.sequence.duration_us) != (
                self.spec.width, self.spec.height, self.spec.frame_rate.fraction(), self.spec.duration_us):
            raise ValueError("Recipe and render specification must match")
        if self.captions and self.captions.duration_us != self.spec.duration_us:
            raise ValueError("Recipe captions must match the render clock")
        if self.caption_exclusions and (not self.captions or any(
                area.timeline.end_us > self.spec.duration_us for area in self.caption_exclusions)):
            raise ValueError("Caption exclusions must fit the captioned render clock")
        if self.crop_x is not None and (len(self.sequence.items) != 1 or self.sequence.items[0].intentional_black):
            raise ValueError("Legacy crop position requires one source item")
        return self
