"""Source-clock evidence for confirmed cuts and unresolved transitions."""
from typing import Literal

from pydantic import Field, model_validator

from app.domain.base import Contract, Digest, Id, TimeUs, Versioned
from app.domain.proxy import FrameIndex, MAX_FRAMES
from app.domain.timeline import Interval

SHOT_DETECTOR_VERSION = "motion-compensated-difference-v1"


class CutBoundary(Contract):
    source_us: TimeUs
    proxy_frame: FrameIndex
    source_frame: FrameIndex


class UncertainTransition(Contract):
    source: Interval
    reason: Literal["gradual_change", "unmapped_frames"]


class ShotMap(Versioned):
    input_hash: Digest
    source_asset_id: Id
    proxy_id: Id
    detector: str
    duration_us: TimeUs
    shots: list[Interval] = Field(min_length=1, max_length=MAX_FRAMES)
    cuts: list[CutBoundary] = Field(max_length=MAX_FRAMES - 1)
    uncertain: list[UncertainTransition] = Field(max_length=MAX_FRAMES)

    @model_validator(mode="after")
    def partition(self):
        ends = [0, *(cut.source_us for cut in self.cuts), self.duration_us]
        if list(zip(ends, ends[1:])) != [(shot.start_us, shot.end_us) for shot in self.shots]:
            raise ValueError("Confirmed cuts must partition the source into contiguous shots")
        for field in ("proxy_frame", "source_frame"):
            indices = [getattr(cut, field) for cut in self.cuts]
            if any(a >= b for a, b in zip(indices, indices[1:])):
                raise ValueError("Confirmed cuts must increase in source and proxy frame order")
        if any(change.source.end_us > self.duration_us for change in self.uncertain):
            raise ValueError("Unresolved transitions must stay within the source")
        return self

    def intersect(self, cut: Interval):
        if cut.end_us > self.duration_us:
            raise ValueError("The requested interval extends past the shot map")
        for i, shot in enumerate(self.shots):
            start, end = max(shot.start_us, cut.start_us), min(shot.end_us, cut.end_us)
            if start < end:
                yield i, Interval(start_us=start, end_us=end)
            if shot.end_us >= cut.end_us:
                break
