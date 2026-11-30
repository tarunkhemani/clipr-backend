"""Immutable analysis derivatives; canonical source time is relative to media start."""
from bisect import bisect_right
from datetime import datetime
from fractions import Fraction
from typing import Annotated, Literal

from pydantic import Field, model_validator

from app.domain.base import Contract, Digest, Id, Rational, TimeUs, Versioned

MAX_FRAMES = 500_000
SignedTime = Annotated[int, Field(strict=True, ge=-9_007_199_254_740_991, le=9_007_199_254_740_991)]
FrameIndex = Annotated[int, Field(strict=True, ge=0, lt=MAX_FRAMES)]
FrameDuration = Annotated[int, Field(strict=True, gt=0, le=9_007_199_254_740_991)]


def round_fraction(value: Fraction) -> int:
    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


def mapped_source_indices(pts, time_base, origin_us, frame_rate, count):
    base, rate = time_base.fraction(), frame_rate.fraction()
    denominator = rate.numerator * 1_000_000 * base.numerator
    for frame in range(count):
        # An exact rational comparison expressed as an integer threshold.
        threshold = ((frame * rate.denominator * 1_000_000 + origin_us * rate.numerator) * base.denominator) // denominator
        yield max(0, bisect_right(pts, threshold) - 1)


class ProxySpec(Versioned):
    width: int = Field(default=640, strict=True, ge=64, le=1280)
    height: int = Field(default=640, strict=True, ge=64, le=1280)
    fit: Literal["contain", "cover"] = "contain"
    frame_rate: Rational = Field(default_factory=lambda: Rational(numerator=30, denominator=1))

    @model_validator(mode="after")
    def supported(self):
        if self.width % 2 or self.height % 2:
            raise ValueError("Proxy dimensions must be even")
        if not 1 <= self.frame_rate.fraction() <= 60:
            raise ValueError("Proxy frame rate must be between 1 and 60 fps")
        return self


class ProxyGeometry(Contract):
    source_width: int = Field(strict=True, gt=0)
    source_height: int = Field(strict=True, gt=0)
    source_sar: Rational
    rotation_degrees: Literal[0, 90, 180, 270]
    scaled_width: int = Field(strict=True, gt=0)
    scaled_height: int = Field(strict=True, gt=0)
    # Placement in the canvas: positive means padding; negative means cropping.
    offset_x: int = Field(strict=True)
    offset_y: int = Field(strict=True)


class FrameMap(Versioned):
    time_mapping: Literal["identity"] = "identity"
    audio_policy: Literal["timestamp_resample_pad_trim"] = "timestamp_resample_pad_trim"
    source_asset_id: Id
    proxy_asset_id: Id
    source_stream_index: int = Field(strict=True, ge=0)
    source_time_base: Rational
    source_origin_us: SignedTime
    source_duration_us: TimeUs
    source_pts: list[SignedTime] = Field(min_length=1, max_length=MAX_FRAMES)
    source_frame_duration_ticks: list[FrameDuration | None] = Field(min_length=1, max_length=MAX_FRAMES)
    proxy_frame_rate: Rational
    proxy_source_frames: list[FrameIndex] = Field(min_length=1, max_length=MAX_FRAMES)
    # Audio is synchronized to the same origin; source speed remains 1:1.
    audio_start_us: SignedTime | None = None
    audio_end_us: SignedTime | None = None
    source_video_end_us: SignedTime | None = None

    @model_validator(mode="after")
    def valid_map(self):
        if self.source_duration_us <= 0:
            raise ValueError("A frame map requires a positive source duration")
        if not 1 <= self.proxy_frame_rate.fraction() <= 60:
            raise ValueError("Proxy frame rate must be between 1 and 60 fps")
        if any(self.source_frame_time_us(index) >= self.source_duration_us for index in (0, len(self.source_pts) - 1)):
            raise ValueError("Source frames must start within the source content timeline")
        if len(self.source_pts) != len(self.source_frame_duration_ticks):
            raise ValueError("Every source frame needs its recorded duration or null")
        if any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in self.source_frame_duration_ticks if d is not None):
            raise ValueError("Recorded frame durations must be positive integer ticks")
        if any(b <= a for a, b in zip(self.source_pts, self.source_pts[1:])):
            raise ValueError("Source presentation timestamps must strictly increase")
        rate = self.proxy_frame_rate.fraction()
        expected_count = -(-self.source_duration_us * rate.numerator // (1_000_000 * rate.denominator))
        if len(self.proxy_source_frames) != expected_count:
            raise ValueError("Proxy frames must cover the source duration exactly to the next frame boundary")
        for source, expected in zip(self.proxy_source_frames, mapped_source_indices(self.source_pts,
                self.source_time_base, self.source_origin_us, self.proxy_frame_rate, expected_count)):
            if source != expected:
                raise ValueError("Proxy/source mapping disagrees with recorded source timestamps")
        return self

    def source_frame_time_us(self, index: int) -> int:
        return round_fraction(self.source_pts[index] * self.source_time_base.fraction() * 1_000_000) - self.source_origin_us

    def source_time_us(self, proxy_time_us: int) -> int:
        if isinstance(proxy_time_us, bool) or not isinstance(proxy_time_us, int) or not 0 <= proxy_time_us <= self.source_duration_us:
            raise ValueError("Proxy time is outside the source content; padded tail cannot define a cut")
        return proxy_time_us


class AnalysisProxy(Versioned):
    id: Id
    source_asset_id: Id
    proxy_asset_id: Id
    frame_map_asset_id: Id
    input_hash: Digest
    normalizer_version: str
    ffmpeg_version: str
    spec: ProxySpec
    geometry: ProxyGeometry
    source_origin_us: SignedTime
    time_mapping: Literal["identity"] = "identity"
    source_duration_us: TimeUs
    proxy_duration_us: TimeUs
    source_frame_count: int = Field(strict=True, gt=0, le=MAX_FRAMES)
    proxy_frame_count: int = Field(strict=True, gt=0, le=MAX_FRAMES)
    audio_state: Literal["present", "absent"]
    speech_state: Literal["not_analyzed", "unavailable"]
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime

    @model_validator(mode="after")
    def states(self):
        if (self.audio_state == "absent") != (self.speech_state == "unavailable"):
            raise ValueError("Speech is unavailable only when the source has no audio")
        if self.proxy_duration_us < self.source_duration_us:
            raise ValueError("Proxy must cover its source")
        return self
