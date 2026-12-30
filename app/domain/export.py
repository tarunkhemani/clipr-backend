"""The supported MP4 contract and exact conversions at render boundaries."""
from fractions import Fraction
import math
from typing import Literal

from pydantic import Field, field_validator, model_validator

from app.domain.base import Rational, Versioned


# New clips. The lower crf makes up for what the quicker preset loses. The defaults below stay as they are,
# because saved records and earlier clips rely on them.
NEW_CLIP_ENCODING = {"preset": "veryfast", "crf": 16}


def ceil_fraction(value: Fraction) -> int:
    return -(-value.numerator // value.denominator)


def seconds_text(time_us: int) -> str:
    if type(time_us) is not int or time_us < 0:
        raise ValueError("Time must be nonnegative integer microseconds")
    return f"{time_us // 1_000_000}.{time_us % 1_000_000:06d}"


class ExportSpec(Versioned):
    width: int = Field(default=1080, strict=True, ge=16, le=4096, multiple_of=2)
    height: int = Field(default=1920, strict=True, ge=16, le=4096, multiple_of=2)
    frame_rate: Rational = Field(default_factory=lambda: Rational(numerator=30, denominator=1))
    duration_us: int = Field(strict=True, gt=0, le=7_200_000_000)
    container: Literal["mp4"] = "mp4"
    video_codec: Literal["h264"] = "h264"
    pixel_format: Literal["yuv420p"] = "yuv420p"
    audio_codec: Literal["aac"] = "aac"
    sample_rate: Literal[44100, 48000] = 48000
    channels: Literal[1, 2] = 2
    crf: int = Field(default=18, strict=True, ge=0, le=35)
    preset: Literal["ultrafast", "veryfast", "fast", "medium"] = "fast"

    @field_validator("sample_rate", "channels", mode="before")
    @classmethod
    def integer_audio_settings(cls, value):
        if type(value) is not int:
            raise ValueError("Audio settings require integers")
        return value

    @model_validator(mode="after")
    def supported(self):
        if self.width % 2 or self.height % 2 or self.width * self.height > 8_847_360:
            raise ValueError("H.264 output needs even dimensions within the supported image area")
        if not 1 <= self.frame_rate.fraction() <= 60:
            raise ValueError("Output frame rate must be between 1 and 60 fps")
        if self.movie_timescale > 2_147_483_647:
            raise ValueError("The frame and audio rates exceed the supported MP4 time base")
        return self

    @property
    def movie_timescale(self) -> int:
        # MP4 edit-list durations otherwise round to milliseconds and can drop
        # the end of a final AAC packet. Represent both media grids exactly.
        return math.lcm(self.frame_rate.fraction().numerator, self.sample_rate)

    def frame_boundary(self, time_us: int) -> int:
        """First frame whose presentation time is at/after an edit boundary."""
        seconds_text(time_us)
        return ceil_fraction(Fraction(time_us, 1_000_000) * self.frame_rate.fraction())

    def sample_boundary(self, time_us: int) -> int:
        seconds_text(time_us)
        return ceil_fraction(Fraction(time_us * self.sample_rate, 1_000_000))

    @property
    def frame_count(self) -> int:
        return self.frame_boundary(self.duration_us)

    @property
    def sample_count(self) -> int:
        return self.sample_boundary(self.duration_us)

    @classmethod
    def from_sequence(cls, sequence, **encoding):
        return cls(width=sequence.width, height=sequence.height, frame_rate=sequence.frame_rate,
                   duration_us=sequence.duration_us, **encoding)
