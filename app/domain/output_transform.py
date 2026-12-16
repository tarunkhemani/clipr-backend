"""Rendition settings applied after the canonical source edit."""
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from app.domain.export import ExportSpec, ceil_fraction
from app.domain.timeline import Interval

SpeedRate = Literal["1/1", "5/4", "3/2", "2/1"]
NORMAL_RATE = "1/1"


@dataclass(frozen=True)
class OutputRates:
    clip_rate: SpeedRate = NORMAL_RATE
    gameplay_rate: SpeedRate = NORMAL_RATE


@dataclass(frozen=True)
class OutputClock:
    spec: ExportSpec
    clip_rate: SpeedRate = NORMAL_RATE

    @property
    def speed(self):
        return Fraction(self.clip_rate)

    @property
    def source_fps(self):
        return self.spec.frame_rate.fraction() / self.speed

    def frame_boundary(self, source_us):
        return ceil_fraction(Fraction(source_us, 1_000_000) * self.source_fps)

    @property
    def frame_count(self):
        return self.frame_boundary(self.spec.duration_us)

    @property
    def sample_count(self):
        return ceil_fraction(Fraction(self.spec.duration_us * self.spec.sample_rate, 1_000_000) / self.speed)

    def duration_us(self, has_audio):
        picture = Fraction(self.frame_count, 1) / self.spec.frame_rate.fraction()
        audio = Fraction(self.sample_count, self.spec.sample_rate) if has_audio else 0
        return ceil_fraction(max(picture, audio) * 1_000_000)


def output_time_us(source_us, speed):
    return ceil_fraction(Fraction(source_us, 1) / speed)


def retime_interval(interval, speed):
    start, end = (output_time_us(time, speed) for time in (interval.start_us, interval.end_us))
    return Interval(start_us=start, end_us=end) if start < end else None


def retime_captions(track, clock):
    if track is None or clock.clip_rate == NORMAL_RATE:
        return track
    speed = clock.speed
    groups = []
    for group in track.groups:
        interval = retime_interval(group.timeline, speed)
        if interval is None:
            continue
        words = []
        for word in group.words:
            timing = retime_interval(word.timeline, speed)
            if timing:
                words.append(word.model_copy(update={"timeline": timing}))
        # If a word collapses on the microsecond grid, retain the phrase text
        # and occurrence IDs with phrase timing.
        groups.append(group.model_copy(update={"timeline": interval,
            "words": words if len(words) == len(group.words) else []}))
    duration = output_time_us(track.duration_us, speed)
    return track.model_copy(update={"duration_us": duration, "groups": groups}) if groups else None
