"""Validate and summarize a frozen replay graph on the original source clock."""
from dataclasses import dataclass
from itertools import groupby
from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from app.domain.base import Contract, TimeUs
from app.domain.clip_evidence import EvidenceFixture, EvidenceSource, TimedObservation, VideoId, YOUTUBE_REPLAY_SAMPLE_VERSION
from app.domain.timeline import Interval

MAX_REPLAY_BINS = 256
MAX_REPLAY_PEAKS = 3
REPLAY_SERIES_VERSION = "youtube-replay-bins-v1"
BASELINE_BINS = 3
MIN_PROMINENCE = 0.15


class ReplayBin(Interval):
    model_config = ConfigDict(strict=True)

    value: float = Field(ge=0, le=1, allow_inf_nan=False)


class ReplaySeries(Contract):
    model_config = ConfigDict(strict=True)

    version: Literal[REPLAY_SERIES_VERSION]
    video_id: VideoId
    duration_us: TimeUs = Field(gt=0)
    bins: list[ReplayBin] = Field(min_length=1, max_length=MAX_REPLAY_BINS)

    @model_validator(mode="after")
    def validate_clock(self):
        end_us = 0
        for item in self.bins:
            if item.start_us < end_us or item.end_us > self.duration_us:
                raise ValueError("Replay bins must be ordered, disjoint and within the source duration")
            end_us = item.end_us
        return self

    @classmethod
    def from_heatmap(cls, heatmap, *, video_id, duration_us):
        if not isinstance(heatmap, list) or not 1 <= len(heatmap) <= MAX_REPLAY_BINS:
            return None
        try:
            bins = []
            for item in heatmap:
                start, end = item["start_time"], item["end_time"]
                if not all(type(value) in (int, float) and 0 <= value <= duration_us / 1_000_000 for value in (start, end)):
                    return None
                bins.append(ReplayBin(start_us=round(start * 1_000_000), end_us=round(end * 1_000_000), value=item["value"]))
            return cls(version=REPLAY_SERIES_VERSION, video_id=video_id, duration_us=duration_us,
                       bins=sorted(bins, key=lambda item: item.start_us))
        except (KeyError, TypeError, ValueError, OverflowError):
            return None

    def cut(self, start_us, duration_us):
        """The same graph for a part of the video, on the clock of that part, or None when it has nothing there."""
        bins = [ReplayBin(start_us=max(0, item.start_us - start_us), end_us=min(duration_us, item.end_us - start_us), value=item.value)
                for item in self.bins if item.end_us > start_us and item.start_us < start_us + duration_us]
        return ReplaySeries(version=self.version, video_id=self.video_id, duration_us=duration_us, bins=bins) if bins else None


class SuppliedReplayGraph(Contract):
    """A separately supplied, job-retainable creator sample on the original clock."""

    model_config = ConfigDict(strict=True)
    adapter_version: Literal[YOUTUBE_REPLAY_SAMPLE_VERSION]
    access: Literal["creator_owned", "synthetic"]
    retention: Literal["job"]
    source: EvidenceSource
    series: ReplaySeries

    def evidence(self, *, part=None):
        """`part`: where the source begins in its video, and how long that video is. The graph is then of the whole video."""
        start_us, duration_us = part or (0, self.source.duration_us)
        if (self.series.video_id, self.series.duration_us) != (self.source.video_id, duration_us):
            raise ValueError("The replay graph does not match the source clock")
        series = self.series.cut(start_us, self.source.duration_us) if part else self.series
        return EvidenceFixture(source=self.source, adapter_version=self.adapter_version, access=self.access,
            retention=self.retention, availability="available", observations=replay_peaks(series) if series else [])


@dataclass(frozen=True)
class Peak:
    start_us: int
    end_us: int
    value: float
    precision_us: int
    prominence: float


def local_peaks(bins):
    first = 0
    for summit, plateau in groupby(bins, key=lambda item: item.value):
        end = first + sum(1 for _ in plateau)
        before, after = bins[max(0, first - BASELINE_BINS):first], bins[end:end + BASELINE_BINS]
        flanks = [flank for flank in (before, after) if flank]
        if (flanks and (not before or before[-1].value < summit) and (not after or after[0].value < summit)):
            baseline = max(min(item.value for item in flank) for flank in flanks)
            threshold = baseline + MIN_PROMINENCE
            if summit >= threshold:
                left, right = first, end
                while left > first - len(before) and bins[left - 1].value >= threshold:
                    left -= 1
                while right < end + len(after) and bins[right].value >= threshold:
                    right += 1
                yield Peak(bins[left].start_us, bins[right - 1].end_us, summit,
                           max(item.end_us - item.start_us for item in bins[left:right]), summit - baseline)
        first = end


def replay_peaks(series):
    # Gaps have no replay measurements and cannot establish a baseline.
    block, peaks = [], []
    for item in series.bins:
        if block and item.start_us != block[-1].end_us:
            peaks.extend(local_peaks(block))
            block = []
        block.append(item)
    peaks.extend(local_peaks(block))

    merged = []
    for peak in sorted(peaks, key=lambda item: item.start_us):
        if merged and peak.start_us <= merged[-1].end_us:
            prior = merged.pop()
            peak = Peak(prior.start_us, max(prior.end_us, peak.end_us), max(prior.value, peak.value),
                        max(prior.precision_us, peak.precision_us), max(prior.prominence, peak.prominence))
        merged.append(peak)
    strongest = sorted(merged, key=lambda item: (-item.prominence, -item.value, item.start_us))[:MAX_REPLAY_PEAKS]
    return [TimedObservation(interval=Interval(start_us=peak.start_us, end_us=peak.end_us), kind="replay_peak",
                             unit="normalized_intensity", value=peak.value, precision_us=peak.precision_us)
            for peak in sorted(strongest, key=lambda item: item.start_us)]
