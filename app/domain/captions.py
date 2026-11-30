"""Renderer input: occurrence identity and integer sequence time survive grouping."""
from pydantic import Field, model_validator

from app.domain.base import Contract, Id, Text, TimeUs, Versioned, unique
from app.domain.timeline import CaptionStyle, Interval, ProtectedArea


class CaptionToken(Contract):
    id: Id
    text: Text
    timeline: Interval


class CaptionGroup(Contract):
    id: Id
    text: Text
    timeline: Interval
    word_ids: list[Id] = Field(default_factory=list)
    # Empty means explicit phrase timing, never evenly distributed words.
    words: list[CaptionToken] = Field(default_factory=list, max_length=128)

    @model_validator(mode="after")
    def coverage(self):
        unique(self.word_ids, "caption occurrence IDs")
        if self.words:
            if self.word_ids != [w.id for w in self.words] or self.text != " ".join(w.text for w in self.words):
                raise ValueError("Timed caption words must match the displayed occurrences")
            if self.timeline.start_us != self.words[0].timeline.start_us or self.timeline.end_us != max(w.timeline.end_us for w in self.words):
                raise ValueError("Cue must retain its actual word boundaries")
            if any(b.timeline.start_us < a.timeline.start_us for a, b in zip(self.words, self.words[1:])):
                raise ValueError("Caption words must stay in occurrence order")
        return self


class TimedCaptionArea(Contract):
    """A saved canvas exclusion on the sequence clock."""

    timeline: Interval
    area: ProtectedArea


class CaptionTrack(Versioned):
    duration_us: TimeUs
    groups: list[CaptionGroup] = Field(min_length=1, max_length=10_000)
    style: CaptionStyle = Field(default_factory=CaptionStyle)
    protected_areas: list[ProtectedArea] = Field(default_factory=list, max_length=32)

    @model_validator(mode="after")
    def bounds(self):
        unique((g.id for g in self.groups), "caption cue IDs")
        unique((i for g in self.groups for i in g.word_ids), "caption occurrence IDs")
        if any(g.timeline.end_us > self.duration_us for g in self.groups):
            raise ValueError("Caption lies outside the sequence")
        if any(b.timeline.start_us < a.timeline.end_us for a, b in zip(self.groups, self.groups[1:])):
            raise ValueError("Caption groups must be ordered and non-overlapping")
        return self
