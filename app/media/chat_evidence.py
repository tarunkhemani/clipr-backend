"""Read a permitted video-relative archive and keep only neutral reaction marks."""

from statistics import median
from typing import Annotated, Literal
from unicodedata import normalize

from pydantic import ConfigDict, StringConstraints, model_validator

from app.domain.base import Contract, TimeUs
from app.domain.clip_evidence import YOUTUBE_CHAT_VERSION, EvidenceFixture, EvidenceSource, TimedObservation
from app.domain.strict_json import strict_json
from app.domain.timeline import Interval
from app.media.comment_evidence import HUMOR


BIN_US = 5_000_000
BASELINE_BINS = 12
MIN_PARTICIPANTS = 3
MAX_MARKS = 4
MAX_ARCHIVE_BYTES = 512 * 1024
MAX_RECORD_BYTES = 4096


class ArchiveHeader(Contract):
    model_config = ConfigDict(strict=True)

    adapter_version: Literal[YOUTUBE_CHAT_VERSION]
    source: EvidenceSource
    recording: Literal["completed"]
    access: Literal["synthetic", "creator_owned"]
    retention: Literal["job"]
    availability: Literal["available", "unavailable"]
    archive_span_us: Interval

    @model_validator(mode="after")
    def aligned(self):
        if not self.source.video_id:
            raise ValueError("Chat requires a canonical video ID")
        if self.archive_span_us != Interval(start_us=0, end_us=self.source.duration_us):
            raise ValueError("Chat must already cover the original video clock")
        return self


class ArchiveEvent(Contract):
    model_config = ConfigDict(strict=True)

    offset_us: TimeUs
    kind: Literal["message", "raid", "join", "subscription", "system"]
    sender: Literal["participant", "bot", "system"]
    participant_key: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] | None = None
    text: Annotated[str, StringConstraints(max_length=1024)] = ""


def read_records(stream):
    consumed = 0
    while raw := stream.readline(MAX_RECORD_BYTES + 1):
        consumed += len(raw)
        if len(raw) > MAX_RECORD_BYTES or consumed > MAX_ARCHIVE_BYTES:
            raise ValueError("Chat archive exceeds the fixture limits")
        yield strict_json(raw.decode("utf-8"))


def bin_counts(records, header):
    counts = {}
    raid_bins = set()
    last_offset = -1
    current_bin = -1
    participants = set()
    for row in records:
        event = ArchiveEvent.model_validate(row)
        if header.availability != "available" or not last_offset <= event.offset_us < header.source.duration_us:
            raise ValueError("Expected ordered chat offsets inside the original duration")
        last_offset = event.offset_us
        bin_number = last_offset // BIN_US
        if bin_number != current_bin:
            if participants:
                counts[current_bin] = len(participants)
                participants.clear()
            current_bin = bin_number
        if event.kind == "raid":
            raid_bins.update((bin_number, bin_number + 1, bin_number + 2))
        elif (event.kind == "message" and event.sender == "participant" and event.participant_key
              and HUMOR.search(normalize("NFKC", event.text))):
            participants.add(event.participant_key)
    if participants:
        counts[current_bin] = len(participants)
    return {number: count for number, count in counts.items() if number not in raid_bins}


def reaction_marks(counts, duration_us):
    ranked = []
    for number, count in counts.items():
        if count < MIN_PARTICIPANTS:
            continue
        prior = [counts.get(index, 0) for index in range(max(0, number - BASELINE_BINS), number)] or [0]
        typical = median(prior)
        deviation = median(abs(sample - typical) for sample in prior)
        if count > typical + 3 * deviation:
            ranked.append((typical - count, number))

    selected = sorted(ranked)[:MAX_MARKS]
    return [TimedObservation(interval=Interval(start_us=number * BIN_US,
                                               end_us=min((number + 1) * BIN_US, duration_us)),
                             kind="chat_reaction", value=1, unit="mark", precision_us=min(BIN_US, duration_us))
            for number in sorted(number for _, number in selected)]


def read_chat_evidence(stream):
    records = read_records(stream)
    header = ArchiveHeader.model_validate(next(records, None))
    counts = bin_counts(records, header)
    return EvidenceFixture(source=header.source, adapter_version=header.adapter_version, access=header.access,
                           retention=header.retention, availability=header.availability,
                           observations=reaction_marks(counts, header.source.duration_us))
