"""Private observations measured against the original recording."""
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, StringConstraints, model_validator

from app.domain.base import Contract, Digest, Id, Rational, TimeUs
from app.domain.timeline import Interval


CLIP_EVIDENCE_VERSION = "clip-evidence-v1"
SUPPLIED_EVIDENCE_VERSION = "clip-evidence-v2"
YOUTUBE_COMMENTS_VERSION = "youtube-comments-fixture-v1"
YOUTUBE_CHAT_VERSION = "youtube-chat-fixture-v1"
YOUTUBE_REPLAY_SAMPLE_VERSION = "youtube-replay-sample-v1"
ADAPTER_VERSIONS = {
    "annotations": "local-annotations-v1",
    "youtube_replay": "youtube-replay-fixture-v1",
    "youtube_comments": YOUTUBE_COMMENTS_VERSION,
    "youtube_chat": YOUTUBE_CHAT_VERSION,
}
MAX_FIXTURE_BYTES = 64 * 1024
VideoId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{11}$")]
FixtureAvailability = Literal["available", "unavailable", "comments_disabled", "missing_credentials", "quota_exceeded"]


class EvidenceSource(Contract):
    model_config = ConfigDict(strict=True)

    source_asset_id: Id
    source_sha256: Digest
    video_id: VideoId | None = None
    clock: Literal["original_us"]
    duration_us: TimeUs = Field(gt=0)
    start_pts_us: int | None
    time_base: Rational | None

    @classmethod
    def for_asset(cls, asset, *, video_id=None):
        media = asset.metadata
        video = next((stream for stream in media.streams if stream.kind == "video" and not stream.attached_picture), None)
        return cls(source_asset_id=asset.id, source_sha256=asset.sha256, video_id=video_id,
                   clock="original_us", duration_us=media.duration_us, start_pts_us=media.start_us,
                   time_base=video.time_base if video else None)


class TimedObservation(Contract):
    model_config = ConfigDict(strict=True)

    interval: Interval
    kind: Literal["annotation", "replay_peak", "comment_cluster", "chat_reaction"]
    value: float = Field(ge=0, le=1, allow_inf_nan=False)
    unit: Literal["mark", "normalized_intensity"]
    precision_us: TimeUs = Field(gt=0)

    @model_validator(mode="after")
    def valid_measurement(self):
        if self.kind in {"annotation", "comment_cluster", "chat_reaction"} and (self.unit != "mark" or self.value != 1):
            raise ValueError("A timed mark must have unit mark and value 1")
        if self.kind == "replay_peak" and self.unit != "normalized_intensity":
            raise ValueError("A replay peak requires normalized intensity")
        return self


class EvidenceFixture(Contract):
    model_config = ConfigDict(strict=True)

    source: EvidenceSource
    adapter_version: Literal["local-annotations-v1", "youtube-replay-fixture-v1", YOUTUBE_REPLAY_SAMPLE_VERSION,
                             YOUTUBE_COMMENTS_VERSION, YOUTUBE_CHAT_VERSION]
    access: Literal["synthetic", "creator_owned"]
    retention: Literal["job"]
    availability: FixtureAvailability
    observations: list[TimedObservation] = Field(max_length=256)

    @model_validator(mode="after")
    def valid_observations(self):
        replay = self.adapter_version == ADAPTER_VERSIONS["youtube_replay"]
        comments = self.adapter_version == YOUTUBE_COMMENTS_VERSION
        if replay and (self.access != "synthetic" or not self.source.video_id):
            raise ValueError("Replay fixtures require synthetic observations and a canonical video ID")
        if self.adapter_version == YOUTUBE_REPLAY_SAMPLE_VERSION and not self.source.video_id:
            raise ValueError("A supplied replay sample requires a canonical video ID")
        if (comments or self.adapter_version == YOUTUBE_CHAT_VERSION) and not self.source.video_id:
            raise ValueError("YouTube observations require a canonical video ID")
        if not comments and self.availability not in {"available", "unavailable"}:
            raise ValueError("Comment availability requires the comments adapter")
        if self.availability != "available" and self.observations:
            raise ValueError("An unavailable fixture must be empty")
        expected_kind = {"local-annotations-v1": "annotation", "youtube-replay-fixture-v1": "replay_peak",
                         YOUTUBE_REPLAY_SAMPLE_VERSION: "replay_peak",
                         YOUTUBE_COMMENTS_VERSION: "comment_cluster", YOUTUBE_CHAT_VERSION: "chat_reaction"}[self.adapter_version]
        for observation in self.observations:
            if (observation.kind != expected_kind or observation.interval.end_us > self.source.duration_us
                    or observation.precision_us > self.source.duration_us):
                raise ValueError("Observation does not fit the adapter or source clock")
        return self
