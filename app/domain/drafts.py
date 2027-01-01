"""Creation input is saved independently of an accepted edit snapshot."""
from datetime import datetime
from typing import Annotated, Literal

from pydantic import AwareDatetime, ConfigDict, Field

from app.domain.base import ClientId, Contract, Id, PositiveInt, Text, Versioned
from app.domain.publishing import InstagramConsent, OriginalIdentity, PublishingRequest
from app.domain.records import Project

Voice = Literal["christopher", "guy", "ryan", "jenny", "aria", "sonia"]
Gameplay = Literal["gta", "subway"]
ClipStyle = Literal["best", "funny", "motivational", "interesting", "debate", "story", "custom"]

MAX_CLIP_SECONDS = 88
MAX_CLIPS = 5
DEFAULT_CLIP_AUDIENCE = "Interested newcomer with no prior knowledge of this recording"
FAN_CLIP_AUDIENCE = "People who already follow this creator and know internet culture"


def unset(value):
    return value is None


class ClipPreferences(Contract):
    gameplay: Gameplay | None = Field(default=None, exclude_if=unset)
    include_gameplay: bool | None = Field(default=None, strict=True, exclude_if=unset)
    include_captions: bool | None = Field(default=None, strict=True, exclude_if=unset)
    clip_style: ClipStyle | None = Field(default=None, exclude_if=unset)
    audience: str | None = Field(default=None, max_length=500, exclude_if=unset)
    about: str | None = Field(default=None, max_length=500, exclude_if=unset,
        description="What the video is and who is in it, in the owner's words.")
    spoken_language: Literal["en", "hi-en"] | None = Field(default=None, exclude_if=unset,
        description="What is spoken: only English, or Hindi with or without English. Without it each part is recognized by itself.")
    min_duration_seconds: int | None = Field(default=None, strict=True, ge=1, le=MAX_CLIP_SECONDS, exclude_if=unset)
    max_duration_seconds: int | None = Field(default=None, strict=True, ge=1, le=MAX_CLIP_SECONDS, exclude_if=unset)
    max_clips: int | None = Field(default=None, strict=True, ge=1, le=MAX_CLIPS, exclude_if=unset)

    def effective_options(self):
        from app.domain.dialogue import DialogueOptions
        return DialogueOptions(min_duration_us=(self.min_duration_seconds or 1) * 1_000_000,
            max_duration_us=(self.max_duration_seconds or MAX_CLIP_SECONDS) * 1_000_000,
            max_choices=self.max_clips or MAX_CLIPS)


class ClipDraft(ClipPreferences):
    kind: Literal["clips"] = "clips"
    url: str = Field(default="", max_length=2048)
    part_start_seconds: int | None = Field(default=None, strict=True, ge=0, le=99_999_999, exclude_if=unset,
        description="Where the part of the linked video begins. Without it a part begins with the video.")
    part_end_seconds: int | None = Field(default=None, strict=True, ge=0, le=99_999_999, exclude_if=unset,
        description="Where the part of the linked video ends. Without a start and an end the whole video is used.")
    source_asset_id: Id | None = Field(default=None, exclude_if=unset)
    file_mode: Literal["automatic"] | None = Field(default=None, exclude_if=unset,
        description="Remember the automatic clipping choice when reopening this file draft.")


class ClipRequest(ClipPreferences):
    model_config = ConfigDict(extra="ignore")
    youtube_url: str = Field(min_length=1, max_length=2048)


class TemplateDraft(Contract):
    kind: Literal["template"] = "template"
    topic: str = Field(default="", max_length=20_000)
    template: str = Field(default="random_facts", min_length=1, max_length=100)
    voice: Voice = "christopher"
    background_asset_id: Id | None = None


class StoryDraft(Contract):
    kind: Literal["story"] = "story"
    script: str = Field(default="", max_length=20_000)
    voice: Voice = "christopher"


CreationDraft = Annotated[ClipDraft | TemplateDraft | StoryDraft, Field(discriminator="kind")]


class ProjectWorkspace(Versioned):
    project: Project
    draft: CreationDraft
    draft_revision: PositiveInt | None = None
    save_id: Id | None = None
    saved_at: datetime | None = None


class DraftSave(Versioned):
    expected_revision: PositiveInt
    save_id: Id
    name: Text
    draft: CreationDraft


class ProjectCreationRequest(Versioned):
    expected_revision: PositiveInt
    client_id: ClientId = "local"
    idempotency_key: str = Field(min_length=1, max_length=128)
    source_job_id: Id | None = Field(default=None, exclude_if=unset)
    selection_mode: Literal["new_style", "transcribe_again"] | None = Field(default=None, exclude_if=unset,
        description="Run fresh clip selection with the retained source and analysis from source_job_id, "
                    "or with the retained source and a new transcript.")
    replacement_asset_id: Id | None = Field(default=None, exclude_if=unset)
    file_mode: Literal["automatic"] | None = Field(default=None, exclude_if=unset,
        description="Find clips automatically in the uploaded video attached to this clip draft.")
    publishing: PublishingRequest | None = Field(default=None, exclude_if=unset,
        description="Opt in for this submission with specific destination account IDs.")


class InstagramQueueRequest(Versioned):
    expected_revision: PositiveInt
    client_id: ClientId = "local"
    idempotency_key: str = Field(min_length=1, max_length=128)
    source_url: str = Field(min_length=1, max_length=2048)
    consent: InstagramConsent


class AcceptedInstagramLink(Contract):
    approval: InstagramQueueRequest
    draft: ClipDraft
    original: OriginalIdentity | None = None


class QueuedSource(Contract):
    site: Literal["youtube", "twitch", "kick"]
    url: str
    start_seconds: int | None = Field(default=None, exclude_if=unset)
    end_seconds: int | None = Field(default=None, exclude_if=unset)


class InstagramQueueReceipt(Versioned):
    sequence: PositiveInt
    project_id: Id
    revision: PositiveInt
    video_id: str
    source: QueuedSource | None = Field(default=None, exclude_if=unset,
        description="The site, link and chosen part. Without it the source is the whole YouTube video named by video_id.")
    consent: InstagramConsent
    accepted_at: AwareDatetime
    state: Literal["waiting", "waiting_storage", "waiting_capacity", "needs_original", "promoted", "cancelled", "failed"]
    job_id: Id | None
    reason: str | None
