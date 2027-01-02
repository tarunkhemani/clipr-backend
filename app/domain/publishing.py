"""Plan clip deliveries from validated render results and an account queue snapshot."""

from bisect import insort
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal

from pydantic import AwareDatetime, ConfigDict, Field, StrictBool, StringConstraints, model_validator

from app.domain.base import Contract, Digest, Id, PositiveInt, TimeUs, unique
from app.domain.hashing import digest
from app.domain.hashtags import without_hashtags
from app.domain.publishing_metadata import ApprovedMetadata, ApprovedReelCaption, CaptionText, short_title
from app.domain.written_captions import WrittenCaption, written_caption
from app.domain.youtube import linked_part, linked_video, part_link, whole_youtube


class PublishingAccount(Contract):
    model_config = ConfigDict(frozen=True)

    platform: Literal["youtube", "instagram"]
    account_id: Annotated[str, StringConstraints(min_length=1, max_length=128, pattern=r"^\S+$")]


class InstagramAccount(PublishingAccount):
    platform: Literal["instagram"]


class YouTubeAccount(PublishingAccount):
    platform: Literal["youtube"]


class YouTubePost(Contract):
    """Shorts take the clip's own title and use the approved Reel caption as their description."""
    account: YouTubeAccount
    visibility: Literal["private", "unlisted", "public"]
    made_for_kids: StrictBool
    contains_synthetic_media: StrictBool


class InstagramConsent(Contract):
    """Owner approval for one queued link. It can post Reels, YouTube Shorts or both."""
    account: InstagramAccount | None = Field(default=None, exclude_if=lambda value: value is None)
    youtube: YouTubePost | None = Field(default=None, exclude_if=lambda value: value is None)
    rights_confirmed: StrictBool
    confirmed: StrictBool
    interval_minutes: int = Field(strict=True, ge=60, le=60)
    metadata: ApprovedReelCaption | WrittenCaption | Annotated[tuple[ApprovedReelCaption | WrittenCaption, ...], Field(min_length=1, max_length=5)]
    download_confirmed: StrictBool = Field(default=False, exclude_if=lambda value: not value)

    def for_clip(self, number: int, *names) -> ApprovedReelCaption:
        """The text for one clip. `names` is what the finished clip offers for a caption by Clipr, the best first."""
        # Render failures leave gaps. Never shift captions to the next successful Reel.
        caption = self.metadata[number - 1] if isinstance(self.metadata, tuple) else self.metadata
        return written_caption(*names, hashtags=caption.hashtags) if isinstance(caption, WrittenCaption) else caption

    @property
    def written(self) -> bool:
        """Whether Clipr writes any of the captions."""
        return any(isinstance(caption, WrittenCaption) for caption in (self.metadata if isinstance(self.metadata, tuple) else (self.metadata,)))

    @property
    def accounts(self) -> tuple[PublishingAccount, ...]:
        chosen = (self.account, self.youtube and self.youtube.account)
        return tuple(PublishingAccount(platform=a.platform, account_id=a.account_id) for a in chosen if a)

    def record_for(self, platform: str, number: int, title: str = "", hook: str = "") -> ApprovedReelCaption | ApprovedMetadata:
        caption = self.for_clip(number, title, hook)
        if platform != "youtube":
            return caption
        post = self.youtube
        return ApprovedMetadata(visibility=post.visibility, made_for_kids=post.made_for_kids,
            contains_synthetic_media=post.contains_synthetic_media,
            text=CaptionText(title=short_title(title, without_hashtags(caption.reel_caption), f"Clip {number}"),
                             description=caption.reel_caption, reel_caption="", language="en"))

    @model_validator(mode="after")
    def explicit_consent(self):
        if not self.accounts:
            raise ValueError("Choose Instagram, YouTube or both")
        captions = self.metadata if isinstance(self.metadata, tuple) else (self.metadata,)
        if self.youtube and any(len(caption.reel_caption.encode("utf-8")) > 5000 for caption in captions if isinstance(caption, ApprovedReelCaption)):
            raise ValueError("Shorten the caption to fit a YouTube description")
        if not self.rights_confirmed or not self.confirmed:
            raise ValueError("Confirm publishing rights and this batch")
        return self


class SimulationConsent(Contract):
    rights_confirmed: StrictBool
    confirmed: StrictBool
    reels_public: StrictBool
    review_first: StrictBool
    start_at: AwareDatetime | None = None
    interval_minutes: int = Field(strict=True, ge=1, le=1440)
    metadata: ApprovedMetadata

    def for_platform(self, platform):
        if platform == "instagram":
            return self.metadata.model_copy(update={"visibility": "public"})
        return self.metadata


class PublishingRequest(Contract):
    enabled: StrictBool = False
    destinations: tuple[PublishingAccount, ...] = Field(default=(), max_length=2)
    simulation: SimulationConsent | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def distinct_platforms(self):
        unique((account.platform for account in self.destinations), "publishing platforms")
        if self.enabled and not self.destinations:
            raise ValueError("Choose a destination before enabling publishing")
        if self.simulation:
            consent = self.simulation
            if not self.enabled or not consent.rights_confirmed or not consent.confirmed:
                raise ValueError("Confirm publishing rights and this batch")
            if consent.reels_public != any(a.platform == "instagram" for a in self.destinations):
                raise ValueError("Confirm public Reel visibility for Instagram")
        return self


class PublishingDestination(Contract):
    account: PublishingAccount
    # The caller has verified the owner's posting consent and destination requirements.
    authorized: StrictBool = False


class SimulationBinding(Contract):
    owner_id: str
    original_id: Id
    consent: SimulationConsent


class OriginalIdentity(Contract):
    asset_id: Id
    sha256: Digest
    authorized_us: TimeUs


class InstagramBinding(Contract):
    owner_id: str
    sequence: PositiveInt
    approved_us: TimeUs
    video_id: Annotated[str, StringConstraints(pattern=r"^([A-Za-z0-9_-]{11}|twitch:[1-9][0-9]{0,19}|kick:[0-9a-f-]{36})$")]
    source_url: str | None = Field(default=None, max_length=2048, exclude_if=lambda value: value is None,
        description="The link with its chosen part. Without it the source is the whole YouTube video named by video_id.")
    original: OriginalIdentity | None
    consent: InstagramConsent

    @property
    def link(self):
        return self.source_url or f"https://www.youtube.com/watch?v={self.video_id}"

    @model_validator(mode="after")
    def one_source(self):
        if self.source_url is None:
            if ":" in self.video_id:
                raise ValueError("A stream needs its link")
            return self
        video = linked_video(self.source_url)
        if (video.key != self.video_id or whole_youtube(self.source_url)
                or self.source_url != part_link(video.url, linked_part(self.source_url))):
            raise ValueError("The link must be the saved address of this video")
        return self

    @model_validator(mode="after")
    def source_approval(self):
        if self.original is None and not self.consent.download_confirmed:
            raise ValueError("Confirm authorized retrieval or attach the original")
        return self


class PublishingInstruction(Contract):
    simulation: SimulationBinding | None = Field(default=None, exclude_if=lambda value: value is None)
    instagram: InstagramBinding | None = Field(default=None, exclude_if=lambda value: value is None)
    enabled: StrictBool = False
    source_eligible: StrictBool = False
    review_first: StrictBool = False
    destinations: tuple[PublishingDestination, ...] = ()
    start_at: AwareDatetime | None = None
    interval_minutes: PositiveInt = 60

    @model_validator(mode="after")
    def distinct_destinations(self):
        unique((destination.account for destination in self.destinations), "publishing destinations")
        if self.instagram and (self.simulation or self.review_first or self.start_at is not None
                or self.interval_minutes != self.instagram.consent.interval_minutes
                or not all(destination.authorized for destination in self.destinations)
                or tuple(destination.account for destination in self.destinations) != self.instagram.consent.accounts):
            raise ValueError("The queue instruction must match the approved accounts and interval")
        return self


class FinalClip(Contract):
    clip_number: PositiveInt
    asset_id: Id
    sha256: Digest
    is_draft: StrictBool = False


class FinishedClips(Contract):
    state: Literal["queued", "running", "completed", "partial", "failed", "cancelled"]
    clips: tuple[FinalClip, ...] = ()  # In final results order.
    failed_clip_numbers: tuple[PositiveInt | None, ...] = ()


class PlannedDelivery(Contract):
    id: Digest
    account: PublishingAccount
    clip: FinalClip
    scheduled_at: AwareDatetime
    interval_minutes: PositiveInt


class AccountReservation(Contract):
    delivery: PlannedDelivery
    published_at: AwareDatetime | None = None
    # Cancelled or left out. It still names its file, but nobody waits for its slot.
    closed: bool = False


# A minute more than YouTube's 24 hours, because its clock is not ours.
UPLOAD_WINDOW = timedelta(hours=24, minutes=1)


class UploadRoom:
    """How many more videos a channel takes: at most `limit` in any 24 hours, and none before `opens`."""
    def __init__(self, times=(), *, limit=None, opens=None):
        self.times, self.limit, self.opens = sorted(times), limit, opens

    def after(self, due):
        if self.opens:
            due = max(due, self.opens)
        if self.limit and len(self.times) >= self.limit:
            due = max(due, self.times[-self.limit] + UPLOAD_WINDOW)
        return due

    def add(self, at):
        insort(self.times, at)


class PublishingHold(Contract):
    reason: Literal[
        "publishing_disabled", "job_not_publishable", "no_final_clips", "source_ineligible",
        "batch_needs_review", "no_destinations", "destination_not_authorized", "render_failed",
        "draft_needs_review", "already_reserved", "duplicate_file", "invalid_final_clip", "staging_hold_expired",
        "staging_storage_full", "staging_file_too_large", "staging_window_exceeded", "reel_not_accepted",
        "youtube_limit",
    ]
    clip_number: PositiveInt | None = None
    account: PublishingAccount | None = None


class PublishingPlan(Contract):
    deliveries: tuple[PlannedDelivery, ...] = ()
    holds: tuple[PublishingHold, ...] = ()


def _clock_utc(clock: Callable[[], datetime]) -> datetime:
    now = clock()
    if now.utcoffset() is None:
        raise ValueError("The publishing clock must return a timezone-aware time")
    return now.astimezone(timezone.utc)


def _after_reservation(reservation: AccountReservation, interval_minutes: int) -> datetime:
    anchor = reservation.published_at or reservation.delivery.scheduled_at
    gap = timedelta(minutes=max(interval_minutes, reservation.delivery.interval_minutes))
    return anchor.astimezone(timezone.utc) + gap


def plan_publication(
    instruction: PublishingInstruction,
    outputs: FinishedClips,
    reservations: Sequence[AccountReservation],
    *,
    clock: Callable[[], datetime],
    uploads: UploadRoom | None = None,
) -> PublishingPlan:
    """Propose new slots from the current queue, after applying any reschedule.

    All accounts share one time per clip. Only while YouTube limits the channel (`uploads`) do
    Shorts follow later in the same order, so that they never hold back the other account.

    The caller must read the snapshot and save the resulting slots atomically.
    """
    if not instruction.enabled:
        return PublishingPlan(holds=(PublishingHold(reason="publishing_disabled"),))

    holds = [PublishingHold(reason="render_failed", clip_number=number) for number in outputs.failed_clip_numbers]
    if outputs.state not in {"completed", "partial"}:
        return PublishingPlan(holds=(*holds, PublishingHold(reason="job_not_publishable")))
    if not outputs.clips:
        return PublishingPlan(holds=(*holds, PublishingHold(reason="no_final_clips")))
    if not instruction.source_eligible:
        return PublishingPlan(holds=(*holds, PublishingHold(reason="source_ineligible")))
    if instruction.review_first:
        return PublishingPlan(holds=(*holds, PublishingHold(reason="batch_needs_review")))
    if not instruction.destinations:
        return PublishingPlan(holds=(*holds, PublishingHold(reason="no_destinations")))

    accounts = []
    for destination in instruction.destinations:
        if destination.authorized:
            accounts.append(destination.account)
        else:
            holds.append(PublishingHold(reason="destination_not_authorized", account=destination.account))
    if not accounts:
        return PublishingPlan(holds=tuple(holds))

    due_at = _clock_utc(clock)
    if instruction.start_at is not None:
        due_at = max(due_at, instruction.start_at.astimezone(timezone.utc))
    reserved_files, taken = set(), set()
    free = dict.fromkeys(accounts, due_at)
    for reservation in reservations:
        delivery = reservation.delivery
        if delivery.account in accounts:
            reserved_files.add((delivery.account, delivery.clip.sha256))
            if reservation.closed:
                taken.add(delivery.scheduled_at)
            else:
                free[delivery.account] = max(free[delivery.account], _after_reservation(reservation, instruction.interval_minutes))
    later = {account for account in accounts if uploads and account.platform == "youtube"}
    due_at = max((free[account] for account in accounts if account not in later), default=due_at)

    seen_files = set()
    deliveries = []
    interval = timedelta(minutes=instruction.interval_minutes)
    for clip in outputs.clips:
        if clip.is_draft:
            holds.append(PublishingHold(reason="draft_needs_review", clip_number=clip.clip_number))
            continue
        if clip.sha256 in seen_files:
            holds.append(PublishingHold(reason="duplicate_file", clip_number=clip.clip_number))
            continue
        seen_files.add(clip.sha256)

        slot = []
        due_at = _unused(due_at, taken)
        for account in accounts:
            if (account, clip.sha256) in reserved_files:
                holds.append(PublishingHold(reason="already_reserved", clip_number=clip.clip_number, account=account))
                continue
            # A saved retry can copy identical bytes into a new asset record.
            delivery_id = digest(["publishing-delivery-v1", account.platform, account.account_id, clip.sha256])
            at = due_at
            if account in later:
                at = _unused(uploads.after(max(due_at, free[account])), taken)
                uploads.add(at)
                free[account] = at + interval
            slot.append(PlannedDelivery(id=delivery_id, account=account, clip=clip, scheduled_at=at,
                                        interval_minutes=instruction.interval_minutes))
        if slot:
            deliveries.extend(slot)
            due_at += interval
    return PublishingPlan(deliveries=tuple(deliveries), holds=tuple(holds))


def _unused(at, taken):
    # Closed slots still identify their original files in the journal.
    # Use the next free instant without adding another full gap.
    while at in taken:
        at += timedelta(microseconds=1)
    return at


def reschedule_account(
    account: PublishingAccount,
    reservations: Sequence[AccountReservation],
    *,
    clock: Callable[[], datetime],
    occupied: frozenset[datetime] = frozenset(),
    fixed: frozenset[str] = frozenset(),
    requested: tuple[str, datetime] | None = None,
    uploads: UploadRoom | None = None,
    uploaded: frozenset[str] = frozenset(),
) -> tuple[PlannedDelivery, ...]:
    """Space one account's pending deliveries after downtime or a late publication."""
    now = _clock_utc(clock)
    pending, published = [], []
    for reservation in reservations:
        if reservation.delivery.account != account:
            continue
        if reservation.published_at is None:
            pending.append(reservation.delivery)
        else:
            published.append(reservation)

    previous = max(published, key=lambda record: record.published_at.astimezone(timezone.utc), default=None)
    rescheduled = []
    before_target = requested is not None
    for delivery in sorted(pending, key=lambda item: item.scheduled_at.astimezone(timezone.utc)):
        if delivery.id in fixed or (before_target and delivery.id != requested[0]):
            previous = AccountReservation(delivery=delivery)
            if uploads and delivery.id not in uploaded:
                uploads.add(delivery.scheduled_at)
            continue
        before_target = False
        target = requested[1] if requested and requested[0] == delivery.id else delivery.scheduled_at
        due_at = max(now, target.astimezone(timezone.utc))
        if previous is not None:
            due_at = max(due_at, _after_reservation(previous, delivery.interval_minutes))
        new_upload = uploads and delivery.id not in uploaded
        due_at = _unused(uploads.after(due_at) if new_upload else due_at, occupied)
        if new_upload:
            uploads.add(due_at)
        delivery = delivery.model_copy(update={"scheduled_at": due_at})
        rescheduled.append(delivery)
        previous = AccountReservation(delivery=delivery)
    return tuple(rescheduled)
