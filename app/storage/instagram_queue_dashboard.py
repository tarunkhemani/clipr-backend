"""Owner queue status and Reel controls. Reads and writes use consistent snapshots."""
from datetime import datetime
from typing import Literal

import sqlalchemy as sa
from pydantic import Field, StrictBool, field_validator

from app.domain.base import Contract, Digest, utc_now
from app.domain.drafts import AcceptedInstagramLink, InstagramQueueReceipt
from app.domain.publishing import PublishingInstruction
from app.domain.publishing_metadata import ApprovedMetadata, ApprovedReelCaption, CaptionText, typed_title
from app.domain.records import Job
from app.storage import tables as t
from app.storage.clip_posts import SimilarPost, post_for, repeats_of
from app.storage.publishing_dashboard import PublishingDashboard, _item, _rows, conflict
from app.storage.publishing_dispatch import OPEN_QUESTIONS, PublishingDispatch
from app.storage.publishing_intake import WAITING, receipt
from app.storage.publishing_service import connected, instagram_control, move_pending_slots
from app.storage.publishing_staging import TERMINAL_DELIVERIES
from app.storage.repository import StoreError
from app.storage.resource_service import time_us


ReelAction = Literal["cancel", "check", "posted", "missing", "repost"]


class PostedClip(Contract):
    """The finished clip behind an entry that is not a link."""
    title: str
    clip_number: int
    source_job_id: str


class ReelStatus(Contract):
    id: Digest
    version: Digest
    platform: Literal["youtube", "instagram"]
    clip_number: int
    state: str
    reason: str | None
    scheduled_at: datetime
    published_at: datetime | None
    retain_until: datetime | None = None
    next_attempt: datetime | None
    in_flight: bool
    preparing: bool
    link: str | None
    metadata: ApprovedReelCaption | ApprovedMetadata
    editable: bool
    repeats: list[SimilarPost] = Field(default=[], exclude_if=lambda value: not value)
    actions: list[ReelAction] = Field(default=[], exclude_if=lambda value: not value)


class InstagramQueueStatus(Contract):
    receipt: InstagramQueueReceipt
    position: int | None
    processing_state: str
    stage: str | None
    processing_reason: str | None
    subtitles: bool
    max_clips: int
    account_connected: bool
    reel_state: Literal["pending", "paused", "cancelled", "ready", "complete", "needs_review"]
    reel_actions: list[Literal["pause", "resume", "cancel"]]
    holds: list[str]
    clip: PostedClip | None = Field(default=None, exclude_if=lambda value: value is None)
    reels: list[ReelStatus]


class ReelQueueChange(Contract):
    action: Literal["pause", "resume", "cancel"]


class ReelCaptionChange(Contract):
    version: Digest
    metadata: ApprovedReelCaption
    title: str | None = Field(default=None, max_length=1000, exclude_if=lambda value: value is None,
        description="Only for a Short. Without it the Short keeps its title.")
    confirmed: StrictBool

    @field_validator("title")
    @classmethod
    def usable_title(cls, value):
        return None if value is None else typed_title(value)


class ReelAnswer(Contract):
    version: Digest
    action: ReelAction
    confirmed: StrictBool


def _actions(record, item, control, now):
    """What the owner can do about one Reel. The answers appear only once Clipr has stopped asking Instagram."""
    if item["state"] != "needs_review":
        return []
    if not record.operation_id and record.error_code not in OPEN_QUESTIONS:
        return ["cancel"] if "cancel" in item["actions"] else []
    actions = ["check"] if "reconcile" in item["actions"] else []
    actions += ["posted", "missing"]
    # A Short keeps its one saved upload. Only Instagram can check a retired upload before making another.
    if (item["platform"] == "instagram" and control is None and record.media_state == "ready" and record.retain_until_us > time_us(now)
            and record.error_code != "already_posted"):
        actions.append("repost")
    return actions


def _binding(db, row):
    intents = t.publishing_intents
    data = db.scalar(sa.select(intents.c.instruction).where(intents.c.job_id == row.job_id)) if row.job_id else None
    binding = PublishingInstruction.model_validate(data).instagram if data else None
    if binding and binding.owner_id == row.owner_id and binding.sequence == row.sequence:
        return binding
    return None


def _reels(db, row, binding, now):
    return [(record, _item(db, binding, record, now)) for record in db.execute(_rows(row.job_id))] if binding else []


def _can_control(pending, reels):
    return pending or any("cancel" in item["actions"] for _, item in reels)


class InstagramQueueDashboard:
    def __init__(self, intake, *, clock=utc_now):
        self.intake, self.clock = intake, clock

    def overview(self, owner, *, before=None):
        with self.intake.repository.engine.connect() as db:
            db.exec_driver_sql("BEGIN")
            rows = self.intake.instagram_rows(db, owner, before=before)
            q = t.publishing_intake.c
            waiting = db.scalars(sa.select(q.sequence).where(q.state.in_(WAITING)).order_by(q.sequence))
            positions = {sequence: index for index, sequence in enumerate(waiting, 1)}
            return [self._status(db, row, positions.get(row.sequence)) for row in rows]

    def _activity(self, db, row):
        job_data = db.scalar(sa.select(t.jobs.c.record).where(t.jobs.c.id == row.job_id)) if row.job_id else None
        job = Job.model_validate(job_data) if job_data else None
        batches = t.publishing_batches.c
        results = db.execute(sa.select(batches.expanded_us, batches.holds).where(batches.job_id == row.job_id)).all() if job else []
        pending = (row.state in (*WAITING, "needs_original") or (job and job.state in ("queued", "running"))
                   or any(batch.expanded_us is None for batch in results))
        return job, results, bool(pending)

    def _status(self, db, row, position):
        link = AcceptedInstagramLink.model_validate(row.request)
        account = all(connected(db, row.owner_id, account) for account in link.approval.consent.accounts)
        job, batches, pending = self._activity(db, row)
        control = instagram_control(db, row.sequence)
        now = self.clock()
        reels = _reels(db, row, _binding(db, row), now)
        adjustable = _can_control(pending, reels) and control != "cancelled"
        actions = []
        if adjustable:
            if control != "paused":
                actions.append("pause")
            elif account:
                actions.append("resume")
            actions.append("cancel")
        pending_reels = any(item["state"] not in TERMINAL_DELIVERIES for _, item in reels)
        holds = list(dict.fromkeys(hold["reason"] for batch in batches for hold in batch.holds))
        attention = any(reason in {"staging_storage_full", "staging_file_too_large", "staging_window_exceeded",
                                   "staging_hold_expired"} for reason in holds) or any(
            item["state"] == "needs_review" or item["reason"] == "staging_deadline_near" for _, item in reels)
        state = control or ("ready" if pending_reels else "pending" if pending else "complete")
        if attention and control != "cancelled":
            state = "needs_review"
        stage = next((s.name for s in job.stages if s.state in ("running", "waiting_retry", "pending", "failed")), None) if job else None
        reason = job.errors[0].code if job and job.errors else row.reason
        if job and job.outcome == "no_candidates":
            reason = job.outcome
        posted = post_for(db, row.sequence) if self.intake.repository.database.clip_posts_ready else None
        waiting_reels = [item for _, item in reels if item["state"] not in TERMINAL_DELIVERIES]
        repeats = repeats_of(db, row.owner_id, row.job_id, waiting_reels) if posted is not None or (
            waiting_reels and self.intake.repository.database.clip_posts_ready) else {}
        items = []
        for record, item in reels:
            payload = {name: item[name] for name in ReelStatus.model_fields if name not in {"editable", "actions", "repeats"}}
            items.append(ReelStatus(**payload, repeats=repeats.get(item["id"], []), actions=_actions(record, item, control, now),
                editable=control != "cancelled" and "edit" in item["actions"]))
        return InstagramQueueStatus(receipt=receipt(row), position=position, stage=stage,
            processing_state=("stopping" if job.cancel_requested_at and job.state == "running" else job.state) if job else row.state,
            processing_reason=reason, subtitles=link.draft.include_captions is not False, max_clips=link.draft.max_clips or 5,
            account_connected=account, reel_state=state, reel_actions=actions,
            holds=holds, reels=items, clip=PostedClip(title=posted.title, clip_number=posted.clip_number,
                source_job_id=posted.source_job_id) if posted else None)

    def change(self, owner, sequence, action):
        controls = t.instagram_queue_controls
        with self.intake.queue.transaction() as db:
            row = self.intake._owned(db, owner, sequence, instagram_only=True)
            status = self._status(db, row, None)
            previous = instagram_control(db, sequence)
            target = {"pause": "paused", "cancel": "cancelled", "resume": None}[action]
            if previous == target:
                return
            if action not in status.reel_actions:
                raise StoreError("reel_queue_changed", "Refresh the queue before changing its Reels.", 409)
            if previous:
                db.execute(controls.delete().where(controls.c.sequence == sequence))
            if target:
                db.execute(controls.insert().values(sequence=sequence, state=target))
            dispatch = PublishingDispatch(self.intake.repository, clock=self.clock)
            binding = _binding(db, row)
            now = self.clock()
            for _, item in _reels(db, row, binding, now):
                if action in item["actions"] and not item["in_flight"]:
                    dispatch.change(item["id"], action, transaction=db, reschedule=False)
            if action == "resume" and binding:
                for account in binding.consent.accounts:
                    move_pending_slots(db, account, now)

    def answer(self, owner, sequence, delivery_id, change):
        """Settle one Reel that holds up the others."""
        with self.intake.queue.transaction() as db:
            row = self.intake._owned(db, owner, sequence, instagram_only=True)
            binding = _binding(db, row)
            record = db.execute(_rows(row.job_id).where(t.publishing_deliveries.c.id == delivery_id)).one_or_none() if binding else None
            if record is None:
                raise StoreError("delivery_missing", "This delivery is unavailable.", 404)
            now = self.clock()
            item = _item(db, binding, record, now)
            if item["version"] != change.version or change.action not in _actions(record, item, instagram_control(db, sequence), now):
                raise conflict()
            if change.action != "check" and not change.confirmed:
                raise StoreError("confirmation_required", "Confirm your answer first.", 409)
            dispatch = PublishingDispatch(self.intake.repository, clock=self.clock)
            if change.action in {"cancel", "check"}:
                dispatch.change(delivery_id, {"check": "reconcile"}.get(change.action, "cancel"), transaction=db)
            else:
                dispatch.answer(delivery_id, change.action, transaction=db)

    def edit(self, owner, sequence, delivery_id, change):
        with self.intake.queue.transaction() as db:
            row = self.intake._owned(db, owner, sequence, instagram_only=True)
            binding = _binding(db, row)
            record = db.execute(_rows(row.job_id).where(t.publishing_deliveries.c.id == delivery_id)).one_or_none() if binding else None
            if record is None:
                raise StoreError("delivery_missing", "This delivery is unavailable.", 404)
            now = self.clock()
            item = _item(db, binding, record, now)
            if item["version"] != change.version or "edit" not in item["actions"] or instagram_control(db, sequence) == "cancelled":
                raise conflict()
            if item["platform"] == "youtube":
                # Only the words change. Who sees the Short and the answers for YouTube stay as they were approved.
                approved, caption = ApprovedMetadata.model_validate(item["metadata"]), change.metadata.reel_caption
                if len(caption.encode("utf-8")) > 5000:
                    raise StoreError("caption_too_long", "Shorten the caption to fit a YouTube description.", 422)
                text = CaptionText(title=change.title or approved.text.title, description=caption, reel_caption="", language=approved.text.language)
                change = change.model_copy(update={"metadata": approved.model_copy(update={"text": text})})
            PublishingDashboard._edit(db, record, change, now)
