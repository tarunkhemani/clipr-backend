"""Durable intake for approved Instagram links and offline publishing tests."""
from dataclasses import dataclass
from datetime import datetime, timezone

import sqlalchemy as sa
from pydantic import ValidationError

from app.domain.drafts import AcceptedInstagramLink, ClipDraft, InstagramQueueReceipt, InstagramQueueRequest, ProjectCreationRequest, QueuedSource
from app.domain.publishing import PublishingInstruction
from app.domain.youtube import linked_part, linked_video, whole_youtube
from app.media.youtube import require_part_length, require_site
from app.storage import tables as t
from app.storage.draft_service import DraftService
from app.storage.publishing_originals import (conflict, declared_original, draft_link, original_identity, save_original, source_key,
                                              source_link, validate_upload)
from app.storage.publishing_service import connected
from app.storage.repository import StoreError
from app.storage.resource_service import time_us

WAITING = ("waiting", "waiting_storage", "waiting_capacity")
STORAGE_ERRORS = {"job_disk_capacity", "job_storage_limit"}
ORIGINAL_ERRORS = {"publishing_original_required", "publishing_original_conflict",
                   "asset_missing", "asset_expired", "asset_changed"}
RECHECK_US = 60 * 1_000_000
MAX_CAPACITY_CHECKS = 24 * 60


@dataclass(frozen=True)
class IntakeReceipt:
    sequence: int
    state: str
    accepted_at: datetime
    job_id: str | None
    reason: str | None


def queued_source(link):
    if whole_youtube(link):
        return None
    video, part = linked_video(link), linked_part(link) or (None, None)
    return QueuedSource(site=video.site, url=video.url, start_seconds=part[0], end_seconds=part[1])


def receipt(row):
    accepted_at = datetime.fromtimestamp(row.accepted_us / 1_000_000, timezone.utc)
    if "approval" in row.request:
        link = AcceptedInstagramLink.model_validate(row.request)
        source = link.approval.source_url
        return InstagramQueueReceipt(sequence=row.sequence, project_id=row.project_id, revision=row.revision,
            video_id=linked_video(source).key, source=queued_source(source), consent=link.approval.consent, accepted_at=accepted_at,
            state=row.state, job_id=row.job_id, reason=row.reason)
    return IntakeReceipt(row.sequence, row.state, accepted_at, row.job_id, row.reason)


def _head(connection):
    queue = t.publishing_intake
    return connection.execute(sa.select(queue).where(queue.c.state.in_(WAITING))
                              .order_by(queue.c.sequence).limit(1)).one_or_none()


def _active_clips(connection, accepted_us):
    """Whether a clip job is running or came before this link. Links that came later do not delay it."""
    jobs = t.job_queue.c
    return connection.execute(sa.select(jobs.job_id).where(
        jobs.workflow == "clip_extraction", sa.or_(jobs.state == "running", sa.and_(
            jobs.state == "queued", jobs.enqueued_us <= accepted_us))).limit(1)).first() is not None


class PromotionChanged(Exception):
    """The worker's candidate lost its turn while its source was being checked."""


def require_turn(connection, sequence, now_us):
    head = _head(connection)
    if (head is None or head.sequence != sequence or
            (head.next_check_us is not None and head.next_check_us > now_us) or _active_clips(connection, head.accepted_us)):
        raise PromotionChanged()


def record_job(connection, sequence, job_id):
    queue = t.publishing_intake
    row = connection.execute(sa.select(queue).where(queue.c.sequence == sequence,
                                                   queue.c.state.in_(WAITING))).one_or_none()
    if row is None:
        raise PromotionChanged()
    intents = t.publishing_intents.c
    data = connection.scalar(sa.select(intents.instruction).where(intents.job_id == job_id))
    instruction = PublishingInstruction.model_validate(data) if data else PublishingInstruction()
    binding = instruction.instagram if "approval" in row.request else instruction.simulation
    if binding is None or binding.owner_id != row.owner_id:
        raise StoreError("idempotency_conflict", "This key already belongs to another submission.", 409)
    if instruction.instagram:
        link = AcceptedInstagramLink.model_validate(row.request)
        if (binding.sequence != sequence or binding.original != link.original
                or binding.consent != link.approval.consent):
            raise PromotionChanged()
    connection.execute(queue.update().where(queue.c.sequence == sequence)
                       .values(state="promoted", job_id=job_id, reason=None, next_check_us=None))
    # It keeps its place in front of links that were added after it.
    jobs = t.job_queue
    connection.execute(jobs.update().where(jobs.c.job_id == job_id, jobs.c.enqueued_us > row.accepted_us)
                       .values(enqueued_us=row.accepted_us))


class PublishingIntake:
    def __init__(self, queue):
        self.queue = queue
        self.repository = queue.repository

    def _owned(self, connection, owner_id, sequence, *, instagram_only=False):
        queue = t.publishing_intake
        row = connection.execute(sa.select(queue).where(queue.c.owner_id == owner_id,
                                                         queue.c.sequence == sequence)).one_or_none()
        if row is None or (instagram_only and "approval" not in row.request):
            raise StoreError("intake_missing", "Queued link not found.", 404)
        return row

    def get(self, owner_id, sequence, *, instagram_only=False):
        with self.repository.engine.connect() as connection:
            return receipt(self._owned(connection, owner_id, sequence, instagram_only=instagram_only))

    def list_instagram(self, owner_id, *, before=None):
        with self.repository.engine.connect() as connection:
            return [receipt(row) for row in self.instagram_rows(connection, owner_id, before=before)]

    @staticmethod
    def instagram_rows(connection, owner_id, *, before=None):
        queue = t.publishing_intake
        query = sa.select(queue).where(queue.c.owner_id == owner_id,
            sa.func.json_type(queue.c.request, "$.approval") == "object")
        if before is not None:
            query = query.where(queue.c.sequence < before)
        return connection.execute(query.order_by(queue.c.sequence.desc()).limit(100)).all()

    def recover_instagram(self, owner_id, project_id, client_id, key):
        queue = t.publishing_intake
        with self.repository.engine.connect() as connection:
            row = connection.execute(sa.select(queue).where(queue.c.owner_id == owner_id, queue.c.project_id == project_id,
                queue.c.client_id == client_id, queue.c.key == key,
                sa.func.json_type(queue.c.request, "$.approval") == "object")).one_or_none()
            if row is None:
                raise StoreError("intake_missing", "Queued link not found.", 404)
            return receipt(row)

    def cancel(self, owner_id, sequence, *, instagram_only=False):
        with self.queue.transaction() as connection:
            row = self._owned(connection, owner_id, sequence, instagram_only=instagram_only)
            if row.state in (*WAITING, "needs_original"):
                connection.execute(t.publishing_intake.update().where(t.publishing_intake.c.sequence == sequence)
                                   .values(state="cancelled", reason=None, next_check_us=None))
            elif row.state != "cancelled":
                raise StoreError("intake_not_waiting", "This request has left the intake queue.", 409)
            return receipt(self._owned(connection, owner_id, sequence))

    def attach_instagram(self, owner_id, sequence, asset_id, *, rights_confirmed, url=None):
        if rights_confirmed is not True:
            raise StoreError("publishing_rights_required", "Confirm your authority to publish the original.", 403)
        with self.repository.engine.connect() as connection:
            row = self._owned(connection, owner_id, sequence, instagram_only=True)
        link = AcceptedInstagramLink.model_validate(row.request)
        source = link.approval.source_url
        video_id = source_key(source)
        if url is not None and source_key(source_link(url)) != video_id:
            raise conflict()
        if row.state != "needs_original":
            return self._attachment_replay(row, link, asset_id)
        asset = validate_upload(self.repository, asset_id, source)
        with self.queue.transaction() as connection:
            row = self._owned(connection, owner_id, sequence, instagram_only=True)
            link = AcceptedInstagramLink.model_validate(row.request)
            if row.state != "needs_original":
                return self._attachment_replay(row, link, asset_id)
            self._check_account(connection, owner_id, link.approval)
            original = save_original(connection, owner_id, asset, video_id)
            saved = link.model_copy(update={"original": original}).model_dump(mode="json")
            queue = t.publishing_intake
            connection.execute(queue.update().where(queue.c.sequence == sequence)
                .values(request=saved, state="waiting", reason=None, next_check_us=None, checks=0))
            return receipt(self._owned(connection, owner_id, sequence))

    @staticmethod
    def _attachment_replay(row, link, asset_id):
        if row.state in (*WAITING, "promoted") and link.original and link.original.asset_id == asset_id:
            return receipt(row)
        raise StoreError("intake_not_waiting_for_original", "This link is not waiting for an original.", 409)

    def enqueue(self, owner_id, project_id, request):
        return self._enqueue(owner_id, project_id, ProjectCreationRequest.model_validate(request.model_dump(mode="json")))

    def enqueue_instagram(self, owner_id, project_id, request):
        request = InstagramQueueRequest.model_validate(request.model_dump(mode="json"))
        request = request.model_copy(update={"source_url": source_link(request.source_url)})
        return self._enqueue(owner_id, project_id, request)

    @staticmethod
    def _check_account(connection, owner_id, request):
        if not all(connected(connection, owner_id, account) for account in request.consent.accounts):
            raise StoreError("account_changed", "The connected account changed. Refresh and confirm again.", 409)

    def _enqueue(self, owner_id, project_id, request):
        from app.storage.job_service import saved_creation_hash, submission_identity

        if not owner_id:
            raise StoreError("publishing_owner_required", "Sign in as the publishing owner.", 403)
        instagram = isinstance(request, InstagramQueueRequest)
        client_id, key = submission_identity(request.client_id, request.idempotency_key)
        request_hash = saved_creation_hash(project_id, request)
        queue = t.publishing_intake
        with self.queue.transaction() as connection:
            prior = connection.execute(sa.select(queue).where(queue.c.owner_id == owner_id,
                queue.c.project_id == project_id, queue.c.client_id == client_id, queue.c.key == key)).one_or_none()
            if prior is not None:
                if prior.request_hash != request_hash:
                    raise StoreError("idempotency_conflict", "This queue key already identifies different input.", 409)
                return receipt(prior)
            if not instagram:
                publishing = request.publishing
                if (not publishing or not publishing.simulation
                        or tuple(destination.platform for destination in publishing.destinations) != ("instagram",)
                        or request.source_job_id or request.replacement_asset_id or request.selection_mode):
                    raise StoreError("intake_requires_simulated_link", "Queue a fresh Instagram simulation link.", 409)
            workspace = DraftService(self.repository)._get(connection, project_id)
            if workspace.project.current_revision != request.expected_revision:
                raise StoreError("revision_conflict", "Newer edits exist. Save the current draft first.", 409,
                                 current_revision=workspace.project.current_revision)
            draft = workspace.draft
            if not isinstance(draft, ClipDraft) or draft.source_asset_id:
                raise StoreError("intake_requires_link", "Queue a saved link for automatic clip creation.", 409)
            source = draft_link(draft)
            state, reason, saved = "waiting", None, request
            if instagram:
                self._check_account(connection, owner_id, request)
                # The owner confirms the part too: its clips are posted without anybody looking at them first.
                if source != request.source_url:
                    raise StoreError("publishing_link_changed", "Confirm the link in the saved draft.", 409)
                try:
                    options = draft.effective_options()
                except ValidationError as error:
                    raise StoreError("invalid_clip_preferences", "Choose a minimum clip length at or below the maximum.") from error
                captions = request.consent.metadata
                if isinstance(captions, tuple) and len(captions) != options.max_choices:
                    raise StoreError("caption_count_mismatch", "Approve one Reel caption for each requested clip.")
                binding = declared_original(connection, owner_id, source_key(source))
                saved = AcceptedInstagramLink(approval=request, draft=draft.model_copy(update={
                    "url": source, "part_start_seconds": None, "part_end_seconds": None}),
                    original=original_identity(binding) if binding else None)
                if binding is None and not request.consent.download_confirmed:
                    state, reason = "needs_original", "publishing_original_required"
                elif binding is None:
                    require_site(source)
                    require_part_length(source, self.queue.settings.import_max_duration_seconds)
            pending = connection.scalar(sa.select(sa.func.count()).select_from(queue).where(
                queue.c.state.in_((*WAITING, "needs_original"))))
            if pending >= self.queue.settings.local_max_pending_jobs:
                raise StoreError("intake_full", "The publishing intake queue is full.", 429, retryable=True)
            result = connection.execute(queue.insert().values(owner_id=owner_id, project_id=project_id,
                revision=request.expected_revision, client_id=client_id, key=key, request_hash=request_hash,
                request=saved.model_dump(mode="json"), state=state, reason=reason, accepted_us=time_us(self.queue.clock())))
            return receipt(self._owned(connection, owner_id, result.inserted_primary_key[0]))

    def promote_next(self):
        from app.storage.job_service import JobService

        if not self.repository.database.publishing_intake_ready:
            return None
        while True:
            with self.repository.engine.connect() as connection:
                head = _head(connection)
                if (head is None or (head.next_check_us is not None and head.next_check_us > time_us(self.queue.clock()))
                        or _active_clips(connection, head.accepted_us)):
                    return None
            instagram = "approval" in head.request
            jobs = JobService(self.repository, settings=self.queue.settings, publishing_owner=head.owner_id,
                              publishing_simulation=not instagram)
            jobs.queue.clock = self.queue.clock
            try:
                if instagram:
                    link = AcceptedInstagramLink.model_validate(head.request)
                    job = jobs.submit_instagram_link(head.project_id, link, sequence=head.sequence,
                                                     approved_us=head.accepted_us, request_hash=head.request_hash)
                else:
                    request = ProjectCreationRequest.model_validate(head.request)
                    job = jobs.submit_saved_creation(head.project_id, request, intake_sequence=head.sequence)
                # A replay may return an existing submission before the creation transaction.
                if self.get(head.owner_id, head.sequence).job_id is None:
                    with self.queue.transaction() as connection:
                        record_job(connection, head.sequence, job.id)
                return job.id
            except PromotionChanged:
                return None
            except StoreError as error:
                if self._defer(head, error):
                    return None

    def _defer(self, head, error):
        with self.queue.transaction() as connection:
            if _head(connection) != head or _active_clips(connection, head.accepted_us):
                return True
            state, next_check = "failed", None
            checks = head.checks
            if error.code in ORIGINAL_ERRORS:
                state = "needs_original"
            elif error.retryable and checks < MAX_CAPACITY_CHECKS:
                checks += 1
                state = "waiting_storage" if error.code in STORAGE_ERRORS else "waiting_capacity"
                next_check = time_us(self.queue.clock()) + RECHECK_US
            connection.execute(t.publishing_intake.update().where(t.publishing_intake.c.sequence == head.sequence)
                .values(state=state, reason=error.code, checks=checks, next_check_us=next_check))
            return next_check is not None
