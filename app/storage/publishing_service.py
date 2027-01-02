"""Journal validated render outputs and reserve hourly slots without provider calls."""
from copy import deepcopy
from datetime import timedelta

import sqlalchemy as sa
from sqlalchemy.dialects.sqlite import insert

from app.domain.base import utc_now
from app.domain.publishing import (AccountReservation, FinalClip, FinishedClips, PlannedDelivery,
                                   PublishingAccount, PublishingHold, PublishingInstruction, plan_publication,
                                   reschedule_account)
from app.domain.records import Asset
from app.domain.youtube import linked_video
from app.storage import tables as t
from app.storage.publishing_originals import declared_original, original_identity, source_key
from app.storage.publishing_staging import (DEFAULT_STAGING_BYTES, TERMINAL_DELIVERIES, protection_limit,
                                            reserved_bytes, slot_deadline)
from app.storage.repository import StoreError
from app.storage.resource_service import time_us
from app.storage.retention_service import from_us
from app.storage.youtube_limits import upload_room

# Give the local queue time to recover while bounding temporary disk protection.
STAGING_HOLD = timedelta(hours=1)
MINUTE_US = 60_000_000
CLOSED = ("cancelled", "failed")


def connected(connection, owner, account):
    a = t.publishing_accounts.c
    return connection.scalar(sa.select(a.account_id).where(a.owner_id == owner,
        a.platform == account.platform, a.account_id == account.account_id)) is not None


def instagram_control(connection, sequence):
    controls = t.instagram_queue_controls
    return connection.scalar(sa.select(controls.c.state).where(controls.c.sequence == sequence))


def save_intent(connection, job_id, request, instruction):
    binding = instruction.instagram or instruction.simulation
    if binding:
        for account in authorized_accounts(instruction):
            if not connected(connection, binding.owner_id, account):
                raise StoreError("account_changed", "The connected account changed. Refresh and confirm again.", 409)
    connection.execute(t.publishing_intents.insert().values(job_id=job_id,
        source_job_id=None if instruction.instagram else request.source_job_id,
        request=request.model_dump(mode="json"), instruction=instruction.model_dump(mode="json")))


def authorized_accounts(instruction):
    if not instruction.enabled or not instruction.source_eligible or instruction.review_first:
        return ()
    return tuple(destination.account for destination in instruction.destinations if destination.authorized)


def instagram_source_approved(connection, job_id, binding):
    if connection.scalar(sa.text("SELECT 1 FROM sqlite_master WHERE name = 'clip_posts_v1'")):
        # The owner confirmed the rights to this finished clip itself.
        posted = connection.scalar(sa.select(t.clip_posts.c.media_sha256).where(
            t.clip_posts.c.job_id == job_id, t.clip_posts.c.sequence == binding.sequence))
        if posted is not None:
            return binding.original is not None and binding.original.sha256 == posted
    if binding.original is not None:
        original = declared_original(connection, binding.owner_id, source_key(binding.link))
        return original is not None and original_identity(original) == binding.original
    queue = t.job_queue
    imported = connection.scalar(sa.select(queue.c.results["import"]).where(queue.c.job_id == job_id))
    if not imported or imported["errors"]:
        return False
    asset_ids = imported["artifact_ids"]
    if len(asset_ids) != 1 or imported["data"].get("source_asset_id") != asset_ids[0]:
        return False
    assets = t.assets
    provenance = assets.c.record["provenance"]
    return bool(connection.scalar(sa.select(assets.c.id).where(assets.c.id == asset_ids[0],
        provenance["origin"].as_string() == "provider", provenance["provider"].as_string() == linked_video(binding.link).site,
        provenance["source_identity"].as_string() == binding.link)))


def authorization_error(connection, operation, *, instagram_owner=None):
    """Recheck the saved intent both when arming a claim and immediately before provider writes."""
    intents, batches, deliveries = t.publishing_intents, t.publishing_batches, t.publishing_deliveries
    intent = connection.execute(sa.select(intents.c.instruction, intents.c.job_id).select_from(intents.join(batches)
        .join(deliveries, deliveries.c.batch_id == batches.c.id)).where(deliveries.c.id == operation.delivery_id)).one_or_none()
    if not intent:
        return "destination_not_authorized"
    instruction = PublishingInstruction.model_validate(intent.instruction)
    if operation.account not in authorized_accounts(instruction):
        return "destination_not_authorized"
    if instagram_owner is not None or instruction.instagram:
        binding = instruction.instagram
        if binding is None or binding.owner_id != instagram_owner:
            return "instagram_sending_disabled"
        if instagram_control(connection, binding.sequence) in {"paused", "cancelled"}:
            return "batch_paused"
        if not connected(connection, binding.owner_id, operation.account):
            return "account_unavailable"
        if not instagram_source_approved(connection, intent.job_id, binding):
            return "source_ineligible"
        metadata = t.publishing_metadata.c
        if not connection.scalar(sa.select(metadata.delivery_id).where(metadata.delivery_id == operation.delivery_id,
                metadata.approved_us >= binding.approved_us)):
            return "metadata_required"
        return None
    binding = instruction.simulation
    if binding:
        originals = t.publishing_originals.c
        if not connected(connection, binding.owner_id, operation.account):
            return "account_unavailable"
        if not connection.scalar(sa.select(originals.asset_id).where(
                originals.asset_id == binding.original_id, originals.owner_id == binding.owner_id)):
            return "source_ineligible"
        if not connection.scalar(sa.select(t.publishing_metadata.c.delivery_id).where(
                t.publishing_metadata.c.delivery_id == operation.delivery_id)):
            return "metadata_required"
    return None


def clip_names(connection, job_id):
    """The title and the opening words of each finished clip."""
    queue = t.job_queue.c
    results = connection.scalar(sa.select(queue.results).where(queue.job_id == job_id)) or {}
    cards = results.get("render", {}).get("data", {}).get("clips")
    return {card["asset_id"]: (card.get("title"), card.get("hook")) for card in (cards if isinstance(cards, list) else ())
            if isinstance(card, dict) and isinstance(card.get("asset_id"), str)}


def refused_by(connection, job_id):
    """The platform that does not take the copy of a finished clip, if the worker found one."""
    return connection.scalar(sa.select(t.job_queue.c.results["render"]["data"]["clips"][0]["refused_by"].as_string())
                             .where(t.job_queue.c.job_id == job_id))


def valid_clip_number(value):
    return type(value) is int and 0 < value <= 2_147_483_647


def capture_batch(connection, job):
    """Write the batch and byte holds with the terminal job and its download links."""
    render = next((stage for stage in job.stages if stage.name == "render" and stage.attempts), None)
    if render is None:
        return
    attempt_id = render.attempts[-1].id
    intents, batches = t.publishing_intents, t.publishing_batches
    intent = connection.scalar(sa.select(intents.c.instruction).where(intents.c.job_id == job.id,
        ~sa.exists().where(batches.c.id == attempt_id)))
    if intent is None:
        return
    queue = t.job_queue
    result = connection.scalar(sa.select(queue.c.results).where(queue.c.job_id == job.id)).get("render")
    if result is None:
        return
    asset_ids = set(job.artifact_ids) & set(result["artifact_ids"])
    journal = t.retention_objects
    assets = {row.id: Asset.model_validate(row.record) for row in connection.execute(sa.select(t.assets.c.id, t.assets.c.record)
        .where(t.assets.c.id.in_(asset_ids), ~sa.exists().where(journal.c.asset_id == t.assets.c.id,
            journal.c.state.in_(("deleting", "expired")))))}
    instruction = PublishingInstruction.model_validate(intent)
    captions = instruction.instagram.consent.metadata if instruction.instagram else None
    deadline = time_us(job.updated_at + STAGING_HOLD) if authorized_accounts(instruction) else None
    files, holds, seen_assets, seen_numbers, protected_checksums = [], [], set(), set(), set()
    cards = result["data"].get("clips")
    for card in cards if isinstance(cards, list) else ():
        if not isinstance(card, dict):
            holds.append(PublishingHold(reason="invalid_final_clip"))
            continue
        number, asset_id = card.get("clip_number"), card.get("asset_id")
        asset = assets.get(asset_id) if isinstance(asset_id, str) else None
        if (asset is None or not valid_clip_number(number) or asset_id in seen_assets or number in seen_numbers
                or (isinstance(captions, tuple) and number > len(captions))
                or asset.metadata.kind != "video" or asset.media_type != "video/mp4" or asset.provenance.origin != "derived"):
            holds.append(PublishingHold(reason="invalid_final_clip", clip_number=number if valid_clip_number(number) else None))
            continue
        seen_assets.add(asset_id)
        seen_numbers.add(number)
        # Nobody has heard or seen a clip that depends on sound or picture, so it waits for a person like a draft does.
        draft = card.get("selection_method") == "transcript_draft" or card.get("needs_media") is True
        protect = deadline is not None and not draft and asset.sha256 not in protected_checksums
        if protect:
            protected_checksums.add(asset.sha256)
        files.append(dict(batch_id=attempt_id, asset_id=asset_id, position=len(files), clip_number=number,
            sha256=asset.sha256, size_bytes=asset.size_bytes, is_draft=draft, protected_until_us=deadline if protect else None))
    if asset_ids - seen_assets and not holds:
        holds.append(PublishingHold(reason="invalid_final_clip"))
    failures = result["data"].get("failures")
    numbers = [item.get("clip_number") if isinstance(item, dict) else None
               for item in failures] if isinstance(failures, list) else []
    if job.state == "partial" and not numbers:
        numbers = [None]
    connection.execute(batches.insert().values(id=attempt_id,
        job_id=job.id, ready_us=time_us(job.updated_at), result_state=job.state, expanded_us=None,
        failed_clip_numbers=[number if valid_clip_number(number) else None for number in numbers],
        holds=[hold.model_dump(mode="json") for hold in holds]))
    if files:
        connection.execute(t.publishing_files.insert(), files)


def _reservations(connection, accounts, files, interval_minutes, now):
    if not accounts or not files:
        return ()
    r, d, f = t.publishing_reservations, t.publishing_deliveries, t.publishing_files
    after_slot = sa.func.coalesce(r.c.published_us, r.c.scheduled_us) + sa.func.max(r.c.interval_minutes, interval_minutes) * MINUTE_US
    rows = connection.execute(sa.select(r, d.c.state, f.c.asset_id, f.c.clip_number).join(d, d.c.id == r.c.delivery_id)
        .join(f, sa.and_(f.c.batch_id == d.c.batch_id, f.c.asset_id == d.c.asset_id)).where(
            sa.tuple_(r.c.platform, r.c.account_id).in_([(account.platform, account.account_id) for account in accounts]),
            sa.or_(r.c.sha256.in_({file.sha256 for file in files}), after_slot > now))).all()
    return tuple(_reservation(row) for row in rows)


def _reservation(row):
    return AccountReservation(delivery=PlannedDelivery(id=row.delivery_id,
        account=PublishingAccount(platform=row.platform, account_id=row.account_id),
        clip=FinalClip(asset_id=row.asset_id, clip_number=row.clip_number, sha256=row.sha256),
        scheduled_at=from_us(row.scheduled_us), interval_minutes=row.interval_minutes),
        published_at=from_us(row.published_us), closed=row.published_us is None and row.state in CLOSED)


def _close(connection, row, state, error, now_us):
    d, x, attempts = t.publishing_deliveries, t.publishing_dispatch, t.publishing_attempts
    if row.claim_id:
        record = connection.scalar(sa.select(attempts.c.record).where(attempts.c.id == row.claim_id))
        connection.execute(attempts.update().where(attempts.c.id == row.claim_id).values(
            finished_us=now_us, record={**record, "outcome": state, "error_code": error}))
    connection.execute(insert(x).values(delivery_id=row.delivery_id, error_code=error)
        .on_conflict_do_update(index_elements=[x.c.delivery_id], set_=dict(
            error_code=error, claim_id=None, worker_id=None, lease_expires_us=None)))
    connection.execute(d.update().where(d.c.id == row.delivery_id).values(state=state))


def move_pending_slots(connection, account, now, *, earliest=None, requested=None):
    """Move only this account's backlog, inside the same writer as claim/confirmation."""
    r, d, f = t.publishing_reservations, t.publishing_deliveries, t.publishing_files
    b, m, x, u = t.publishing_batches, t.publishing_media, t.publishing_dispatch, t.publishing_uploads
    target = sa.and_(r.c.platform == account.platform, r.c.account_id == account.account_id)
    last = sa.select(sa.func.max(r.c.published_us)).where(target).scalar_subquery()
    rows = connection.execute(sa.select(r, d.c.state, f.c.asset_id, f.c.clip_number, b.c.ready_us,
        m.c.id.label("media_id"), m.c.state.label("media_state"), m.c.retain_until_us,
        x.c.operation_id, x.c.error_code, x.c.claim_id, u.c.video_id)
        .join(d, d.c.id == r.c.delivery_id)
        .join(f, sa.and_(f.c.batch_id == d.c.batch_id, f.c.asset_id == d.c.asset_id))
        .join(b, b.c.id == d.c.batch_id)
        .outerjoin(m, sa.and_(m.c.batch_id == d.c.batch_id, m.c.asset_id == d.c.asset_id))
        .outerjoin(x, x.c.delivery_id == d.c.id).outerjoin(u, u.c.delivery_id == d.c.id)
        .where(target, sa.or_(r.c.published_us.is_(None), r.c.published_us == last))).all()
    occupied = frozenset(from_us(row.scheduled_us) for row in rows if row.state in CLOSED)
    active = [_reservation(row) for row in rows if row.state not in CLOSED]
    # A late provider receipt must still be checked against the slot that armed its operation.
    fixed = frozenset(row.delivery_id for row in rows if row.published_us is None
        and (row.operation_id or row.state in {"sending", "processing"} or row.error_code == "missing_operation"))
    old = {row.delivery_id: row for row in rows}
    now_us = time_us(now)
    uploaded = frozenset(row.delivery_id for row in rows if row.video_id)
    limited = upload_room(connection, account, now)

    def lost(delivery):
        """Why the private copy cannot serve this slot, or None."""
        row = old[delivery.id]
        if slot_deadline(time_us(delivery.scheduled_at)) > protection_limit(row.ready_us, account.platform):
            return "staging_window_exceeded"
        if row.media_state in {"deleting", "deleted"} or (row.media_state == "ready" and not (
                row.retain_until_us and row.retain_until_us > now_us)):
            return "staged_media_expired"

    while True:
        revised = reschedule_account(account, active, clock=lambda: earliest or now, occupied=occupied, requested=requested,
                                     fixed=fixed, uploads=limited and deepcopy(limited), uploaded=uploaded)
        # A Short that YouTube cannot take in time is left out, and the ones behind it move up.
        out = None if requested or account.platform != "youtube" else next(
            (item for item in revised if old[item.id].state != "needs_review" and lost(item) == "staging_window_exceeded"), None)
        if out is None:
            break
        _close(connection, old[out.id], "failed", "youtube_limit" if limited else "staging_window_exceeded", now_us)
        active = [item for item in active if item.delivery.id != out.id]
        occupied |= {from_us(old[out.id].scheduled_us)}
    # Moving backwards through the queue vacates later unique slots first.
    for delivery in reversed(revised):
        due = time_us(delivery.scheduled_at)
        row = old[delivery.id]
        deadline = slot_deadline(due)
        error = lost(delivery)
        if error and requested:
            raise StoreError("publishing_window", "The private copy cannot cover this schedule and its recovery window.", 409)
        if error and row.state != "needs_review":
            _close(connection, row, "needs_review", error, now_us)
        elif not error and row.media_state == "ready" and row.retain_until_us < deadline:
            connection.execute(m.update().where(m.c.id == row.media_id).values(retain_until_us=deadline))
        if due != row.scheduled_us:
            connection.execute(r.update().where(r.c.delivery_id == delivery.id).values(scheduled_us=due))
    return revised


class PublishingQueue:
    def __init__(self, repository, *, max_bytes=DEFAULT_STAGING_BYTES, clock=utc_now):
        self.repository, self.clock = repository, clock
        self.max_bytes = max_bytes

    def expand_next(self):
        """Reserve one pending batch, serializing concurrent expanders across processes."""
        if not self.repository.database.publishing_ready:
            return None
        batches, intents = t.publishing_batches, t.publishing_intents
        pending = sa.select(batches.c.id).where(batches.c.expanded_us.is_(None)).order_by(batches.c.ready_us, batches.c.id).limit(1)
        with self.repository.engine.connect() as connection:
            if connection.scalar(pending) is None:
                return None
        with self.repository.engine.begin() as connection:
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            batch_id = connection.scalar(pending)
            if batch_id is None:
                return None
            batch = connection.execute(sa.select(batches, intents.c.instruction).join(intents).where(
                batches.c.id == batch_id)).mappings().one()
            return self._expand(connection, batch)

    def _expand(self, connection, batch):
        now = self.clock()
        now_us = time_us(now)
        files = t.publishing_files
        batch_id = batch["id"]
        instruction = PublishingInstruction.model_validate(batch["instruction"])
        control, refusals = None, []
        if instruction.instagram:
            binding = instruction.instagram
            if self.repository.database.instagram_queue_controls_ready:
                control = instagram_control(connection, binding.sequence)
            if control == "cancelled":
                instruction = instruction.model_copy(update={"enabled": False})
            elif not instagram_source_approved(connection, batch["job_id"], binding):
                instruction = instruction.model_copy(update={"source_eligible": False})
            else:
                # One disconnected account must not hold back the other platform.
                instruction = instruction.model_copy(update={"destinations": tuple(
                    destination.model_copy(update={"authorized": connected(connection, binding.owner_id, destination.account)})
                    for destination in instruction.destinations)})
                if refused := refused_by(connection, batch["job_id"]):
                    refusals = [PublishingHold(reason="reel_not_accepted", account=destination.account)
                                for destination in instruction.destinations if destination.account.platform == refused]
                    instruction = instruction.model_copy(update={"destinations": tuple(
                        destination for destination in instruction.destinations if destination.account.platform != refused)})
        accounts = authorized_accounts(instruction)
        rows = connection.execute(sa.select(files).where(files.c.batch_id == batch_id).order_by(files.c.position)).all()
        protected_checksums = {row.sha256 for row in rows if row.protected_until_us and row.protected_until_us > now_us}
        clips, holds = [], [*(PublishingHold.model_validate(hold) for hold in batch["holds"]), *refusals]
        for row in rows:
            if accounts and not row.is_draft and row.sha256 not in protected_checksums:
                holds.append(PublishingHold(reason="staging_hold_expired", clip_number=row.clip_number))
                continue
            clips.append(FinalClip(asset_id=row.asset_id, clip_number=row.clip_number, sha256=row.sha256, is_draft=row.is_draft))
        outputs = FinishedClips(state=batch["result_state"], clips=tuple(clips), failed_clip_numbers=batch["failed_clip_numbers"])
        if clips and self.repository.database.publishing_dispatch_ready:
            for account in accounts:
                move_pending_slots(connection, account, now)
        rooms = [upload_room(connection, account, now, planned=True) for account in accounts
                 ] if self.repository.database.publishing_dispatch_ready else []
        uploads = next(filter(None, rooms), None)
        plan = plan_publication(instruction, outputs, _reservations(connection, accounts, clips,
            instruction.interval_minutes, now_us), clock=lambda: now, uploads=uploads)
        planned = plan.deliveries
        if planned and self.repository.database.publishing_media_ready:
            planned, limits = self._admit(connection, batch, rows, planned, now_us, limited=uploads is not None)
            holds.extend(limits)
        selected = {delivery.clip.asset_id for delivery in planned}
        if planned:
            # Review reserves the same slots and staged bytes but cannot be claimed.
            consent = instruction.simulation.consent if instruction.simulation else None
            review = consent and consent.review_first
            connection.execute(t.publishing_deliveries.insert(), [dict(id=delivery.id, batch_id=batch_id,
                asset_id=delivery.clip.asset_id, state="needs_review" if review else "paused" if control == "paused"
                else "preparing") for delivery in planned])
            if review:
                connection.execute(t.publishing_dispatch.insert(), [
                    dict(delivery_id=item.id, error_code="metadata_required") for item in planned])
            elif instruction.instagram or consent:
                names = clip_names(connection, batch["job_id"]) if instruction.instagram else {}
                connection.execute(t.publishing_metadata.insert(), [
                    dict(delivery_id=item.id, approved_us=instruction.instagram.approved_us if instruction.instagram else now_us,
                         record=(instruction.instagram.consent.record_for(item.account.platform, item.clip.clip_number,
                                                                          *names.get(item.clip.asset_id, ())) if instruction.instagram
                                 else consent.for_platform(item.account.platform)).model_dump(mode="json"))
                    for item in planned])
            connection.execute(t.publishing_reservations.insert(), [dict(delivery_id=delivery.id, platform=delivery.account.platform,
                account_id=delivery.account.account_id, sha256=delivery.clip.sha256, scheduled_us=time_us(delivery.scheduled_at),
                interval_minutes=delivery.interval_minutes) for delivery in planned])
        connection.execute(files.update().where(files.c.batch_id == batch_id, files.c.asset_id.not_in(selected),
            files.c.protected_until_us.is_not(None)).values(protected_until_us=None))
        batches = t.publishing_batches
        connection.execute(batches.update().where(batches.c.id == batch_id).values(expanded_us=now_us,
            holds=[hold.model_dump(mode="json") for hold in (*holds, *plan.holds)]))
        return batch_id

    def _admit(self, connection, batch, files, planned, now_us, *, limited):
        remaining = self.max_bytes - reserved_bytes(connection, now_us)
        sizes = {row.asset_id: row.size_bytes for row in files}
        accepted, holds, reserved = [], [], set()
        for delivery in planned:
            asset_id = delivery.clip.asset_id
            size = sizes[asset_id]
            reason = None
            platform = delivery.account.platform
            if slot_deadline(time_us(delivery.scheduled_at)) > protection_limit(batch["ready_us"], platform):
                reason = "youtube_limit" if limited and platform == "youtube" else "staging_window_exceeded"
            elif size > self.max_bytes:
                reason = "staging_file_too_large"
            elif asset_id not in reserved and size > remaining:
                reason = "staging_storage_full"
            if reason:
                holds.append(PublishingHold(reason=reason, clip_number=delivery.clip.clip_number, account=delivery.account))
                continue
            if asset_id not in reserved:
                remaining -= size
                reserved.add(asset_id)
            accepted.append(delivery)
        return accepted, holds
