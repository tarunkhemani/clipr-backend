"""Journal validated render outputs and reserve hourly slots without provider calls."""
from datetime import timedelta

import sqlalchemy as sa

from app.domain.base import utc_now
from app.domain.publishing import (AccountReservation, FinalClip, FinishedClips, PlannedDelivery,
                                   PublishingAccount, PublishingHold, PublishingInstruction, plan_publication,
                                   reschedule_account)
from app.domain.records import Asset
from app.storage import tables as t
from app.storage.repository import StoreError
from app.storage.resource_service import time_us
from app.storage.retention_service import from_us

# Give the local queue time to recover while bounding temporary disk protection.
STAGING_HOLD = timedelta(hours=1)
MINUTE_US = 60_000_000


def connected(connection, owner, account):
    a = t.publishing_accounts.c
    return connection.scalar(sa.select(a.account_id).where(a.owner_id == owner,
        a.platform == account.platform, a.account_id == account.account_id)) is not None


def save_intent(connection, job_id, request, instruction):
    if instruction.simulation:
        for account in authorized_accounts(instruction):
            if not connected(connection, instruction.simulation.owner_id, account):
                raise StoreError("account_changed", "The connected account changed. Refresh and confirm again.", 409)
    connection.execute(t.publishing_intents.insert().values(job_id=job_id, source_job_id=request.source_job_id,
        request=request.model_dump(mode="json"), instruction=instruction.model_dump(mode="json")))


def authorized_accounts(instruction):
    if not instruction.enabled or not instruction.source_eligible or instruction.review_first:
        return ()
    return tuple(destination.account for destination in instruction.destinations if destination.authorized)


def authorization_error(connection, operation):
    """Recheck the saved intent both when arming a claim and immediately before provider writes."""
    intents, batches, deliveries = t.publishing_intents, t.publishing_batches, t.publishing_deliveries
    intent = connection.scalar(sa.select(intents.c.instruction).select_from(intents.join(batches)
        .join(deliveries, deliveries.c.batch_id == batches.c.id)).where(deliveries.c.id == operation.delivery_id))
    if not intent:
        return "destination_not_authorized"
    instruction = PublishingInstruction.model_validate(intent)
    if operation.account not in authorized_accounts(instruction):
        return "destination_not_authorized"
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
                or asset.metadata.kind != "video" or asset.media_type != "video/mp4" or asset.provenance.origin != "derived"):
            holds.append(PublishingHold(reason="invalid_final_clip", clip_number=number if valid_clip_number(number) else None))
            continue
        seen_assets.add(asset_id)
        seen_numbers.add(number)
        draft = card.get("selection_method") == "transcript_draft"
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
    rows = connection.execute(sa.select(r, f.c.asset_id, f.c.clip_number).join(d, d.c.id == r.c.delivery_id)
        .join(f, sa.and_(f.c.batch_id == d.c.batch_id, f.c.asset_id == d.c.asset_id)).where(
            sa.tuple_(r.c.platform, r.c.account_id).in_([(account.platform, account.account_id) for account in accounts]),
            sa.or_(r.c.sha256.in_({file.sha256 for file in files}), after_slot > now))).all()
    return tuple(_reservation(row) for row in rows)


def _reservation(row):
    return AccountReservation(delivery=PlannedDelivery(id=row.delivery_id,
        account=PublishingAccount(platform=row.platform, account_id=row.account_id),
        clip=FinalClip(asset_id=row.asset_id, clip_number=row.clip_number, sha256=row.sha256),
        scheduled_at=from_us(row.scheduled_us), interval_minutes=row.interval_minutes),
        published_at=from_us(row.published_us))


def move_pending_slots(connection, account, earliest, *, requested=None):
    """Move only this account's backlog, inside the same writer as claim/confirmation."""
    r, d, f = t.publishing_reservations, t.publishing_deliveries, t.publishing_files
    target = sa.and_(r.c.platform == account.platform, r.c.account_id == account.account_id)
    last = sa.select(sa.func.max(r.c.published_us)).where(target).scalar_subquery()
    rows = connection.execute(sa.select(r, d.c.state, f.c.asset_id, f.c.clip_number)
        .join(d, d.c.id == r.c.delivery_id)
        .join(f, sa.and_(f.c.batch_id == d.c.batch_id, f.c.asset_id == d.c.asset_id))
        .where(target, sa.or_(r.c.published_us.is_(None), r.c.published_us == last))).all()
    occupied = frozenset(from_us(row.scheduled_us) for row in rows if row.state in {"cancelled", "failed"})
    active = [_reservation(row) for row in rows if row.state not in {"cancelled", "failed"}]
    revised = reschedule_account(account, active, clock=lambda: earliest, occupied=occupied, requested=requested)
    old = {row.delivery_id: row.scheduled_us for row in rows}
    # Moving backwards through the queue vacates later unique slots first.
    for delivery in reversed(revised):
        due = time_us(delivery.scheduled_at)
        if due != old[delivery.id]:
            connection.execute(r.update().where(r.c.delivery_id == delivery.id).values(scheduled_us=due))
    return revised


class PublishingQueue:
    def __init__(self, repository, *, clock=utc_now):
        self.repository, self.clock = repository, clock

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
        accounts = authorized_accounts(instruction)
        rows = connection.execute(sa.select(files).where(files.c.batch_id == batch_id).order_by(files.c.position)).all()
        protected_checksums = {row.sha256 for row in rows if row.protected_until_us and row.protected_until_us > now_us}
        clips, holds = [], [PublishingHold.model_validate(hold) for hold in batch["holds"]]
        for row in rows:
            if accounts and not row.is_draft and row.sha256 not in protected_checksums:
                holds.append(PublishingHold(reason="staging_hold_expired", clip_number=row.clip_number))
                continue
            clips.append(FinalClip(asset_id=row.asset_id, clip_number=row.clip_number, sha256=row.sha256, is_draft=row.is_draft))
        outputs = FinishedClips(state=batch["result_state"], clips=tuple(clips), failed_clip_numbers=batch["failed_clip_numbers"])
        plan = plan_publication(instruction, outputs, _reservations(connection, accounts, clips,
            instruction.interval_minutes, now_us), clock=lambda: now)
        selected = {delivery.clip.asset_id for delivery in plan.deliveries}
        if plan.deliveries:
            # Review reserves the same slots and staged bytes but cannot be claimed.
            consent = instruction.simulation.consent if instruction.simulation else None
            review = consent and consent.review_first
            connection.execute(t.publishing_deliveries.insert(), [dict(id=delivery.id, batch_id=batch_id,
                asset_id=delivery.clip.asset_id, state="needs_review" if review else "preparing") for delivery in plan.deliveries])
            if review:
                connection.execute(t.publishing_dispatch.insert(), [
                    dict(delivery_id=item.id, error_code="metadata_required") for item in plan.deliveries])
            elif consent:
                connection.execute(t.publishing_metadata.insert(), [
                    dict(delivery_id=item.id, approved_us=now_us,
                         record=consent.for_platform(item.account.platform).model_dump(mode="json"))
                    for item in plan.deliveries])
            connection.execute(t.publishing_reservations.insert(), [dict(delivery_id=delivery.id, platform=delivery.account.platform,
                account_id=delivery.account.account_id, sha256=delivery.clip.sha256, scheduled_us=time_us(delivery.scheduled_at),
                interval_minutes=delivery.interval_minutes) for delivery in plan.deliveries])
        connection.execute(files.update().where(files.c.batch_id == batch_id, files.c.asset_id.not_in(selected),
            files.c.protected_until_us.is_not(None)).values(protected_until_us=None))
        batches = t.publishing_batches
        connection.execute(batches.update().where(batches.c.id == batch_id).values(expanded_us=now_us,
            holds=[hold.model_dump(mode="json") for hold in (*holds, *plan.holds)]))
        return batch_id
