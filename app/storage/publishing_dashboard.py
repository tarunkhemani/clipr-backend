"""Owner view of simulated deliveries. A control and its preconditions share a writer."""
from datetime import timedelta
from typing import Literal

import sqlalchemy as sa
from pydantic import AwareDatetime, StrictBool

from app.domain.base import Contract, Digest, utc_now
from app.domain.hashing import digest
from app.domain.publishing import PublishingAccount, PublishingInstruction
from app.domain.publishing_metadata import ApprovedMetadata
from app.storage import tables as t
from app.storage.publishing_dispatch import PublishingDispatch
from app.storage.publishing_metadata import approved_record
from app.storage.publishing_service import connected, move_pending_slots
from app.storage.publishing_staging import TERMINAL_DELIVERIES
from app.storage.repository import StoreError
from app.storage.resource_service import time_us
from app.storage.retention_service import from_us


class DeliveryChange(Contract):
    action: Literal["pause", "resume", "cancel", "edit", "reschedule", "reconcile"]
    version: Digest
    metadata: ApprovedMetadata | None = None
    confirmed: StrictBool = False
    scheduled_at: AwareDatetime | None = None


def conflict():
    return StoreError("delivery_changed", "Check the updated delivery before trying again.", 409)


def _rows(job_id):
    r, d, b, f = t.publishing_reservations, t.publishing_deliveries, t.publishing_batches, t.publishing_files
    x, m, media = t.publishing_dispatch, t.publishing_metadata, t.publishing_media
    reel, upload = t.publishing_reels, t.publishing_uploads
    return sa.select(r, d.c.state, d.c.asset_id, f.c.clip_number, x.c.error_code, x.c.claim_id, x.c.operation_id,
        x.c.next_attempt_us, x.c.post_id, approved_record(), media.c.retain_until_us, media.c.state.label("media_state"),
        media.c.error_code.label("media_error"), reel.c.permalink, reel.c.id.label("container"), upload.c.delivery_id.label("upload")
    ).select_from(r.join(d).join(f).join(b, b.c.id == d.c.batch_id)
        .outerjoin(x, x.c.delivery_id == d.c.id).outerjoin(m, m.c.delivery_id == d.c.id)
        .outerjoin(media, sa.and_(media.c.batch_id == d.c.batch_id, media.c.asset_id == d.c.asset_id))
        .outerjoin(reel, sa.and_(reel.c.delivery_id == d.c.id, reel.c.retired.is_(False)))
        .outerjoin(upload, upload.c.delivery_id == d.c.id)
    ).where(b.c.job_id == job_id).order_by(f.c.position, r.c.platform.desc())


def _binding(db, job_id, owner):
    intents = t.publishing_intents
    data = db.scalar(sa.select(intents.c.instruction).where(intents.c.job_id == job_id))
    binding = PublishingInstruction.model_validate(data).simulation if data else None
    return binding if binding and binding.owner_id == owner else None


def _account(row):
    return PublishingAccount(platform=row.platform, account_id=row.account_id)


def _item(db, binding, row, now):
    actions = []
    terminal = row.state in TERMINAL_DELIVERIES
    linked = connected(db, binding.owner_id, _account(row))
    expired = row.retain_until_us is not None and row.retain_until_us <= time_us(now)
    awaiting = row.state == "needs_review" and row.error_code == "metadata_required"
    if not terminal:
        if not row.operation_id and row.error_code != "missing_operation":
            actions.append("cancel")
            if row.state in ("queued", "retrying", "preparing"):
                actions.append("pause")
            if linked and not expired and row.media_state not in ("deleted", "deleting"):
                if not row.claim_id and (awaiting or row.state in ("preparing", "queued", "paused", "retrying")):
                    actions.append("reschedule")
                    if not row.container and not row.upload:
                        actions.append("edit")
        if linked and row.state == "paused" and (row.operation_id or not expired):
            actions.append("resume")
        if linked and row.operation_id and row.state == "needs_review":
            actions.append("reconcile")
    reason = row.error_code
    if not terminal:
        if not linked:
            reason = "account_unavailable"
        elif expired and not row.operation_id:
            reason = "staged_media_expired"
        elif row.media_error:
            reason = row.media_error
    link = None
    if row.state == "published" and row.post_id:
        link = row.permalink if row.platform == "instagram" else f"https://www.youtube.com/shorts/{row.post_id}"
    metadata = row.record or binding.consent.for_platform(row.platform).model_dump(mode="json")
    version = digest([row.delivery_id, row.state, row.scheduled_us, row.record, row.operation_id, row.error_code])
    return dict(id=row.delivery_id, version=version, asset_id=row.asset_id, clip_number=row.clip_number,
        platform=row.platform, account_id=row.account_id, state=row.state, reason=reason,
        scheduled_at=from_us(row.scheduled_us), published_at=from_us(row.published_us),
        next_attempt=from_us(row.next_attempt_us), retain_until=from_us(row.retain_until_us),
        in_flight=bool(row.operation_id) and not terminal, preparing=bool(row.claim_id and not row.operation_id),
        link=link, metadata=metadata, approved=row.record is not None, actions=actions)


class PublishingDashboard:
    def __init__(self, repository, owner, *, clock=utc_now):
        self.repository, self.owner, self.clock = repository, owner, clock

    def status(self, job_id):
        with self.repository.engine.connect() as db:
            db.exec_driver_sql("BEGIN")
            binding = _binding(db, job_id, self.owner)
            if not binding:
                return {"active": False}
            b = t.publishing_batches
            batches = db.execute(sa.select(b.c.holds, b.c.expanded_us).where(b.c.job_id == job_id)).all()
            paused = db.scalar(sa.select(t.publishing_control.c.paused).where(t.publishing_control.c.id == 1))
            now = self.clock()
            return dict(active=True, paused=paused, pending=not batches or any(b.expanded_us is None for b in batches),
                        holds=[hold for batch in batches for hold in batch.holds],
                        deliveries=[_item(db, binding, row, now) for row in db.execute(_rows(job_id))])

    def change(self, job_id, delivery_id, change):
        with self.repository.engine.begin() as db:
            db.exec_driver_sql("BEGIN IMMEDIATE")
            binding = _binding(db, job_id, self.owner)
            row = db.execute(_rows(job_id).where(t.publishing_deliveries.c.id == delivery_id)).one_or_none()
            if not binding or not row:
                raise StoreError("delivery_missing", "This delivery is unavailable.", 404)
            now = self.clock()
            item = _item(db, binding, row, now)
            if item["version"] != change.version or change.action not in item["actions"]:
                raise conflict()
            if change.action == "edit":
                self._edit(db, row, change, now)
            elif change.action == "reschedule":
                date = change.scheduled_at
                if not date or date <= now or date >= (item["retain_until"] or now + timedelta(days=1)):
                    raise StoreError("publishing_window", "Choose a future time before the file expires.", 409)
                revised = move_pending_slots(db, _account(row), now, requested=(delivery_id, date))
                if not revised or revised[0].scheduled_at != date:
                    raise StoreError("slot_conflict", "Leave the required gap after the previous post.", 409)
                for slot in revised:
                    media, d = t.publishing_media, t.publishing_deliveries
                    deadline = db.scalar(sa.select(media.c.retain_until_us).select_from(d.join(media,
                        sa.and_(d.c.batch_id == media.c.batch_id, d.c.asset_id == media.c.asset_id)))
                        .where(d.c.id == slot.id))
                    if deadline and time_us(slot.scheduled_at) >= deadline:
                        raise StoreError("publishing_window", "This would push a later post past its file expiry.", 409)
            else:
                PublishingDispatch(self.repository, clock=self.clock).change(delivery_id, change.action, transaction=db)
        return self.status(job_id)

    @staticmethod
    def _edit(db, row, change, now):
        if not change.confirmed or not change.metadata:
            raise StoreError("approval_required", "Confirm the exact text and visibility.", 409)
        if row.platform == "instagram" and change.metadata.visibility != "public":
            raise StoreError("reel_visibility", "Confirm public Reel visibility.", 409)
        m, x, d = t.publishing_metadata, t.publishing_dispatch, t.publishing_deliveries
        values = dict(record=change.metadata.model_dump(mode="json"), approved_us=time_us(now))
        if row.record:
            db.execute(t.publishing_edits.insert().values(delivery_id=row.delivery_id, **values))
        else:
            db.execute(m.insert().values(delivery_id=row.delivery_id, **values))
        if row.state == "needs_review":
            db.execute(x.update().where(x.c.delivery_id == row.delivery_id).values(error_code=None))
            db.execute(d.update().where(d.c.id == row.delivery_id).values(
                state="queued" if row.media_state == "ready" else "preparing"))
