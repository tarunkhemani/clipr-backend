"""Read the final clip card and freeze an owner's exact per-delivery approval."""
import sqlalchemy as sa
from pydantic import TypeAdapter

from app.domain.base import utc_now
from app.domain.publishing_metadata import ApprovedMetadata, ApprovedReelCaption, ClipContext
from app.storage import tables as t
from app.storage.repository import StoreError
from app.storage.resource_service import time_us

APPROVAL = TypeAdapter(ApprovedMetadata | ApprovedReelCaption)


def approved_record():
    m, e = t.publishing_metadata, t.publishing_edits
    latest = sa.select(e.c.record).where(e.c.delivery_id == m.c.delivery_id).order_by(
        e.c.id.desc()).limit(1).correlate(m).scalar_subquery()
    return sa.func.coalesce(latest, m.c.record).label("record")


class PublishingMetadata:
    def __init__(self, repository, *, clock=utc_now):
        self.engine, self.clock = repository.engine, clock

    def context(self, delivery_id, *, language, transcript=""):
        """Use only this result's card and an optional excerpt supplied by the owner."""
        d, b, q = t.publishing_deliveries, t.publishing_batches, t.job_queue
        with self.engine.connect() as db:
            row = db.execute(sa.select(d.c.asset_id, q.c.results).select_from(
                d.join(b, d.c.batch_id == b.c.id).join(q, q.c.job_id == b.c.job_id))
                .where(d.c.id == delivery_id)).one_or_none()
        if row:
            for card in (row.results or {}).get("render", {}).get("data", {}).get("clips", []):
                if isinstance(card, dict) and card.get("asset_id") == row.asset_id:
                    return ClipContext(title=card.get("title", ""), hook=card.get("hook", ""),
                                       transcript=transcript, language=language)
        raise StoreError("clip_context_missing", "Review the clip and enter the text manually.", 409)

    def approve(self, delivery_id, metadata, *, confirmed):
        """Called only after a trusted owner review. Batch consent remains independently required."""
        if confirmed is not True:
            raise StoreError("approval_required", "Confirm the exact text and visibility first.", 409)
        record = ApprovedMetadata.model_validate(metadata).model_dump(mode="json")
        d, x, m = t.publishing_deliveries, t.publishing_dispatch, t.publishing_metadata
        with self.engine.begin() as db:
            db.exec_driver_sql("BEGIN IMMEDIATE")
            row = db.execute(sa.select(d.c.state, x.c.error_code, x.c.claim_id, x.c.operation_id)
                .select_from(d.outerjoin(x)).where(d.c.id == delivery_id)).one_or_none()
            previous = db.scalar(sa.select(approved_record()).where(m.c.delivery_id == delivery_id))
            if previous == record:
                return
            held = row and row.state == "needs_review" and row.error_code == "metadata_required"
            if (not row or previous or row.claim_id or row.operation_id or
                    (not held and row.state not in {"preparing", "queued", "paused"})):
                raise StoreError("approval_conflict", "The delivery cannot accept new metadata.", 409)
            db.execute(m.insert().values(delivery_id=delivery_id, approved_us=time_us(self.clock()), record=record))
            if held:
                db.execute(d.update().where(d.c.id == delivery_id).values(state="queued"))
                db.execute(x.update().where(x.c.delivery_id == delivery_id).values(error_code=None))

    def approved(self, delivery_id):
        m = t.publishing_metadata
        with self.engine.connect() as db:
            record = db.scalar(sa.select(approved_record()).where(m.c.delivery_id == delivery_id))
        return APPROVAL.validate_python(record) if record is not None else None
