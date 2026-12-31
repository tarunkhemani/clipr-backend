"""Durable container references. Signed fetch URLs stay entirely outside SQLite."""
from datetime import timedelta

import sqlalchemy as sa

from app.storage import tables as t
from app.storage.publishing_dispatch import ClaimLost
from app.storage.publishing_staging import TRANSFER_LEASE
from app.storage.publishing_uploads import PreparationJournal
from app.storage.resource_service import time_us
from app.storage.retention_service import from_us

reels = t.publishing_reels
FETCH_WINDOW = timedelta(minutes=3)


class ReelJournal(PreparationJournal):
    def __init__(self, repository, clock, *, instagram_owner=None):
        super().__init__(repository, "instagram", clock, instagram_owner=instagram_owner)

    def load(self, delivery_id):
        with self.engine.connect() as db:
            return db.execute(sa.select(reels).where(reels.c.delivery_id == delivery_id,
                reels.c.retired.is_(False))).one_or_none()

    def creations(self, delivery_id):
        with self.engine.connect() as db:
            return db.scalar(sa.select(sa.func.count()).select_from(reels).where(reels.c.delivery_id == delivery_id))

    def sent_before(self, delivery_id):
        """Uploads of this Reel that Instagram was already asked to make public."""
        a = t.publishing_attempts.c
        sent = sa.exists().where(a.delivery_id == delivery_id, a.record["action"].as_string() == "send")
        with self.engine.connect() as db:
            return db.scalars(sa.select(reels.c.container_id).where(reels.c.delivery_id == delivery_id, sent,
                reels.c.retired.is_(True), reels.c.ready_us.is_not(None), reels.c.container_id.is_not(None))).all()

    def sent_at(self, operation):
        a = t.publishing_attempts.c
        with self.engine.connect() as db:
            return from_us(db.execute(sa.select(a.started_us).where(
                a.delivery_id == operation.delivery_id, a.record["action"].as_string() == "send",
                a.record["operation_id"].as_string() == operation.id)).scalar_one_or_none())

    def begin(self, operation, object_id):
        """Fence even a crash before create returns. An async fetch outlives the RPC lease."""
        m, d = t.publishing_media, t.publishing_deliveries
        with self.engine.begin() as db:
            db.exec_driver_sql("BEGIN IMMEDIATE")
            self._current(db, operation)
            now = self.clock()
            expires = now + FETCH_WINDOW
            if not db.scalar(sa.select(m.c.id).join(d, sa.and_(m.c.batch_id == d.c.batch_id,
                    m.c.asset_id == d.c.asset_id)).where(d.c.id == operation.delivery_id, m.c.id == object_id,
                    m.c.state == "ready", m.c.retain_until_us >= time_us(expires))):
                return None
            db.execute(reels.insert().values(id=operation.claim_id, delivery_id=operation.delivery_id,
                                             created_us=time_us(now)))
            db.execute(t.publishing_transfers.insert().values(id=operation.claim_id, media_id=object_id,
                delivery_id=operation.delivery_id, expires_us=time_us(now + TRANSFER_LEASE)))
            return expires

    def update(self, operation, row_id, *, sending=False, end_fetch=False, **fields):
        with self.engine.begin() as db:
            db.exec_driver_sql("BEGIN IMMEDIATE")
            self._current(db, operation, sending=sending)
            if fields:
                target = reels.update().where(reels.c.id == row_id, reels.c.delivery_id == operation.delivery_id,
                                               reels.c.retired.is_(False), reels.c.media_id.is_(None))
                if db.execute(target.values(**fields)).rowcount != 1:
                    raise ClaimLost()
            if end_fetch:
                leases = t.publishing_transfers
                db.execute(leases.delete().where(leases.c.id == row_id, leases.c.delivery_id == operation.delivery_id))
