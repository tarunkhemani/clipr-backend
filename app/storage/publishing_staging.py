"""Stage one private object for all deliveries of a selected final MP4."""
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import re
from typing import Protocol

import sqlalchemy as sa

from app.domain.base import new_id, utc_now
from app.media.assets import sha256_file
from app.media.errors import MediaError
from app.storage import tables as t
from app.storage.repository import StoreError
from app.storage.resource_service import time_us
from app.storage.retention_service import from_us

STAGED_RETENTION = timedelta(hours=24)
STAGED_MAX_AGE = timedelta(hours=48)
# A Short may wait for YouTube's limit. The bucket deletes copies after three days, and a last transfer can take an hour more.
YOUTUBE_MAX_AGE = timedelta(hours=70)
RECOVERY_MARGIN = timedelta(hours=4)
DEFAULT_STAGING_BYTES = 2 * 1024**3
COPY_LEASE = timedelta(minutes=5)
RETRY_DELAY = timedelta(minutes=1)
TRANSFER_LEASE = timedelta(minutes=15)
TRANSFER_GRACE = timedelta(hours=1)
ORPHAN_GRACE = timedelta(hours=1)
TERMINAL_DELIVERIES = ("published", "failed", "cancelled")
TRANSFER_STATES = ("queued", "sending", "processing", "retrying")

media = t.publishing_media
files = t.publishing_files
deliveries = t.publishing_deliveries
transfers = t.publishing_transfers


@dataclass(frozen=True)
class ObjectReceipt:
    size_bytes: int
    sha256: str


class PrivateObjectStore(Protocol):
    """An isolated publishing namespace with bounded operations and atomic writes."""

    def head(self, object_id: str) -> ObjectReceipt | None:
        """Return verified object size and SHA-256, or None when absent."""
        ...

    def put_if_absent(self, object_id: str, source_path: Path, *, size_bytes: int, sha256: str) -> None:
        """Publish only complete, verified bytes. A conflicting write leaves the existing object intact."""
        ...

    def delete(self, object_id: str) -> None:
        """Delete the complete object if it exists."""
        ...

    def old_objects(self, before: datetime) -> Iterable[str]:
        """List object IDs in this namespace created before the cutoff."""
        ...


@dataclass(frozen=True)
class StagingStatus:
    state: str
    error: str | None = None
    retain_until: datetime | None = None


@dataclass(frozen=True)
class Transfer:
    id: str
    object_id: str
    expires_at: datetime


def _same_file(left, right):
    return sa.and_(left.c.batch_id == right.c.batch_id, left.c.asset_id == right.c.asset_id)


def _has_consumer(file):
    return sa.exists(sa.select(deliveries.c.id).where(_same_file(deliveries, file),
        deliveries.c.state.not_in(TERMINAL_DELIVERIES)))


def reserved_bytes(connection, now_us):
    """Count each selected file once, including pending copies and outstanding deletions."""
    return connection.scalar(sa.select(sa.func.coalesce(sa.func.sum(files.c.size_bytes), 0))
        .select_from(files.outerjoin(media, _same_file(files, media)))
        .where(sa.or_(media.c.state.in_(("copying", "ready", "deleting")),
            sa.and_(sa.or_(media.c.id.is_(None), media.c.state == "waiting"),
                files.c.protected_until_us > now_us, _has_consumer(files)))))


def protection_limit(ready_us, platform="youtube"):
    """How long a copy may be kept for a post on this platform. Both use one copy, so the longer time holds for the file."""
    age = YOUTUBE_MAX_AGE if platform == "youtube" else STAGED_MAX_AGE
    return ready_us + int(age.total_seconds() * 1_000_000)


def slot_deadline(scheduled_us):
    return scheduled_us + int(RECOVERY_MARGIN.total_seconds() * 1_000_000)


def _last_slot(batch_id, asset_id):
    reservations = t.publishing_reservations
    return sa.select(sa.func.max(reservations.c.scheduled_us)).select_from(reservations.join(deliveries)).where(
        deliveries.c.batch_id == batch_id, deliveries.c.asset_id == asset_id,
        deliveries.c.state.not_in(TERMINAL_DELIVERIES))


class PublishingStaging:
    def __init__(self, repository, store: PrivateObjectStore, *, max_bytes: int, clock=utc_now):
        if max_bytes <= 0:
            raise ValueError("Private publishing storage must have a positive byte limit")
        self.repository, self.store = repository, store
        self.max_bytes, self.clock = max_bytes, clock

    @contextmanager
    def _transaction(self):
        with self.repository.engine.begin() as connection:
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            yield connection

    def stage_next(self):
        """Copy or reconcile one selected file outside the SQLite writer lock."""
        if not self.repository.database.publishing_media_ready:
            return None
        with self._transaction() as connection:
            work = self._claim(connection)
        if work is None or work["claim_id"] is None:
            return work["object_id"] if work is not None else None

        object_id, claim_id = work["object_id"], work["claim_id"]
        try:
            error = self._copy(work)
        except OSError:
            now = self.clock()
            deadline = from_us(work["protected_until_us"])
            if deadline is not None and now < deadline + COPY_LEASE:
                with self._transaction() as connection:
                    connection.execute(media.update().where(media.c.id == object_id, media.c.claim_id == claim_id)
                        .values(process_after_us=time_us(min(now + RETRY_DELAY, deadline + COPY_LEASE)), claim_id=None,
                                error_code="staging_store_unavailable"))
                return object_id
            error = "staging_hold_expired"

        with self._transaction() as connection:
            row = connection.execute(sa.select(media).where(media.c.id == object_id,
                media.c.claim_id == claim_id)).mappings().one_or_none()
            if row is not None:
                if error is not None:
                    self._stop(connection, work, error, may_have_object=True)
                else:
                    due = connection.scalar(_last_slot(work["batch_id"], work["asset_id"]))
                    limit = protection_limit(work["ready_us"])
                    deadline = min(limit, max(time_us(self.clock() + STAGED_RETENTION), slot_deadline(due) if due else 0))
                    connection.execute(media.update().where(media.c.id == object_id).values(state="ready",
                        claim_id=None, error_code=None, retain_until_us=deadline))
                    self._release_hold(connection, work)
                    connection.execute(deliveries.update().where(deliveries.c.batch_id == work["batch_id"],
                        deliveries.c.asset_id == work["asset_id"], deliveries.c.state == "preparing").values(state="queued"))
        return object_id

    def _claim(self, connection):
        now = self.clock()
        now_us = time_us(now)
        batches = t.publishing_batches
        has_consumer = _has_consumer(files)
        row = connection.execute(sa.select(files, batches.c.ready_us, media.c.id.label("object_id"), media.c.state,
            has_consumer.label("has_consumer")).select_from(files.join(batches).outerjoin(media, _same_file(files, media)))
            .where(sa.or_(sa.and_(media.c.id.is_(None), has_consumer),
                sa.and_(media.c.state.in_(("waiting", "copying")), media.c.process_after_us <= now_us)))
            .order_by(batches.c.ready_us, batches.c.id, files.c.position).limit(1)).mappings().one_or_none()
        if row is None:
            return None
        work = dict(row, claim_id=None)
        if row["object_id"] is None:
            work["object_id"] = new_id()
            connection.execute(media.insert().values(id=work["object_id"], batch_id=row["batch_id"],
                asset_id=row["asset_id"], state="waiting", process_after_us=now_us))

        copying = row["state"] == "copying"
        if not row["has_consumer"]:
            self._stop(connection, work, None, may_have_object=copying)
            return work
        if not copying:
            deadline = row["protected_until_us"]
            if deadline is None or deadline <= now_us:
                self._stop(connection, work, "staging_hold_expired", may_have_object=False)
                return work
            if row["size_bytes"] > self.max_bytes:
                self._stop(connection, work, "staging_file_too_large", may_have_object=False)
                return work
            used = connection.scalar(sa.select(sa.func.coalesce(sa.func.sum(files.c.size_bytes), 0))
                .select_from(files.join(media, _same_file(files, media)))
                .where(media.c.state.in_(("copying", "ready", "deleting"))))
            if used + row["size_bytes"] > self.max_bytes:
                connection.execute(media.update().where(media.c.id == work["object_id"]).values(
                    error_code="staging_storage_full", process_after_us=min(deadline, time_us(now + RETRY_DELAY))))
                return work

        work["claim_id"] = new_id()
        connection.execute(media.update().where(media.c.id == work["object_id"]).values(state="copying",
            claim_id=work["claim_id"], process_after_us=time_us(now + COPY_LEASE)))
        return work

    def _copy(self, work):
        object_id = work["object_id"]
        expected = ObjectReceipt(work["size_bytes"], work["sha256"])
        deadline = from_us(work["protected_until_us"])
        if deadline is None or self.clock() >= deadline + COPY_LEASE:
            return "staging_hold_expired"
        receipt = self.store.head(object_id)
        if receipt is None:
            if self.clock() >= deadline:
                return "staging_hold_expired"
            try:
                _, path = self.repository.asset_path(work["asset_id"])
                original = ObjectReceipt(path.stat().st_size, sha256_file(path))
            except (MediaError, FileNotFoundError):
                return "staging_original_missing"
            if original != expected:
                return "staging_integrity_mismatch"
            if self.clock() >= deadline:
                return "staging_hold_expired"
            self.store.put_if_absent(object_id, path, size_bytes=expected.size_bytes, sha256=expected.sha256)
            receipt = self.store.head(object_id)
            if receipt is None:
                raise OSError("The staged write could not be verified")
        if self.clock() >= deadline + COPY_LEASE:
            return "staging_hold_expired"
        return "staging_integrity_mismatch" if receipt != expected else None

    def _release_hold(self, connection, work):
        connection.execute(files.update().where(files.c.batch_id == work["batch_id"],
            files.c.asset_id == work["asset_id"]).values(protected_until_us=None))

    def _stop(self, connection, work, error, *, may_have_object):
        connection.execute(media.update().where(media.c.id == work["object_id"]).values(
            state="deleting" if may_have_object else "deleted", claim_id=None, error_code=error,
            process_after_us=time_us(self.clock())))
        self._release_hold(connection, work)
        if error is not None:
            connection.execute(deliveries.update().where(deliveries.c.batch_id == work["batch_id"],
                deliveries.c.asset_id == work["asset_id"],
                # Reconciliation can finish without bytes already sent to the provider.
                deliveries.c.state.not_in((*TERMINAL_DELIVERIES, "sending", "processing")))
                .values(state="needs_review"))

    def _delivery_media(self, connection, delivery_id):
        row = connection.execute(sa.select(media, deliveries.c.state.label("delivery_state"))
            .select_from(deliveries.outerjoin(media, _same_file(deliveries, media)))
            .where(deliveries.c.id == delivery_id)).mappings().one_or_none()
        if row is None:
            raise StoreError("publishing_delivery_missing", "The publishing delivery could not be found.", 404)
        return row

    def status(self, delivery_id):
        with self.repository.engine.connect() as connection:
            row = self._delivery_media(connection, delivery_id)
        deadline = from_us(row["retain_until_us"])
        error = row["error_code"]
        if row["state"] == "ready" and self.clock() >= deadline:
            error = "staged_media_expired"
        return StagingStatus(row["state"] or "pending", error, deadline)

    def acquire_transfer(self, delivery_id):
        """Register a consumer before opening bytes. Renew long reads before their lease lapses."""
        with self._transaction() as connection:
            row = self._delivery_media(connection, delivery_id)
            now = self.clock()
            deadline = row["retain_until_us"]
            if deadline is not None and time_us(now) >= deadline:
                raise StoreError("staged_media_expired", "The private publishing copy has expired.", 410)
            if row["state"] != "ready" or row["delivery_state"] not in TRANSFER_STATES:
                raise StoreError("staged_media_unavailable", "The delivery cannot read staged media.", 409)
            lease = Transfer(new_id(), row["id"], now + TRANSFER_LEASE)
            connection.execute(transfers.insert().values(id=lease.id, media_id=lease.object_id,
                delivery_id=delivery_id, expires_us=time_us(lease.expires_at)))
        return lease

    def renew_transfer(self, lease_id):
        with self._transaction() as connection:
            now = self.clock()
            row = connection.execute(sa.select(transfers.c.media_id, media.c.retain_until_us)
                .select_from(transfers.join(media)).where(transfers.c.id == lease_id,
                    transfers.c.expires_us > time_us(now), media.c.state == "ready")).one_or_none()
            if row is None or now >= from_us(row.retain_until_us) + TRANSFER_GRACE:
                raise StoreError("publishing_transfer_expired", "The publishing transfer lease has expired.", 410)
            expires = min(now + TRANSFER_LEASE, from_us(row.retain_until_us) + TRANSFER_GRACE)
            connection.execute(transfers.update().where(transfers.c.id == lease_id).values(expires_us=time_us(expires)))
        return Transfer(lease_id, row.media_id, expires)

    def release_transfer(self, lease_id):
        with self.repository.engine.begin() as connection:
            connection.execute(transfers.delete().where(transfers.c.id == lease_id))

    def sweep(self):
        """Retire copies after the last consumer and lease, with recoverable deletion."""
        if not self.repository.database.publishing_media_ready:
            return
        with self._transaction() as connection:
            now_us = time_us(self.clock())
            connection.execute(transfers.delete().where(transfers.c.expires_us <= now_us))
            # A copy staged by the previous publisher can still carry its old 24-hour deadline.
            batches = t.publishing_batches
            limit = protection_limit(sa.select(batches.c.ready_us).where(batches.c.id == media.c.batch_id).scalar_subquery())
            deadline = slot_deadline(_last_slot(media.c.batch_id, media.c.asset_id).scalar_subquery())
            connection.execute(media.update().where(media.c.state == "ready", media.c.retain_until_us > now_us,
                media.c.retain_until_us < deadline, deadline <= limit).values(retain_until_us=deadline))
            active_transfer = sa.exists(sa.select(transfers.c.id).where(transfers.c.media_id == media.c.id))
            has_consumer = _has_consumer(media)
            retiring = connection.execute(sa.select(media, has_consumer.label("has_consumer"))
                .where(media.c.state == "ready", ~active_transfer,
                    sa.or_(media.c.retain_until_us <= now_us, ~has_consumer))
                .order_by(media.c.retain_until_us, media.c.id).limit(100)).mappings().all()
            for row in retiring:
                error = "staged_media_expired" if row["retain_until_us"] <= now_us and row["has_consumer"] else None
                self._stop(connection, dict(row, object_id=row["id"]), error, may_have_object=True)
            deleting = connection.scalars(sa.select(media.c.id).where(media.c.state == "deleting",
                media.c.process_after_us <= now_us).order_by(media.c.process_after_us, media.c.id).limit(100)).all()

        for object_id in deleting:
            try:
                self.store.delete(object_id)
            except OSError:
                with self._transaction() as connection:
                    connection.execute(media.update().where(media.c.id == object_id, media.c.state == "deleting")
                        .values(process_after_us=time_us(self.clock() + RETRY_DELAY)))
                continue
            with self._transaction() as connection:
                connection.execute(media.update().where(media.c.id == object_id, media.c.state == "deleting")
                    .values(state="deleted"))

    def sweep_orphans(self):
        """Reconcile aged objects independently of ordinary queue cleanup."""
        if not self.repository.database.publishing_media_ready:
            return
        for object_id in self.store.old_objects(self.clock() - ORPHAN_GRACE):
            if not re.fullmatch(r"[0-9a-f]{32}", object_id):
                continue
            with self.repository.engine.connect() as connection:
                owned = connection.scalar(sa.select(media.c.id).where(media.c.id == object_id, media.c.state != "deleted"))
            if owned is None:
                self.store.delete(object_id)
