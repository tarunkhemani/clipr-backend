"""Short, fenced transactions for the independent publisher. No provider I/O."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import timedelta

import sqlalchemy as sa
from sqlalchemy.dialects.sqlite import insert

from app.domain.base import new_id, utc_now
from app.domain.publishing import PublishingAccount
from app.domain.publishing_delivery import Decision, Operation, ProviderReply, decide, preparation_result
from app.storage import tables as t
from app.storage.publishing_service import authorization_error, move_pending_slots
from app.storage.publishing_staging import TERMINAL_DELIVERIES
from app.storage.repository import StoreError
from app.storage.resource_service import time_us
from app.storage.retention_service import from_us
from app.storage.youtube_limits import refusal, upload_room

CLAIM_LEASE = timedelta(seconds=30)
HEARTBEAT_SECONDS = 10
PREPARE_AHEAD = timedelta(minutes=15)
# A public send may have gone through, although no operation is on record any more.
OPEN_QUESTIONS = {"missing_operation", "already_posted"}

control = t.publishing_control
attempts = t.publishing_attempts
dispatch = t.publishing_dispatch
deliveries = t.publishing_deliveries
reservations = t.publishing_reservations


class ClaimLost(Exception):
    """The caller no longer has authority to send or record a result."""


@dataclass(frozen=True)
class Claim:
    id: str
    worker_id: str
    operation: Operation
    checking: bool
    preparing: bool = False

    def record(self):
        return dict(action="prepare" if self.preparing else "check" if self.checking else "send", worker_id=self.worker_id,
                    operation_id=self.operation.id)


def _prepared(platform, delivery_id):
    if platform == "instagram":
        reels = t.publishing_reels.c
        return sa.exists().where(reels.delivery_id == delivery_id, reels.ready_us.is_not(None), reels.retired.is_(False))
    uploads = t.publishing_uploads.c
    return sa.exists().where(uploads.delivery_id == delivery_id, uploads.ready.is_(True))


def _blocked(slot):
    earlier, prior = reservations.alias(), deliveries.alias()
    return sa.exists(sa.select(earlier.c.delivery_id).join(prior, prior.c.id == earlier.c.delivery_id)
        .where(earlier.c.platform == slot.c.platform, earlier.c.account_id == slot.c.account_id,
               earlier.c.scheduled_us < slot.c.scheduled_us, prior.c.state.not_in(TERMINAL_DELIVERIES)))


def _due(platform, now, prepare, instagram_owner, sending_enabled):
    now_us = time_us(now)
    r, d, x, f = reservations, deliveries, dispatch, t.publishing_files
    batches, intents = t.publishing_batches, t.publishing_intents
    instagram = sa.select(intents.c.instruction).select_from(batches.join(intents)).where(
        batches.c.id == d.c.batch_id).correlate(d).scalar_subquery()
    if instagram_owner is None:
        eligible = sa.func.json_type(instagram, "$.instagram").is_distinct_from("object")
    else:
        eligible = sa.func.json_extract(instagram, "$.instagram.owner_id") == instagram_owner
    # Only the oldest unresolved slot on each account may progress, even while
    # that slot is preparing, leased, paused, or waiting for a status check.
    enabled = sa.exists().where(control.c.id == 1, control.c.paused.is_(False)) if sending_enabled else sa.false()
    due = r.c.scheduled_us <= now_us
    preparing = sa.false()
    if prepare:
        preparing = sa.and_(x.c.operation_id.is_(None), ~_prepared(platform, r.c.delivery_id))
        due = sa.or_(due, sa.and_(preparing, r.c.scheduled_us <= time_us(now + PREPARE_AHEAD),
                                  sa.exists().where(t.publishing_metadata.c.delivery_id == r.c.delivery_id)))
    else:
        # A generic simulator cannot stand in for the private preparation workflow.
        due = sa.and_(due, ~sa.exists().where(t.publishing_metadata.c.delivery_id == r.c.delivery_id))
    return (sa.select(r, d.c.state, f.c.size_bytes, x.c.claim_id, x.c.operation_id, x.c.provider_operation_id,
                      preparing.label("preparing"))
        .select_from(r.join(d).join(f).outerjoin(x, x.c.delivery_id == d.c.id))
        .where(r.c.platform == platform, r.c.published_us.is_(None), due,
               d.c.state.in_(("queued", "retrying", "sending", "processing")),
               sa.or_(x.c.operation_id.is_not(None), enabled),
               sa.or_(x.c.lease_expires_us.is_(None), x.c.lease_expires_us <= now_us),
               sa.or_(x.c.next_attempt_us.is_(None), x.c.next_attempt_us <= now_us), ~_blocked(r), eligible)
        .order_by(r.c.scheduled_us, r.c.delivery_id).limit(1))


def _no_room(connection, row, now):
    """YouTube would refuse a new upload. One that has begun may go on."""
    if row is None or not row.preparing or row.platform != "youtube":
        return False
    room = upload_room(connection, PublishingAccount(platform=row.platform, account_id=row.account_id), now)
    return bool(room and room.after(now) > now and not connection.scalar(sa.select(
        sa.exists().where(t.publishing_uploads.c.delivery_id == row.delivery_id))))


def _ensure_dispatch(connection, delivery_id):
    connection.execute(insert(dispatch).values(delivery_id=delivery_id).on_conflict_do_nothing())


def _close_attempt(connection, claim_id, now_us, **fields):
    record = connection.scalar(sa.select(attempts.c.record).where(attempts.c.id == claim_id))
    connection.execute(attempts.update().where(attempts.c.id == claim_id)
        .values(finished_us=now_us, record={**record, **fields}))


class PublishingDispatch:
    def __init__(self, repository, *, clock=utc_now, instagram_owner=None, sending_enabled=True):
        self.engine, self.clock = repository.engine, clock
        self.instagram_owner, self.sending_enabled = instagram_owner, sending_enabled

    @contextmanager
    def _transaction(self):
        with self.engine.begin() as connection:
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            yield connection

    def set_paused(self, paused: bool):
        """Stop new sends globally. Allow status reads for already armed operations."""
        with self._transaction() as connection:
            connection.execute(control.update().where(control.c.id == 1).values(paused=paused))

    def claim(self, platform, worker_id, *, prepare=False):
        with self.engine.connect() as connection:
            now = self.clock()
            row = connection.execute(_due(platform, now, prepare, self.instagram_owner, self.sending_enabled)).one_or_none()
            if row is None or _no_room(connection, row, now):
                return None
        with self._transaction() as connection:
            now = self.clock()
            now_us = time_us(now)
            row = connection.execute(_due(platform, now, prepare, self.instagram_owner, self.sending_enabled)).one_or_none()
            if row is None or _no_room(connection, row, now):
                return None
            account = PublishingAccount(platform=platform, account_id=row.account_id)
            checking = row.operation_id is not None
            if not checking and row.state in {"sending", "processing"}:
                # An incomplete journal cannot establish whether the write took effect.
                if row.claim_id:
                    _close_attempt(connection, row.claim_id, now_us, outcome="missing_operation")
                _ensure_dispatch(connection, row.delivery_id)
                connection.execute(dispatch.update().where(dispatch.c.delivery_id == row.delivery_id)
                    .values(claim_id=None, worker_id=None, lease_expires_us=None, error_code="missing_operation"))
                connection.execute(deliveries.update().where(deliveries.c.id == row.delivery_id)
                    .values(state="needs_review"))
                return None
            if not checking and not row.preparing:
                revised = move_pending_slots(connection, account, now)
                if not revised or revised[0].id != row.delivery_id or revised[0].scheduled_at > now:
                    return None
                if connection.scalar(sa.select(deliveries.c.state).where(deliveries.c.id == row.delivery_id)) == "needs_review":
                    return None

            if row.claim_id:
                _close_attempt(connection, row.claim_id, now_us, outcome="lease_expired")
            claim_id = new_id()
            operation = Operation(row.operation_id or new_id(), row.delivery_id, account, row.sha256, row.size_bytes,
                                  row.provider_operation_id, claim_id)
            claim = Claim(claim_id, worker_id, operation, checking, row.preparing)
            connection.execute(attempts.insert().values(id=claim.id, delivery_id=row.delivery_id, started_us=now_us,
                                                       record=claim.record()))
            _ensure_dispatch(connection, row.delivery_id)
            connection.execute(dispatch.update().where(dispatch.c.delivery_id == row.delivery_id).values(
                worker_id=worker_id, claim_id=claim.id, lease_expires_us=time_us(now + CLAIM_LEASE)))
            return claim

    def _owned(self, connection, claim, now):
        row = connection.execute(sa.select(dispatch, deliveries.c.state)
            .join(deliveries, deliveries.c.id == dispatch.c.delivery_id)
            .where(dispatch.c.delivery_id == claim.operation.delivery_id, dispatch.c.claim_id == claim.id,
                   dispatch.c.worker_id == claim.worker_id, dispatch.c.lease_expires_us > time_us(now))).one_or_none()
        if row is None or row.state not in {"queued", "retrying", "sending", "processing"}:
            raise ClaimLost()
        return row

    def heartbeat(self, claim):
        with self._transaction() as connection:
            now = self.clock()
            self._owned(connection, claim, now)
            connection.execute(dispatch.update().where(dispatch.c.claim_id == claim.id)
                .values(lease_expires_us=time_us(now + CLAIM_LEASE)))

    def start(self, claim, transfer=None):
        """Commit the operation reference before giving the provider any bytes."""
        with self._transaction() as connection:
            now = self.clock()
            row = self._owned(connection, claim, now)
            operation = claim.operation
            if claim.checking:
                if row.operation_id != operation.id:
                    raise ClaimLost()
                return True
            if row.operation_id or row.state not in {"queued", "retrying"}:
                raise ClaimLost()
            if not self.sending_enabled or connection.scalar(sa.select(control.c.paused).where(control.c.id == 1)) is not False:
                _close_attempt(connection, claim.id, time_us(now), outcome="global_pause")
                connection.execute(dispatch.update().where(dispatch.c.claim_id == claim.id)
                    .values(claim_id=None, worker_id=None, lease_expires_us=None))
                return False
            if not claim.preparing:
                revised = move_pending_slots(connection, operation.account, now)
                if connection.scalar(sa.select(deliveries.c.state).where(deliveries.c.id == operation.delivery_id)) in {"needs_review", "failed"}:
                    return False
                due = connection.scalar(sa.select(reservations.c.delivery_id).where(
                    reservations.c.delivery_id == operation.delivery_id, ~_blocked(reservations)))
                if not due or not revised or revised[0].id != operation.delivery_id or revised[0].scheduled_at > now:
                    _close_attempt(connection, claim.id, time_us(now), outcome="slot_deferred")
                    connection.execute(dispatch.update().where(dispatch.c.claim_id == claim.id)
                        .values(claim_id=None, worker_id=None, lease_expires_us=None))
                    return False
            leases, media = t.publishing_transfers, t.publishing_media
            if transfer is None or not connection.scalar(sa.select(leases.c.id).join(media).where(
                    leases.c.id == transfer.id, leases.c.delivery_id == operation.delivery_id,
                    leases.c.media_id == transfer.object_id, leases.c.expires_us > time_us(now),
                    media.c.state == "ready", media.c.retain_until_us > time_us(now))):
                self._save(connection, claim, now, Decision("needs_review", "staged_media_unavailable",
                                                           keep_operation=False))
                return False
            reason = authorization_error(connection, operation, instagram_owner=self.instagram_owner)
            if reason:
                target = "paused" if reason in {"account_unavailable", "batch_paused"} else "needs_review"
                self._save(connection, claim, now, Decision(target, reason, keep_operation=False))
                return False
            if claim.preparing:
                # Keep pause and cancel available. This claim may only create a private draft.
                return True
            connection.execute(dispatch.update().where(dispatch.c.claim_id == claim.id)
                .values(operation_id=operation.id, next_attempt_us=None, error_code=None))
            connection.execute(deliveries.update().where(deliveries.c.id == operation.delivery_id).values(state="sending"))
            return True

    def finish(self, claim, reply: ProviderReply):
        with self._transaction() as connection:
            now = self.clock()
            row = self._owned(connection, claim, now)
            limit = refusal(connection, claim.operation.account, reply, now) if reply.limit else {}
            if limit:
                wait = max(0, limit["wait_until_us"] - time_us(now))
                reply = reply.model_copy(update={"retry_after_seconds": -(-wait // 1_000_000)})
            if claim.preparing:
                if reply.outcome == "private_ready":
                    if claim.operation.account.platform == "instagram":
                        reels = t.publishing_reels
                        target = reels.update().where(reels.c.delivery_id == claim.operation.delivery_id,
                            reels.c.retired.is_(False), reels.c.container_id.is_not(None),
                            reels.c.container_id == reply.provider_operation_id).values(ready_us=time_us(now))
                    else:
                        uploads = t.publishing_uploads
                        target = uploads.update().where(uploads.c.delivery_id == claim.operation.delivery_id,
                            uploads.c.video_id.is_not(None), uploads.c.video_id == reply.provider_operation_id).values(ready=True)
                    if not connection.execute(target).rowcount:
                        reply = ProviderReply(outcome="upload_unconfirmed")
                decision = preparation_result(reply, retries=row.retries, polls=row.polls, now=now)
                self._save(connection, claim, now, decision, reply, limit)
                return
            if row.operation_id != claim.operation.id:
                raise ClaimLost()
            if row.provider_operation_id and reply.provider_operation_id not in (None, row.provider_operation_id):
                self._save(connection, claim, now, Decision("needs_review", "provider_reference_mismatch"))
                return
            scheduled = connection.scalar(sa.select(reservations.c.scheduled_us)
                .where(reservations.c.delivery_id == claim.operation.delivery_id))
            decision = decide(reply, checking=claim.checking, retries=row.retries, polls=row.polls,
                              scheduled_at=from_us(scheduled), now=now)
            if decision.state == "published" and claim.operation.account.platform == "instagram" and connection.scalar(
                    sa.select(t.publishing_metadata.c.delivery_id).where(
                        t.publishing_metadata.c.delivery_id == claim.operation.delivery_id)):
                reels = t.publishing_reels
                if not reply.permalink or reply.visibility != "public" or not connection.execute(
                        reels.update().where(reels.c.delivery_id == claim.operation.delivery_id,
                            reels.c.ready_us.is_not(None), reels.c.retired.is_(False),
                            reels.c.container_id == reply.provider_operation_id,
                            reels.c.media_id.is_(None) | (reels.c.media_id == reply.post_id))
                        .values(media_id=reply.post_id, permalink=reply.permalink)).rowcount:
                    decision = Decision("needs_review", "reel_unconfirmed")
            self._save(connection, claim, now, decision, reply, limit)

    def _save(self, connection, claim, now, decision, reply=None, limit=None):
        operation = claim.operation
        published = decision.state == "published"
        provider_id = operation.provider_operation_id or (reply.provider_operation_id if reply else None)
        _close_attempt(connection, claim.id, time_us(now), outcome=decision.state,
                       response=reply.outcome if reply else None, error_code=decision.error, **(limit or {}),
                       **({"visibility": reply.visibility} if published and reply.visibility else {}))
        connection.execute(dispatch.update().where(dispatch.c.claim_id == claim.id).values(
            claim_id=None, worker_id=None, lease_expires_us=None, retries=decision.retries, polls=decision.polls,
            operation_id=operation.id if decision.keep_operation else None, post_id=reply.post_id if published else None,
            provider_operation_id=provider_id if decision.keep_operation else None,
            next_attempt_us=time_us(decision.next_attempt) if decision.next_attempt else None, error_code=decision.error))
        connection.execute(deliveries.update().where(deliveries.c.id == operation.delivery_id).values(state=decision.state))
        if published:
            connection.execute(reservations.update().where(reservations.c.delivery_id == operation.delivery_id)
                .values(published_us=time_us(reply.published_at)))
        # A provider limit can outlast the private copy, so move the slot and extend that copy with it.
        limited = decision.error == "quota_exhausted"
        if published or decision.state == "failed" or (decision.state == "retrying" and (limited or not claim.preparing)):
            move_pending_slots(connection, operation.account, now, earliest=decision.next_attempt)

    def answer(self, delivery_id, action, *, transaction):
        """The owner looked on Instagram, because Instagram itself gave no clear answer.

        "posted": it is there. "missing": it is not, and stays out. "repost": it is not, and may go out again.
        """
        connection, now = transaction, self.clock()
        now_us = time_us(now)
        row = connection.execute(sa.select(dispatch, deliveries.c.state, deliveries.c.batch_id, deliveries.c.asset_id,
            reservations.c.platform, reservations.c.account_id, reservations.c.scheduled_us)
            .select_from(deliveries.join(dispatch).join(reservations)).where(deliveries.c.id == delivery_id)).one_or_none()
        if (row is None or row.state != "needs_review" or action not in {"posted", "missing", "repost"}
                or not (row.operation_id or row.error_code in OPEN_QUESTIONS)
                or (action == "repost" and row.platform != "instagram")):
            raise StoreError("publishing_action_conflict", "This action is unavailable for the delivery.", 409)
        connection.execute(attempts.insert().values(id=new_id(), delivery_id=delivery_id, started_us=now_us,
            finished_us=now_us, record=dict(action="owner_answer", answer=action, operation_id=row.operation_id)))
        values = dict(claim_id=None, worker_id=None, lease_expires_us=None, next_attempt_us=None)
        account = PublishingAccount(platform=row.platform, account_id=row.account_id)
        if action == "posted":
            sent = connection.scalar(sa.select(sa.func.max(attempts.c.started_us)).where(
                attempts.c.delivery_id == delivery_id, attempts.c.record["action"].as_string() == "send"))
            values["error_code"], state = "owner_confirmed", "published"
            connection.execute(reservations.update().where(reservations.c.delivery_id == delivery_id)
                .values(published_us=sent or min(row.scheduled_us, now_us)))
        elif action == "missing":
            values["error_code"], state = "owner_not_posted", "failed"
        else:
            media, reels = t.publishing_media, t.publishing_reels
            if not connection.scalar(sa.select(media.c.id).where(media.c.batch_id == row.batch_id,
                    media.c.asset_id == row.asset_id, media.c.state == "ready", media.c.retain_until_us > now_us)):
                raise StoreError("staged_media_expired", "The private publishing copy has expired.", 410)
            # The publisher asks Instagram about the retired upload before it makes another.
            connection.execute(reels.update().where(reels.c.delivery_id == delivery_id).values(retired=True))
            values.update(operation_id=None, provider_operation_id=None, retries=0, polls=0, error_code=None)
            state = "queued"
        connection.execute(dispatch.update().where(dispatch.c.delivery_id == delivery_id).values(**values))
        connection.execute(deliveries.update().where(deliveries.c.id == delivery_id).values(state=state))
        move_pending_slots(connection, account, now)
        if connection.scalar(sa.select(deliveries.c.state).where(deliveries.c.id == delivery_id)) != state:
            raise StoreError("staged_media_expired", "The private publishing copy has expired.", 410)

    def change(self, delivery_id, action, *, transaction=None, reschedule=True):
        """Operator controls never turn an unresolved operation into a fresh send."""
        with self._transaction() if transaction is None else nullcontext(transaction) as connection:
            state = connection.scalar(sa.select(deliveries.c.state).where(deliveries.c.id == delivery_id))
            if state is None:
                raise StoreError("publishing_delivery_missing", "The publishing delivery could not be found.", 404)
            _ensure_dispatch(connection, delivery_id)
            row = connection.execute(sa.select(dispatch).where(dispatch.c.delivery_id == delivery_id)).one()
            if action == "pause" and state in {"preparing", "queued", "retrying"} and not row.operation_id:
                target = "paused"
            elif (action == "cancel" and state in {"preparing", "queued", "paused", "retrying", "needs_review"}
                    and not row.operation_id and row.error_code != "missing_operation"):
                target = "cancelled"
            elif action == "resume" and state == "paused":
                target = "processing" if row.operation_id else "retrying" if row.retries else "queued"
                media = t.publishing_media
                if target == "queued" and not connection.scalar(sa.select(media.c.id).select_from(
                        deliveries.join(media, sa.and_(deliveries.c.batch_id == media.c.batch_id,
                            deliveries.c.asset_id == media.c.asset_id))).where(
                                deliveries.c.id == delivery_id, media.c.state == "ready")):
                    target = "preparing"
            elif action == "reconcile" and state == "needs_review" and row.operation_id:
                target = "processing"
            else:
                raise StoreError("publishing_action_conflict", "This action is unavailable for the delivery.", 409)
            if row.claim_id:
                _close_attempt(connection, row.claim_id, time_us(self.clock()), outcome=target)
            connection.execute(dispatch.update().where(dispatch.c.delivery_id == delivery_id).values(
                claim_id=None, worker_id=None, lease_expires_us=None, error_code=None,
                retries=0 if action == "reconcile" else row.retries, polls=0 if action == "reconcile" else row.polls))
            connection.execute(deliveries.update().where(deliveries.c.id == delivery_id).values(state=target))
            if action == "resume" and reschedule and not row.operation_id:
                account = connection.execute(sa.select(reservations.c.platform, reservations.c.account_id)
                    .where(reservations.c.delivery_id == delivery_id)).one()
                move_pending_slots(connection, PublishingAccount(**account._mapping), self.clock())
