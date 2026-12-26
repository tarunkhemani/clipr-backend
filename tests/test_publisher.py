"""Delivery, recovery and operator controls with local clocks and fake providers."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
from threading import Barrier, Event

import pytest
import sqlalchemy as sa

from app.domain.base import new_id
from app.domain.publishing_delivery import MAX_FAILURES, ProviderReply
from app.publisher.runtime import Publisher
from app.storage import tables as t
from app.storage.database import Database
from app.storage.publishing_dispatch import CLAIM_LEASE, ClaimLost
from app.storage.repository import Repository, StoreError
from app.storage.retention_service import from_us
from test_publishing_queue import Clock, NOON_IST, approved_jobs, claim_render, complete_render, register_clip, repo, rows, saved_request
from test_publishing_staging import PrivateStore, expanded_batch

HOUR = timedelta(hours=1)


class Script:
    def __init__(self, clock):
        self.clock = clock
        self.responses = deque()
        self.calls = []

    def send(self, operation, object_id):
        self.calls.append(("send", operation.id, self.clock()))
        return self.reply()

    def check(self, operation):
        self.calls.append(("check", operation.id, self.clock()))
        return self.reply()

    def reply(self):
        if self.responses:
            reply = self.responses.popleft()
            if isinstance(reply, Exception):
                raise reply
            return reply
        return ProviderReply(outcome="published", published_at=self.clock(), post_id=new_id())


def ready(repo, count=2):
    clock = Clock()
    expanded_batch(repo, clock, [f"clip-{i}".encode() for i in range(count)])
    youtube, instagram = Script(clock), Script(clock)
    publisher = Publisher(repo, PrivateStore(clock), {"youtube": youtube, "instagram": instagram},
                          max_bytes=1024, clock=clock)
    for _ in range(count):
        assert publisher.prepare_next()
    assert not publisher.prepare_next()
    return clock, publisher, youtube, instagram


def slots(repo, platform):
    r, d, x = t.publishing_reservations, t.publishing_deliveries, t.publishing_dispatch
    with repo.engine.connect() as connection:
        return connection.execute(sa.select(r, d.c.state, x.c.operation_id, x.c.post_id, x.c.error_code,
            x.c.next_attempt_us, x.c.claim_id, x.c.lease_expires_us)
            .select_from(r.join(d).outerjoin(x, x.c.delivery_id == d.c.id))
            .where(r.c.platform == platform).order_by(r.c.scheduled_us)).all()


def times(repo, platform):
    return [from_us(row.scheduled_us) for row in slots(repo, platform)]


def test_downtime_moves_each_overdue_slot_once_and_new_batch_uses_revised_times(repo, tmp_path):
    clock, publisher, youtube, instagram = ready(repo, 5)
    initial = {platform: [due.isoformat() for due in times(repo, platform)] for platform in publisher.providers}
    publisher.run_once()
    assert [call[2] for call in youtube.calls] == [NOON_IST]
    clock.now += 3 * HOUR
    publisher.run_once()
    publisher.run_once()
    for platform in publisher.providers:
        assert [row.state for row in slots(repo, platform)] == ["published"] * 2 + ["queued"] * 3
        assert times(repo, platform) == [NOON_IST] + [clock() + i * HOUR for i in range(4)]
    jobs = approved_jobs(repo, clock)
    job = jobs.submit_saved_creation(*saved_request(repo, "another"))
    claim = claim_render(jobs.queue, job.id)
    register_clip(jobs.queue, claim, 1, b"different")
    complete_render(jobs.queue, claim)
    publisher.run_once()
    assert times(repo, "youtube")[-1] == times(repo, "instagram")[-1] == clock() + 4 * HOUR
    for _ in range(4):
        clock.now += HOUR
        publisher.run_once()
    for provider in (youtube, instagram):
        assert [call[2] for call in provider.calls] == [NOON_IST + i * HOUR for i in (0, 3, 4, 5, 6, 7)]
    assert not publisher.staging.store.objects
    assert len(rows(repo, t.publishing_attempts)) == 12
    actual = {platform: [dict(scheduled=from_us(row.scheduled_us).isoformat(),
                              published=from_us(row.published_us).isoformat()) for row in slots(repo, platform)]
              for platform in publisher.providers}
    (tmp_path / "recovery.json").write_text(json.dumps(dict(simulation=True, offline_hours=3,
        original_utc=initial, recovered_with_second_batch_utc=actual), indent=2) + "\n", encoding="utf-8")


def test_competing_publishers_and_expired_worker_cannot_repeat_or_replace_accepted_post(repo):
    clock, first, youtube, _ = ready(repo)
    other = Database(repo.store.root)
    other.upgrade()
    second = Publisher(Repository(other), first.staging.store, first.providers, max_bytes=1024, clock=clock)
    barrier = Barrier(2)

    def take(publisher):
        barrier.wait(timeout=5)
        return publisher.dispatch.claim("youtube", publisher.worker_id)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            claims = list(pool.map(take, (first, second)))
        assert claims.count(None) == 1
        owner, backup = (second, first) if claims[0] is None else (first, second)
        claim = next(c for c in claims if c)
        transfer = owner.staging.acquire_transfer(claim.operation.delivery_id)
        assert owner.dispatch.start(claim, transfer)
        accepted = youtube.send(claim.operation, transfer.object_id)
        clock.now += CLAIM_LEASE - timedelta(seconds=1)
        owner.dispatch.heartbeat(claim)
        clock.now += timedelta(seconds=2)
        assert not backup.deliver_next("youtube")
        clock.now += CLAIM_LEASE
        with pytest.raises(ClaimLost):
            owner.dispatch.heartbeat(claim)
        with pytest.raises(ClaimLost):
            owner.dispatch.finish(claim, accepted)
        youtube.responses.append(accepted)
        assert backup.deliver_next("youtube")
        with pytest.raises(ClaimLost):
            owner.dispatch.finish(claim, ProviderReply(outcome="rejected"))
        owner.staging.release_transfer(transfer.id)
        first_slot, second_slot = slots(repo, "youtube")
        assert first_slot.post_id == accepted.post_id and from_us(first_slot.published_us) == NOON_IST
        assert first_slot.state == "published" and from_us(second_slot.scheduled_us) == NOON_IST + HOUR
        assert [call[:2] for call in youtube.calls] == [("send", claim.operation.id), ("check", claim.operation.id)]
        records = rows(repo, t.publishing_attempts, t.publishing_attempts.c.started_us)
        assert [row["record"]["outcome"] for row in records] == ["lease_expired", "published"]
    finally:
        other.close()


def test_reclaimed_before_send_requires_new_permit_and_stale_worker_cannot_start(repo):
    clock, publisher, youtube, _ = ready(repo)
    claim = publisher.dispatch.claim("youtube", new_id())
    transfer = publisher.staging.acquire_transfer(claim.operation.delivery_id)
    clock.now += CLAIM_LEASE
    with pytest.raises(ClaimLost):
        publisher.dispatch.start(claim, transfer)
    assert publisher.deliver_next("youtube")
    with pytest.raises(ClaimLost):
        publisher.dispatch.start(claim, transfer)
    assert len(youtube.calls) == 1 and youtube.calls[0][0] == "send"
    assert youtube.calls[0][1] != claim.operation.id
    publisher.staging.release_transfer(transfer.id)


def test_lost_reply_and_read_failures_never_resend_even_after_manual_reconciliation(repo):
    clock, publisher, youtube, instagram = ready(repo)
    secret = "PRIVATE_RESPONSE_DO_NOT_LOG"
    instagram.responses.extend([OSError(secret), ProviderReply(outcome="transient"),
                                *[ProviderReply(outcome="unknown")] * (MAX_FAILURES - 2)])
    for i in range(MAX_FAILURES):
        assert publisher.deliver_next("instagram")
        first, _ = slots(repo, "instagram")
        if i < MAX_FAILURES - 1:
            assert first.state == "processing"
            assert not publisher.deliver_next("instagram")
            clock.now = from_us(first.next_attempt_us)
    assert first.state == "needs_review" and first.error_code == "unconfirmed_publication"
    assert secret not in str(rows(repo, t.publishing_attempts))
    clock.now = NOON_IST + 3 * HOUR
    assert not publisher.deliver_next("instagram")
    assert publisher.deliver_next("youtube")
    for action in ("cancel", "resume"):
        with pytest.raises(StoreError):
            publisher.dispatch.change(first.delivery_id, action)
    publisher.dispatch.change(first.delivery_id, "reconcile")
    instagram.responses.append(ProviderReply(outcome="published", post_id="accepted", published_at=clock() - HOUR / 3))
    assert publisher.deliver_next("instagram")
    assert [call[0] for call in instagram.calls] == ["send"] + ["check"] * MAX_FAILURES
    assert {call[1] for call in instagram.calls} == {first.operation_id}
    assert times(repo, "instagram")[1] == clock() + 2 * HOUR / 3
    assert not publisher.deliver_next("instagram")
    assert len(youtube.calls) == 1


def test_processing_waits_for_provider_and_spaces_from_actual_post_per_account(repo):
    clock, publisher, youtube, instagram = ready(repo, 3)
    instagram.responses.append(ProviderReply(outcome="processing", retry_after_seconds=4500))
    publisher.run_once()
    first = slots(repo, "instagram")[0]
    assert first.state == "processing" and first.post_id is None
    assert from_us(first.next_attempt_us) == NOON_IST + timedelta(minutes=75)
    clock.now += HOUR
    publisher.run_once()
    assert len(youtube.calls) == 2 and len(instagram.calls) == 1
    clock.now += timedelta(minutes=15)
    publisher.run_once()
    delayed = slots(repo, "instagram")
    assert from_us(delayed[0].published_us) == clock()
    assert times(repo, "instagram") == [NOON_IST, clock() + HOUR, clock() + 2 * HOUR]
    assert instagram.calls[-1][:2] == ("check", first.operation_id)
    assert times(repo, "youtube") == [NOON_IST + i * HOUR for i in range(3)]
    clock.now = NOON_IST + 2 * HOUR
    publisher.run_once()
    assert len(youtube.calls) == 3 and len(instagram.calls) == 2


def test_expired_token_pauses_only_that_destination_until_resumed(repo):
    clock, publisher, youtube, instagram = ready(repo, 3)
    instagram.responses.append(ProviderReply(outcome="token_expired"))
    publisher.run_once()
    first = slots(repo, "instagram")[0]
    assert first.state == "paused" and first.error_code == "token_expired"
    clock.now += 2 * HOUR
    publisher.run_once()
    assert len(youtube.calls) == 2 and len(instagram.calls) == 1
    publisher.dispatch.change(first.delivery_id, "resume")
    publisher.run_once()
    assert times(repo, "instagram") == [clock() + i * HOUR for i in range(3)]
    assert [call[0] for call in instagram.calls] == ["send", "send"]


def test_known_refusal_honors_retry_after_exponential_backoff_and_limit(repo):
    clock, publisher, youtube, _ = ready(repo)
    youtube.responses.extend([ProviderReply(outcome="transient", retry_after_seconds=600),
                              *[ProviderReply(outcome="transient")] * (MAX_FAILURES - 1)])
    for delay in (600, 60, 120, 240):
        assert publisher.deliver_next("youtube")
        slot = slots(repo, "youtube")[0]
        assert slot.state == "retrying" and slot.operation_id is None
        expected = clock() + timedelta(seconds=delay)
        assert from_us(slot.next_attempt_us) == from_us(slot.scheduled_us) == expected
        assert times(repo, "youtube")[1] == expected + HOUR
        clock.now = expected - timedelta(microseconds=1)
        assert not publisher.deliver_next("youtube")
        clock.now = expected
    assert publisher.deliver_next("youtube")
    first, _ = slots(repo, "youtube")
    assert first.state == "failed" and first.error_code == "retry_limit"
    assert not publisher.deliver_next("youtube") and len(youtube.calls) == MAX_FAILURES
    with pytest.raises(StoreError):
        publisher.dispatch.change(first.delivery_id, "resume")


def test_blocked_network_call_renews_lease_and_other_platform_keeps_running(repo, monkeypatch):
    from app.publisher import runtime
    from app.storage import publishing_staging

    clock, publisher, youtube, instagram = ready(repo, 3)
    monkeypatch.setattr(runtime, "HEARTBEAT_SECONDS", 0.05)
    monkeypatch.setattr(publishing_staging, "TRANSFER_LEASE", timedelta(seconds=45))
    stop, release, entered = Event(), Event(), Event()

    def slow_call():
        entered.set()
        assert release.wait(10)
        return ProviderReply(outcome="published", post_id="reel", published_at=clock())

    def independent_call():
        assert entered.wait(5) and not release.is_set()
        return ProviderReply(outcome="published", post_id="short", published_at=clock())

    monkeypatch.setattr(instagram, "reply", slow_call)
    monkeypatch.setattr(youtube, "reply", independent_call)
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(publisher.run, stop, poll_seconds=0.03)
        try:
            assert entered.wait(5)
            # Even an unrelated writer can commit during the blocked call.
            with repo.engine.begin() as connection:
                connection.exec_driver_sql("BEGIN IMMEDIATE")
                assert connection.scalar(sa.select(t.publishing_control.c.paused)) is False
            for _ in range(100):
                if slots(repo, "youtube")[0].state == "published":
                    break
                stop.wait(.03)
            assert slots(repo, "youtube")[0].post_id == "short" and len(youtube.calls) == 1
            first = slots(repo, "instagram")[0]
            assert first.state == "sending" and first.claim_id
            assert not publisher.deliver_next("instagram")
            clock.now += timedelta(seconds=20)
            # A heartbeat that started before the clock jump can still be committing.
            # Observe both durable deadlines, independent of thread timing.
            for _ in range(100):
                renewed = from_us(slots(repo, "instagram")[0].lease_expires_us)
                transfers = rows(repo, t.publishing_transfers)
                if (renewed == clock() + CLAIM_LEASE and len(transfers) == 1
                        and from_us(transfers[0]["expires_us"]) == clock() + timedelta(seconds=45)):
                    break
                stop.wait(.03)
            assert renewed == clock() + CLAIM_LEASE
            transfer, = transfers
            assert from_us(transfer["expires_us"]) == clock() + timedelta(seconds=45)
        finally:
            stop.set()
            release.set()
        task.result(timeout=5)
    assert slots(repo, "instagram")[0].post_id == "reel"
    assert not rows(repo, t.publishing_transfers)


def test_global_pause_between_claim_and_send_then_per_delivery_pause_and_cancel(repo, monkeypatch):
    clock, publisher, youtube, instagram = ready(repo)
    acquire = publisher.staging.acquire_transfer

    def pause_before_send(delivery_id):
        lease = acquire(delivery_id)
        publisher.dispatch.set_paused(True)
        return lease

    with monkeypatch.context() as patch:
        patch.setattr(publisher.staging, "acquire_transfer", pause_before_send)
        publisher.run_once()
    assert not youtube.calls and not instagram.calls and not rows(repo, t.publishing_transfers)
    first = slots(repo, "youtube")[0]
    assert first.state == "queued" and not first.operation_id and not first.claim_id
    publisher.dispatch.change(first.delivery_id, "pause")
    publisher.dispatch.set_paused(False)
    publisher.run_once()
    assert not youtube.calls and len(instagram.calls) == 1
    clock.now += HOUR
    assert not publisher.deliver_next("youtube")
    publisher.dispatch.change(first.delivery_id, "cancel")
    publisher.run_once()
    assert [r.state for r in slots(repo, "youtube")] == ["cancelled", "published"]
    assert len(youtube.calls) == 1 and len(instagram.calls) == 2
    assert not publisher.staging.store.objects
    for action in ("resume", "cancel", "pause", "reconcile"):
        with pytest.raises(StoreError):
            publisher.dispatch.change(slots(repo, "youtube")[-1].delivery_id, action)


def test_cancel_claimed_before_send_but_never_in_flight(repo):
    _, publisher, youtube, _ = ready(repo)
    claim = publisher.dispatch.claim("youtube", publisher.worker_id)
    lease = publisher.staging.acquire_transfer(claim.operation.delivery_id)
    publisher.dispatch.change(claim.operation.delivery_id, "cancel")
    with pytest.raises(ClaimLost):
        publisher.dispatch.start(claim, lease)
    publisher.staging.release_transfer(lease.id)
    assert not youtube.calls
    other = publisher.dispatch.claim("instagram", publisher.worker_id)
    lease = publisher.staging.acquire_transfer(other.operation.delivery_id)
    assert publisher.dispatch.start(other, lease)
    with pytest.raises(StoreError):
        publisher.dispatch.change(other.operation.delivery_id, "cancel")
    publisher.dispatch.finish(other, ProviderReply(outcome="rejected"))
    publisher.staging.release_transfer(lease.id)
    assert slots(repo, "instagram")[0].state == "failed"


def test_provider_reference_survives_restart_token_expiry_and_media_expiration(repo, monkeypatch):
    clock, publisher, youtube, instagram = ready(repo, 1)
    instagram.responses.append(ProviderReply(outcome="processing", provider_operation_id="container-1"))
    publisher.run_once()
    initial = slots(repo, "instagram")[0]
    reopened = Database(repo.store.root)
    reopened.upgrade()
    try:
        recovered = Publisher(Repository(reopened), publisher.staging.store, publisher.providers, max_bytes=1024, clock=clock)
        clock.now += 24 * HOUR
        recovered.staging.sweep()
        assert not recovered.staging.store.objects
        assert slots(repo, "instagram")[0].state == "processing"
        observed = []

        def check(operation):
            observed.append((operation.id, operation.provider_operation_id))
            if len(observed) == 1:
                return ProviderReply(outcome="token_expired")
            return ProviderReply(outcome="published", post_id="reel-1", published_at=NOON_IST + HOUR)

        monkeypatch.setattr(instagram, "check", check)
        recovered.run_once()
        assert slots(repo, "instagram")[0].state == "paused"
        with pytest.raises(StoreError):
            recovered.dispatch.change(initial.delivery_id, "cancel")
        recovered.dispatch.change(initial.delivery_id, "resume")
        recovered.run_once()
        assert slots(repo, "instagram")[0].post_id == "reel-1"
        assert observed == [(initial.operation_id, "container-1")] * 2
        assert len(instagram.calls) == len(youtube.calls) == 1
    finally:
        reopened.close()


@pytest.mark.parametrize(("reference", "offset", "reason"), [
    ("other", 0, "provider_reference_mismatch"), ("container", -1, "invalid_publication_time"),
    ("container", 61, "invalid_publication_time")])
def test_inconsistent_confirmation_blocks_resending(repo, reference, offset, reason):
    clock, publisher, _, instagram = ready(repo, 1)
    instagram.responses.extend([
        ProviderReply(outcome="processing", provider_operation_id="container"),
        ProviderReply(outcome="published", post_id="unexpected", provider_operation_id=reference,
                      published_at=clock() + timedelta(seconds=offset))])
    publisher.run_once()
    clock.now += timedelta(minutes=1)
    publisher.run_once()
    row = slots(repo, "instagram")[0]
    assert row.state == "needs_review" and row.error_code == reason
    assert row.published_us is None and row.post_id is None
    assert not publisher.deliver_next("instagram")
    assert [call[0] for call in instagram.calls] == ["send", "check"]


def test_expired_media_before_send_cannot_be_submitted(repo):
    clock, publisher, youtube, instagram = ready(repo, 1)
    clock.now += 24 * HOUR
    publisher.run_once()
    assert not instagram.calls and not youtube.calls
    for platform in publisher.providers:
        row, = slots(repo, platform)
        assert row.state == "needs_review" and row.operation_id is None
        assert publisher.staging.status(row.delivery_id).error == "staged_media_expired"


def test_missing_reference_on_an_in_flight_delivery_never_arms_a_new_send(repo):
    _, publisher, youtube, _ = ready(repo, 1)
    delivery = slots(repo, "youtube")[0]
    with repo.engine.begin() as connection:
        connection.execute(t.publishing_deliveries.update()
            .where(t.publishing_deliveries.c.id == delivery.delivery_id).values(state="sending"))
    publisher.run_once()
    held = slots(repo, "youtube")[0]
    assert (held.state, held.error_code) == ("needs_review", "missing_operation")
    assert not youtube.calls
    for action in ("resume", "cancel", "reconcile"):
        with pytest.raises(StoreError):
            publisher.dispatch.change(delivery.delivery_id, action)
