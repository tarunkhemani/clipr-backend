from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from app.domain.publishing import (
    AccountReservation,
    FinalClip,
    FinishedClips,
    PublishingAccount,
    PublishingDestination,
    PublishingInstruction,
    plan_publication,
    reschedule_account,
)

IST = timezone(timedelta(hours=5, minutes=30))
NOON = datetime(2026, 12, 22, 12, tzinfo=IST)
YOUTUBE = PublishingAccount(platform="youtube", account_id="fake-channel")
INSTAGRAM = PublishingAccount(platform="instagram", account_id="fake-professional-account")


@dataclass
class FakeClock:
    now: datetime = NOON

    def __call__(self):
        return self.now


def instruction(*accounts, **options):
    destinations = tuple(PublishingDestination(account=account, authorized=True) for account in accounts)
    return PublishingInstruction(**{"enabled": True, "source_eligible": True, "destinations": destinations, **options})


def clip(number, *, content=None, is_draft=False):
    return FinalClip(clip_number=number, asset_id=f"{number:032x}",
                     sha256=f"{content if content is not None else number:064x}", is_draft=is_draft)


def completed(*clips):
    return FinishedClips(state="completed", clips=clips)


def reserve(plan):
    return [AccountReservation(delivery=delivery) for delivery in plan.deliveries]


def test_five_clips_have_ten_deliveries_then_next_batch_starts_at_17_ist():
    clock = FakeClock()
    request = instruction(YOUTUBE, INSTAGRAM)
    outputs = completed(*(clip(number) for number in range(1, 6)))
    plan = plan_publication(request, outputs, [], clock=clock)

    assert not plan.holds
    assert [(delivery.clip.clip_number, delivery.account, delivery.scheduled_at.astimezone(IST))
            for delivery in plan.deliveries] == [
        (number, account, NOON + timedelta(hours=number - 1))
        for number in range(1, 6) for account in (YOUTUBE, INSTAGRAM)
    ]
    assert len({delivery.id for delivery in plan.deliveries}) == 10
    assert all(delivery.scheduled_at.tzinfo == timezone.utc for delivery in plan.deliveries)
    assert plan.deliveries[-1].scheduled_at - plan.deliveries[0].scheduled_at == timedelta(hours=4)

    saved = [AccountReservation.model_validate_json(record.model_dump_json()) for record in reserve(plan)]
    next_plan = plan_publication(request, completed(clip(6)), saved, clock=clock)
    assert [delivery.scheduled_at for delivery in next_plan.deliveries] == [NOON + timedelta(hours=5)] * 2

    clock.now += timedelta(minutes=5)
    replay = plan_publication(request, outputs, saved, clock=clock)
    assert not replay.deliveries
    assert len(replay.holds) == 10
    assert {hold.reason for hold in replay.holds} == {"already_reserved"}
    assert [delivery.id for delivery in plan_publication(request, outputs, [], clock=clock).deliveries] == [
        delivery.id for delivery in plan.deliveries
    ]


def test_partial_retry_keeps_usable_clips_and_adds_only_new_file():
    clock = FakeClock()
    request = instruction(YOUTUBE, INSTAGRAM)
    partial = FinishedClips(state="partial", clips=(clip(1), clip(3)), failed_clip_numbers=(2, 4))
    first = plan_publication(request, partial, [], clock=clock)
    assert [delivery.clip.clip_number for delivery in first.deliveries] == [1, 1, 3, 3]
    assert [(hold.reason, hold.clip_number) for hold in first.holds] == [("render_failed", 2), ("render_failed", 4)]

    carried = clip(1).model_copy(update={"asset_id": "f" * 32})
    retry = FinishedClips(state="partial", clips=(carried, clip(2), clip(3)), failed_clip_numbers=(4,))
    saved = reserve(first)
    next_plan = plan_publication(request, retry, saved, clock=clock)
    assert [(delivery.clip.clip_number, delivery.scheduled_at) for delivery in next_plan.deliveries] == [
        (2, NOON + timedelta(hours=2)), (2, NOON + timedelta(hours=2))
    ]
    assert [(hold.reason, hold.clip_number) for hold in next_plan.holds] == [
        ("render_failed", 4), ("already_reserved", 1), ("already_reserved", 1),
        ("already_reserved", 3), ("already_reserved", 3),
    ]
    later = plan_publication(request, retry, [*saved, *reserve(next_plan)], clock=clock)
    assert not later.deliveries


@pytest.mark.parametrize(("request_options", "outputs", "reason"), [
    ({"enabled": False}, completed(clip(1)), "publishing_disabled"),
    ({"source_eligible": False}, completed(clip(1)), "source_ineligible"),
    ({"review_first": True}, completed(clip(1)), "batch_needs_review"),
    ({"destinations": ()}, completed(clip(1)), "no_destinations"),
    ({"destinations": (PublishingDestination(account=YOUTUBE),)}, completed(clip(1)), "destination_not_authorized"),
    ({}, completed(), "no_final_clips"),
    ({}, FinishedClips(state="cancelled", clips=(clip(1),)), "job_not_publishable"),
    ({}, FinishedClips(state="failed", clips=(clip(1),)), "job_not_publishable"),
    ({}, FinishedClips(state="running", clips=(clip(1),)), "job_not_publishable"),
])
def test_batch_holds(request_options, outputs, reason):
    plan = plan_publication(instruction(YOUTUBE, **request_options), outputs, [], clock=FakeClock())
    assert not plan.deliveries
    assert [hold.reason for hold in plan.holds] == [reason]


def test_default_instruction_cannot_schedule():
    plan = plan_publication(PublishingInstruction(), completed(clip(1)), [], clock=FakeClock())
    assert not plan.deliveries
    assert plan.holds[0].reason == "publishing_disabled"


def test_unapproved_destination_leaves_other_account_and_result_order_intact():
    request = instruction(destinations=(PublishingDestination(account=INSTAGRAM),
                                       PublishingDestination(account=YOUTUBE, authorized=True)))
    outputs = completed(clip(5), clip(4, is_draft=True), clip(2, content=5), clip(1))
    plan = plan_publication(request, outputs, [], clock=FakeClock())

    assert [(row.clip.clip_number, row.account, row.scheduled_at) for row in plan.deliveries] == [
        (5, YOUTUBE, NOON), (1, YOUTUBE, NOON + timedelta(hours=1))
    ]
    assert [(hold.reason, hold.clip_number, hold.account) for hold in plan.holds] == [
        ("destination_not_authorized", None, INSTAGRAM), ("draft_needs_review", 4, None),
        ("duplicate_file", 2, None),
    ]


def test_same_file_can_be_reserved_for_a_different_account():
    clock = FakeClock()
    outputs = completed(clip(1))
    first = plan_publication(instruction(YOUTUBE), outputs, [], clock=clock)
    second = plan_publication(instruction(YOUTUBE, INSTAGRAM), outputs, reserve(first), clock=clock)
    assert [(row.account, row.scheduled_at) for row in second.deliveries] == [(INSTAGRAM, NOON + timedelta(hours=1))]
    assert second.deliveries[0].id != first.deliveries[0].id
    assert second.holds[0].account == YOUTUBE


@pytest.mark.parametrize(("previous_gap", "new_gap"), [(120, 30), (30, 120)])
def test_cross_account_boundary_uses_larger_gap_and_ignores_other_accounts(previous_gap, new_gap):
    clock = FakeClock()
    other = PublishingAccount(platform="youtube", account_id="another-channel")
    blocked = plan_publication(instruction(other, start_at=NOON + timedelta(days=1)), completed(clip(1)), [], clock=clock)
    previous = plan_publication(instruction(INSTAGRAM, interval_minutes=previous_gap), completed(clip(1)), [], clock=clock)
    # Instagram published 15 minutes later than its reservation.
    actual = NOON + timedelta(minutes=15)
    clock.now = actual
    saved = AccountReservation(delivery=previous.deliveries[0], published_at=actual)
    later = plan_publication(instruction(YOUTUBE, INSTAGRAM, interval_minutes=new_gap), completed(clip(2)),
                             [saved, *reserve(blocked)], clock=clock)
    assert [row.scheduled_at for row in later.deliveries] == [actual + timedelta(hours=2)] * 2


def test_later_start_crosses_midnight_in_india_using_utc_storage():
    start = NOON.replace(hour=23, minute=30)
    plan = plan_publication(instruction(INSTAGRAM, start_at=start), completed(clip(1), clip(2)), [], clock=FakeClock())
    assert [row.scheduled_at.isoformat() for row in plan.deliveries] == [
        "2026-12-22T18:00:00+00:00", "2026-12-22T19:00:00+00:00"
    ]
    assert plan.deliveries[-1].scheduled_at.astimezone(IST).isoformat() == "2026-12-23T00:30:00+05:30"


def test_restart_spaces_overdue_slots_from_clock_and_last_confirmed_publication():
    clock = FakeClock()
    plan = plan_publication(instruction(YOUTUBE, INSTAGRAM), completed(clip(1), clip(2), clip(3)), [], clock=clock)
    clock.now += timedelta(hours=3)
    actual = clock.now - timedelta(minutes=20)
    reservations = reserve(plan)
    reservations[1] = AccountReservation(delivery=plan.deliveries[1], published_at=actual)

    youtube = reschedule_account(YOUTUBE, reservations, clock=clock)
    instagram = reschedule_account(INSTAGRAM, reservations, clock=clock)
    assert [row.scheduled_at for row in youtube] == [clock.now + timedelta(hours=index) for index in range(3)]
    assert [row.scheduled_at for row in instagram] == [actual + timedelta(hours=1), actual + timedelta(hours=2)]
    assert [row.id for row in youtube] == [plan.deliveries[index].id for index in (0, 2, 4)]
    assert [row.id for row in instagram] == [plan.deliveries[index].id for index in (3, 5)]

    saved = [reservations[1], *(AccountReservation(delivery=row) for row in (*youtube, *instagram))]
    assert reschedule_account(INSTAGRAM, saved, clock=clock) == instagram
    next_plan = plan_publication(instruction(YOUTUBE, INSTAGRAM), completed(clip(4)), saved, clock=clock)
    assert [row.scheduled_at for row in next_plan.deliveries] == [clock.now + timedelta(hours=3)] * 2


def test_restart_before_requested_start_keeps_future_slots():
    clock = FakeClock()
    request = instruction(YOUTUBE, start_at=NOON + timedelta(hours=2))
    plan = plan_publication(request, completed(clip(1), clip(2)), [], clock=clock)
    clock.now += timedelta(hours=1)
    assert reschedule_account(YOUTUBE, reserve(plan), clock=clock) == plan.deliveries


def test_invalid_clock_interval_and_duplicate_destinations_are_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        plan_publication(instruction(YOUTUBE), completed(clip(1)), [], clock=FakeClock(NOON.replace(tzinfo=None)))
    with pytest.raises(ValidationError, match="interval_minutes"):
        instruction(YOUTUBE, interval_minutes=0)
    with pytest.raises(ValidationError, match="Duplicate publishing destinations"):
        instruction(YOUTUBE, YOUTUBE)
    with pytest.raises(ValidationError, match="enabled"):
        instruction(YOUTUBE, enabled="true")
