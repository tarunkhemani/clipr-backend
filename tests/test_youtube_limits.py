"""YouTube's limits with a simulated clock: Instagram goes on, Shorts follow in order, and nothing is posted twice."""
from datetime import datetime, timedelta, timezone
from itertools import count
from pathlib import Path
import runpy

import pytest

from app.api import publishing
from app.api.publishing import PREFIX
from app.domain.publishing import UPLOAD_WINDOW, UploadRoom
from app.domain.publishing_delivery import ProviderReply
from app.publisher.runtime import Publisher
from app.publisher.youtube import QuotaExceeded
from app.publisher.youtube_data import check_limits
from app.storage import tables as t
from app.storage.publishing_staging import RECOVERY_MARGIN, YOUTUBE_MAX_AGE
from app.storage.resource_service import time_us
from app.storage.retention_service import from_us
from app.worker.runtime import Worker
from test_publisher import slots
from test_publishing_access import connect, owner_client, IdentityFixture
from test_publishing_instagram_queue import declare, enqueue, register_upload, request_for, save_link
from test_publishing_queue import URL, claim_render, complete_render, register_clip, repo, rows
from test_publishing_staging import PrivateStore
from test_publishing_youtube_live import SHORT

HOUR, MINUTE, DAY = timedelta(hours=1), timedelta(minutes=1), timedelta(days=1)


class Tube:
    """A channel that takes `cap` uploads in 24 hours, counted as YouTube does, with the owner's own uploads."""
    def __init__(self, repo, clock, cap=10):
        self.repo, self.clock, self.cap = repo, clock, cap
        self.uploads, self.own, self.refused, self.posts, self.kind = [], [], [], [], "channel"

    def prepare(self, operation, object_id):
        now = self.clock()
        if sum(at > now - DAY for at in self.uploads + self.own) >= self.cap:
            self.refused.append(now)
            return ProviderReply(outcome="quota_exhausted", retry_after_seconds=6 * 3600, limit=self.kind)
        self.uploads.append(now)
        video = f"video-{len(self.uploads)}"
        with self.repo.engine.begin() as db:
            db.execute(t.publishing_uploads.insert().values(delivery_id=operation.delivery_id, video_id=video))
        return ProviderReply(outcome="private_ready", provider_operation_id=video)

    def send(self, operation, object_id):
        self.posts.append((operation.sha256, self.clock()))
        return ProviderReply(outcome="published", published_at=self.clock(), post_id=f"post-{len(self.posts)}")


class Gram:
    def __init__(self, repo, clock):
        self.repo, self.clock, self.posts = repo, clock, []

    def prepare(self, operation, object_id):
        container = f"container-{operation.delivery_id[:20]}"
        with self.repo.engine.begin() as db:
            db.execute(t.publishing_reels.insert().values(id=operation.claim_id, delivery_id=operation.delivery_id,
                                                          created_us=0, container_id=container))
        return ProviderReply(outcome="private_ready", provider_operation_id=container)

    def send(self, operation, object_id):
        self.posts.append((operation.sha256, self.clock()))
        number = len(self.posts)
        return ProviderReply(outcome="published", published_at=self.clock(), post_id=str(number), visibility="public",
                             provider_operation_id=f"container-{operation.delivery_id[:20]}",
                             permalink=f"https://www.instagram.com/reel/{number}/")


class Site:
    def __init__(self, repo, client, identity, cap=10):
        self.repo, self.client, self.clock = repo, client, identity.clock
        self.tube, self.gram = Tube(repo, self.clock, cap), Gram(repo, self.clock)
        self.store, self.names, self.clips = PrivateStore(self.clock), count(1), []
        self.worker = Worker(repo)
        self.worker.queue.clock = self.clock
        declare(client, register_upload(repo, b"original"), URL)
        self.restart()

    def restart(self):
        self.publisher = Publisher(self.repo, self.store, {"youtube": self.tube, "instagram": self.gram},
                                   max_bytes=10_000_000, clock=self.clock, instagram_owner="owner")

    def add(self, clips, *, instagram=True):
        """Queue one link and finish its clips now."""
        name = f"link-{next(self.names)}"
        project, revision = save_link(self.client, URL, name, count=clips)
        body = request_for(revision)
        body["consent"]["youtube"] = SHORT
        if not instagram:
            del body["consent"]["account"]
        sequence = enqueue(self.client, project, body)["sequence"]
        claim = claim_render(self.worker.queue, self.worker.intake.promote_next())
        made = [register_clip(self.worker.queue, claim, number, f"{name} clip {number}".encode())[0].sha256
                for number in range(1, clips + 1)]
        complete_render(self.worker.queue, claim)
        self.clips += made
        self.settle()
        return sequence

    def settle(self):
        """Do everything that is due now."""
        while self.publisher.prepare_next():
            pass
        while any([self.publisher.deliver_next(name) for name in ("youtube", "instagram")]):
            pass

    def until(self, end, step=5 * MINUTE):
        while self.clock.now < end:
            self.clock.now = min(end, self.clock.now + step)
            self.settle()
            if not self.clock.now.minute:
                self.publisher.staging.sweep()

    def reels(self, sequence):
        entry, = [item for item in self.client.get(PREFIX + "/overview").json() if item["receipt"]["sequence"] == sequence]
        return entry

    def check(self):
        """What must hold at any time, whatever happened."""
        uploads = sorted(self.tube.uploads)
        assert all(later - earlier >= DAY for earlier, later in zip(uploads, uploads[self.tube.cap:]))
        for provider in (self.tube, self.gram):
            posted = [name for name, _ in provider.posts]
            assert len(set(posted)) == len(posted)
            assert posted == [name for name in self.clips if name in posted]
            times = [at for _, at in provider.posts]
            assert all(later - earlier >= HOUR for earlier, later in zip(times, times[1:]))


@pytest.fixture
def site(repo, monkeypatch):
    identity = IdentityFixture()
    # Keep the queue page's own routes on the simulated clock too.
    dashboard = publishing.InstagramQueueDashboard
    monkeypatch.setattr(publishing, "InstagramQueueDashboard", lambda service, **_: dashboard(service, clock=identity.clock))
    with owner_client(repo, identity, instagram_queue=True) as client:
        connect(client, "instagram")
        connect(client, "youtube")
        yield Site(repo, client, identity)


def refusals(repo):
    return [row.record for row in rows(repo, t.publishing_attempts, t.publishing_attempts.c.started_us) if row.record.get("limit")]


def test_the_refusal_of_2_january(site, repo):
    """Ten uploads from 16:18 UTC on, a refusal at 08:26, and the next try when the first upload is a day old."""
    first = site.clock.now = datetime(2027, 1, 1, 16, 18, tzinfo=timezone.utc)
    site.add(5)
    site.add(4)
    site.until(datetime(2027, 1, 2, 6, 32, tzinfo=timezone.utc))
    site.add(1)
    assert len(site.tube.uploads) == 10 and not site.tube.refused
    site.until(datetime(2027, 1, 2, 8, 26, tzinfo=timezone.utc))
    site.add(1)
    record, = refusals(repo)
    assert (record["limit"], record["uploads"]) == ("channel", 10)
    waiting = slots(repo, "youtube")[-1]
    assert waiting.state == "retrying" and from_us(waiting.next_attempt_us) == first + UPLOAD_WINDOW
    assert rows(repo, t.publishing_dispatch)[-1].retries == 0
    assert site.gram.posts[-1][1] == site.clock.now

    # New clips: Instagram keeps its hours, and YouTube comes later in the same order.
    site.until(datetime(2027, 1, 2, 9, 30, tzinfo=timezone.utc))
    site.add(3)
    assert [from_us(row.scheduled_us) for row in slots(repo, "instagram")[-3:]] == [site.clock.now + i * HOUR for i in range(3)]
    due = [from_us(row.scheduled_us) for row in slots(repo, "youtube")[-4:]]
    assert due[0] == first + UPLOAD_WINDOW and due == sorted(due)
    site.until(first + 2 * DAY)
    assert len(site.tube.refused) == 1  # It plans ahead and does not run into the limit again.
    assert [name for name, _ in site.tube.posts] == [name for name, _ in site.gram.posts] == site.clips
    assert site.tube.posts[10][1] <= first + UPLOAD_WINDOW + 5 * MINUTE
    site.check()


def test_thirty_clips_over_three_days_with_restarts(site, repo):
    start = site.clock.now
    for day in range(3):
        for _ in range(2):
            site.add(5)
            site.until(site.clock.now + 5 * HOUR)
            site.restart()
        site.until(start + (day + 1) * DAY)
    site.until(start + 4 * DAY, 10 * MINUTE)
    assert [name for name, _ in site.tube.posts] == [name for name, _ in site.gram.posts] == site.clips and len(site.clips) == 30
    site.check()


def test_too_many_clips_leave_some_shorts_out_and_the_rest_go_on(site, repo):
    site.tube.cap = 3
    start = site.clock.now
    sequences = [site.add(5) for _ in range(4)]
    site.until(start + 4 * DAY, 15 * MINUTE)
    assert [name for name, _ in site.gram.posts] == site.clips
    left = [row for row in slots(repo, "youtube") if row.state != "published"]
    assert left and {(row.state, row.error_code) for row in left} == {("failed", "youtube_limit")}
    assert len(site.tube.posts) + len(left) == 20 and len(site.tube.posts) >= 9
    assert not any(row.state == "needs_review" for row in rows(repo, t.publishing_deliveries))
    last = site.reels(sequences[-1])["reels"]
    assert {item["reason"] for item in last if item["platform"] == "youtube"} == {"youtube_limit"}
    # A new link is not held up by the ones that were left out. What cannot fit is said at once.
    fresh = site.add(5)
    site.until(site.clock.now + 2 * HOUR)
    assert any(item["platform"] == "youtube" and item["state"] == "published" for item in site.reels(fresh)["reels"])
    for _ in range(3):
        sequence = site.add(5)
    entry = site.reels(sequence)
    assert "youtube_limit" in entry["holds"] and entry["reel_state"] == "ready"
    assert len([item for item in entry["reels"] if item["platform"] == "instagram"]) == 5
    site.check()


def test_own_uploads_cause_a_second_refusal(site, repo):
    """The owner's videos are unknown to Clipr. It asks again when one of its own leaves, and no Short is lost."""
    site.tube.cap = 4
    start = site.clock.now
    site.add(5)
    site.until(start + 4 * HOUR)
    assert refusals(repo)[-1]["uploads"] == 4
    site.tube.own = [start + 23 * HOUR] * 2
    site.until(start + 30 * HOUR)
    assert len(refusals(repo)) > 2 and min(item["uploads"] for item in refusals(repo)) < 4
    site.add(3)
    site.until(start + 3 * DAY, 10 * MINUTE)
    assert [name for name, _ in site.tube.posts] == site.clips
    assert all(row.retries == 0 for row in rows(repo, t.publishing_dispatch))
    site.check()


def test_only_own_uploads_wait_six_hours_and_never_fail(site, repo):
    start = site.clock.now
    site.tube.own = [start - HOUR + 2 * DAY] * 10  # Nothing of Clipr's can leave, for two days.
    site.add(1)
    site.until(start + 2 * DAY, 30 * MINUTE)
    assert [at - start for at in site.tube.refused] == [i * 6 * HOUR for i in range(9)]
    short, = slots(repo, "youtube")
    assert short.state == "retrying" and short.error_code == "quota_exhausted" and len(site.gram.posts) == 1


def test_project_limit_waits_for_the_new_day_in_california(site, repo):
    site.tube.cap, site.tube.kind = 2, "project"
    start = site.clock.now  # 06:30 UTC
    site.add(3)
    site.until(start + 2 * HOUR)
    # The refused request came after 08:05, so the next day counts.
    assert site.tube.refused and from_us(slots(repo, "youtube")[-1].next_attempt_us) == datetime(2026, 12, 23, 8, 5, tzinfo=timezone.utc)
    site.add(1)
    assert from_us(slots(repo, "instagram")[-1].scheduled_us) == start + 3 * HOUR
    site.until(start + 2 * DAY, 10 * MINUTE)
    assert [name for name, _ in site.tube.posts] == site.clips
    site.check()


def test_cancel_and_youtube_alone(site, repo):
    site.tube.cap = 2
    start = site.clock.now
    both = site.add(3)
    site.until(start + 2 * HOUR)
    assert site.tube.refused
    assert site.client.post(f"{PREFIX}/queue/{both}/reels", json={"action": "cancel"}).status_code == 204
    site.add(2, instagram=False)
    calls = len(site.tube.refused)
    site.until(start + DAY - MINUTE)
    assert len(site.tube.refused) == calls  # The cancelled Short took its wait with it, but the limit is still known.
    site.until(start + 2 * DAY, 10 * MINUTE)
    assert [name for name, _ in site.tube.posts] == site.clips[:2] + site.clips[3:]
    site.check()


def test_pause_keeps_the_wait(site, repo):
    site.tube.cap = 1
    start = site.clock.now
    sequence = site.add(2)
    site.until(start + HOUR)
    path = f"{PREFIX}/queue/{sequence}/reels"
    assert site.client.post(path, json={"action": "pause"}).status_code == 204
    site.until(start + 3 * HOUR)
    assert site.client.post(path, json={"action": "resume"}).status_code == 204
    site.until(start + DAY)
    assert len(site.tube.refused) == 1 and len(site.tube.posts) == 1
    site.until(start + DAY + HOUR)
    assert len(site.tube.posts) == 2


def test_a_learned_number_is_forgotten_after_a_week(site, repo):
    site.tube.cap = 2
    site.add(3)
    site.until(site.clock.now + 2 * DAY, 10 * MINUTE)
    site.tube.cap = 5
    site.until(site.clock.now + 6 * DAY, DAY)
    before = len(site.tube.refused)
    start = site.clock.now
    site.add(5)
    assert [from_us(row.scheduled_us) for row in slots(repo, "youtube")[-5:]] == [start + i * HOUR for i in range(5)]
    site.until(start + 5 * HOUR)
    assert len(site.tube.posts) == 8 and len(site.tube.refused) == before


def test_a_release_may_start_while_a_short_waits_for_the_limit(site, repo):
    release = runpy.run_path(str(Path(__file__).parents[1] / "deploy/owner/release_state.py"))
    def soon(at):
        with release["read_only"](repo.database.path) as db:
            return release["busy"](db, time_us(at)).get("Reels due within 15 minutes", 0)
    site.tube.cap = 1
    site.add(2)
    assert soon(site.clock.now + 30 * MINUTE) == 0 and soon(site.clock.now + 50 * MINUTE) == 2
    site.until(site.clock.now + HOUR)
    short = slots(repo, "youtube")[-1]
    assert short.state == "retrying" and len(site.gram.posts) == 2
    again = from_us(short.next_attempt_us)
    assert soon(site.clock.now) == soon(again - 16 * MINUTE) == 0
    assert soon(again - 15 * MINUTE) == soon(again + MINUTE) == 1
    with repo.engine.begin() as db:  # Without a known next try it may go out at any moment.
        db.execute(t.publishing_dispatch.update().where(t.publishing_dispatch.c.delivery_id == short.delivery_id).values(next_attempt_us=None))
    assert soon(site.clock.now) == 1


def test_shared_times_without_a_limit(site, repo):
    site.add(2, instagram=False)
    site.add(2)
    assert [row.scheduled_us for row in slots(repo, "instagram")] == [row.scheduled_us for row in slots(repo, "youtube")[-2:]]


def test_copy_is_kept_long_enough_for_a_late_short(site, repo):
    site.tube.cap = 1
    start = site.clock.now
    site.add(3)
    site.until(start + HOUR)
    last = slots(repo, "youtube")[-1]
    copies = sorted(from_us(row.retain_until_us) for row in rows(repo, t.publishing_media) if row.retain_until_us)
    assert copies[-1] == from_us(last.scheduled_us) + RECOVERY_MARGIN > start + 2 * DAY and copies[-1] <= start + YOUTUBE_MAX_AGE
    site.until(start + 2 * DAY + HOUR, 10 * MINUTE)
    assert [name for name, _ in site.tube.posts] == site.clips
    site.publisher.staging.sweep()
    assert not site.store.objects


@pytest.mark.parametrize("reason,limit", [("uploadLimitExceeded", "channel"), ("quotaExceeded", "project"), ("rateLimitExceeded", "rate")])
def test_google_reasons(reason, limit):
    with pytest.raises(QuotaExceeded) as error:
        check_limits(403, b'{"error":{"errors":[{"reason":"%s"}]}}' % reason.encode())
    assert error.value.limit == limit


def test_room():
    at = datetime(2027, 1, 1, tzinfo=timezone.utc)
    room = UploadRoom([at + i * HOUR for i in range(3)], limit=3)
    assert room.after(at + 5 * HOUR) == at + UPLOAD_WINDOW
    room.add(at + UPLOAD_WINDOW)
    assert room.after(at + 5 * HOUR) == at + HOUR + UPLOAD_WINDOW
    assert UploadRoom([at] * 9).after(at) == at and UploadRoom(opens=at + HOUR).after(at) == at + HOUR
