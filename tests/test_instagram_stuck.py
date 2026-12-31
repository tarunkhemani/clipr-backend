"""A Reel without a clear answer must not stop the channel, and must never be posted twice. Instagram is simulated."""
from datetime import timedelta

import pytest
import sqlalchemy as sa

from app.api.publishing import PREFIX, intake
from app.media.probe import binary
from app.media.process import run_process
from app.publisher.instagram import Container, InstagramAdapter, Reel, Usage
from app.publisher.runtime import Publisher
from app.storage import tables as t
from app.storage.publishing_accounts import ConnectedProvider
from app.storage.resource_service import time_us
from app.worker.runtime import Worker
from test_publishing_instagram_queue import declare, enqueue, owner, register_upload, request_for, save_link
from test_publishing_queue import URL, claim_render, complete_render, register_clip, repo, rows
from test_publishing_staging import PrivateStore

HOUR = timedelta(hours=1)


@pytest.fixture(scope="session")
def mp4s(tmp_path_factory):
    folder, files = tmp_path_factory.mktemp("stuck"), []
    for number in range(3):
        path = folder / f"{number}.mp4"
        run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=180x320:r=30:d=4",
            "-f", "lavfi", "-i", f"sine=frequency={440 + 110 * number}:sample_rate=48000:duration=4", "-c:v", "libx264",
            "-preset", "ultrafast", "-crf", "30", "-g", "30", "-threads", "1", "-c:a", "aac", "-b:a", "96k",
            "-use_editlist", "0", "-movflags", "+faststart", str(path)])
        files.append(path.read_bytes())
    return files


class Instagram:
    """Remembers every private upload and every public post, like the real service."""

    def __init__(self, clock):
        self.clock, self.uploads, self.posts, self.captions = clock, {}, [], {}
        self.lose = set()  # Which replies get lost: create, publish
        self.publish_works = True

    def usage(self, token, account):
        return Usage(len(self.posts), None, 180)

    def create(self, token, account, *, media_type, video_url, caption, is_ai_generated):
        upload = str(1000 + len(self.uploads))
        self.uploads[upload], self.captions[upload] = "FINISHED", caption
        if "create" in self.lose:
            raise OSError("lost")
        return upload

    def status(self, token, container_id):
        return Container(container_id, None, self.uploads[container_id])

    def media_publish(self, token, account, *, creation_id):
        if self.publish_works:
            self.uploads[creation_id] = "PUBLISHED"
            self.posts.append(creation_id)
        if "publish" in self.lose:
            raise OSError("lost")
        return "9" + creation_id

    def resolve(self, token, account, container_id, media_id):
        return media_id and Reel(media_id, account, container_id, "REELS",
                                 f"https://www.instagram.com/reel/Fixture_{container_id}/", self.clock())


class Channel:
    def __init__(self, repo, identity, client, files):
        self.repo, self.client, self.clock = repo, client, identity.clock
        source = register_upload(repo, b"original")
        declare(client, source, URL)
        project, revision = save_link(client, URL, "link")
        self.link = enqueue(client, project, request_for(revision))
        self.worker = Worker(repo)
        self.worker.queue.clock = self.clock
        client.app.dependency_overrides[intake] = lambda: self.worker.intake  # The page sees the same time.
        claim = claim_render(self.worker.queue, self.worker.intake.promote_next(), source=repo.get_asset(source))
        for number, payload in enumerate(files, 1):
            register_clip(self.worker.queue, claim, number, payload)
        complete_render(self.worker.queue, claim)
        self.instagram, store = Instagram(self.clock), PrivateStore(self.clock)
        adapter = InstagramAdapter(repo, store, self.instagram, clock=self.clock, instagram_owner="owner",
                                   sign_get=lambda key, expires_at: "https://objects.invalid/" + key)
        self.publisher = Publisher(repo, store, {"instagram": ConnectedProvider(identity.service(repo), "owner", adapter)},
                                   max_bytes=64_000_000, clock=self.clock, instagram_owner="owner")
        self.publisher.dispatch.set_paused(False)
        while self.publisher.prepare_next():
            pass

    def run(self, minutes):
        for _ in range(minutes):
            while self.publisher.deliver_next("instagram"):
                pass
            self.clock.now += timedelta(minutes=1)

    @property
    def reels(self):
        response = self.client.get(PREFIX + "/overview")
        assert response.status_code == 200, response.text
        return response.json()[0]["reels"]

    @property
    def states(self):
        return [reel["state"] for reel in self.reels]

    def answer(self, index, action, *, confirmed=True, version=None):
        reel = self.reels[index]
        return self.client.post(f"{PREFIX}/queue/{self.link['sequence']}/reels/{reel['id']}/answer",
                                json=dict(action=action, version=version or reel["version"], confirmed=confirmed))


@pytest.fixture
def channel(repo, owner, mp4s):
    return Channel(repo, *owner, mp4s)


def unconfirmed(channel, *, posted):
    """The reply to the public post gets lost."""
    channel.instagram.lose, channel.instagram.publish_works = {"publish"}, posted
    channel.run(20)
    channel.instagram.lose, channel.instagram.publish_works = set(), True
    assert channel.states[0] == "needs_review"


def test_three_reels_go_out_an_hour_apart(channel):
    channel.run(150)
    assert channel.states == ["published"] * 3 and len(channel.instagram.posts) == 3


def test_owner_says_it_is_there(channel):
    unconfirmed(channel, posted=True)
    channel.run(120)
    assert len(channel.instagram.posts) == 1 and channel.states[1] == "queued"  # The others wait.
    assert {"posted", "missing", "repost", "check"} <= set(channel.reels[0]["actions"])
    assert channel.answer(0, "posted", confirmed=False).status_code == 409
    assert channel.answer(0, "posted", version="0" * 64).status_code == 409
    assert channel.answer(0, "posted").status_code == 204
    first = channel.reels[0]
    assert first["state"] == "published" and first["published_at"] and not first.get("actions")
    channel.run(70)
    assert channel.states == ["published"] * 3 and len(channel.instagram.posts) == 3
    assert channel.answer(0, "missing").status_code == 409


def test_owner_says_it_is_not_there(channel):
    unconfirmed(channel, posted=False)
    assert channel.answer(0, "missing").status_code == 204
    channel.run(130)
    assert channel.states == ["failed", "published", "published"] and len(channel.instagram.posts) == 2


def test_owner_says_post_it_again(channel):
    unconfirmed(channel, posted=False)
    lost = channel.instagram.uploads.copy()
    assert channel.answer(0, "repost").status_code == 204
    channel.run(190)
    assert channel.states == ["published"] * 3 and len(channel.instagram.posts) == 3
    assert channel.instagram.posts[0] not in lost


def test_a_wrong_answer_does_not_post_twice(channel):
    # The Reel is public. The owner overlooked it. Instagram itself still knows.
    unconfirmed(channel, posted=True)
    assert channel.answer(0, "repost").status_code == 204
    channel.run(10)
    assert len(channel.instagram.posts) == 1
    assert channel.reels[0]["reason"] == "already_posted"
    assert channel.answer(0, "posted").status_code == 204
    channel.run(130)
    assert channel.states == ["published"] * 3 and len(channel.instagram.posts) == 3


def test_an_expired_upload_was_never_posted(channel):
    unconfirmed(channel, posted=False)
    channel.instagram.uploads.update(dict.fromkeys(channel.instagram.uploads, "EXPIRED"))
    assert channel.answer(0, "check", confirmed=False).status_code == 204
    channel.run(130)
    assert channel.states == ["failed", "published", "published"]
    assert channel.reels[0]["reason"] == "not_published"


@pytest.mark.parametrize("lost_replies", [1, 3])
def test_a_lost_preparation_is_done_again(channel, lost_replies):
    service, create = channel.instagram, channel.instagram.create
    calls = []

    def lossy(*args, **kwargs):
        calls.append(1)
        service.lose = {"create"} if len(calls) <= lost_replies else set()
        return create(*args, **kwargs)
    service.create = lossy
    channel.run(200)
    assert channel.states == ["published"] * 3 and len(service.posts) == len(set(service.posts)) == 3
    assert len(service.uploads) == 3 + lost_replies


def test_one_bad_reel_can_be_skipped(channel):
    # Its private copy is damaged, so it can never be posted.
    media = rows(channel.repo, t.publishing_media)
    first = channel.reels[0]["id"]
    asset = next(row["asset_id"] for row in rows(channel.repo, t.publishing_deliveries) if row["id"] == first)
    key = next(row["id"] for row in media if row["asset_id"] == asset)
    channel.publisher.staging.store.objects[key] = (b"damaged", channel.clock())
    channel.run(100)
    assert channel.states == ["needs_review", "queued", "queued"]
    assert channel.reels[0]["actions"] == ["cancel"]
    assert channel.answer(0, "missing").status_code == 409
    assert channel.answer(0, "cancel").status_code == 204
    channel.run(70)
    assert channel.states == ["cancelled", "published", "published"]


def test_answers_need_the_owner_and_time_left(channel):
    unconfirmed(channel, posted=False)
    channel.client.cookies.set("session", "visitor")
    path = f"{PREFIX}/queue/{channel.link['sequence']}/reels/{'0' * 64}/answer"
    assert channel.client.post(path, json=dict(action="posted", version="0" * 64, confirmed=True)).status_code == 403
    channel.client.cookies.set("session", "second")
    channel.clock.now += timedelta(hours=47)
    channel.publisher.staging.sweep()
    assert "repost" not in channel.reels[0]["actions"] and "missing" in channel.reels[0]["actions"]
    assert channel.answer(0, "repost").status_code == 409
    with channel.repo.engine.connect() as db:
        assert db.scalar(sa.select(sa.func.count()).select_from(t.publishing_attempts)) > 0
