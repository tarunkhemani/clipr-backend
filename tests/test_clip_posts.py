"""Post a finished clip through the Instagram queue. Instagram is simulated, the copies are real."""
from datetime import timedelta

import pytest

from app.api.publishing import PREFIX, intake
from app.core.settings import get_settings
from app.domain.base import new_id
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.publisher.instagram import InstagramAdapter
from app.publisher.runtime import Publisher
from app.storage import tables as t
from app.storage.asset_service import AssetService
from app.storage.publishing_accounts import ConnectedProvider
from app.storage.retention_service import RetentionService
from app.worker.runtime import Worker
from test_instagram_stuck import Instagram, mp4s
from test_publishing_instagram_queue import declare, enqueue, owner, register_upload, request_for, save_link
from test_publishing_queue import URL, claim_render, complete_render, repo, rows
from test_publishing_staging import PrivateStore
from app.domain.records import Provenance

SECOND = 1_000_000


class Shop:
    """Finished clips of an ordinary job, the worker and a publisher with a stand-in for Instagram."""

    def __init__(self, repo, identity, client, files):
        self.repo, self.client, self.clock, self.files = repo, client, identity.clock, files
        self.worker = Worker(repo)
        self.worker.queue.clock = self.clock
        self.worker.retention.clock = self.clock
        client.app.dependency_overrides[intake] = lambda: self.worker.intake
        self.source = register_upload(repo, b"original")
        self.instagram, store = Instagram(self.clock), PrivateStore(self.clock)
        adapter = InstagramAdapter(repo, store, self.instagram, clock=self.clock, instagram_owner="owner",
                                   sign_get=lambda key, expires_at: "https://objects.invalid/" + key)
        self.publisher = Publisher(repo, store, {"instagram": ConnectedProvider(identity.service(repo), "owner", adapter)},
                                   max_bytes=64_000_000, clock=self.clock, instagram_owner="owner")
        self.publisher.dispatch.set_paused(False)

    def job(self, spans, *, auto=False, key="job", url=URL):
        project, revision = save_link(self.client, url, key)
        if auto:
            if not rows(self.repo, t.publishing_originals):
                declare(self.client, self.source, URL)
            enqueue(self.client, project, request_for(revision, key=key))
            job = self.worker.intake.promote_next()
        else:
            response = self.client.post(f"/api/v1/projects/{project}/creations",
                                        json=dict(expected_revision=revision, idempotency_key=key))
            assert response.status_code == 202, response.text
            job = response.json()["id"]
        claim, clips = claim_render(self.worker.queue, job, source=self.repo.get_asset(self.source)), []
        for number, (start, end) in enumerate(spans, 1):
            path = self.repo.store.root / "clips" / f"{new_id()}.mp4"
            path.write_bytes(self.files[number - 1])
            asset = AssetService(self.repo)._record(path, *self._media(path), Provenance(origin="derived"))
            card = dict(clip_number=number, title=f"Clip {number} of {key}", selection_method="ranked",
                        recommendation=dict(source=dict(start_us=start * SECOND, end_us=end * SECOND)))
            self.worker.queue.register_asset(claim, asset, path, alias=("clip", job, number), clip_card=card)
            clips.append(asset.id)
        complete_render(self.worker.queue, claim)
        return project, job, clips

    @staticmethod
    def _media(path):
        from app.storage.asset_service import inspect_asset
        return inspect_asset(path)

    def check(self, job, clip):
        response = self.client.get(f"{PREFIX}/clips/{job}/{clip}")
        assert response.status_code == 200, response.text
        return response.json()

    def post(self, job, clip, *, key="post", caption="Look at this", seen=None, **changes):
        seen = seen or self.check(job, clip)
        return self.client.post(f"{PREFIX}/clips/{job}/{clip}", json=dict(media_asset_id=seen["media_asset_id"],
            idempotency_key=key, similar_version=seen["similar_version"], consent=request_for(1, caption=caption)["consent"], **changes))

    def work(self):
        while self.worker.run_once():
            pass
        self.worker.publishing.expand_next()

    def run(self, minutes):
        while self.publisher.prepare_next():
            pass
        for _ in range(minutes):
            while self.publisher.deliver_next("instagram"):
                pass
            self.clock.now += timedelta(minutes=1)

    def overview(self):
        response = self.client.get(PREFIX + "/overview")
        assert response.status_code == 200, response.text
        return response.json()


@pytest.fixture
def shop(repo, owner, mp4s):
    return Shop(repo, *owner, mp4s)


def test_a_finished_clip_is_posted_with_its_own_caption(shop, repo):
    project, job, (first, second, _) = shop.job([(10, 40), (100, 130), (200, 230)])
    seen = shop.check(job, second)
    assert seen["state"] == "ready" and not seen["similar"] and not seen.get("problem")
    receipt = shop.post(job, second, caption="My own words 🎬")
    assert receipt.status_code == 202, receipt.text
    assert shop.post(job, second, caption="My own words 🎬", seen=seen).json() == receipt.json()  # The same press twice.
    assert shop.post(job, second, caption="Other words", seen=seen).status_code == 409
    waiting, = shop.overview()
    assert waiting["clip"] == dict(title="Clip 2 of job", clip_number=2, source_job_id=job)
    assert waiting["reel_state"] == "pending" and waiting["reel_actions"] == ["pause", "cancel"]
    shop.work()
    shop.run(5)
    entry, = shop.overview()
    assert [reel["state"] for reel in entry["reels"]] == ["published"] and len(shop.instagram.posts) == 1
    assert list(shop.instagram.captions.values()) == ["My own words 🎬"]
    # The project still shows its clips, not the copy.
    listed = shop.client.get(f"/api/v1/projects/{project}/jobs").json()
    assert [item["id"] for item in listed] == [job]
    copy = AssetService(repo).resolve(repo.get_job(receipt.json()["job_id"]).artifact_ids[0])[1]
    before, after = probe_media(AssetService(repo).resolve(second)[1]), probe_media(copy)
    assert (after.video.width, after.video.height, after.video.frame_rate) == (before.video.width, before.video.height, before.video.frame_rate)
    assert abs(after.duration_us - before.duration_us) < 50_000


def test_clips_wait_their_hour_behind_auto_post(shop):
    _, auto, _ = shop.job([(10, 40)], auto=True, key="auto")
    shop.work()
    _, job, clips = shop.job([(300, 330), (400, 430)], key="own")
    assert shop.post(job, clips[1]).status_code == 202
    shop.work()
    shop.run(50)
    assert len(shop.instagram.posts) == 1
    shop.run(30)
    assert len(shop.instagram.posts) == 2
    posted, automatic = shop.overview()
    assert "clip" not in automatic and automatic["reels"][0]["state"] == posted["reels"][0]["state"] == "published"


def test_the_same_moment_needs_a_second_confirmation(shop):
    _, auto, _ = shop.job([(10, 40)], auto=True, key="auto")
    shop.work()
    # The same video again, cut a little differently: another file, the same moment.
    _, job, (same, other, _) = shop.job([(14, 44), (100, 130), (38, 70)], key="again")
    clean = shop.check(job, other)
    assert not clean["similar"] and not shop.check(job, _)["similar"]
    seen = shop.check(job, same)
    assert [(post["state"], post["clip_number"]) for post in seen["similar"]] == [("scheduled", 1)]
    refused = shop.post(job, same)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "moment_already_posted"
    # A list that was read before the other post does not count as a confirmation.
    assert shop.post(job, same, seen=dict(seen, similar_version=clean["similar_version"]), repeat_confirmed=True).status_code == 409
    assert shop.post(job, same, repeat_confirmed=True).status_code == 202
    shop.work()
    entry = shop.overview()[0]
    assert entry["reels"][0]["repeats"][0]["sequence"] == 1  # The queue page says so, too.
    shop.run(70)
    assert len(shop.instagram.posts) == 2


def test_two_tabs_cannot_post_one_clip_twice(shop):
    _, job, (clip,) = shop.job([(10, 40)])
    seen = shop.check(job, clip)
    assert shop.post(job, clip, key="tab-1", seen=seen).status_code == 202
    assert shop.post(job, clip, key="tab-2", seen=seen).status_code == 409
    assert [post["state"] for post in shop.check(job, clip)["similar"]] == ["making"]


def test_a_cancelled_post_can_be_made_again(shop):
    _, job, (clip,) = shop.job([(10, 40)])
    first = shop.post(job, clip, key="first").json()
    shop.work()
    cancel = shop.client.post(f"{PREFIX}/queue/{first['sequence']}/reels", json=dict(action="cancel"))
    assert cancel.status_code == 204
    assert not shop.check(job, clip)["similar"]
    assert shop.post(job, clip, key="second").status_code == 202
    shop.work()
    shop.run(70)
    assert [entry["reels"][0]["state"] for entry in shop.overview()] == ["published", "cancelled"]
    assert len(shop.instagram.posts) == 1


def test_going_back_waits_for_a_clip_posted_by_hand(shop, capsys):
    from tools import ready_older_version
    _, job, (clip,) = shop.job([(10, 40)])
    first = shop.post(job, clip).json()
    shop.work()
    with pytest.raises(SystemExit) as refused:
        ready_older_version.main()
    assert refused.value.code == 3 and "1 clips posted by hand" in capsys.readouterr().err
    assert shop.client.post(f"{PREFIX}/queue/{first['sequence']}/reels", json=dict(action="cancel")).status_code == 204
    assert ready_older_version.main() == 0


def test_cancelled_before_the_copy_is_ready(shop):
    _, job, (clip,) = shop.job([(10, 40)])
    first = shop.post(job, clip).json()
    assert shop.client.post(f"{PREFIX}/queue/{first['sequence']}/reels", json=dict(action="cancel")).status_code == 204
    shop.work()
    shop.run(70)
    assert not shop.instagram.posts and not shop.overview()[0]["reels"]


def test_a_waiting_clip_outlives_its_download_time(shop, repo):
    _, job, (clip,) = shop.job([(10, 40)])
    assert shop.post(job, clip).status_code == 202
    shop.clock.now += timedelta(minutes=30)  # Results are kept for 20 minutes on the server.
    shop.worker.retention.sweep(new_id())
    shop.work()
    shop.run(5)
    assert len(shop.instagram.posts) == 1
    late = shop.check(job, clip) if repo.get_asset(clip).availability == "available" else None
    assert late is None or late["problem"] == "expired" or late["state"] != "ready"


@pytest.mark.parametrize("change, status", [
    (dict(consent=dict(rights_confirmed=False)), 422), (dict(consent=dict(confirmed=False)), 422),
    (dict(media_asset_id="f" * 32), 409), (dict(consent=dict(account=dict(platform="instagram", account_id="old"))), 409),
    (dict(consent=dict(youtube=dict(account=dict(platform="youtube", account_id="fake-channel"), visibility="public",
                                    made_for_kids=False, contains_synthetic_media=False))), 422)])
def test_nothing_is_queued_without_a_valid_approval(shop, repo, change, status):
    _, job, (clip,) = shop.job([(10, 40)])
    seen = shop.check(job, clip)
    body = dict(media_asset_id=clip, idempotency_key="x", similar_version=seen["similar_version"], consent=request_for(1)["consent"])
    for name, value in change.items():
        body[name] = {**body[name], **value} if isinstance(value, dict) else value
    assert shop.client.post(f"{PREFIX}/clips/{job}/{clip}", json=body).status_code == status
    shop.client.cookies.set("session", "visitor")
    assert shop.client.get(f"{PREFIX}/clips/{job}/{clip}").status_code == 403
    assert not rows(repo, t.clip_posts) and len(rows(repo, t.jobs)) == 1


def test_the_switch_turns_it_off(shop, monkeypatch):
    _, job, (clip,) = shop.job([(10, 40)])
    assert shop.client.get("/api/v1/capabilities").json()["post_finished_clips"] is True
    monkeypatch.setenv("CLIPR_POST_FINISHED_CLIPS", "false")
    get_settings.cache_clear()
    shop.worker.queue.settings = get_settings()
    assert "post_finished_clips" not in shop.client.get("/api/v1/capabilities").json()
    assert shop.client.get(f"{PREFIX}/clips/{job}/{clip}").status_code == 404


@pytest.mark.parametrize("rate,pictures", [("30", 90), ("30", 91), ("30", 92), ("30000/1001", 91), ("30000/1001", 92), ("24", 74)])
def test_a_clip_of_any_length_keeps_every_picture(shop, repo, tmp_path, rate, pictures):
    """A third of all lengths at 30 pictures a second end in ...667 microseconds, which once asked for a picture too many."""
    path = tmp_path / "clip.mp4"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s=180x320:r={rate}", "-f", "lavfi", "-i",
        "sine=440:sample_rate=48000", "-frames:v", str(pictures), "-t", "4", "-shortest", "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-ac", "2", "-movflags", "+faststart", str(path)])
    shop.files = [path.read_bytes()]
    _, job, (clip,) = shop.job([(10, 40)])
    before = repo.get_asset(clip).metadata.streams[0].duration_us
    assert shop.post(job, clip).status_code in (200, 201, 202)
    shop.work()
    made = repo.get_job(shop.overview()[0]["receipt"]["job_id"])
    assert made.state == "completed", made.errors
    copy = repo.get_asset(shop.worker.queue.results(made.id)["render"].data["clips"][0]["asset_id"])
    assert abs(copy.metadata.streams[0].duration_us - before) <= 2
