"""A YouTube, Twitch or Kick link, whole or in part, goes from the queue to simulated posts. No site is asked."""
from datetime import timedelta
from itertools import count
from pathlib import Path
import shutil

import pytest

from app.api.publishing import PREFIX, intake
from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.drafts import AcceptedInstagramLink
from app.domain.publishing import InstagramBinding
from app.media import youtube
from app.publisher.instagram import InstagramAdapter
from app.publisher.runtime import Publisher
from app.publisher.youtube import UploadResponse, VideoStatus, YouTubeAdapter
from app.storage import tables as t
from app.storage.asset_service import AssetService, inspect_asset
from app.storage.publishing_accounts import ConnectedProvider
from app.storage.publishing_service import instagram_source_approved
from app.domain.records import Provenance
from app.worker.contracts import StageOutput
from app.worker.runtime import Worker
from test_imports import INFO, media
from test_instagram_stuck import Instagram, mp4s
from test_publishing_access import connect
from test_publishing_instagram_queue import enqueue, owner, register_upload, request_for
from test_publishing_queue import URL, repo, rows
from test_publishing_staging import PrivateStore
from test_publishing_youtube_live import SHORT

SECOND = 1_000_000
TWITCH = "https://www.twitch.tv/videos/2967878539"
KICK = "https://kick.com/xqc/videos/01a2c408-c5d8-7399-a5ae-94aa744f8f2f"
KEYS = {URL: "AbCdEfGhI_1", TWITCH: "twitch:2967878539", KICK: "kick:01a2c408-c5d8-7399-a5ae-94aa744f8f2f"}
SITES = {URL: "youtube", TWITCH: "twitch", KICK: "kick"}
PART = (7200, 7230)
INSTAGRAM = request_for(1)["consent"]["account"]
PLACES = {"instagram": dict(account=INSTAGRAM), "youtube": dict(youtube=SHORT), "both": dict(account=INSTAGRAM, youtube=SHORT)}


class Shorts:
    """Keeps every private upload and every public Short, like the real service."""

    def __init__(self, clock):
        self.clock, self.uploads, self.public, self.numbers = clock, {}, {}, count(1)

    def initiate(self, token, metadata, size):
        session = f"https://upload.invalid/{next(self.numbers)}"
        self.uploads[session] = dict(metadata=metadata, size=size, got=b"")
        return session

    def put(self, token, session, content_range, payload):
        upload = self.uploads[session]
        upload["got"] += payload
        if len(upload["got"]) == upload["size"]:
            return UploadResponse(201, video_id="short-" + session.rsplit("/", 1)[1])
        return UploadResponse(308, f"bytes=0-{len(upload['got']) - 1}" if upload["got"] else None)

    def status(self, token, video_id):
        return VideoStatus(video_id, "fake-channel", "succeeded", "public" if video_id in self.public else "private", self.public.get(video_id))

    def visibility(self, token, video_id, privacy):
        self.public[video_id] = self.clock()


class Everything:
    """The owner's page, the worker with a pretend site, and the publisher with a pretend Instagram and YouTube."""

    def __init__(self, repo, identity, client, files, source, monkeypatch):
        self.repo, self.client, self.clock, self.files, self.asked = repo, client, identity.clock, files, []
        connect(client, "youtube")
        self.worker = Worker(repo)
        self.worker.queue.clock = self.worker.retention.clock = self.clock
        client.app.dependency_overrides[intake] = lambda: self.worker.intake

        def download(attempt, url, *, part=None, **limits):
            self.asked.append((url, part))
            path = Path(attempt.path(".mp4"))
            shutil.copyfile(source, path)
            return path, {**INFO, **({"part": {"start": part[0] - 4.0, "end": float(part[1]), "video_duration": 20_000.0}} if part else {})}, url
        monkeypatch.setattr(youtube, "download_with_retry", download)
        self.instagram, self.shorts, store = Instagram(self.clock), Shorts(self.clock), PrivateStore(self.clock)
        accounts = identity.service(repo)
        self.publisher = Publisher(repo, store, {
            "instagram": ConnectedProvider(accounts, "owner", InstagramAdapter(repo, store, self.instagram, clock=self.clock,
                instagram_owner="owner", sign_get=lambda key, expires_at: "https://objects.invalid/" + key)),
            "youtube": ConnectedProvider(accounts, "owner", YouTubeAdapter(repo, store, self.shorts, key=identity.key,
                clock=self.clock, instagram_owner="owner"))}, max_bytes=64_000_000, clock=self.clock, instagram_owner="owner")
        self.publisher.dispatch.set_paused(False)

    def draft(self, url, *, part=None, name="link", **changes):
        project = self.client.post("/api/v1/projects", json={"name": name, "kind": "clips"}).json()["id"]
        chosen = dict(part_start_seconds=part[0], part_end_seconds=part[1]) if part else {}
        saved = self.client.put(f"/api/v1/projects/{project}/draft", json=dict(expected_revision=1, save_id=new_id(), name=name,
            draft=dict(kind="clips", url=url, include_gameplay=False, **{"max_clips": 3, **chosen, **changes})))
        assert saved.status_code == 200, saved.text
        return project, saved.json()["draft_revision"]

    @staticmethod
    def body(revision, link, where="instagram", *, key="link", download=True):
        body = request_for(revision, link, key=key)
        body["consent"].pop("account")
        body["consent"].update(PLACES[where], **({"download_confirmed": True} if download else {}))
        return body

    def queue(self, url, *, part=None, where="instagram", key="link", **options):
        project, revision = self.draft(url, part=part, name=key)
        link = f"{url}#t={part[0]}-{part[1]}" if part else url
        return enqueue(self.client, project, self.body(revision, link, where, key=key, **options))

    def refused(self, url, link=None, *, where="instagram", download=True, **draft):
        project, revision = self.draft(url, **draft)
        response = self.client.post(f"{PREFIX}/projects/{project}/queue", json=self.body(revision, link or url, where, download=download))
        assert response.status_code >= 400, response.text
        assert not rows(self.repo, t.publishing_intake) and not rows(self.repo, t.jobs)
        return response.json()["error"]

    def finish(self, spans, titles=None):
        """Run the real import of the next queued link and hand over finished clips."""
        assert self.worker.run_once()
        queue = self.worker.queue
        for stage in ("transcription", "selection"):
            claim = queue.claim(new_id())
            assert claim.stage == stage
            queue.complete(claim, StageOutput())
        claim, clips = queue.claim(new_id()), []
        for number, (start, end) in enumerate(spans, 1):
            path = self.repo.store.root / "clips" / f"{new_id()}.mp4"
            path.write_bytes(self.files[number - 1] + b"\0\0\0\x0cfree" + claim.job.id[:4].encode())
            asset = AssetService(self.repo)._record(path, *inspect_asset(path), Provenance(origin="derived"))
            queue.register_asset(claim, asset, path, alias=("clip", claim.job.id, number), clip_card=dict(clip_number=number,
                **(titles[number - 1] if titles else dict(title=f"Clip {number}")), selection_method="ranked", recommendation=dict(source=dict(start_us=start * SECOND, end_us=end * SECOND))))
            clips.append(asset.id)
        queue.complete(claim, queue.results(claim.job.id)["render"])
        self.worker.publishing.expand_next()
        return claim.job.id, clips

    def post(self, minutes, *, step=1):
        while self.publisher.prepare_next():
            pass
        for _ in range(0, minutes, step):
            for platform in self.publisher.providers:
                while self.publisher.deliver_next(platform):
                    pass
            self.clock.now += timedelta(minutes=step)

    def overview(self):
        response = self.client.get(PREFIX + "/overview")
        assert response.status_code == 200, response.text
        return response.json()


@pytest.fixture
def clipr(repo, owner, mp4s, media, monkeypatch):
    return Everything(repo, *owner, mp4s, media / "landscape_audio.mp4", monkeypatch)


@pytest.mark.parametrize("where", PLACES)
@pytest.mark.parametrize("url, part", [(TWITCH, PART), (KICK, PART), (URL, PART), (TWITCH, None), (KICK, None), (URL, None)])
def test_a_link_goes_from_the_queue_to_simulated_posts(clipr, url, part, where):
    receipt = clipr.queue(url, part=part, where=where)
    assert receipt["state"] == "waiting" and receipt["video_id"] == KEYS[url]
    whole_youtube = url == URL and not part
    chosen = dict(start_seconds=part[0], end_seconds=part[1]) if part else {}
    assert receipt.get("source") == (None if whole_youtube else dict(site=SITES[url], url=url, **chosen))
    job, clips = clipr.finish([(1, 11), (12, 22)])
    assert clipr.asked == [(url, part)]
    clipr.post(90)
    entry, = clipr.overview()
    places = {"instagram", "youtube"} if where == "both" else {where}
    assert {reel["platform"] for reel in entry["reels"]} == places and len(entry["reels"]) == 2 * len(places)
    assert {reel["state"] for reel in entry["reels"]} == {"published"} and not entry["holds"]
    assert len(clipr.instagram.posts) == 2 * ("instagram" in places) and len(clipr.shorts.public) == 2 * ("youtube" in places)
    for place in places:  # One hour between the posts of each account.
        first, second = sorted(row.scheduled_us for row in rows(clipr.repo, t.publishing_reservations) if row.platform == place)
        assert second - first >= 3600 * SECOND


def test_a_whole_youtube_link_is_saved_as_before(clipr):
    """An older version must still be able to read it, and entries saved by an older version mean the same."""
    receipt = clipr.queue(URL)
    saved, = rows(clipr.repo, t.publishing_intake)
    assert "source" not in receipt and saved.request["approval"]["source_url"] == URL
    assert clipr.worker.run_once()
    instruction, = [row.instruction["instagram"] for row in rows(clipr.repo, t.publishing_intents)]
    assert instruction["video_id"] == "AbCdEfGhI_1"
    assert set(instruction) == {"owner_id", "sequence", "approved_us", "video_id", "original", "consent"}


def test_the_chosen_part_is_saved_once_and_a_repeated_request_is_the_same_entry(clipr):
    project, revision = clipr.draft(TWITCH + "?t=1h", part=PART)
    body = clipr.body(revision, "https://m.twitch.tv/videos/2967878539#t=7200-7230")
    first = enqueue(clipr.client, project, body)
    assert enqueue(clipr.client, project, {**body, "source_url": TWITCH + "#t=7200-7230"}) == first
    link = AcceptedInstagramLink.model_validate(rows(clipr.repo, t.publishing_intake)[0].request)
    assert link.approval.source_url == link.draft.url == TWITCH + "#t=7200-7230"
    assert link.draft.part_start_seconds is None and link.draft.part_end_seconds is None
    other = clipr.client.post(f"{PREFIX}/projects/{project}/queue", json={**body, "source_url": TWITCH + "#t=7200-7231"})
    assert other.status_code == 409 and other.json()["error"]["code"] == "idempotency_conflict"


@pytest.mark.parametrize("url, link, draft, code", [
    (TWITCH, TWITCH, dict(part=PART), "publishing_link_changed"),  # The draft has a part that nobody confirmed.
    (TWITCH, TWITCH + "#t=7200-7230", {}, "publishing_link_changed"),
    (TWITCH, TWITCH + "#t=7200-7231", dict(part=PART), "publishing_link_changed"),
    (TWITCH, URL, {}, "publishing_link_changed"),
    (KICK, KICK.replace("8f2f", "8f2e"), {}, "publishing_link_changed"),
    ("https://www.twitch.tv/monstercat", None, {}, "unsupported_twitch_link"),
    ("https://kick.com/xqc", None, {}, "unsupported_kick_link"),
    ("https://example.com/video", None, {}, "publishing_link_invalid"),
    (TWITCH, TWITCH, dict(part_start_seconds=50), "import_part_invalid"),
    (TWITCH, TWITCH + "#t=60-50", dict(part=(60, 50)), "import_part_invalid"),
    (KICK, KICK + "#t=0-99999", dict(part=(0, 99999)), "import_too_long"),
])
def test_a_link_that_cannot_work_is_refused_before_it_waits(clipr, monkeypatch, url, link, draft, code):
    monkeypatch.setenv("CLIPR_IMPORT_MAX_DURATION_SECONDS", "10800")
    get_settings.cache_clear()
    clipr.worker.queue.settings = get_settings()
    assert clipr.refused(url, link, **draft)["code"] == code


def test_a_site_that_is_switched_off_takes_no_new_links(clipr, monkeypatch):
    monkeypatch.setenv("CLIPR_TWITCH_LINKS", "false")
    get_settings.cache_clear()
    assert clipr.refused(TWITCH)["code"] == "link_site_off"
    assert clipr.queue(KICK)["state"] == "waiting"


def test_an_attached_original_belongs_to_its_part(clipr, media):
    from test_publishing_queue import media_fixture
    entry = clipr.queue(TWITCH, part=PART, download=False)
    assert entry["state"] == "needs_original"
    path = f"{PREFIX}/queue/{entry['sequence']}/original"

    def upload(seconds, name=None):
        asset, file = media_fixture(clipr.repo, f"{seconds}{name}".encode(), provenance=Provenance(origin="upload", source_identity=name))
        asset = asset.model_copy(update={"metadata": asset.metadata.model_copy(update={"duration_us": seconds * SECOND})})
        clipr.repo.register_asset(asset, file)
        return asset.id

    def attach(asset, **more):
        return clipr.client.post(path, json=dict(asset_id=asset, rights_confirmed=True, **more))
    assert attach(upload(7000)).json()["error"]["code"] == "upload_not_the_part"  # Probably the whole stream.
    assert attach(upload(30, TWITCH + "#t=0-30")).status_code == 409  # Made for another part.
    good = upload(30)
    assert attach(good, url=TWITCH + "#t=0-30").status_code == 409
    accepted = attach(good, url=TWITCH + "#t=7200-7230")
    assert accepted.status_code == 200 and accepted.json()["state"] == "waiting"
    assert rows(clipr.repo, t.publishing_originals)[0].video_id == "twitch:2967878539#t=7200-7230"
    # Another part of the same stream is another source, which still has no original.
    assert clipr.queue(TWITCH, part=(0, 30), key="other", download=False)["state"] == "needs_original"
    job = clipr.worker.intake.promote_next()
    assert clipr.worker.queue.plan_for(job).parameters["source_asset_id"] == good


def test_the_same_moment_is_noticed_across_parts_and_not_across_sites(clipr):
    clipr.queue(TWITCH, part=(7200, 7260), key="first")
    clipr.finish([(10, 40)])  # The pretend download begins four seconds early: 7206 to 7236.
    clipr.queue(TWITCH, part=(7190, 7250), key="second")
    clipr.finish([(21, 50), (1, 11)])  # 7207 to 7236, and a moment before it.
    clipr.queue(KICK, part=(7190, 7250), key="third")
    clipr.finish([(21, 50)])
    kick, second, first = clipr.overview()
    repeats = {reel["clip_number"]: [post["sequence"] for post in reel.get("repeats", [])] for reel in second["reels"]}
    assert repeats == {1: [first["receipt"]["sequence"]], 2: []}
    assert "repeats" not in kick["reels"][0]


def test_an_attached_part_is_compared_on_the_clock_of_the_stream(clipr):
    from test_publishing_queue import media_fixture
    from app.storage.clip_posts import _spans
    entry = clipr.queue(TWITCH, part=PART, download=False)
    asset, file = media_fixture(clipr.repo, b"part", provenance=Provenance(origin="upload"))
    asset = asset.model_copy(update={"metadata": asset.metadata.model_copy(update={"duration_us": 30 * SECOND})})
    clipr.repo.register_asset(asset, file)
    assert clipr.client.post(f"{PREFIX}/queue/{entry['sequence']}/original", json=dict(asset_id=asset.id, rights_confirmed=True)).status_code == 200
    job, _ = clipr.finish([(1, 11)])
    with clipr.repo.engine.connect() as db:
        assert _spans(db, job) == {1: (7201 * SECOND, 7211 * SECOND)}


def test_a_clip_posted_by_hand_warns_the_queue_also_when_it_was_saved_without_its_stream(clipr):
    project, revision = clipr.draft(TWITCH, part=(7200, 7260))
    made = clipr.client.post(f"/api/v1/projects/{project}/creations", json=dict(expected_revision=revision, idempotency_key="own"))
    assert made.status_code == 202, made.text
    job, (clip,) = clipr.finish([(10, 40)])
    seen = clipr.client.get(f"{PREFIX}/clips/{job}/{clip}").json()
    posted = clipr.client.post(f"{PREFIX}/clips/{job}/{clip}", json=dict(media_asset_id=seen["media_asset_id"], idempotency_key="hand",
        similar_version=seen["similar_version"], consent=request_for(1)["consent"]))
    assert posted.status_code == 202, posted.text
    assert rows(clipr.repo, t.clip_posts)[0].video_id == "twitch:2967878539"
    binding = rows(clipr.repo, t.publishing_intents)[0].instruction["instagram"]
    assert binding["video_id"] == "-----------" and "source_url" not in binding  # As the version of 1 January writes it.
    while clipr.worker.run_once():
        pass
    with clipr.repo.engine.begin() as db:  # The version of 1 January saved no video for it.
        db.execute(t.clip_posts.update().values(video_id=None))
    clipr.queue(TWITCH, part=(7190, 7250), key="later")
    clipr.finish([(21, 50)])
    later = clipr.overview()[0]
    assert [post["sequence"] for post in later["reels"][0]["repeats"]] == [posted.json()["sequence"]]


def test_another_download_is_never_posted_for_a_part(clipr):
    """The check before the posts are planned and again right before each of them."""
    clipr.queue(TWITCH, part=PART)
    job, _ = clipr.finish([(1, 11)])
    binding = InstagramBinding.model_validate(rows(clipr.repo, t.publishing_intents)[0].instruction["instagram"])
    with clipr.repo.engine.connect() as db:
        assert instagram_source_approved(db, job, binding)
        for video_id, source_url in (("twitch:2967878539", TWITCH), ("twitch:2967878539", TWITCH + "#t=0-30"),
                                     (KEYS[KICK], KICK), ("AbCdEfGhI_1", None), ("AbCdEfGhI_1", URL + "#t=7200-7230")):
            other = InstagramBinding.model_validate({**binding.model_dump(), "video_id": video_id, "source_url": source_url})
            assert not instagram_source_approved(db, job, other)


@pytest.mark.parametrize("video_id, source_url", [
    ("twitch:2967878539", None), ("AbCdEfGhI_1", TWITCH), ("twitch:2967878539", KICK), ("AbCdEfGhI_1", URL),
    ("twitch:2967878539", "https://m.twitch.tv/videos/2967878539"), ("twitch:abc", TWITCH), ("2967878539", TWITCH)])
def test_an_entry_names_one_source_only(video_id, source_url):
    with pytest.raises(ValueError):
        InstagramBinding(owner_id="owner", sequence=1, approved_us=1, video_id=video_id, source_url=source_url, original=None,
                         consent={**request_for(1)["consent"], "download_confirmed": True})


class ByHand:
    """Finished clips of a job that the owner started, and the form "Post" on each of them."""

    def __init__(self, clipr):
        self.clipr = clipr

    def job(self, spans, *, url=TWITCH, part=(7200, 7260), key="own"):
        project, revision = self.clipr.draft(url, part=part, name=key)
        made = self.clipr.client.post(f"/api/v1/projects/{project}/creations", json=dict(expected_revision=revision, idempotency_key=key))
        assert made.status_code == 202, made.text
        return self.clipr.finish(spans)

    def check(self, job, clip):
        response = self.clipr.client.get(f"{PREFIX}/clips/{job}/{clip}/accounts")
        assert response.status_code == 200, response.text
        return response.json()

    def body(self, seen, where="both", *, title="My title", key="hand", again=False, **consent):
        body = dict(media_asset_id=seen["media_asset_id"], idempotency_key=key,
                    consent={**self.clipr.body(1, URL, where, download=False)["consent"], **consent})
        if where != "youtube":
            body.update(similar_version=seen["similar_version"], repeat_confirmed=again is True or again == "instagram")
        if where != "instagram":
            body["youtube"] = dict(title=title, similar_version=seen["youtube"]["similar_version"],
                                   repeat_confirmed=again is True or again == "youtube")
        return body

    def send(self, job, clip, body):
        return self.clipr.client.post(f"{PREFIX}/clips/{job}/{clip}", json=body)

    def post(self, job, clip, where="both", **options):
        response = self.send(job, clip, self.body(self.check(job, clip), where, **options))
        assert response.status_code == 202, response.text
        self.work()
        return response.json()

    def work(self):
        while self.clipr.worker.run_once():
            pass
        self.clipr.worker.publishing.expand_next()

    def states(self, entry=0):
        return {reel["platform"]: reel["state"] for reel in self.clipr.overview()[entry]["reels"]}


@pytest.fixture
def hand(clipr):
    return ByHand(clipr)


@pytest.mark.parametrize("where", PLACES)
def test_one_finished_clip_reaches_the_chosen_accounts(clipr, hand, where):
    job, (clip,) = hand.job([(1, 11)])
    seen = hand.check(job, clip)
    assert seen["youtube"]["similar"] == [] and "problem" not in {name for name, value in seen["youtube"].items() if value}
    body = hand.body(seen, where, title="  Who won   the race? 🏁 ")
    first = hand.send(job, clip, body)
    assert first.status_code == 202, first.text
    assert hand.send(job, clip, body).json() == first.json()  # The same press twice.
    hand.work()
    clipr.post(5)
    places = {"instagram", "youtube"} if where == "both" else {where}
    entry, = clipr.overview()
    assert hand.states() == {place: "published" for place in places} and not entry["holds"]
    assert entry["clip"] == dict(title="Clip 1", clip_number=1, source_job_id=job)  # The queue names the clip as the results do.
    assert len(clipr.instagram.posts) == ("instagram" in places) and len(clipr.shorts.public) == ("youtube" in places)
    caption = request_for(1)["consent"]["metadata"]["reel_caption"]
    if "instagram" in places:
        assert list(clipr.instagram.captions.values()) == [caption]
    if "youtube" in places:
        upload, = clipr.shorts.uploads.values()
        assert upload["metadata"]["snippet"]["title"] == "Who won the race? 🏁" and upload["metadata"]["snippet"]["description"] == caption
        assert upload["metadata"]["status"]["selfDeclaredMadeForKids"] is False


def test_an_older_page_gets_the_answer_it_knows(clipr, hand):
    job, (clip,) = hand.job([(1, 11)])
    old = clipr.client.get(f"{PREFIX}/clips/{job}/{clip}").json()
    assert "youtube" not in old and set(old) <= {"state", "problem", "media_asset_id", "similar", "similar_version", "next_slot"}


def test_when_instagram_refuses_the_short_still_goes_out(clipr, hand):
    job, (one, two) = hand.job([(1, 11), (20, 30)])
    hand.post(job, one)
    hand.post(job, two, key="next")
    clipr.instagram.publish_works, clipr.instagram.lose = False, {"publish"}
    clipr.post(30)
    assert hand.states(1) == {"instagram": "needs_review", "youtube": "published"}
    # The open question on Instagram holds up later Reels, and no Short.
    clipr.post(90, step=5)
    assert hand.states()["youtube"] == "published" and hand.states()["instagram"] != "published"
    assert len(clipr.shorts.public) == 2 and not clipr.instagram.posts


def test_when_youtube_refuses_the_reel_still_goes_out(clipr, hand, monkeypatch):
    job, (clip,) = hand.job([(1, 11)])
    monkeypatch.setattr(clipr.shorts, "status", lambda token, video: VideoStatus(video, "fake-channel", "rejected", "private"))
    hand.post(job, clip)
    clipr.post(30)
    assert hand.states()["instagram"] == "published" and hand.states()["youtube"] in {"failed", "needs_review"}
    assert len(clipr.instagram.posts) == 1 and not clipr.shorts.public


def test_an_account_that_was_disconnected_does_not_stop_the_other(clipr, hand):
    job, (clip,) = hand.job([(1, 11)])
    assert hand.send(job, clip, hand.body(hand.check(job, clip))).status_code == 202
    with clipr.repo.engine.begin() as db:
        db.execute(t.publishing_accounts.delete().where(t.publishing_accounts.c.platform == "instagram"))
    hand.work()
    clipr.post(5)
    assert hand.states() == {"youtube": "published"} and clipr.overview()[0]["holds"] == ["destination_not_authorized"]


def test_a_file_that_only_instagram_refuses_still_becomes_a_short(clipr, hand, monkeypatch):
    monkeypatch.setattr("app.worker.clip_post.suitable", lambda *args: None)
    job, (one, two, three) = hand.job([(1, 11), (20, 30), (40, 50)])
    hand.post(job, one)
    hand.post(job, two, "youtube", key="short")
    hand.post(job, three, "instagram", key="reel")
    assert not hand.check(job, one)["similar"]  # It may still be posted to Instagram.
    clipr.post(90, step=5)
    reel, short, both = clipr.overview()
    assert reel["processing_reason"] == "reel_not_accepted" and not reel["reels"]
    assert hand.states(1) == hand.states(2) == {"youtube": "published"}
    assert not short["holds"] and both["holds"] == ["reel_not_accepted"]


def test_each_account_has_its_own_repeat_warning(clipr, hand):
    job, (clip,) = hand.job([(1, 11)])
    first = hand.post(job, clip, "instagram", key="first")
    seen = hand.check(job, clip)
    assert [post["sequence"] for post in seen["similar"]] == [first["sequence"]] and not seen["youtube"]["similar"]
    second = hand.post(job, clip, "youtube", key="second")
    seen = hand.check(job, clip)
    assert [[post["sequence"] for post in part["similar"]] for part in (seen, seen["youtube"])] == [[first["sequence"]], [second["sequence"]]]
    # For both, each repeat is confirmed by itself.
    for again in (False, "instagram", "youtube"):
        refused = hand.send(job, clip, hand.body(seen, key=f"no-{again}", again=again))
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "moment_already_posted"
    assert hand.send(job, clip, hand.body(seen, key="yes", again=True)).status_code == 202
    hand.work()
    clipr.post(180, step=5)
    assert len(clipr.instagram.posts) == len(clipr.shorts.public) == 2
    with clipr.repo.engine.connect() as db:
        from app.storage.clip_posts import similar_posts
        reels, shorts = (similar_posts(db, "owner", "twitch:2967878539", None, (7197 * SECOND, 7207 * SECOND), platform=name)
                         for name in ("instagram", "youtube"))
    assert all(post.link.startswith("https://www.instagram.com/reel/") for post in reels) and len(reels) == 2
    assert {post.link for post in shorts} == {f"https://www.youtube.com/shorts/{name}" for name in clipr.shorts.public}


def test_a_short_posted_by_hand_warns_the_queue_for_shorts_only(clipr, hand):
    job, (clip,) = hand.job([(10, 40)])
    posted = hand.post(job, clip, "youtube")
    clipr.queue(TWITCH, part=(7190, 7250), key="later", where="both")
    clipr.finish([(21, 50)])
    assert {reel["platform"]: [post["sequence"] for post in reel.get("repeats", [])] for reel in clipr.overview()[0]["reels"]} == {
        "youtube": [posted["sequence"]], "instagram": []}


def test_a_post_to_one_account_does_not_wait_for_the_other(clipr, hand):
    job, clips = hand.job([(1, 11), (20, 30), (40, 50)])
    hand.post(job, clips[0], "instagram", key="reel")
    clipr.post(5)
    seen = hand.check(job, clips[1])
    assert seen["next_slot"] > seen["youtube"]["next_slot"]
    hand.post(job, clips[1], "youtube", key="short")
    clipr.post(5)
    assert len(clipr.shorts.public) == 1
    hand.post(job, clips[2], "both", key="both")
    clipr.post(75, step=5)
    assert len(clipr.instagram.posts) == len(clipr.shorts.public) == 2
    for place in ("instagram", "youtube"):
        first, second = sorted(row.published_us for row in rows(clipr.repo, t.publishing_reservations) if row.platform == place)
        assert second - first >= 3600 * SECOND


@pytest.mark.parametrize("change, problem, short_problem", [
    (dict(duration_us=2 * SECOND), "too_short", None), (dict(duration_us=181 * SECOND), None, "too_long"),
    (dict(width=1920, height=1080), None, "not_vertical"), (dict(width=1080, height=1080), None, None),
    (dict(width=1920, height=1080, rotation=90), None, None), (dict(has_audio=False), "no_sound", "no_sound")])
def test_a_clip_that_one_account_cannot_take_can_go_to_the_other(clipr, hand, monkeypatch, change, problem, short_problem):
    from app.storage.clip_posts import ClipPosts
    job, (clip,) = hand.job([(1, 11)])
    real = ClipPosts._clip

    def changed(self, *args):
        found, output, asset = real(self, *args)[:3]
        return found, output, asset.model_copy(update={"metadata": asset.metadata.model_copy(update=change)})
    monkeypatch.setattr(ClipPosts, "_clip", changed)
    seen = hand.check(job, clip)
    assert (seen.get("problem"), seen["youtube"].get("problem")) == (problem, short_problem)
    for where, wrong in (("both", problem or short_problem), ("instagram", problem), ("youtube", short_problem)):
        response = hand.send(job, clip, hand.body(seen, where, key=where, again=True))
        assert response.status_code == (409 if wrong else 202), response.text
        if wrong:
            assert response.json()["error"]["code"] == "clip_not_postable"
        else:
            sent = clipr.client.post(f"{PREFIX}/queue/{response.json()['sequence']}/reels", json=dict(action="cancel"))
            assert sent.status_code == 204


@pytest.mark.parametrize("change", [
    dict(youtube=None), dict(youtube=dict(title=" ")), dict(youtube=dict(title="a < b")), dict(youtube=dict(title="two\nlines")),
    dict(youtube=dict(title="x" * 101)), dict(youtube=dict(title="🏁" * 51)), dict(similar_version=None),
    dict(consent=dict(youtube=None)), dict(consent=dict(confirmed=False)), dict(consent=dict(metadata=dict(
        reel_caption="🌊" * 1500, without_caption=False, visibility="public")))])
def test_nothing_is_posted_without_a_complete_approval(clipr, hand, change):
    job, (clip,) = hand.job([(1, 11)])
    body = hand.body(hand.check(job, clip))
    for name, value in change.items():
        body[name] = {**body[name], **value} if isinstance(value, dict) else value
    assert hand.send(job, clip, body).status_code == 422
    assert not rows(clipr.repo, t.clip_posts)


@pytest.mark.parametrize("rate, pictures", [("30", 91), ("30000/1001", 92)])
def test_a_clip_whose_length_was_once_a_picture_too_long_also_becomes_a_short(clipr, hand, tmp_path, rate, pictures):
    from app.media.probe import binary
    from app.media.process import run_process
    path = tmp_path / "clip.mp4"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s=180x320:r={rate}", "-f", "lavfi", "-i",
        "sine=440:sample_rate=48000", "-frames:v", str(pictures), "-t", "4", "-shortest", "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-ac", "2", "-movflags", "+faststart", str(path)])
    clipr.files = [path.read_bytes()]
    job, (clip,) = hand.job([(1, 11)])
    hand.post(job, clip)
    clipr.post(5)
    assert hand.states() == {"instagram": "published", "youtube": "published"}


WRITTEN = dict(written_by="clipr", visibility="public")
TITLES = [dict(title="Who won the race? 🏁"), dict(title="A <b>wild</b> ending", hook="And then"), dict(title="The last lap")]


def typed(text):
    return dict(reel_caption=text, without_caption=not text, visibility="public")


def queue_written(clipr, metadata, where="both", key="link"):
    project, revision = clipr.draft(TWITCH, part=PART, name=key)
    body = clipr.body(revision, TWITCH + "#t=7200-7230", where, key=key)
    body["consent"]["metadata"] = metadata
    return enqueue(clipr.client, project, body)


def texts(entry):
    """What each post says, by account and clip."""
    found = {}
    for reel in entry["reels"]:
        metadata = reel["metadata"]
        found[reel["platform"], reel["clip_number"]] = metadata["text"]["description"] if reel["platform"] == "youtube" else metadata["reel_caption"]
    return found


def test_clipr_writes_the_captions_and_a_typed_one_wins(clipr):
    receipt = queue_written(clipr, [WRITTEN, WRITTEN, typed("My own words #racing")])
    assert receipt["consent"]["metadata"] == [WRITTEN, WRITTEN, typed("My own words #racing")]
    assert not clipr.overview()[0]["reels"]  # The texts do not exist yet, and the page can say so.
    clipr.finish([(1, 11), (12, 22), (23, 33)], TITLES)
    expected = {1: "Who won the race? 🏁", 2: "A b wild /b ending", 3: "My own words #racing"}
    assert texts(clipr.overview()[0]) == {(place, number): text for place in ("instagram", "youtube") for number, text in expected.items()}
    clipr.post(150, step=5)
    assert sorted(clipr.instagram.captions.values()) == sorted(expected.values())
    sent = [upload["metadata"]["snippet"] for upload in clipr.shorts.uploads.values()]
    assert sorted(snippet["description"] for snippet in sent) == sorted(expected.values())
    assert {snippet["title"] for snippet in sent} == {"Who won the race? 🏁", "A b wild /b ending", "The last lap"}


def test_one_choice_gives_every_clip_its_own_text_and_a_skipped_clip_shifts_nothing(clipr):
    queue_written(clipr, WRITTEN, "instagram")
    clipr.finish([(1, 11), (12, 22)], TITLES)
    assert texts(clipr.overview()[0]) == {("instagram", 1): "Who won the race? 🏁", ("instagram", 2): "A b wild /b ending"}


@pytest.mark.parametrize("card, caption", [
    (dict(title="#a #b #c #d #e #f ##g"), "#a #b #c #d #e f g"), (dict(title="x" * 9000), "x" * 1000), (dict(title="🏁" * 9000), "🏁" * 1000),
    (dict(title="two\nlines\tand\x00more"), "two lines and more"), (dict(title=" <> ", hook="The opening words"), "The opening words"),
    (dict(title="Untitled clip", hook="The opening words"), "The opening words"), (dict(title="Untitled clip", hook=""), ""), (dict(title=None), ""),
    (dict(), ""), (dict(title=7), "7"), (dict(title="\ud83c"), "")])
def test_no_title_can_stop_a_post(clipr, card, caption):
    from app.domain.written_captions import written_caption
    assert written_caption(card.get("title"), card.get("hook")).reel_caption == caption
    if "\ud83c" in str(card.get("title")):
        return  # A broken sign cannot be saved with a job in the first place.
    queue_written(clipr, [WRITTEN] * 3)
    clipr.finish([(1, 11)], [card])
    clipr.post(5)
    entry, = clipr.overview()
    assert not entry["holds"] and {reel["state"] for reel in entry["reels"]} == {"published"}
    assert set(texts(entry).values()) == {caption} and len(clipr.instagram.posts) == len(clipr.shorts.public) == 1


def test_the_text_of_a_reel_and_of_a_short_can_be_changed_until_it_goes_out(clipr):
    sequence = queue_written(clipr, [WRITTEN] * 3)["sequence"]
    clipr.finish([(1, 11), (12, 22)], TITLES)
    clipr.post(5)  # The first clip is out.

    def find(place, number):
        return next(reel for reel in clipr.overview()[0]["reels"] if (reel["platform"], reel["clip_number"]) == (place, number))

    def change(item, text, confirmed=True, **more):
        return clipr.client.post(f"{PREFIX}/queue/{sequence}/reels/{item['id']}", json=dict(version=item["version"], metadata=typed(text), confirmed=confirmed, **more))
    assert not find("instagram", 1)["editable"] and not find("youtube", 1)["editable"]
    assert change(find("youtube", 1), "Too late").status_code == 409
    short, reel = find("youtube", 2), find("instagram", 2)
    assert short["editable"] and reel["editable"]
    assert change(short, "Not approved", confirmed=False).status_code == 409
    for wrong in (dict(title="a < b"), dict(title=" "), dict(title="x" * 101)):
        assert change(short, "Text", **wrong).status_code == 422
    assert change(short, "🌊" * 1500).status_code == 422  # More than a YouTube description takes.
    assert change(reel, "A new Reel text").status_code == 204
    assert change(short, "A new description", title="A  new title").status_code == 204
    assert change(short, "From an old page").status_code == 409
    assert change(find("youtube", 2), "").status_code == 204  # The title stays when only the text changes.
    metadata = find("youtube", 2)["metadata"]
    assert metadata["text"]["title"] == "A new title" and metadata["text"]["description"] == ""
    assert (metadata["visibility"], metadata["made_for_kids"], metadata["contains_synthetic_media"]) == ("public", False, False)
    assert change(find("youtube", 2), "A new description").status_code == 204
    clipr.post(70)
    assert "A new Reel text" in clipr.instagram.captions.values()
    last = list(clipr.shorts.uploads.values())[-1]["metadata"]
    assert last["snippet"]["title"] == "A new title" and last["snippet"]["description"] == "A new description"
    assert len(clipr.shorts.public) == len(clipr.instagram.posts) == 2


def test_a_clip_posted_by_hand_needs_its_own_text(clipr, hand):
    job, (clip,) = hand.job([(1, 11)])
    refused = hand.send(job, clip, hand.body(hand.check(job, clip), metadata=WRITTEN))
    assert refused.status_code == 422 and not rows(clipr.repo, t.clip_posts)


TAGGED = {**WRITTEN, "hashtags": "#gaming #valorant"}
TAGS = "\n\n#gaming #valorant"


def test_the_owners_hashtags_go_below_every_caption_that_clipr_writes(clipr):
    metadata = [TAGGED, TAGGED, typed("My own words\n\n#gaming")]
    assert queue_written(clipr, metadata)["consent"]["metadata"] == metadata
    clipr.finish([(1, 11), (12, 22), (23, 33)], TITLES)
    expected = {1: "Who won the race? 🏁" + TAGS, 2: "A b wild /b ending" + TAGS, 3: "My own words\n\n#gaming"}
    assert texts(clipr.overview()[0]) == {(place, number): text for place in ("instagram", "youtube") for number, text in expected.items()}
    clipr.post(150, step=5)
    assert sorted(clipr.instagram.captions.values()) == sorted(expected.values())
    sent = [upload["metadata"]["snippet"] for upload in clipr.shorts.uploads.values()]
    assert sorted(snippet["description"] for snippet in sent) == sorted(expected.values())
    assert {snippet["title"] for snippet in sent} == {"Who won the race? 🏁", "A b wild /b ending", "The last lap"}


@pytest.mark.parametrize("where", ["instagram", "youtube"])
def test_one_set_of_hashtags_reaches_every_clip_and_a_skipped_clip_shifts_nothing(clipr, where):
    queue_written(clipr, TAGGED, where)
    clipr.finish([(1, 11), (12, 22)], [dict(title="One"), dict(title=" <> ")])
    clipr.post(70)
    entry, = clipr.overview()
    assert {reel["state"] for reel in entry["reels"]} == {"published"}
    assert texts(entry) == {(where, 1): "One" + TAGS, (where, 2): TAGS.strip()}
    if where == "youtube":
        assert [upload["metadata"]["snippet"]["title"] for upload in clipr.shorts.uploads.values()] == ["One", "Clip 2"]


FIVE = "#a #b #c #d #e"


@pytest.mark.parametrize("title, hashtags, caption", [
    ("Big #win today", "#gaming", "Big #win today\n\n#gaming"), ("Big #win today", FIVE, "Big win today\n\n" + FIVE),
    ("#x #y #z end", "#a #b #c", "#x #y z end\n\n#a #b #c"), ("A #Gaming, night #gamings", "#gaming", "A Gaming, night #gamings\n\n#gaming"),
    ("x" * 9000, "#gaming", "x" * 993 + "\n\n#gaming"), ("", "#हिन्दी", "#हिन्दी"), ("Untitled clip", "#gaming", "#gaming")])
def test_the_owners_hashtags_win_over_those_in_a_title(title, hashtags, caption):
    from app.domain.written_captions import written_caption
    written = written_caption(title, hashtags=hashtags)
    assert written.reel_caption == caption and not written.without_caption


def test_the_longest_text_with_hashtags_still_fits_a_short():
    from app.domain.publishing import InstagramConsent
    hashtags = " ".join("#" + letter * 100 for letter in "𝐀𝐁𝐂𝐃𝐄")
    consent = InstagramConsent(youtube=SHORT, rights_confirmed=True, confirmed=True, interval_minutes=60, metadata={**WRITTEN, "hashtags": hashtags})
    record = consent.record_for("youtube", 1, "🏁" * 9000)
    assert record.text.description.endswith("\n\n" + hashtags) and "#" not in record.text.title


@pytest.mark.parametrize("hashtags", ["gaming", "#", "#a  #b", "#a,#b", "#a\n#b", "#a#b", "#a<b", " #a", FIVE + " #f", "#" + "x" * 101, None, ["#a"]])
def test_hashtags_that_could_stop_a_post_are_refused(clipr, hashtags):
    project, revision = clipr.draft(TWITCH)
    body = clipr.body(revision, TWITCH)
    body["consent"]["metadata"] = {**WRITTEN, "hashtags": hashtags}
    assert clipr.client.post(f"{PREFIX}/projects/{project}/queue", json=body).status_code == 422
    assert not rows(clipr.repo, t.publishing_intake)


def test_without_hashtags_a_link_is_saved_as_the_version_before_reads_it(clipr):
    queue_written(clipr, {**WRITTEN, "hashtags": ""})
    assert rows(clipr.repo, t.publishing_intake)[0]["request"]["approval"]["consent"]["metadata"] == WRITTEN


@pytest.mark.parametrize("wrong", [dict(written_by="me", visibility="public"), dict(written_by="clipr"), {**WRITTEN, "reel_caption": "x"}, [WRITTEN] * 2])
def test_only_a_complete_choice_lets_clipr_write(clipr, wrong):
    project, revision = clipr.draft(TWITCH)
    body = clipr.body(revision, TWITCH)
    body["consent"]["metadata"] = wrong
    assert clipr.client.post(f"{PREFIX}/projects/{project}/queue", json=body).status_code == 422
    assert not rows(clipr.repo, t.publishing_intake)


def set_aside(clipr):
    with clipr.repo.engine.connect() as db:
        return [list(row.request) == ["newer"] for row in db.execute(t.publishing_intake.select().order_by(t.publishing_intake.c.sequence))]


@pytest.mark.parametrize("url, part, metadata", [(TWITCH, None, None), (URL, PART, None), (URL, None, [WRITTEN] * 3), (URL, None, WRITTEN)])
def test_going_back_waits_for_links_that_an_older_version_cannot_read(clipr, capsys, tmp_path, url, part, metadata):
    """As for clips posted by hand: nothing is changed while such a link has something to do, and then the others stay as they are."""
    from tools.ready_older_version import main
    known = ["languages", "parts"]
    clipr.queue(URL, key="old")
    clipr.finish([(1, 11), (12, 22)])
    assert main(known) == 0 and set_aside(clipr) == [False]
    project, revision = clipr.draft(url, part=part, name="new")
    body = clipr.body(revision, f"{url}#t={part[0]}-{part[1]}" if part else url, "both", key="new")
    if metadata:
        body["consent"]["metadata"] = metadata
    sequence = enqueue(clipr.client, project, body)["sequence"]

    def refused():
        before = rows(clipr.repo, t.publishing_intake)
        with pytest.raises(SystemExit) as error:
            main(known)
        assert error.value.code == 3 and "1 links to streams" in capsys.readouterr().err
        assert rows(clipr.repo, t.publishing_intake) == before
        return main([*known, "anywhere"]) == 0  # A version that can read them needs nothing.
    assert refused()  # It waits for its turn.
    clipr.finish([(30, 40), (50, 60)], TITLES)
    assert refused()  # It is made, and its posts wait.
    assert clipr.client.post(f"{PREFIX}/queue/{sequence}/reels", json=dict(action="cancel")).status_code == 204
    shown, before = clipr.overview(), rows(clipr.repo, t.publishing_intake)
    assert main(known) == 0 and set_aside(clipr) == [False, True]
    assert [entry["receipt"]["sequence"] for entry in clipr.overview()] == [1]  # Nothing stumbles over it, here or there.
    clipr.repo.database.upgrade()  # The newer version starts again.
    assert clipr.overview() == shown and rows(clipr.repo, t.publishing_intake) == before


def hidden_as(clipr):
    with clipr.repo.engine.connect() as db:
        return [list(row.request)[0] if len(row.request) == 1 else "" for row in db.execute(t.publishing_intake.select().order_by(t.publishing_intake.c.sequence))]


def test_going_back_to_a_version_without_hashtags_only_concerns_links_with_hashtags(clipr, capsys, tmp_path):
    from test_server_tools import tool
    from tools.ready_older_version import main
    known = ["languages", "parts", "anywhere"]
    written = queue_written(clipr, [WRITTEN] * 3, key="written")["sequence"]
    assert main(known) == 0 and hidden_as(clipr) == [""]
    assert clipr.client.delete(f"{PREFIX}/queue/{written}").status_code == 200
    tagged = queue_written(clipr, [WRITTEN, TAGGED, typed("Mine")], key="tagged")["sequence"]
    before = rows(clipr.repo, t.publishing_intake)
    with pytest.raises(SystemExit) as error:
        main(known)
    assert error.value.code == 3 and "1 links with your hashtags" in capsys.readouterr().err
    assert rows(clipr.repo, t.publishing_intake) == before and main([*known, "hashtags"]) == 0
    assert clipr.client.delete(f"{PREFIX}/queue/{tagged}").status_code == 200
    shown, before = clipr.overview(), rows(clipr.repo, t.publishing_intake)
    # The version before looks for "newer" when it starts, so the link needs another name, also on the way to an even older one.
    assert main(known) == 0 and hidden_as(clipr) == ["", "newer_hashtags"]
    compare, copy = tool("release_state")["main"], str(tmp_path / "before.sqlite3")
    compare("backup", copy, database=clipr.repo.database.path)
    clipr.repo.database.upgrade()
    compare("compare", copy, database=clipr.repo.database.path)
    assert clipr.overview() == shown and rows(clipr.repo, t.publishing_intake) == before
    assert main(known[:2]) == 0 and hidden_as(clipr) == ["newer", "newer_hashtags"]


def test_a_release_does_not_take_returned_links_for_a_changed_queue(clipr, tmp_path):
    from test_server_tools import tool
    from tools.ready_older_version import main
    compare, copy = tool("release_state")["main"], str(tmp_path / "before.sqlite3")
    entry = clipr.queue(KICK, key="äöü 🏁")
    assert clipr.client.delete(f"{PREFIX}/queue/{entry['sequence']}").status_code == 200
    main(["languages", "parts"])
    assert set_aside(clipr) == [True]
    compare("backup", copy, database=clipr.repo.database.path)
    clipr.repo.database.upgrade()
    assert set_aside(clipr) == [False]
    compare("compare", copy, database=clipr.repo.database.path)
    with clipr.repo.engine.begin() as db:
        db.execute(t.publishing_intake.update().values(reason="other"))
    with pytest.raises(SystemExit, match="changed during the release: intake"):
        compare("compare", copy, database=clipr.repo.database.path)


def test_posts_paused_while_the_clips_are_made_wait_until_their_texts_were_read(clipr):
    sequence = queue_written(clipr, [WRITTEN] * 3)["sequence"]
    assert clipr.client.post(f"{PREFIX}/queue/{sequence}/reels", json=dict(action="pause")).status_code == 204
    clipr.finish([(1, 11)], TITLES)
    clipr.post(30)
    reels = clipr.overview()[0]["reels"]
    assert {reel["state"] for reel in reels} == {"paused"} and all(reel["editable"] for reel in reels) and not clipr.instagram.posts
    for reel in reels:
        changed = clipr.client.post(f"{PREFIX}/queue/{sequence}/reels/{reel['id']}", json=dict(version=reel["version"], metadata=typed("Read first"), confirmed=True))
        assert changed.status_code == 204, changed.text
    assert clipr.client.post(f"{PREFIX}/queue/{sequence}/reels", json=dict(action="resume")).status_code == 204
    clipr.post(5)
    entry, = clipr.overview()
    assert set(texts(entry).values()) == {"Read first"} and {reel["state"] for reel in entry["reels"]} == {"published"}
