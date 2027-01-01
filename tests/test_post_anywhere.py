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

    def finish(self, spans):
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
                title=f"Clip {number}", selection_method="ranked", recommendation=dict(source=dict(start_us=start * SECOND, end_us=end * SECOND))))
            clips.append(asset.id)
        queue.complete(claim, queue.results(claim.job.id)["render"])
        self.worker.publishing.expand_next()
        return claim.job.id, clips

    def post(self, minutes):
        while self.publisher.prepare_next():
            pass
        for _ in range(minutes):
            for platform in self.publisher.providers:
                while self.publisher.deliver_next(platform):
                    pass
            self.clock.now += timedelta(minutes=1)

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
