"""Simulated Instagram Login, async fetch and publication against real MP4 bytes."""
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from alembic import command
from alembic.config import Config
import numpy as np
import pytest
import sqlalchemy as sa

from app.domain.export import NEW_CLIP_ENCODING, ExportSpec
from app.media.export import render_source
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.publisher.instagram import Container, InstagramAdapter, RateLimited, Reel, Usage
from app.publisher.reel_media import _idr, eligible_reel, fast_start, suitable
from app.storage import tables as t
from app.storage.database import Database
from app.storage.publishing_accounts import ConnectedProvider
from app.storage.repository import Repository
from app.storage.resource_service import time_us
from app.worker import workflows
from test_publisher import slots
from test_publishing_access import connect, owner_client
from test_publishing_queue import NOON_IST, approved_jobs, repo, rows, saved_request
from test_publishing_youtube import Scenario, portrait


@pytest.fixture(scope="module")
def mp4(tmp_path_factory):
    path = tmp_path_factory.mktemp("reel") / "both.mp4"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=360x640:r=30:d=4",
        "-f", "lavfi", "-i", "sine=sample_rate=48000:duration=4", "-c:v", "libx264", "-preset", "ultrafast",
        "-crf", "20", "-g", "30", "-threads", "1", "-c:a", "aac", "-b:a", "128k", "-use_editlist", "0",
        "-movflags", "+faststart", str(path)])
    return path


class FakeInstagram:
    def __init__(self, case):
        self.clock, self.store = case.clock, case.store
        self.signed, self.requests, self.fetches, self.publishes, self.polls = {}, [], [], [], []
        self.limit = Usage(0, 0, 180)
        self.lost_create = self.lost_publish = self.refuse = self.read_limit = False
        self.slow = self.defer_fetch = self.no_match = False
        self.status_code = "IN_PROGRESS"
        self.media = None
        self.changed = {}
        self.before_publish = None

    def sign(self, object_id, *, expires_at):
        url = f"https://objects.invalid/{object_id}?X-Amz-Signature=fixture-only-{len(self.signed)}"
        self.signed[url] = (object_id, self.clock(), expires_at)
        return url

    def usage(self, token, account):
        assert token.startswith("token-fixture") and account == "fake-reels"
        if self.before_publish and self.status_code == "FINISHED":
            self.before_publish()
        return self.limit

    def create(self, token, account, *, media_type, video_url, caption, is_ai_generated):
        assert media_type == "REELS" and account == "fake-reels" and video_url in self.signed
        self.requests.append((caption, is_ai_generated))
        self.url = video_url
        self.container = str(1000 + len(self.requests))
        self.status_code = "IN_PROGRESS"
        self.fetched = False
        if self.lost_create:
            raise OSError(video_url)
        return self.container

    def status(self, token, container_id):
        assert self.container == container_id
        self.polls.append(self.clock())
        if self.status_code == "IN_PROGRESS" and not self.defer_fetch:
            key, issued, expires = self.signed[self.url]
            if not self.fetched:
                if self.clock() >= expires:
                    return Container(container_id, "fake-reels", "ERROR", fetch_expired=True)
                self.fetches.append(self.store.read(key))
                self.fetched = True
            if not self.slow:
                self.status_code = "FINISHED"
        return Container(container_id, "fake-reels", self.status_code)

    def media_publish(self, token, account, *, creation_id):
        assert creation_id == self.container and self.status_code == "FINISHED"
        if self.refuse:
            raise RateLimited(120)
        self.publishes.append(self.clock())
        self.media = Reel("87654", account, creation_id, "REELS", "https://www.instagram.com/reel/Fixture_7/", self.clock())
        self.status_code = "PUBLISHED"
        if self.lost_publish:
            raise OSError(self.url)
        return self.media.id

    def resolve(self, token, account, container_id, media_id):
        if self.read_limit:
            raise RateLimited(240)
        return None if self.no_match else replace(self.media, **self.changed)


class Pair(Scenario):
    def __init__(self, repo, payload):
        super().__init__(repo, payload)
        with owner_client(repo, self.identity) as client:
            connect(client, "instagram")
        self.ig = FakeInstagram(self)
        self.publisher = self.paired(repo)

    def paired(self, repo):
        publisher = self.open(repo)
        adapter = InstagramAdapter(repo, self.store, self.ig, sign_get=self.ig.sign, clock=self.clock)
        publisher.providers["instagram"] = ConnectedProvider(self.identity.service(repo), "owner", adapter)
        return publisher

    @property
    def reel(self):
        return slots(self.repo, "instagram")[0]

    def authorize(self, visibility="public"):
        approval = self.approve().model_copy(update={"visibility": visibility, "contains_synthetic_media": True})
        self.metadata.approve(self.reel.delivery_id, approval, confirmed=True)
        return approval

    def step(self, seconds=0):
        self.clock.now += timedelta(seconds=seconds)
        return self.publisher.deliver_next("instagram")

    def later(self):
        with self.repo.engine.begin() as db:
            db.execute(t.publishing_reservations.update().values(scheduled_us=time_us(NOON_IST + timedelta(hours=1))))


@pytest.fixture
def pair(repo, mp4):
    return Pair(repo, mp4.read_bytes())


def assert_redacted(repo, caplog):
    diagnostics = caplog.text + str([rows(repo, table) for table in (t.publishing_attempts, t.publishing_dispatch,
        t.publishing_reels, t.publishing_transfers, t.publishing_metadata, t.publishing_reservations)])
    for marker in ("objects.invalid", "X-Amz-Signature", "fixture-only-", "token-fixture"):
        assert marker not in diagnostics


def test_paired_recovery(repo, pair, mp4, tmp_path, caplog):
    pair.later()
    approval = pair.authorize()
    ig = pair.ig
    ig.slow = ig.lost_publish = True
    assert not pair.step(2699) and not ig.signed
    assert pair.step(1) and len(rows(repo, t.publishing_transfers)) == 1
    assert ig.requests == [(approval.text.reel_caption, True)]
    assert pair.tick() and not pair.tick()
    assert not pair.step(59) and pair.step(1)
    assert pair.reel.state == "retrying" and not ig.publishes
    ig.slow = False
    assert pair.step(60) and pair.reel.state == "queued" and not rows(repo, t.publishing_transfers)
    assert not pair.step(779) and not ig.publishes
    assert pair.tick(1) and pair.slot.state == "published"
    yt = pair.slot
    assert pair.step() and pair.reel.state == "processing" and not pair.reel.post_id
    assert ig.fetches == [mp4.read_bytes()] == [bytes(pair.service.received)]
    assert len(pair.store.puts) == 1
    with repo.engine.begin() as db:
        cfg = Config()
        cfg.set_main_option("script_location", str(Path(t.__file__).with_name("migrations")))
        cfg.attributes["connection"] = db
        command.downgrade(cfg, "0017")
        assert db.exec_driver_sql("SELECT version_num FROM alembic_version").scalar() == "0017"
    other = Database(repo.store.root)
    try:
        other.upgrade()
        pair.publisher = pair.paired(Repository(other))
        assert not pair.step(59) and pair.step(1) and not pair.step()
        assert pair.reel.state == "published" and pair.reel.post_id == ig.media.id
        assert ig.publishes == [NOON_IST + timedelta(hours=1)]
        assert pair.reel.published_us == time_us(ig.publishes[0])
        row, = rows(repo, t.publishing_reels)
        assert row["media_id"] == ig.media.id and row["permalink"] == ig.media.permalink
        assert pair.slot == yt and not pair.tick() and len(pair.service.updates) == 1
        assert_redacted(repo, caplog)
        pair.publisher.staging.sweep()
        assert not pair.store.objects
        (tmp_path / "paired.json").write_text(json.dumps(dict(simulated=True, bytes=len(ig.fetches[0]),
            sha256=sha256(ig.fetches[0]).hexdigest(), copies=len(pair.store.puts),
            youtube_visibility_changes=len(pair.service.updates), instagram_publications=len(ig.publishes),
            container=row["container_id"], media_id=row["media_id"], fake_permalink=row["permalink"],
            signed_at=next(iter(ig.signed.values()))[1].isoformat(), polls=[p.isoformat() for p in ig.polls],
            published_at=ig.media.timestamp.isoformat(), reconciled_at=pair.clock().isoformat(),
            signed_urls_in_diagnostics=False, cleaned_up=True), indent=2) + "\n", encoding="utf8")
    finally:
        other.close()


@pytest.mark.parametrize("failure", ["url", "container", "ready_expired"])
def test_expiry_before_publish_is_replaceable(pair, repo, failure, tmp_path):
    pair.authorize()
    ig = pair.ig
    if failure == "ready_expired":
        pair.later()
        pair.clock.now += timedelta(minutes=45)
    assert pair.step() and pair.tick()
    if failure == "url":
        ig.defer_fetch = True
        assert pair.step(60) and pair.step(60)
        ig.defer_fetch = False
    elif failure == "container":
        ig.status_code = "EXPIRED"
    else:
        assert pair.step(60)
        ig.status_code = "EXPIRED"
    assert pair.step(840 if failure == "ready_expired" else 60)
    assert not ig.publishes and pair.reel.state == "retrying"
    assert pair.tick() and pair.slot.state == "published"
    yt = pair.slot
    assert not pair.step(29) and pair.step(1) and pair.step(60) and pair.step()
    assert pair.slot == yt and len(pair.service.updates) == 1 and not pair.tick()
    assert pair.reel.state == "published" and len(ig.publishes) == 1
    assert len(ig.signed) == len(ig.requests) == 2
    old, new = rows(repo, t.publishing_reels, t.publishing_reels.c.created_us)
    assert old["retired"] and not old["media_id"] and new["media_id"] == ig.media.id
    assert not rows(repo, t.publishing_transfers)
    (tmp_path / "expiry.json").write_text(json.dumps(dict(simulated=True, expired=failure,
        signature_lifetimes_s=[(end - start).total_seconds() for key, start, end in ig.signed.values()],
        replaced=old["container_id"], published=new["container_id"], successful_fetches=len(ig.fetches),
        youtube_updates=len(pair.service.updates), instagram_writes=len(ig.publishes)), indent=2) + "\n", encoding="utf8")


def test_standard_export_and_short_fixture_need_review(repo, mp4, portrait, tmp_path):
    short = tmp_path / "two.mp4"
    short.write_bytes(portrait)
    assert probe_media(short).duration_us < 3_000_000
    case = Pair(repo, portrait)
    case.authorize()
    assert case.step() and case.reel.error_code == "invalid_reel" and not case.ig.signed
    assert case.tick() and case.tick() and case.slot.state == "published"
    path = repo.store.root / "clips" / "ordinary.mp4"
    render_source(str(mp4), str(path), ExportSpec(width=360, height=640, duration_us=4_000_000, preset="ultrafast"))
    data = path.read_bytes()
    assert b"elst" in data and not fast_start(data)
    assert fast_start(mp4.read_bytes())
    (tmp_path / "export.json").write_text(json.dumps(dict(
        standard_export_bytes=len(data), edit_list=True, standard_export_reel_eligible=False,
        short_bytes=len(portrait), short_youtube=case.slot.state, short_reel=case.reel.error_code,
        short_signatures=len(case.ig.signed)), indent=2) + "\n", encoding="utf8")


def test_authorized_render_preserves_timing_and_delivers_identical_bytes(repo, mp4, monkeypatch, tmp_path):
    from test_publishing_queue import Clock
    from app.media.versions import reel_export_enabled
    from test_exports import pcm

    target = repo.store.root / "clips" / "paired.mp4"
    spec = ExportSpec(width=360, height=640, duration_us=3_733_333, preset="veryfast")

    def render(claim):
        assert claim.plan.parameters["publishing_export"] == "reels-mp4-v1"
        monkeypatch.setattr(workflows, "_execute", lambda context: render_source(str(mp4), str(target), spec))
        workflows.execute(SimpleNamespace(claim=claim))
        return target.read_bytes()

    case = Pair(repo, render)
    jobs = approved_jobs(repo, Clock())
    project, request = saved_request(repo, "short-only")
    yt = request.publishing.model_copy(update={"destinations": request.publishing.destinations[:1]})
    short = jobs.submit_saved_creation(project, request.model_copy(update={"publishing": yt}))
    assert "publishing_export" not in jobs.queue.plan_for(short.id).parameters
    assert not reel_export_enabled.get()
    media = probe_media(target)
    assert media.video.start_us == media.audio.start_us == 0
    assert media.video.duration_us == media.audio.duration_us == spec.duration_us
    assert media.video.frame_rate == 30 and fast_start(target.read_bytes())
    samples = pcm(target)[:spec.sample_count]
    reference = pcm(mp4)[:spec.sample_count]
    correlation = float(np.corrcoef(samples, reference)[0, 1])
    assert correlation > .98
    case.authorize()
    assert case.step() and case.step(60) and case.step()
    assert case.tick() and case.tick()
    assert case.reel.state == case.slot.state == "published"
    assert case.ig.fetches == [target.read_bytes()] == [bytes(case.service.received)]
    (tmp_path / "render.json").write_text(json.dumps(dict(simulated=True, bytes=target.stat().st_size,
        sha256=sha256(target.read_bytes()).hexdigest(), video_us=media.video.duration_us, audio_us=media.audio.duration_us,
        video_start_us=media.video.start_us, audio_start_us=media.audio.start_us, correlation=correlation,
        edit_lists=False, both_received_identical_bytes=True), indent=2) + "\n", encoding="utf8")


def scenes(path, cuts, frames=150):
    """Detailed pictures that have nothing in common and change at the given frames, with sound."""
    edges = [0, *cuts, frames]
    args, chain = [], ""
    for n, (start, end) in enumerate(zip(edges, edges[1:])):
        args += ["-f", "lavfi", "-i", f"color=gray:s=45x80:r=30,noise=alls=90:all_seed={n * 977 + 5},scale=360:640:flags=bicubic"]
        chain += f"[{n}:v]trim=end_frame={end - start},setpts=PTS-STARTPTS,format=yuv420p,setsar=1[v{n}];"
    count = len(edges) - 1
    chain += "".join(f"[v{n}]" for n in range(count)) + f"concat=n={count}:v=1:a=0[v]"
    run_process([binary("ffmpeg"), "-v", "error", *args, "-f", "lavfi", "-i", "sine=sample_rate=48000",
        "-filter_complex", chain, "-map", "[v]", "-map", f"{count}:a", "-t", str(frames / 30),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-c:a", "aac", "-b:a", "128k", str(path)])


def key_pictures(path):
    """The number of each key picture, and whether a player can start there."""
    data = memoryview(path.read_bytes())
    lines = run_process([binary("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
        "packet=size,pos,flags", "-of", "csv=p=0", str(path)]).stdout.split()
    found = {}
    for number, line in enumerate(lines):
        size, offset, flags = line.split(",")
        if "K" in flags:
            found[number] = _idr(data[int(offset):int(offset) + int(size)], "h264", 4)
    return found


def as_exported_before(source, path):
    """The encoder settings of the Reels export until 2 January 2027."""
    run_process([binary("ffmpeg"), "-v", "error", "-i", str(source), "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
        "-pix_fmt", "yuv420p", "-bf", "0", "-flags:v", "+cgop", "-maxrate:v", "16M", "-bufsize:v", "8M", "-use_editlist", "0",
        "-c:a", "aac", "-b:a", "124k", "-bsf:a", "noise=drop='lt(pts,0)'", "-movflags", "+faststart", str(path)])


def reel_export(repo, source, name="reel"):
    from app.media.versions import reel_export_enabled

    target = repo.store.root / "clips" / f"{name}.mp4"
    token = reel_export_enabled.set(True)
    try:
        render_source(str(source), str(target), ExportSpec(width=360, height=640, duration_us=5_000_000, **NEW_CLIP_ENCODING))
    finally:
        reel_export_enabled.reset(token)
    return target


@pytest.mark.parametrize("cuts", [(40, 64, 89), (60, 76), (60, 61, 62, 90), (75,), ()])
def test_quick_cuts_make_a_file_that_instagram_takes(repo, tmp_path, cuts):
    source = tmp_path / "source.mp4"
    scenes(source, cuts)
    target = reel_export(repo, source)
    keys = key_pictures(target)
    assert all(keys.values()), keys
    assert set(cuts[:2]) <= set(keys)  # The second cut, less than 25 pictures later, is what link #22 failed on.
    assert suitable(target, target.read_bytes()) is not None


def test_the_check_still_refuses_the_old_file_and_a_new_copy_of_it_passes(repo, tmp_path):
    source, old = tmp_path / "source.mp4", tmp_path / "old.mp4"
    scenes(source, (40, 64, 89))
    as_exported_before(source, old)
    assert key_pictures(old)[64] is False and fast_start(old.read_bytes())
    assert suitable(old, old.read_bytes()) is None
    copy = reel_export(repo, old)
    assert suitable(copy, copy.read_bytes()) is not None


def test_media_limits(mp4):
    probe = probe_media(mp4)
    video = dict(bit_rate="25000000", field_order="progressive")
    audio = dict(bit_rate="128000")
    assert eligible_reel(probe, video, audio)
    assert not eligible_reel(probe, video, dict(bit_rate="128001"))
    assert not eligible_reel(probe, dict(video, bit_rate="25000001"), audio)
    assert not eligible_reel(probe, dict(video, field_order="tt"), audio)
    for duration in (2_999_999, 900_000_001):
        assert not eligible_reel(replace(probe, duration_us=duration), video, audio)
    for changes in (dict(frame_rate=22), dict(frame_rate=61), dict(width=1921), dict(codec="vp9"),
                    dict(pixel_format="yuv444p"), dict(rotation=90), dict(height=100_000)):
        assert not eligible_reel(replace(probe, streams=(replace(probe.video, **changes), probe.audio)), video, audio)
    for changes in (dict(channels=3), dict(sample_rate=96000), dict(codec="mp3")):
        assert not eligible_reel(replace(probe, streams=(probe.video, replace(probe.audio, **changes))), video, audio)


def test_approval_and_generic_simulator_cannot_bypass_preparation(pair):
    assert pair.step() and pair.reel.error_code == "metadata_required"
    pair.authorize("private")
    assert not pair.publisher.dispatch.claim("instagram", "generic")
    assert pair.step() and pair.reel.error_code == "visibility_mismatch"
    assert not pair.ig.signed


@pytest.mark.parametrize("reason", ["hash", "deadline", "disconnected"])
def test_no_signature_without_bytes_time_and_account(pair, repo, reason):
    pair.authorize()
    if reason == "hash":
        key, = pair.store.puts
        pair.store.objects[key] = (b"changed", pair.clock())
    elif reason == "deadline":
        pair.clock.now += timedelta(hours=23, minutes=58)
    else:
        pair.identity.service(repo).remove("owner", "instagram")
    assert pair.step() and not pair.ig.signed
    assert pair.reel.error_code == dict(hash="invalid_reel", deadline="fetch_window_expired",
                                        disconnected="account_unavailable")[reason]


@pytest.mark.parametrize("limit", [Usage(100, 10, 180), Usage(0, 400, 180), Usage(10, 40, 180, 10)])
def test_rolling_limits_before_signing(pair, limit):
    pair.authorize()
    pair.ig.limit = limit
    assert pair.step() and pair.reel.error_code == "quota_exhausted"
    assert not pair.step(179) and not pair.ig.signed
    pair.ig.limit = Usage(0, 0, 180)
    assert pair.step(1) and len(pair.ig.signed) == 1


def test_publish_and_read_limits_are_distinct(pair, repo):
    pair.authorize()
    assert pair.step() and pair.step(60)
    ig = pair.ig
    ig.limit = Usage(100, 15, 180)
    assert pair.step() and not pair.step(179) and not ig.publishes
    ig.limit = Usage(0, 400, 180)
    ig.refuse = True
    assert pair.step(1) and not pair.step(119) and not ig.publishes
    ig.refuse, ig.read_limit = False, True
    assert pair.step(1) and pair.reel.state == "processing"
    assert rows(repo, t.publishing_reels)[0]["media_id"] == ig.media.id
    assert not pair.step(239)
    ig.read_limit = False
    assert pair.step(1) and pair.reel.state == "published"
    assert len(ig.publishes) == len(ig.requests) == 1


@pytest.mark.parametrize("failure", ["link", "account", "container", "product", "id", "unresolved"])
def test_ambiguous_or_mismatched_result_never_republishes(pair, failure, caplog):
    pair.authorize()
    assert pair.step() and pair.step(60)
    ig = pair.ig
    ig.changed = {"link": dict(permalink=ig.url), "account": dict(account_id="another"),
                  "container": dict(container_id="777"), "product": dict(media_product_type="STORY"),
                  "id": dict(id="990")}.get(failure, {})
    ig.no_match = ig.lost_publish = failure == "unresolved"
    assert pair.step()
    for _ in range(5):
        if pair.reel.state == "needs_review":
            break
        assert pair.step(240)
    assert pair.reel.state == "needs_review" and not pair.reel.post_id and not pair.reel.published_us
    pair.publisher.dispatch.change(pair.reel.delivery_id, "reconcile")
    assert pair.step() and len(ig.publishes) == len(ig.requests) == 1
    assert_redacted(pair.repo, caplog)


def test_expired_upload_is_not_posted_and_holds_nothing_up(pair, caplog):
    # Meta: "The container was not published within 24 hours and has expired."
    pair.authorize()
    assert pair.step() and pair.step(60)
    pair.ig.lost_publish = True
    assert pair.step() and len(pair.ig.publishes) == 1
    pair.ig.status_code = "EXPIRED"
    assert pair.step(240) and pair.reel.state == "failed" and pair.reel.error_code == "not_published"
    assert not pair.step(300) and len(pair.ig.publishes) == len(pair.ig.requests) == 1
    assert_redacted(pair.repo, caplog)


def test_lost_create_is_tried_again_a_limited_number_of_times(pair, caplog):
    pair.authorize()
    pair.ig.lost_create = True
    for _ in range(10):
        pair.step(240)
    assert pair.reel.state == "failed" and pair.reel.error_code == "retry_limit"
    assert len(pair.ig.signed) == 5 and not pair.ig.publishes
    assert_redacted(pair.repo, caplog)


def test_crash_after_publish_before_dispatch_commit_only_reconciles(pair):
    pair.authorize()
    assert pair.step() and pair.step(60)
    publisher = pair.publisher
    claim = publisher.dispatch.claim("instagram", publisher.worker_id, prepare=True)
    lease = publisher.staging.acquire_transfer(pair.reel.delivery_id)
    assert publisher.dispatch.start(claim, lease)
    response = publisher.providers["instagram"].send(claim.operation, lease.object_id)
    assert response.outcome == "published" and pair.reel.state == "sending"
    # Drop the entire response and both worker leases, then reopen in a replacement worker.
    pair.publisher = pair.paired(pair.repo)
    assert not pair.step(29) and pair.step(1)
    assert pair.reel.post_id == pair.ig.media.id and len(pair.ig.publishes) == 1
    assert rows(pair.repo, t.publishing_reels)[0]["permalink"] == pair.ig.media.permalink


def test_outage_during_limit_read_precedes_public_write(pair, monkeypatch):
    pair.authorize()
    assert pair.step() and pair.step(60)
    def down(*args):
        raise OSError("temporarily offline")
    with monkeypatch.context() as patch:
        patch.setattr(pair.ig, "usage", down)
        assert pair.step() and pair.reel.state == "retrying" and not pair.ig.publishes
    assert pair.step(60) and pair.reel.state == "published" and len(pair.ig.publishes) == 1


@pytest.mark.parametrize("action", ["cancel", "pause", "replace", "reject", "timeout"])
def test_controls_and_processing_failures(pair, repo, action):
    pair.authorize()
    assert pair.step()
    ig = pair.ig
    if action == "cancel":
        pair.publisher.dispatch.change(pair.reel.delivery_id, "cancel")
        pair.publisher.dispatch.change(pair.delivery, "cancel")
        pair.publisher.staging.sweep()
        assert pair.store.objects and not pair.step(900)
        pair.publisher.staging.sweep()
        assert not pair.store.objects
    elif action == "timeout":
        ig.slow = True
        for _ in range(5):
            assert pair.step(60)
        assert pair.reel.error_code == "processing_timeout" and len(ig.polls) == 5
    elif action == "reject":
        ig.status_code = "ERROR"
        assert pair.step(60) and pair.reel.state == "failed"
    else:
        assert pair.step(60)
        def change():
            if action == "pause":
                pair.publisher.dispatch.set_paused(True)
            else:
                pair.identity.ids["instagram"] = "new-owner"
                with owner_client(repo, pair.identity) as client:
                    connect(client, "instagram")
        ig.before_publish = change
        assert pair.step() and pair.reel.state == "paused"
    assert not ig.publishes and not pair.reel.post_id
