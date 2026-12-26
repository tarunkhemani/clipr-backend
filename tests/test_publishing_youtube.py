"""Disposable upload sessions and real, locally generated MP4 bytes. No network."""
from datetime import timedelta
import json
from pathlib import Path

from alembic import command
from alembic.config import Config
from cryptography.fernet import Fernet
from pydantic import ValidationError
import pytest
import sqlalchemy as sa

from app.domain.publishing_metadata import ApprovedMetadata, CaptionText, ClipContext, suggest
from app.media.probe import MediaProbe, MediaStream, binary
from app.media.process import run_process
from app.publisher.runtime import Publisher
from app.publisher.youtube import CHUNK_BYTES, QuotaExceeded, UploadResponse, VideoStatus, YouTubeAdapter, eligible_short
from app.storage import tables as t
from app.storage.database import Database
from app.storage.publishing_accounts import ConnectedProvider
from app.storage.publishing_dispatch import ClaimLost
from app.storage.publishing_metadata import PublishingMetadata
from app.storage.repository import Repository, StoreError
from app.storage.resource_service import time_us
from test_publisher import slots
from test_publishing_access import IdentityFixture, connect, owner_client
from test_publishing_queue import (NOON_IST, approved_jobs, claim_render, complete_render, media_fixture,
                                   repo, rows, saved_request)
from test_publishing_staging import PrivateStore


@pytest.fixture(scope="module")
def portrait(tmp_path_factory):
    path = tmp_path_factory.mktemp("short") / "vertical.mp4"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=360x640:r=24:d=2",
                 "-f", "lavfi", "-i", "sine=duration=2", "-c:v", "libx264", "-preset", "ultrafast",
                 "-crf", "14", "-threads", "1", "-c:a", "aac", str(path)])
    assert path.stat().st_size > CHUNK_BYTES
    return path.read_bytes()


class FakeYouTube:
    session = "https://upload.invalid/session?secret=fixture"
    video = "fixture-001"

    def __init__(self, clock):
        self.clock = clock
        self.received = bytearray()
        self.ranges = []
        self.starts = []
        self.updates = []
        self.processing = "succeeded"
        self.privacy = "private"
        self.visible_at = None
        self.channel = "fake-channel"
        self.interrupt = self.quota = self.ignore_update = self.lost_update = False
        self.bad_resume = None

    def initiate(self, token, metadata, size):
        assert token.startswith("token-fixture")
        if self.quota:
            raise QuotaExceeded(180)
        self.starts.append(metadata)
        self.size = size
        return self.session

    def put(self, token, session, content_range, payload):
        assert session == self.session
        self.ranges.append(content_range)
        start = len(self.received)
        if not payload:
            assert content_range == f"bytes */{self.size}"
            if self.bad_resume:
                return self.bad_resume
        else:
            assert content_range == f"bytes {start}-{start + len(payload) - 1}/{self.size}"
            self.received.extend(payload)
            if self.interrupt == "first" or (self.interrupt == "last" and len(self.received) == self.size):
                self.interrupt = False
                raise OSError(self.session)
        if len(self.received) == self.size:
            return UploadResponse(201, video_id=self.video)
        return UploadResponse(308, f"bytes=0-{len(self.received) - 1}")

    def status(self, token, video_id):
        assert video_id == self.video
        if self.quota and self.updates:
            raise QuotaExceeded(180)
        return VideoStatus(video_id, self.channel, self.processing, self.privacy, self.visible_at)

    def visibility(self, token, video_id, privacy):
        assert video_id == self.video and privacy in ("public", "unlisted")
        self.updates.append((privacy, self.clock()))
        if not self.ignore_update:
            self.privacy, self.visible_at = privacy, self.clock()
        if self.lost_update:
            raise OSError(self.session)


class Scenario:
    def __init__(self, repo, payload):
        self.repo, self.identity = repo, IdentityFixture()
        self.clock = self.identity.clock
        with owner_client(repo, self.identity) as client:
            connect(client)
        self.service = FakeYouTube(self.clock)
        self.store, self.key = PrivateStore(self.clock), Fernet.generate_key()
        jobs = approved_jobs(repo, self.clock)
        job = jobs.submit_saved_creation(*saved_request(repo))
        claim = claim_render(jobs.queue, job.id)
        if callable(payload):
            payload = payload(claim)
        asset, path = media_fixture(repo, payload)
        jobs.queue.register_asset(claim, asset, path, alias=("clip", job.id, 1),
            clip_card=dict(clip_number=1, title="First snow", hook="A familiar sound", selection_method="ranked"))
        complete_render(jobs.queue, claim)
        self.publisher = self.open(repo)
        assert self.publisher.prepare_next()
        self.delivery = self.slot.delivery_id
        self.metadata = PublishingMetadata(repo, clock=self.clock)
        self.context = self.metadata.context(self.delivery, transcript="Listen closely.", language="en-IN")

    def open(self, repo):
        adapter = YouTubeAdapter(repo, self.store, self.service, key=self.key, clock=self.clock)
        provider = ConnectedProvider(self.identity.service(repo), "owner", adapter)
        return Publisher(repo, self.store, {"youtube": provider}, max_bytes=10_000_000, clock=self.clock)

    @property
    def slot(self):
        return slots(self.repo, "youtube")[0]

    def approve(self, privacy="public"):
        text = suggest(self.context, enabled=True, hashtags=True)
        approval = ApprovedMetadata(text=text.model_copy(update={"title": "First snow, edited"}),
            visibility=privacy, made_for_kids=False, contains_synthetic_media=False)
        self.metadata.approve(self.delivery, approval, confirmed=True)
        return approval

    def tick(self, seconds=0):
        self.clock.now += timedelta(seconds=seconds)
        return self.publisher.deliver_next("youtube")


@pytest.fixture
def case(repo, portrait):
    return Scenario(repo, portrait)


def test_optional_suggestions_and_approved_template():
    context = ClipContext(title="First Snow", hook="Listen", transcript="Now.", language="en")
    calls = []

    def failed(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("unavailable")

    assert suggest(context, generate=failed) is None and not calls
    assert suggest(context, enabled=True, generate=failed) is None and len(calls) == 1
    template = suggest(context, enabled=True)
    assert template.reel_caption == template.description == "Listen\n\nNow."
    assert suggest(context, enabled=True, generate=failed, fallback=template) == template
    for update in ({"language": "hi"}, {"reel_caption": "#unrequested"}):
        assert suggest(context, enabled=True, generate=lambda *a, **kw: template.model_copy(update=update)) is None


@pytest.mark.parametrize("field,value", [
    ("title", "x" * 101), ("title", "  "), ("description", "é" * 2501), ("title", "<tag>"),
    ("reel_caption", "x" * 2201), ("reel_caption", "#1 #2 #3 #4 #5 #6"), ("language", "English"),
    ("description", "bad\0text")])
def test_validation(field, value):
    valid = dict(title="x" * 100, description="é" * 2500, reel_caption="a" * 2200, language="hi-IN")
    CaptionText(**valid)
    with pytest.raises(ValidationError):
        CaptionText.model_validate({**valid, field: value})


def test_missing_approval_holds_then_exact_edit_is_frozen(repo, case):
    assert case.tick() and case.slot.error_code == "metadata_required"
    assert case.slot.state == "needs_review" and not case.service.starts
    with pytest.raises(StoreError):
        case.metadata.approve(case.delivery, {}, confirmed=False)
    approval = case.approve()
    assert case.approve() == case.metadata.approved(case.delivery) == approval
    with pytest.raises(StoreError):
        case.approve("private")
    with pytest.raises(sa.exc.IntegrityError, match="immutable"), repo.engine.begin() as db:
        db.execute(t.publishing_metadata.update().values(record={}))
    assert case.tick() and case.slot.state == "queued"
    assert case.service.starts == [dict(
        snippet=dict(title="First snow, edited", description="A familiar sound\n\nListen closely.\n\n#First",
                     defaultLanguage="en-IN"),
        status=dict(privacyStatus="private", selfDeclaredMadeForKids=False, containsSyntheticMedia=False))]
    assert approval.text.reel_caption == approval.text.description


@pytest.mark.parametrize("when", ["first", "last"])
def test_resume_after_restart_and_rollback(repo, case, portrait, when, tmp_path):
    case.approve()
    service = case.service
    service.interrupt = when
    assert case.tick() and case.slot.state == "retrying"
    saved, = rows(repo, t.publishing_uploads)
    assert saved["session"] and b"fixture" not in saved["session"] and not saved["video_id"]
    assert "upload.invalid" not in str(rows(repo, t.publishing_attempts))
    with repo.engine.begin() as db:
        config = Config()
        config.set_main_option("script_location", str(Path(t.__file__).with_name("migrations")))
        config.attributes["connection"] = db
        command.downgrade(config, "0016")
        assert db.exec_driver_sql("SELECT version_num FROM alembic_version").scalar() == "0016"
    other = Database(repo.store.root)
    try:
        other.upgrade()
        case.publisher = case.open(Repository(other))
        assert not case.tick(29) and case.tick(1)
        assert case.slot.state == "queued"
        assert service.received == portrait and len(service.starts) == 1 and not service.updates
        assert service.ranges.count(f"bytes */{len(portrait)}") == 1
        if when == "first":
            assert service.ranges[2].startswith(f"bytes {CHUNK_BYTES}-")
        else:
            assert service.ranges[-1].startswith("bytes */")
        upload, = rows(repo, t.publishing_uploads)
        assert upload["session"] is None and upload["video_id"] == service.video and upload["ready"]
        service.lost_update = True
        assert case.tick() and case.slot.state == "processing"
        assert case.tick(30) and case.slot.state == "published" and not case.tick()
        assert case.slot.post_id == service.video and case.slot.published_us == time_us(service.visible_at)
        assert service.updates == [("public", NOON_IST + timedelta(seconds=30))]
        assert slots(repo, "instagram")[0].state == "queued"
        (tmp_path / "resume.json").write_text(json.dumps(dict(simulated=True, interrupted_chunk=when,
            bytes=len(portrait), ranges=service.ranges, private_uploads=len(service.starts),
            visibility_updates=len(service.updates), verified_visibility=service.privacy,
            video_id=case.slot.post_id, visible_at=service.visible_at.isoformat(),
            actions=[r["record"]["action"] for r in rows(repo, t.publishing_attempts, t.publishing_attempts.c.started_us)]
        ), indent=2) + "\n", encoding="utf8")
    finally:
        other.close()


@pytest.mark.parametrize("mode", ["expired", "wrong_key", "invalid_offset"])
def test_uncertain_resume_never_restarts_session(case, mode):
    case.approve()
    case.service.interrupt = "first"
    assert case.tick()
    if mode == "wrong_key":
        case.key = Fernet.generate_key()
        case.publisher = case.open(case.repo)
    else:
        case.service.bad_resume = UploadResponse(404) if mode == "expired" else UploadResponse(308, "bytes=0-999999999")
    assert case.tick(30) and case.slot.state == "needs_review" and case.slot.error_code == "upload_unconfirmed"
    assert len(case.service.starts) == 1 and not case.service.updates


@pytest.mark.parametrize("action", ["cancel", "pause", "public", "unlisted", "private"])
def test_prepare_early_release_only_when_due(repo, case, action):
    privacy = action if action in ("unlisted", "private") else "public"
    case.approve(privacy)
    r = t.publishing_reservations
    with repo.engine.begin() as db:
        db.execute(r.update().where(r.c.delivery_id == case.delivery).values(scheduled_us=time_us(NOON_IST + timedelta(hours=1))))
    assert not case.tick(2699)
    assert case.tick(1) and not case.tick() and case.service.privacy == "private"
    assert case.slot.post_id is None and case.slot.published_us is None
    if action in ("pause", "cancel"):
        case.publisher.dispatch.change(case.delivery, action)
        assert not case.tick(900) and not case.service.updates
        if action == "cancel":
            assert case.slot.state == "cancelled" and rows(repo, t.publishing_uploads)[0]["video_id"] == case.service.video
            return
        case.publisher.dispatch.change(case.delivery, "resume")
    else:
        assert not case.tick(899)
        case.clock.now += timedelta(seconds=1)
    assert case.tick() and case.slot.state == "published" and case.slot.post_id == case.service.video
    assert case.service.updates == ([] if privacy == "private" else [(privacy, case.clock())])
    assert rows(repo, t.publishing_attempts, t.publishing_attempts.c.started_us)[-1]["record"]["visibility"] == privacy


def test_visibility_mismatch_cannot_be_reported_as_public(case):
    case.approve()
    case.service.ignore_update = True
    assert case.tick() and case.tick()
    assert case.slot.state == "needs_review" and case.slot.error_code == "visibility_mismatch"
    assert not case.slot.post_id and not case.slot.published_us and case.service.privacy == "private"
    case.publisher.dispatch.change(case.delivery, "reconcile")
    assert case.tick() and case.slot.state == "needs_review" and len(case.service.updates) == 1


def test_repeated_private_callback_cannot_reopen_or_replace_an_upload(case):
    case.approve()
    publisher = case.publisher
    claim = publisher.dispatch.claim("youtube", publisher.worker_id, prepare=True)
    transfer = publisher.staging.acquire_transfer(case.delivery)
    try:
        assert publisher.dispatch.start(claim, transfer)
        reply = publisher.providers["youtube"].prepare(claim.operation, transfer.object_id)
        assert reply.outcome == "private_ready"
        publisher.dispatch.finish(claim, reply)
        with pytest.raises(ClaimLost):
            publisher.dispatch.finish(claim, reply)
    finally:
        publisher.staging.release_transfer(transfer.id)
    assert case.tick() and case.slot.state == "published"
    assert len(case.service.starts) == len(case.service.updates) == 1


def test_quota_after_visibility_write_delays_only_status_reads(case):
    case.approve()
    assert case.tick()
    case.service.quota = True
    assert case.tick() and case.slot.state == "processing" and not case.tick(179)
    assert case.tick(1) and not case.tick(179)
    case.service.quota = False
    assert case.tick(1) and case.slot.state == "published"
    assert len(case.service.updates) == 1


def test_global_pause_and_wrong_remote_channel(case):
    case.approve()
    case.publisher.dispatch.set_paused(True)
    assert not case.tick() and not case.service.starts
    case.publisher.dispatch.set_paused(False)
    assert case.tick()
    case.service.channel = "some-other-channel"
    assert case.tick() and case.slot.error_code == "upload_unconfirmed" and not case.service.updates


def test_quota_processing_and_rejection(case):
    case.approve()
    case.service.quota = True
    assert case.tick() and case.slot.error_code == "quota_exhausted" and not case.tick(179)
    case.service.quota = False
    case.service.processing = "processing"
    assert case.tick(1) and not case.tick(59)
    case.service.processing = "rejected"
    assert case.tick(1) and case.slot.state == "failed" and not case.slot.published_us
    assert len(case.service.starts) == 1 and not case.service.updates


def test_account_switch_after_private_draft(repo, case):
    case.approve()
    assert case.tick()
    case.identity.ids["youtube"] = "other-channel"
    with owner_client(repo, case.identity) as client:
        connect(client)
    assert case.tick() and case.slot.state == "paused" and not case.service.updates


def test_corrupt_staged_copy_blocks_upload(case):
    case.approve()
    key, = case.store.objects
    payload, created = case.store.objects[key]
    case.store.objects[key] = (b"X" + payload[1:], created)
    assert case.tick() and case.slot.error_code == "invalid_short" and not case.service.starts


@pytest.mark.parametrize("width,height,rotation,duration,expected", [
    (320, 320, 0, 180_000_000, True), (320, 640, 0, 180_000_001, False),
    (640, 320, 0, 60_000_000, False), (640, 320, 90, 60_000_000, True)])
def test_shorts_geometry_and_duration(width, height, rotation, duration, expected):
    video = MediaStream(0, "video", "h264", duration, 0, width, height, rotation)
    assert eligible_short(MediaProbe(duration, "mov,mp4", (video,))) is expected
