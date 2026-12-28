"""Exercise the Clips worker and simulated publishing on disposable media."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

from cryptography.fernet import Fernet
import pytest

from app.api import publishing, v1
from app.api.publishing import PREFIX
from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.drafts import ProjectCreationRequest
from app.domain.hashing import digest
from app.media.probe import binary, validate_media
from app.media.process import run_process
from app.media.versions import REEL_EXPORT
from app.publisher.instagram import InstagramAdapter
from app.publisher.runtime import Publisher
from app.publisher.youtube import YouTubeAdapter
from app.storage import tables as t
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.job_service import JobService
from app.storage.publishing_accounts import ConnectedProvider
from app.storage.publishing_dashboard import PublishingDashboard
from app.storage.publishing_staging import ObjectReceipt
from app.storage.repository import Repository
from app.storage.retention_service import RetentionService
from app.worker.runtime import Worker
from app.worker.workflows import creation_status, execute
from test_dialogue_discovery import long_payload
from test_publishing_access import IdentityFixture, OTHER, SHARE, connect, owner_client
from test_publishing_dashboard import action
from test_publishing_instagram import FakeInstagram
from test_publishing_queue import ACCOUNTS, URL, repo, rows
from test_publishing_staging import PrivateStore
from test_publishing_youtube import FakeYouTube
from test_speech import FakeProvider
from test_style_review import kind_of
from test_style_selection import payload
from test_worker import finish

MINUTE = timedelta(minutes=1)
NOON = datetime(2026, 12, 24, 6, 30, tzinfo=timezone.utc)
READY = NOON - 15 * MINUTE
HOUR = 60 * MINUTE
LINES = json.loads(Path(__file__).with_name("fixtures").joinpath("publishing-lines.json").read_text("utf8"))
ORDER = (2, 4, 0, 3, 1)  # Ranking deliberately differs from the original recording.
TITLE = "Stories from the coast"
CAPTION = "A moment from the coast"


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected downloader, network or generation call")


@pytest.fixture
def offline(repo, monkeypatch):
    identity = IdentityFixture()
    clock = identity.clock
    clock.now = READY

    def jobs(repository, **kwargs):
        service = JobService(repository, **kwargs)
        service.queue.clock = clock
        return service

    # The API, worker and publisher must see the same simulated deadlines.
    monkeypatch.setattr(v1, "JobService", jobs)
    monkeypatch.setattr(v1, "RetentionService", partial(RetentionService, clock=clock))
    monkeypatch.setattr(publishing, "PublishingDashboard", partial(PublishingDashboard, clock=clock))
    monkeypatch.setattr(AssetService, "import_youtube", forbidden)
    monkeypatch.setattr("requests.sessions.Session.request", forbidden)
    for key, value in {
        "CLIPR_STYLE_CLIPS": "true", "CLIPR_SINGLE_PASS_CLIPS": "true",
        "CLIPR_WHOLE_TRANSCRIPT_CLIPS": "false", "CLIPR_SHOT_FRAMING_ENABLED": "true",
        "CLIPR_TEXT_PROVIDER": "agentrouter", "CLIPR_AGENTROUTER_TRANSPORT": "codex",
        "CLIPR_AGENTROUTER_MODEL": "deepseek-v4.1-flash", "AGENTROUTER_API_KEY": "pub09-fixture",
        "CLIPR_AGENTROUTER_PROXY": "http://workstation.invalid:8000",
        "CLIPR_CODEX_BINARY": "fixture.exe", "CLIPR_PROVIDER_RETRY_ATTEMPTS": "1",
    }.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    monkeypatch.setattr("app.providers.codex_text.shutil", SimpleNamespace(which=lambda name: name))
    with owner_client(repo, identity, simulation=True) as client:
        for platform in identity.ids:
            connect(client, platform)
    return identity


def original(folder, index, count):
    # A moving test pattern and tone work everywhere. The review run adds six spoken lines.
    voice = os.getenv("CLIPR_TEST_PUBLISHING_VOICE")
    audio = (["-f", "s16le", "-ar", "22050", "-ac", "1", "-i", str(Path(voice) / f"source-{index}.pcm")]
             if voice else ["-f", "lavfi", "-i", f"sine=frequency={440 + 100 * index}:sample_rate=48000"])
    path = folder / f"original-{index}.mp4"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30",
        *audio, "-t", str(7 * count), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "2",
        "-c:a", "aac", "-ar", "48000", str(path)])
    return path.read_bytes()


def scripted_response(kind, request):
    if kind == "discovery":
        return [dict(setup=n, anchor=n, payoff=n, quote=text, reason="A complete short story.", needs_media=False)
                for n, _, text in request["lines"]]
    cuts = request["cuts"]
    if kind == "viewer":
        return [dict(cut_id=c["cut_id"], takeaway=c["text"], opening_promise=None, payoff_quote=c["text"],
                     guesses=[]) for c in cuts]
    if kind == "fidelity":
        return [dict(cut_id=c["cut_id"], verdict="faithful", reason="The complete thought is audible.",
                     evidence_refs=[c["cut"][-1]["ref"]]) for c in cuts]
    if kind == "look":
        return [dict(cut_id=c["cut_id"], seen="A moving test pattern.") for c in cuts]
    assert kind == "rank"
    choices = {c["text"]: c["cut_id"] for c in cuts}
    return [dict(cut_id=choices[LINES[i]], evidence_quote=LINES[i], reason="The last words explain the opening.")
            for i in (*ORDER, 5) if LINES[i] in choices]


def saved_link(client, index, count, *, destinations=ACCOUNTS):
    project = client.post("/api/v1/projects", json=dict(name=f"Coast {index + 1}", kind="clips")).json()
    path = f"/api/v1/projects/{project['id']}"
    draft = client.put(path + "/draft", json=dict(expected_revision=1, save_id=new_id(), name=project["name"],
        draft=dict(kind="clips", url=OTHER if index else URL, clip_style="best", include_captions=True,
                   include_gameplay=False, max_clips=count, min_duration_seconds=3, max_duration_seconds=6)))
    assert draft.status_code == 200, draft.text
    consent = dict(confirmed=True, rights_confirmed=True, reels_public=True, review_first=False,
        start_at=NOON.isoformat(), interval_minutes=60, metadata=dict(visibility="public", made_for_kids=False,
            contains_synthetic_media=True, text=dict(title=TITLE, description="Offline fixture", language="en",
                                                     reel_caption=CAPTION)))
    body = dict(expected_revision=draft.json()["draft_revision"], idempotency_key=f"coast-{index}",
        publishing=dict(enabled=True, destinations=[a.model_dump() for a in destinations], simulation=consent))
    return project["id"], body


def attach(client, index, data):
    upload = client.post("/api/v1/assets/clip-source", files={"file": ("original.mp4", data, "video/mp4")})
    assert upload.status_code == 201, upload.text
    source = upload.json()["id"]
    attached = client.post(PREFIX + "/originals", json=dict(url=OTHER if index else SHARE, asset_id=source,
                                                            rights_confirmed=True))
    assert attached.status_code == 200, attached.text
    return source


def submit(client, index, data, count):
    project_id, body = saved_link(client, index, count)
    path = f"/api/v1/projects/{project_id}"
    missing = client.post(path + "/creations", json=body)
    assert missing.status_code == 409 and missing.json()["error"]["code"] == "publishing_original_required"
    source = attach(client, index, data)
    accepted = client.post(path + "/creations", json=body)
    assert accepted.status_code == 202, accepted.text
    job_id = accepted.json()["id"]
    assert client.post(path + "/creations", json=body).json()["id"] == job_id
    return job_id, source


def install_scripted_selection(patch, texts, *, outage=False):
    speech = FakeProvider(long_payload([(7*i + 1, 7*i + 6, text) for i, text in enumerate(texts)]))
    calls = []

    def cli(args, *, env, stdin, **kwargs):
        assert args[0] == "fixture.exe" and env["HTTPS_PROXY"] == "http://workstation.invalid:8000"
        request = payload(stdin.read().decode().split("\n\n", 1)[1])
        calls.append(kind_of(request))
        if outage:
            return SimpleNamespace(returncode=1, stdout="", stderr="connection failed")
        answer = json.dumps(scripted_response(calls[-1], request))
        event = dict(type="item.completed", item=dict(type="agent_message", text=answer))
        return SimpleNamespace(returncode=0, stdout=json.dumps(event) + '\n{"type":"turn.completed"}', stderr="")

    patch.setattr("app.storage.speech_service.GroqTranscriptionProvider", lambda: speech)
    patch.setattr("app.providers.codex_text.run_supervised", cli)
    return speech, calls


def generate(repo, client, clock, monkeypatch, folder, index=0, outage=False):
    texts = LINES[5:] if index else LINES[:5]
    recording = original(folder, index, len(texts))
    job_id, source = submit(client, index, recording, len(texts))
    worker = Worker(repo)
    worker.queue.clock = clock
    plan = worker.queue.plan_for(job_id)
    assert plan.parameters["publishing_export"] == REEL_EXPORT
    assert plan.parameters["source_asset_id"] == source and "url" not in plan.parameters
    with monkeypatch.context() as patch:
        speech, calls = install_scripted_selection(patch, texts, outage=outage)
        job = finish(worker, job_id)
    assert len(speech.calls) == 1 and speech.audio_bytes
    if outage:
        # A dropped connection is asked again once before the job gives up.
        assert calls == ["discovery"] * 2 and job.state == "failed", (calls, job.errors)
        assert job.errors[0].code == "provider_retry_limit"
        assert "The connection to AgentRouter failed." in job.errors[0].message
        return job
    assert job.state == "completed", (calls, job.errors)
    assert calls == ["discovery", "viewer", "fidelity", "look", "rank"]
    assert [stage.name for stage in job.stages if stage.state == "completed"] == [
        "import", "transcription", "selection", "render"]
    status = creation_status(worker.queue, job)
    assert status["selection_summary"]["review_status"] == "complete"
    assert status["selection_summary"]["ranked_cuts"] == len(texts)
    clips = []
    order = (0,) if index else ORDER
    for i, (card, position) in enumerate(zip(status["clips"], order, strict=True), 1):
        recommendation = card["recommendation"]
        assert card["clip_number"] == recommendation["rank"] == i and card["selection_method"] == "reviewed"
        assert recommendation["evidence_quote"] == texts[position]
        start = (7 * position + 1) * 1_000_000
        assert recommendation["source"] == dict(start_us=start, end_us=start + 5_000_000)
        asset, path = AssetService(repo).resolve(card["asset_id"])
        probe = validate_media(path, required=("video", "audio"))
        assert (probe.video.width, probe.video.height, probe.video.codec, probe.audio.codec) == (1080, 1920, "h264", "aac")
        assert probe.video.duration_us == probe.audio.duration_us == 5_000_000
        assert asset.sha256 == sha256(path.read_bytes()).hexdigest()
        clips.append(dict(number=i, asset_id=asset.id, sha256=asset.sha256, size_bytes=asset.size_bytes,
                          source_us=recommendation["source"], duration_us=probe.duration_us))
    return dict(job_id=job_id, project_id=job.project_id, source_id=source, source_sha256=sha256(recording).hexdigest(),
        source_audio="speech" if os.getenv("CLIPR_TEST_PUBLISHING_VOICE") else "tone", scripted_requests=calls,
        render=plan.parameters["publishing_export"], selection=status["selection_summary"], clips=clips,
        transcription_ids=job.transcription_ids)


def test_selection_without_workstation(repo, offline, tmp_path, monkeypatch):
    with owner_client(repo, offline, simulation=True) as client:
        job = generate(repo, client, offline.clock, monkeypatch, tmp_path, 1, outage=True)
    stages = {s.name: s.state for s in job.stages}
    assert stages == {
        "import": "completed", "transcription": "completed", "selection": "failed", "render": "skipped"}
    assert not rows(repo, t.publishing_batches) and not rows(repo, t.publishing_deliveries)
    assert not rows(repo, t.publishing_attempts)
    (tmp_path / "outage.json").write_text(json.dumps(dict(simulated=True, state=job.state,
        error=job.errors[0].code, cause="provider_connection", stages=stages, deliveries=0), indent=2) + "\n",
        encoding="utf8")


class YouTubeUploads:
    """Reuse the existing resumable-upload fake with a distinct session and ID per clip."""
    def __init__(self, clock):
        self.clock, self.sessions, self.videos = clock, {}, {}

    def initiate(self, token, metadata, size):
        upload = FakeYouTube(self.clock)
        upload.video = f"pub09-yt-{len(self.videos) + 1}"
        upload.session = f"https://upload.invalid/{upload.video}"
        self.videos[upload.video] = self.sessions[upload.session] = upload
        return upload.initiate(token, metadata, size)

    def put(self, token, session, content_range, payload):
        return self.sessions[session].put(token, session, content_range, payload)

    def status(self, token, video_id):
        return self.videos[video_id].status(token, video_id)

    def visibility(self, token, video_id, privacy):
        return self.videos[video_id].visibility(token, video_id, privacy)


class Reels(FakeInstagram):
    def __init__(self, store, clock):
        super().__init__(SimpleNamespace(store=store, clock=clock))
        self.posts = {}
        self.reject_sha256 = None

    def status(self, token, container_id):
        status = super().status(token, container_id)
        if status.status_code == "FINISHED" and sha256(self.fetches[-1]).hexdigest() == self.reject_sha256:
            return replace(status, status_code="ERROR")
        return status

    def media_publish(self, token, account, *, creation_id):
        super().media_publish(token, account, creation_id=creation_id)
        self.media = replace(self.media, id=str(9000 + len(self.publishes)),
                             permalink=f"https://www.instagram.com/reel/PUB09_{creation_id}/")
        self.posts[self.media.id] = (self.media, self.fetches[-1])
        if self.media.id == "9001":
            raise OSError("Simulated lost publish response")
        return self.media.id


def dashboard(client, batch):
    response = client.get(f"{PREFIX}/jobs/{batch['job_id']}")
    assert response.status_code == 200, response.text
    status = response.json()
    assert status["active"] and not status["pending"] and not status["holds"], status
    return status["deliveries"]


def stage_batch(repo, client, publisher, store, batch, start):
    for _ in batch["clips"]:
        assert publisher.prepare_next()
    assert not publisher.prepare_next()
    media = {row["asset_id"]: row["id"] for row in rows(repo, t.publishing_media)}
    deliveries = dashboard(client, batch)
    expected = [(clip, account, start + i * HOUR) for i, clip in enumerate(batch["clips"]) for account in ACCOUNTS]
    for item, (clip, account, scheduled) in zip(deliveries, expected, strict=True):
        checksum = clip["sha256"]
        assert item["id"] == digest(["publishing-delivery-v1", account.platform, account.account_id, checksum])
        assert (item["clip_number"], item["asset_id"], item["platform"], item["state"]) == (
            clip["number"], clip["asset_id"], account.platform, "queued")
        assert item["approved"] and datetime.fromisoformat(item["scheduled_at"]) == scheduled
        object_id = media[clip["asset_id"]]
        assert store.head(object_id) == ObjectReceipt(clip["size_bytes"], checksum)
        assert store.puts.count(object_id) == 1
        clip["object_id"] = object_id
    return {item["id"]: item["scheduled_at"] for item in deliveries}


def expire_downloads(repo, client, clock, batches, store):
    assets = [(batch["job_id"], clip) for batch in batches for clip in batch["clips"]]
    paths = [AssetService(repo).resolve(clip["asset_id"])[1] for _, clip in assets]
    clock.now = READY + 20 * MINUTE - timedelta(seconds=1)
    for job_id, clip in assets:
        download = client.get(f"/api/v1/assets/{clip['asset_id']}/content", params={"job_id": job_id})
        assert download.status_code == 200
        assert sha256(download.content).hexdigest() == clip["sha256"]
    clock.now += timedelta(seconds=1)
    RetentionService(repo, clock=clock).sweep()
    for (job_id, clip), path in zip(assets, paths, strict=True):
        route = f"/api/v1/assets/{clip['asset_id']}/content"
        assert client.get(route, params={"job_id": job_id}).status_code == client.get(route).status_code == 410
        assert not path.exists()
    remaining = [clip for _, clip in assets][1:]
    assert set(store.objects) == {clip["object_id"] for clip in remaining}
    for clip in remaining:
        assert store.head(clip["object_id"]) == ObjectReceipt(clip["size_bytes"], clip["sha256"])
    for batch in batches:
        assert client.get(f"/api/v1/assets/{batch['source_id']}/content").status_code == 200
        for analysis in batch["transcription_ids"]:
            assert client.get(f"/api/v1/transcriptions/{analysis}").status_code == 200
    return dict(at=clock.now.isoformat(), expired_downloads=len(assets), remaining_private_objects=len(remaining),
                uploaded_originals="retained", upload_transcripts="retained")


def test_hourly_publishing_workflow(repo, offline, tmp_path, monkeypatch):
    clock = offline.clock
    store, youtube, key = PrivateStore(clock), YouTubeUploads(clock), Fernet.generate_key()
    instagram = Reels(store, clock)

    def publisher_for(repository):
        accounts = offline.service(repository)
        adapters = {
            "youtube": YouTubeAdapter(repository, store, youtube, key=key, clock=clock),
            "instagram": InstagramAdapter(repository, store, instagram, sign_get=instagram.sign, clock=clock),
        }
        providers = {platform: ConnectedProvider(accounts, "owner", adapter) for platform, adapter in adapters.items()}
        return Publisher(repository, store, providers, max_bytes=32_000_000, clock=clock)

    publisher = publisher_for(repo)
    with owner_client(repo, offline, simulation=True) as client:
        first = generate(repo, client, clock, monkeypatch, tmp_path)
        planned = stage_batch(repo, client, publisher, store, first, NOON)
        assert len(planned) == 10 and len(store.puts) == 5
        second = generate(repo, client, clock, monkeypatch, tmp_path, index=1)
        next_slot = NOON + 5 * HOUR
        planned.update(stage_batch(repo, client, publisher, store, second, next_slot))
        assert planned == {item["id"]: item["scheduled_at"] for batch in (first, second) for item in dashboard(client, batch)}
        _, reel = dashboard(client, second)
        controls = f"{PREFIX}/jobs/{second['job_id']}"
        assert action(client, controls, reel, "pause").status_code == 200
        assert len(store.puts) == len(set(store.puts)) == 6

        publisher.run_once()
        clock.now += MINUTE
        publisher.run_once()
        assert not instagram.posts and not any(upload.updates for upload in youtube.videos.values())
        clock.now = NOON
        publisher.run_once()
        lost = dashboard(client, first)[1]
        assert lost["state"] == "processing" and lost["published_at"] is None
        assert len(instagram.posts) == 1

    with closing(Database(repo.store.root)) as reopened:
        reopened.upgrade()
        recovered_repo = Repository(reopened)
        restarted = publisher_for(recovered_repo)
        assert restarted.worker_id != publisher.worker_id
        with owner_client(recovered_repo, offline, simulation=True) as client:
            clock.now += MINUTE
            restarted.run_once()
            recovered = dashboard(client, first)[1]
            assert recovered["id"] == lost["id"] and recovered["state"] == "published"
            assert datetime.fromisoformat(recovered["published_at"]) == NOON
            assert len(instagram.posts) == 1
            cleanup = expire_downloads(recovered_repo, client, clock, (first, second), store)

            for offset in range(1, 5):
                slot = NOON + offset * HOUR
                clock.now = slot - 15 * MINUTE
                restarted.run_once()
                clock.now += MINUTE
                restarted.run_once()
                clock.now = slot
                restarted.run_once()

            clock.now = next_slot - 15 * MINUTE
            restarted.run_once()
            clock.now = next_slot
            restarted.run_once()
            short, paused = dashboard(client, second)
            assert short["state"] == "published" and paused["state"] == "paused"
            assert paused["id"] == reel["id"] and paused["published_at"] is None and len(instagram.requests) == 5
            clock.now += 2 * MINUTE
            resumed_at = clock.now.isoformat()
            resumed = action(client, controls, paused, "resume")
            assert resumed.status_code == 200
            assert resumed.json()["deliveries"][1]["scheduled_at"] == resumed_at
            instagram.reject_sha256 = second["clips"][0]["sha256"]
            restarted.run_once()
            clock.now += MINUTE
            restarted.run_once()

            deliveries = [item for batch in (first, second) for item in dashboard(client, batch)]
            final = verify_deliveries(deliveries, planned, (first, second), youtube, instagram, reel["id"], resumed_at)
            attempts = rows(recovered_repo, t.publishing_attempts, t.publishing_attempts.c.started_us)
            recovery = [row["record"] for row in attempts if row["delivery_id"] == lost["id"]
                        and row["record"]["action"] in {"send", "check"}]
            assert [(row["action"], row["outcome"], row["worker_id"]) for row in recovery] == [
                ("send", "processing", publisher.worker_id), ("check", "published", restarted.worker_id)]
            assert recovery[0]["operation_id"] == recovery[1]["operation_id"]
            assert not store.objects and len(store.puts) == 6
            assert not rows(recovered_repo, t.publishing_transfers)
            assert all(row["state"] == "deleted" for row in rows(recovered_repo, t.publishing_media))

    (tmp_path / "workflow.json").write_text(json.dumps(dict(simulated=True, batches=[first, second], deliveries=final,
        private_writes=len(store.puts), cleanup=cleanup, restart=recovery,
        pause=dict(delivery_id=reel["id"], blocked_at=next_slot.isoformat(), resumed_at=resumed_at)), indent=2) + "\n",
        encoding="utf8")


def test_intake_runs_next_link_with_publisher_stopped(repo, offline, tmp_path, monkeypatch):
    gib = 1024 ** 3
    settings = replace(get_settings(), youtube_max_bytes=6 * gib, job_max_bytes=13 * gib,
                       local_max_storage_bytes=20 * gib)
    clock = offline.clock

    def owner_jobs(repository, **kwargs):
        jobs = JobService(repository, settings=settings, **kwargs)
        jobs.queue.clock = clock
        return jobs

    monkeypatch.setattr(v1, "JobService", owner_jobs)
    monkeypatch.setattr("app.storage.admission_service.shutil", SimpleNamespace(
        disk_usage=lambda _: SimpleNamespace(free=32 * gib)))
    reels = ACCOUNTS[1:]
    first_video, second_video = original(tmp_path, 0, 2), original(tmp_path, 1, 1)
    worker = Worker(repo, settings=settings)
    worker.queue.clock = clock
    intake = worker.intake
    first_texts, second_texts = LINES[:2], LINES[5:]

    with owner_client(repo, offline, simulation=True) as client:
        attach(client, 0, first_video)
        attach(client, 1, second_video)
        a_project, a_body = saved_link(client, 0, 2, destinations=reels)
        b_project, b_body = saved_link(client, 1, 1, destinations=reels)
        c_project, c_body = saved_link(client, 1, 1, destinations=reels)
        a = intake.enqueue("owner", a_project, ProjectCreationRequest.model_validate(a_body))
        b_request = ProjectCreationRequest.model_validate(b_body)

        def render_and_submit(claim_context):
            if claim_context.claim.stage == "render":
                clock.now += timedelta(seconds=1)
                running = repo.get_job(claim_context.claim.job.id)
                assert running.state == "running"
                assert worker.queue.usage(running.id).admission.estimate.storage_bytes == 13 * gib
                rejected = client.post(f"/api/v1/projects/{b_project}/creations", json=b_body)
                assert rejected.status_code == 429 and rejected.json()["error"]["code"] == "job_storage_limit"
                barrier = Barrier(2)

                def concurrent_submit():
                    barrier.wait(timeout=5)
                    return intake.enqueue("owner", b_project, b_request)

                with ThreadPoolExecutor(max_workers=2) as pool:
                    copies = [pool.submit(concurrent_submit) for _ in range(2)]
                    b, duplicate = [future.result(timeout=10) for future in copies]
                # Discard the first reply and retry with the original creation key.
                assert b == duplicate == intake.enqueue("owner", b_project, b_request)
                c = intake.enqueue("owner", c_project, ProjectCreationRequest.model_validate(c_body))
                assert a.sequence < b.sequence < c.sequence
                assert b.state == c.state == "waiting" and b.job_id is c.job_id is None
                assert intake.promote_next() is None
                assert len(rows(repo, t.jobs)) == len(rows(repo, t.job_admissions)) == 1
                assert [row["job_id"] for row in rows(repo, t.executions) if row["job_id"]] == [running.id]
                clock.now += timedelta(seconds=1)
            return execute(claim_context)

        worker.handler = render_and_submit
        with monkeypatch.context() as patch:
            _, calls = install_scripted_selection(patch, first_texts)
            assert worker.run_once()
            a_id = intake.get("owner", a.sequence).job_id
            first = finish(worker, a_id)
        assert calls == ["discovery", "viewer", "fidelity", "look", "rank"]
        assert first.state == "completed" and len(first.artifact_ids) >= 2
        assert len(rows(repo, t.publishing_batches)) == 1
        _, b_row, c_row = rows(repo, t.publishing_intake, t.publishing_intake.c.sequence)

    with closing(Database(repo.store.root)) as reopened:
        reopened.upgrade()
        restarted = Worker(Repository(reopened), settings=settings)
        restarted.queue.clock = clock
        clock.now += MINUTE
        with monkeypatch.context() as patch:
            _, calls = install_scripted_selection(patch, second_texts)
            assert restarted.run_once()
            b = restarted.intake.get("owner", b_row.sequence)
            assert b.state == "promoted" and restarted.worker_id != worker.worker_id
            second = finish(restarted, b.job_id)
        assert calls == ["discovery", "viewer", "fidelity", "look", "rank"]
        assert second.state == "completed"
        first_finished = first.stages[-1].attempts[-1].finished_at
        second_started = second.stages[0].attempts[0].started_at
        assert b.accepted_at < first_finished < second_started < NOON + HOUR
        assert restarted.queue.usage(second.id).execution.started_at == second_started
        assert restarted.intake.get("owner", c_row.sequence).state == "waiting"
        assert restarted.intake.cancel("owner", c_row.sequence).state == "cancelled"
        assert not restarted.run_once()
        deliveries = rows(restarted.queue.repository, t.publishing_deliveries)
        assert len(deliveries) == 3
        assert not rows(restarted.queue.repository, t.publishing_attempts)
        assert not rows(restarted.queue.repository, t.publishing_media)
        reservations = rows(restarted.queue.repository, t.publishing_reservations, t.publishing_reservations.c.scheduled_us)
        assert len(reservations) == 3
        assert all(row["platform"] == "instagram" and row["published_us"] is None for row in reservations)

    (tmp_path / "intake.json").write_text(json.dumps(dict(
        simulated=True, publisher_started=False, capacity=dict(reservation_gib=13, media_budget_gib=20,
            direct_submission_error="job_storage_limit"),
        first=dict(job_id=first.id, sequence=a.sequence, accepted=a.accepted_at.isoformat(),
                   started=first.stages[0].attempts[0].started_at.isoformat(), finished=first_finished.isoformat()),
        second=dict(job_id=second.id, sequence=b.sequence, accepted=b.accepted_at.isoformat(),
                    started=second_started.isoformat(), finished=second.stages[-1].attempts[-1].finished_at.isoformat()),
        third=dict(sequence=c_row.sequence, state="cancelled"), duplicate_receipts=1,
        reel_reservations_us=[row["scheduled_us"] for row in reservations], publishing_attempts=0,
        worker_restarted=True), indent=2) + "\n", encoding="utf8")


def verify_deliveries(deliveries, planned, batches, youtube, instagram, failed_id, resumed_at):
    clips = {clip["asset_id"]: clip for batch in batches for clip in batch["clips"]}
    assert len(deliveries) == len({item["id"] for item in deliveries}) == len(planned) == 12
    assert len(youtube.videos) == len(instagram.fetches) == 6 and len(instagram.posts) == 5
    assert instagram.requests == [(CAPTION, True)] * 6
    results = []
    for item in deliveries:
        expected = planned[item["id"]]
        scheduled = resumed_at if item["id"] == failed_id else expected
        assert datetime.fromisoformat(item["scheduled_at"]) == datetime.fromisoformat(scheduled)
        assert not item["actions"]
        post_id = None
        clip = clips[item["asset_id"]]
        if item["id"] == failed_id:
            assert item["state"] == "failed" and item["reason"] == "provider_rejected"
            assert item["published_at"] is None and item["link"] is None
            payload = instagram.fetches[-1]
        else:
            assert item["state"] == "published"
            assert datetime.fromisoformat(item["published_at"]) == datetime.fromisoformat(expected)
            if item["platform"] == "youtube":
                post_id = item["link"].split("/")[-1]
                upload = youtube.videos[post_id]
                assert len(upload.starts) == 1 and upload.starts[0]["snippet"]["title"] == TITLE
                assert upload.updates == [("public", datetime.fromisoformat(expected))]
                payload = upload.received
            else:
                post_id, payload = next((key, data) for key, (post, data) in instagram.posts.items()
                                        if post.permalink == item["link"])
        assert (len(payload), sha256(payload).hexdigest()) == (clip["size_bytes"], clip["sha256"])
        results.append({**{key: item[key] for key in ("id", "asset_id", "clip_number", "platform", "state",
                        "reason", "scheduled_at", "published_at")}, "planned_at": expected, "post_id": post_id,
                        "received_sha256": clip["sha256"], "received_bytes": len(payload)})
    return results
