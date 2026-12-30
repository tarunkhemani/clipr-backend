import asyncio
from dataclasses import asdict, replace
from functools import partial
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import threading
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import httpx
from PIL import Image
import pytest
from starlette.requests import Request

from app.api.uploads import receive_upload
from app.core.settings import get_settings, initialize_storage
from app.media.assets import AssetStore
from app.media.errors import MediaError
from app.media.import_limits import ImportLimits
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.media.youtube import canonical_youtube_url, download_into, validate_youtube_metadata
from app.storage.asset_service import AssetService
from app.storage.repository import StoreError

URL = "https://www.youtube.com/watch?v=AbCdEfGhI_1"
INFO = {"id": "AbCdEfGhI_1", "title": "Synthetic test", "duration": 1.2, "live_status": "not_live"}


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPR_ENV_FILE", "")
    monkeypatch.setenv("CLIPR_DATA_DIR", str(tmp_path / "data"))
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "PEXELS_API_KEY", "PIXABAY_API_KEY"):
        monkeypatch.setenv(name, "")
    get_settings.cache_clear()
    settings = get_settings()
    initialize_storage(settings)
    yield settings
    get_settings.cache_clear()


@pytest.fixture
def api(environment, monkeypatch):
    import main
    monkeypatch.setattr(main, "settings", environment)
    with TestClient(main.app) as client:
        yield main, client


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    from tools.generate_fixtures import generate
    folder = tmp_path_factory.mktemp("import-sources")
    generate(folder)
    source = folder / "landscape_audio.mp4"
    run_process([binary("ffmpeg"), "-v", "error", "-i", str(source), "-c", "copy", str(folder / "source.mov")])
    run_process([binary("ffmpeg"), "-v", "error", "-i", str(source), "-c:v", "libvpx-vp9", "-c:a", "libopus", "-threads", "1", str(folder / "source.webm")])
    run_process([binary("ffmpeg"), "-v", "error", "-display_rotation:v:0", "90", "-i", str(source), "-c", "copy", str(folder / "rotated.mp4")])
    run_process([binary("ffmpeg"), "-v", "error", "-i", str(source), "-c", "copy", "-vn", str(folder / "audio.m4a")])
    run_process([binary("ffmpeg"), "-v", "error", "-i", str(source), "-vf", "select=not(mod(n\\,2))+not(mod(n\\,5))", "-fps_mode", "vfr", "-c:v", "libx264", "-threads", "1", "-an", str(folder / "variable.mp4")])
    return folder


def png():
    stream = io.BytesIO()
    Image.new("RGB", (48, 32), "blue").save(stream, format="PNG")
    return stream.getvalue()


@pytest.mark.parametrize("name", [None, "", "wrong.MP4", "../../../image.exe"])
def test_filename_independent_upload_persists_bytes(api, name):
    app, client = api
    result = client.post("/api/v1/assets/upload", files={"file": (name, png(), "application/octet-stream")})
    assert result.status_code == 201, result.text
    asset = result.json()
    assert asset["media_type"] == "image/png"
    assert client.get(f"/api/v1/assets/{asset['id']}/content").content == png()
    _, path = app.app.state.repository.asset_path(asset["id"])
    assert path.name == asset["id"] + ".png"
    assert list(app.settings.directory("tmp").iterdir()) == []


@pytest.mark.parametrize("source", ["landscape_audio.mp4", "source.mov", "source.webm", "rotated.mp4", "variable.mp4", "narrow_silent.mp4", "audio_only.wav"])
def test_real_containers_rotation_vfr_and_no_audio_import_unchanged(api, media, source):
    app, client = api
    before = (media / source).read_bytes()
    result = client.post("/api/v1/assets/import", content=before, headers={"content-type": "application/octet-stream"})
    assert result.status_code == 201, result.text
    asset = result.json()
    assert client.get(f"/api/v1/assets/{asset['id']}/content").content == before
    assert (media / source).read_bytes() == before
    if source == "rotated.mp4":
        assert asset["metadata"]["rotation"] == 90
    if source in {"variable.mp4", "narrow_silent.mp4"}:
        assert asset["metadata"]["has_audio"] is False
    if source == "variable.mp4":
        stream = asset["metadata"]["streams"][0]
        assert stream["frame_rate"] != stream["nominal_frame_rate"]


def raw_request(chunks, content_type="application/octet-stream", length=None):
    headers = [(b"content-type", content_type.encode())]
    if length is not None:
        headers.append((b"content-length", str(length).encode()))
    messages = iter(chunks)
    async def receive():
        return next(messages)
    return Request({"type": "http", "method": "POST", "path": "/", "headers": headers}, receive)


def test_length_is_rejected_without_reading_any_request_bytes(environment, monkeypatch):
    monkeypatch.setattr(ImportLimits, "configured", classmethod(lambda cls: replace(ImportLimits(), max_bytes=10)))
    async def check():
        with pytest.raises(StoreError) as caught:
            async with receive_upload(raw_request([], length=11), AssetStore()):
                pytest.fail("Oversized import admitted")
        assert caught.value.status == 413
    asyncio.run(check())
    assert not list(environment.directory("tmp").iterdir())


@pytest.mark.parametrize("last,expected", [
    ({"type": "http.request", "body": b"x" * 11, "more_body": True}, "import_too_large"),
    ({"type": "http.disconnect"}, "import_disconnected"),
    ({"type": "http.request", "body": b"", "more_body": False}, "empty_upload"),
])
def test_streamed_limits_disconnect_and_empty_upload_leave_no_files(environment, monkeypatch, last, expected):
    monkeypatch.setattr(ImportLimits, "configured", classmethod(lambda cls: replace(ImportLimits(), max_bytes=10)))
    async def check():
        with pytest.raises(StoreError) as caught:
            async with receive_upload(raw_request([last]), AssetStore()):
                pytest.fail("Invalid upload admitted")
        assert caught.value.code == expected
    asyncio.run(check())
    assert not list(environment.directory("tmp").iterdir())
    assert not list(environment.directory("uploads").iterdir())


def test_upload_deadline_and_low_disk_cleanup(environment, monkeypatch):
    async def slow():
        await asyncio.sleep(60)
    async def check():
        monkeypatch.setattr(ImportLimits, "configured", classmethod(lambda cls: replace(ImportLimits(), timeout_seconds=.05)))
        request = Request({"type": "http", "method": "POST", "path": "/", "headers": [(b"content-type", b"application/octet-stream")]}, slow)
        with pytest.raises(StoreError) as caught:
            async with receive_upload(request, AssetStore()):
                pytest.fail("Timeout admitted")
        assert caught.value.code == "import_timeout"
    asyncio.run(check())
    assert not list(environment.directory("tmp").iterdir())
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    with pytest.raises(StoreError) as caught:
        ImportLimits().check_disk(environment.data_dir)
    assert caught.value.status == 507


@pytest.mark.parametrize("kind", ["truncated", "duplicate", "missing", "field_overflow"])
def test_malformed_multipart_is_not_published(api, kind):
    app, client = api
    if kind == "duplicate":
        result = client.post("/api/v1/assets/upload", files=[("file", ("a", png())), ("file", ("b", png()))])
    elif kind == "missing":
        result = client.post("/api/v1/assets/upload", files={"unexpected": ("a", png())})
    elif kind == "field_overflow":
        result = client.post("/create-short", files={"background_video": ("a", png())}, data={"topic": "x" * 66000, "template": "facts"})
    else:
        result = client.post("/api/v1/assets/upload", content=b'--test\r\nContent-Disposition: form-data; name="file"\r\n\r\n' + png(), headers={"content-type": "multipart/form-data; boundary=test"})
    assert result.status_code in {413, 422}, result.text
    assert not list(app.settings.directory("uploads").iterdir())
    assert not list(app.settings.directory("tmp").iterdir())


def test_duration_rejected_before_full_decode(api, media, monkeypatch):
    import app.storage.asset_service as service
    monkeypatch.setattr(ImportLimits, "configured", classmethod(lambda cls: replace(ImportLimits(), max_duration_seconds=1)))
    monkeypatch.setattr(service, "validate_media", lambda *a, **kw: pytest.fail("Oversized source decoded"))
    _, client = api
    result = client.post("/api/v1/assets/upload", files={"file": ("wrong.png", (media / "landscape_audio.mp4").read_bytes())})
    assert result.status_code == 413
    assert result.json()["error"]["code"] == "import_too_long"


def test_import_does_not_block_health_and_admission_is_bounded(api, monkeypatch):
    app, client = api
    entered, release = threading.Event(), threading.Event()
    original = AssetService.import_owned
    def delayed(self, *args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(AssetService, "import_owned", delayed)
    monkeypatch.setenv("CLIPR_IMPORT_CONCURRENCY", "1")
    get_settings.cache_clear()
    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app.app), base_url="http://test") as browser:
            uploading = asyncio.create_task(browser.post("/api/v1/assets/upload", files={"file": ("a", png())}))
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                health = await asyncio.wait_for(browser.get("/health"), .5)
                assert health.status_code == 200
                busy = await browser.post("/api/v1/assets/upload", files={"file": ("a", png())})
                assert busy.status_code == 429
                assert busy.json()["error"]["code"] == "imports_busy"
            finally:
                release.set()
            assert (await uploading).status_code == 201
    client.portal.call(scenario)
    assert app.app.state.active_imports == 0


def test_legacy_background_uses_content_import(api, media, monkeypatch):
    app, client = api
    import script_generator
    def forbidden(*args):
        raise AssertionError("Submission must not run a provider in the API process")
    monkeypatch.setattr(script_generator, "generate_script", forbidden)
    content = (media / "narrow_silent.mp4").read_bytes()
    result = client.post("/create-short", data={"topic": "A topic", "template": "facts"}, files={"background_video": (None, content)})
    assert result.status_code == 200, result.text
    source = result.json()["source_asset_id"]
    assert client.get(f"/api/v1/assets/{source}/content").content == content
    assert result.json()["status"] == "pending"
    from app.worker.queue import JobQueue
    plan = JobQueue(app.app.state.repository).plan_for(result.json()["job_id"])
    assert plan.parameters["source_asset_id"] == source and plan.stages == ["script", "narration", "render"]
    assert "video_path" not in plan.parameters


@pytest.mark.parametrize("url", [
    "https://youtu.be/AbCdEfGhI_1?t=60", "http://m.youtube.com/watch?v=AbCdEfGhI_1&list=PLxyz",
    "https://youtube.com/shorts/AbCdEfGhI_1", "https://www.youtube.com/embed/AbCdEfGhI_1", URL,
])
def test_youtube_canonicalization(url):
    assert canonical_youtube_url(url) == URL


@pytest.mark.parametrize("url", [
    "https://youtube.com.evil.invalid/watch?v=AbCdEfGhI_1", "https://youtube.com@evil.invalid/watch?v=AbCdEfGhI_1",
    "https://evil@youtube.com/watch?v=AbCdEfGhI_1", "https://youtu.be/AbCdEfGhI_1/extra", "file:///watch?v=AbCdEfGhI_1",
    "https://youtube.com/playlist?list=PLxyz", "https://youtube.com/watch?v=short", "https://youtube.com/@channel",
    "https://youtube.com/watch?v=AbCdEfGhI_1&v=AbCdEfGhI_2", "https://youtube.com:443/watch?v=AbCdEfGhI_1",
])
def test_invalid_youtube_sources_fail_before_work(url):
    with pytest.raises(StoreError) as caught:
        canonical_youtube_url(url)
    assert caught.value.status == 400


@pytest.mark.parametrize("change,code", [
    ({"_type": "playlist"}, "unsupported_youtube_source"), ({"is_live": True}, "unsupported_live_video"),
    ({"live_status": "post_live"}, "unsupported_live_video"), ({"duration": None}, "unknown_source_duration"),
    ({"duration": float("nan")}, "unknown_source_duration"), ({"duration": 99999}, "import_too_long"),
    ({"filesize": 10**12}, "import_too_large"),
])
def test_youtube_metadata_preflight_rejects_expensive_inputs(change, code):
    with pytest.raises(StoreError) as caught:
        validate_youtube_metadata({**INFO, **change}, URL, ImportLimits())
    assert caught.value.code == code


@pytest.mark.parametrize("kind", ["exact", "partial", "missing", "outside", "oversize"])
def test_parent_accepts_only_exact_postprocessed_path(environment, media, monkeypatch, kind):
    import app.media.youtube as youtube
    def child(args, **kwargs):
        payload = json.loads(Path(args[-1]).read_text())
        folder = Path(payload["result_path"]).parent
        path = folder / "actual-final.mov"
        shutil.copyfile(media / "source.mov", path)
        (folder / "first-prefix.part").write_bytes(b"incomplete")
        if kind == "partial": path = folder / "first-prefix.part"
        elif kind == "missing": path = folder / "missing.mp4"
        elif kind == "outside": path = media / "source.mov"
        elif kind == "oversize": path.write_bytes(b"x" * 200_001)
        Path(payload["result_path"]).write_text(json.dumps({"filepath": str(path), "metadata": INFO}))
    monkeypatch.setattr(youtube, "run_process", child)
    with AssetStore().attempt() as attempt:
        if kind == "exact":
            path, info, canonical = download_into(attempt, URL)
            assert path.name == "actual-final.mov" and path.read_bytes() == (media / "source.mov").read_bytes()
        else:
            with pytest.raises(MediaError):
                download_into(attempt, URL, limits=replace(ImportLimits(), max_bytes=200_000))


def test_youtube_api_persists_provenance_without_calling_network(api, media, monkeypatch):
    import app.media.youtube as youtube
    def download(attempt, url, **kwargs):
        path = Path(attempt.path(".mp4"))
        shutil.copyfile(media / "landscape_audio.mp4", path)
        return path, INFO, URL
    monkeypatch.setattr(youtube, "download_into", download)
    app, client = api
    result = client.post("/api/v1/assets/youtube", json={"url": "https://youtu.be/AbCdEfGhI_1?t=1"})
    assert result.status_code == 201, result.text
    asset = result.json()
    assert asset["provenance"]["source_identity"] == URL
    assert asset["provenance"]["provider"] == "youtube"
    assert client.get(f"/api/v1/assets/{asset['id']}/content").content == (media / "landscape_audio.mp4").read_bytes()


@pytest.mark.parametrize("entry", ["worker", "api", "legacy"])
def test_youtube_download_can_outlast_provider_timeout(api, media, monkeypatch, entry):
    from app.media import youtube
    from app.storage.job_service import JobService
    from app.worker.runtime import Worker

    app, client = api
    monkeypatch.setenv("CLIPR_PROVIDER_RETRY_TIMEOUT_SECONDS", "1")
    monkeypatch.setenv("CLIPR_IMPORT_TIMEOUT_SECONDS", "15")
    get_settings.cache_clear()
    timeouts = []

    def child(args, *, timeout, monitor, resource):
        timeouts.append(timeout)
        # A successful transport must also pass the retry wrapper's post-call check.
        time.sleep(1.1)
        monitor()
        payload = json.loads(Path(args[-1]).read_text())
        path = Path(payload["result_path"]).with_suffix(".mp4")
        shutil.copyfile(media / "landscape_audio.mp4", path)
        Path(payload["result_path"]).write_text(json.dumps({"filepath": str(path), "metadata": INFO}))

    monkeypatch.setattr(youtube, "run_process", child)
    if entry == "worker":
        repo = app.app.state.repository
        job = JobService(repo).submit_creation("clip_extraction", {"url": URL})
        assert Worker(repo).run_once()
        stage = repo.get_job(job.id).stages[0]
        assert stage.name == "import" and stage.state == "completed" and len(stage.artifact_ids) == 1
    elif entry == "api":
        result = client.post("/api/v1/assets/youtube", json={"url": URL})
        assert result.status_code == 201, result.text
    else:
        result = youtube.download_video(URL)
        assert Path(result["video_path"]).read_bytes() == (media / "landscape_audio.mp4").read_bytes()
    assert len(timeouts) == 1 and 1 < timeouts[0] <= 15


@pytest.mark.parametrize("entry", ["worker", "api", "legacy"])
def test_completed_youtube_transfer_leaves_a_full_validation_budget(api, media, monkeypatch, entry):
    from app.media import import_limits, youtube
    from app.storage import asset_service
    from app.storage.job_service import JobService
    from app.storage.resource_service import current_execution
    from app.worker.runtime import Worker

    app, client = api
    monkeypatch.setenv("CLIPR_IMPORT_TIMEOUT_SECONDS", "600")
    monkeypatch.setenv("CLIPR_YOUTUBE_VALIDATION_TIMEOUT_SECONDS", "1200")
    monkeypatch.setenv("CLIPR_JOB_TIMEOUT_SECONDS", "2400")
    get_settings.cache_clear()
    now = float(int(time.monotonic()))  # Whole seconds, so that 600 - 400 is exactly 200.
    phase_clock = SimpleNamespace(monotonic=lambda: now)
    for module in (youtube, import_limits, asset_service):
        monkeypatch.setattr(module, "time", phase_clock)
    source = media / "landscape_audio.mp4"
    full_decode = asset_service.validate_media
    phases = []

    def download(attempt, url, *, limits, started):
        nonlocal now
        now += 400
        assert limits.remaining(started) == 200
        if entry == "api":
            assert current_execution().record.timeout_seconds == 1800
        path = Path(attempt.path(".mp4"))
        shutil.copyfile(source, path)
        phases.append("transfer")
        return path, INFO, URL

    def decode(*args, timeout, **kwargs):
        nonlocal now
        assert timeout == 1200
        now += 850
        phases.append("validation")
        return full_decode(*args, timeout=timeout, **kwargs)

    monkeypatch.setattr(youtube, "download_into", download)
    monkeypatch.setattr(asset_service, "validate_media", decode)
    if entry == "worker":
        repo = app.app.state.repository
        job = JobService(repo).submit_creation("clip_extraction", {"url": URL})
        assert Worker(repo).run_once()
        stage = repo.get_job(job.id).stages[0]
        assert stage.state == "completed"
        _, stored = repo.asset_path(stage.artifact_ids[0])
    elif entry == "api":
        response = client.post("/api/v1/assets/youtube", json={"url": URL})
        assert response.status_code == 201, response.text
        _, stored = app.app.state.repository.asset_path(response.json()["id"])
    else:
        stored = Path(youtube.download_video(URL)["video_path"])
    assert phases == ["transfer", "validation"] and stored.read_bytes() == source.read_bytes()


@pytest.mark.parametrize("entry", ["worker", "api", "legacy"])
def test_advancing_youtube_download_survives_the_old_transfer_and_job_cutoffs(api, media, monkeypatch, entry):
    from app.media import import_limits, youtube
    from app.providers import retry
    from app.storage import asset_service
    from app.storage.job_service import JobService
    from app.storage.resource_service import current_execution
    from app.worker.runtime import Worker

    app, client = api
    now = time.monotonic()
    clock = SimpleNamespace(monotonic=lambda: now)
    for module in (import_limits, youtube, retry, asset_service):
        monkeypatch.setattr(module, "time", clock)
    source = media / "landscape_audio.mp4"
    full_decode = asset_service.validate_media

    def child(args, *, timeout, monitor, resource):
        nonlocal now
        assert 7100 < timeout <= 7200
        if entry != "legacy":
            assert current_execution().record.timeout_seconds == (16200 if entry == "worker" else 14400)
        payload = json.loads(Path(args[-1]).read_text())
        folder = Path(payload["result_path"]).parent
        monitor()
        picture = folder / "picture.mp4.part"
        # The video, a smaller audio track and finally the merge grow in turn.
        # The combined directory size drops as completed inputs disappear.
        for index in range(15):
            now += 150
            if index == 10:
                picture.unlink()
            path = picture if index < 10 else folder / ("audio.part" if index < 13 else "merged.temp.mp4")
            with path.open("ab") as output:
                output.write(b"x" * (1024 if index < 10 else 1))
            if entry == "worker" and index == 3:
                Path(payload["progress_path"]).write_text('{"percent": 50}')
            monitor()
            if entry == "worker" and index == 3:
                status = client.get(f"/status/{job.id}").json()
                assert status["progress"] == 8 and status["message"] == "Downloading video from YouTube."
                assert status["progress_detail"] == "50% downloaded"
        path = folder / "final.mp4"
        shutil.copyfile(source, path)
        Path(payload["result_path"]).write_text(json.dumps({"filepath": str(path), "metadata": INFO}))

    def decode(*args, timeout, **kwargs):
        nonlocal now
        assert timeout == 7200
        if entry == "worker":
            status = client.get(f"/status/{job.id}").json()
            assert status["progress"] == 17 and "Download complete" in status["message"]
            kwargs["progress"]("out_time_us=600000")
            assert client.get(f"/status/{job.id}").json()["progress"] > 17
        now += 1800
        return full_decode(*args, timeout=timeout, **kwargs)

    monkeypatch.setattr(youtube, "run_process", child)
    monkeypatch.setattr(asset_service, "validate_media", decode)
    if entry == "worker":
        repo = app.app.state.repository
        job = JobService(repo).submit_creation("clip_extraction", {"url": URL})
        assert Worker(repo).run_once()
        stage = repo.get_job(job.id).stages[0]
        assert stage.state == "completed"
        _, stored = repo.asset_path(stage.artifact_ids[0])
    elif entry == "api":
        result = client.post("/api/v1/assets/youtube", json={"url": URL})
        assert result.status_code == 201, result.text
        _, stored = app.app.state.repository.asset_path(result.json()["id"])
    else:
        stored = Path(youtube.download_video(URL)["video_path"])
    assert stored.read_bytes() == source.read_bytes()
    assert not list(get_settings().directory("tmp").iterdir())


@pytest.mark.parametrize("progress", [False, True])
def test_youtube_watchdog_distinguishes_stalled_media_from_the_hard_cap(environment, monkeypatch, progress):
    from app.media import import_limits, youtube
    from app.providers.retry import automatic

    monkeypatch.setenv("CLIPR_IMPORT_TIMEOUT_SECONDS", "1")
    monkeypatch.setenv("CLIPR_YOUTUBE_DOWNLOAD_IDLE_SECONDS", "5")
    monkeypatch.setenv("CLIPR_YOUTUBE_DOWNLOAD_TIMEOUT_SECONDS", "12")
    get_settings.cache_clear()
    assert ImportLimits.configured().timeout_seconds == 1
    now = time.monotonic()
    clock = SimpleNamespace(monotonic=lambda: now)
    for module in (import_limits, youtube):
        monkeypatch.setattr(module, "time", clock)

    def child(args, *, timeout, monitor, resource):
        nonlocal now
        assert 11 < timeout <= 12
        folder = Path(args[-1]).parent
        monitor()
        for index in range(1, 5):
            now += 3
            for name in ("session.cookies", "transfer.ytdl.tmp", "status.json"):
                (folder / name).write_bytes(b"c" * index)
            if progress or index == 1:
                (folder / "track.mp4.part").write_bytes(b"v" * index)
            monitor()
        pytest.fail("The downloader should have been stopped")

    monkeypatch.setattr(youtube, "run_process", child)
    with pytest.raises(MediaError) as caught, AssetStore().attempt() as attempt:
        download_into(attempt, URL)
    if progress:
        assert caught.value.code == "import_timeout"
    else:
        assert automatic(caught.value) and caught.value.stage == "import"
        assert "no media progress for 5 seconds" in str(caught.value)
    assert not list(environment.directory("tmp").iterdir())


def test_stalled_youtube_subprocess_returns_a_retryable_timeout_and_discards_partial_media(api, monkeypatch):
    from app.media import youtube

    _, client = api
    monkeypatch.setenv("CLIPR_YOUTUBE_DOWNLOAD_IDLE_SECONDS", "1")
    monkeypatch.setenv("CLIPR_PROVIDER_RETRY_ATTEMPTS", "1")
    get_settings.cache_clear()

    def stalled_process(args, **kwargs):
        path = Path(args[-1]).with_suffix(".mp4.part")
        script = "import pathlib, sys, time; pathlib.Path(sys.argv[1]).write_bytes(b'partial'); time.sleep(60)"
        run_process([sys.executable, "-c", script, str(path)], **kwargs)

    monkeypatch.setattr(youtube, "run_process", stalled_process)
    response = client.post("/api/v1/assets/youtube", json={"url": URL})
    assert response.status_code == 408, response.text
    error = response.json()["error"]
    assert error["code"] == "provider_timeout" and error["stage"] == "import" and error["retryable"]
    assert "no media progress" in error["message"]
    for folder in ("tmp", "uploads"):
        assert not list(get_settings().directory(folder).iterdir())


@pytest.mark.parametrize("phase", ["download", "validation"])
@pytest.mark.parametrize("entry,import_seconds,job_seconds,code", [
    ("worker", 1, 30, "import_timeout"), ("api", 1, 30, "import_timeout"),
    ("worker", 30, 1, "job_time_limit"), ("api", 30, 1, "job_time_limit"),
])
def test_youtube_timeout_identifies_the_expired_budget(api, media, monkeypatch, phase, entry, import_seconds, job_seconds, code):
    from app.media import youtube
    from app.storage import asset_service
    from app.storage.job_service import JobService
    from app.worker.runtime import Worker

    app, client = api
    monkeypatch.setenv("CLIPR_IMPORT_TIMEOUT_SECONDS", str(import_seconds if phase == "download" else 30))
    monkeypatch.setenv("CLIPR_YOUTUBE_VALIDATION_TIMEOUT_SECONDS", str(import_seconds))
    monkeypatch.setenv("CLIPR_JOB_TIMEOUT_SECONDS", str(job_seconds))
    get_settings.cache_clear()

    def slow_child(args, **kwargs):
        run_process([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)

    if phase == "download":
        monkeypatch.setattr(youtube, "run_process", slow_child)
    else:
        def download(attempt, url, **kwargs):
            path = Path(attempt.path(".mp4"))
            shutil.copyfile(media / "landscape_audio.mp4", path)
            return path, INFO, URL

        def slow_decode(path, *, timeout, **kwargs):
            slow_child([], timeout=timeout)

        monkeypatch.setattr(youtube, "download_into", download)
        monkeypatch.setattr(asset_service, "validate_media", slow_decode)
    if entry == "api":
        result = client.post("/api/v1/assets/youtube", json={"url": URL})
        assert result.status_code == 408, result.text
        detail = result.json()["error"]
    else:
        repo = app.app.state.repository
        job = JobService(repo).submit_creation("clip_extraction", {"url": URL})
        assert Worker(repo).run_once()
        failed = repo.get_job(job.id)
        assert failed.state == "failed" and not failed.artifact_ids
        detail = failed.errors[0].model_dump()
    if code == "import_timeout":
        assert detail["stage"] == "import" and detail["retryable"]
        if phase == "download":
            assert "YouTube download" in detail["message"] and "1-second" in detail["message"]
        else:
            code = "import_validation_timeout"
            assert "video downloaded" in detail["message"] and "checking" in detail["message"]
    assert detail["code"] == code
    assert not list(get_settings().directory("tmp").iterdir())
    assert not list(get_settings().directory("uploads").iterdir())


@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("oversized", [False, True])
def test_real_ytdlp_download_and_after_move_path(environment, media, merge, oversized):
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    import yt_dlp
    from tools.download_source import perform
    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, *args): pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(media)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        class LocalYouTube(yt_dlp.YoutubeDL):
            def extract_info(self, url, download):
                assert url == URL and download is False
                if merge:
                    formats = [
                        {"format_id": "audio", "url": f"http://127.0.0.1:{server.server_port}/audio.m4a", "ext": "m4a", "vcodec": "none", "acodec": "aac"},
                        {"format_id": "video", "url": f"http://127.0.0.1:{server.server_port}/narrow_silent.mp4", "ext": "mp4", "vcodec": "h264", "acodec": "none", "height": 400},
                    ]
                else:
                    formats = [{"format_id": "local", "url": f"http://127.0.0.1:{server.server_port}/landscape_audio.mp4", "ext": "mp4", "height": 180}]
                info = {**INFO, "extractor": "youtube", "webpage_url": URL, "formats": formats}
                if oversized:
                    # A preselected high-quality track with a known size; any
                    # attempt to transfer this URL fails the local HTTP test.
                    high = {**formats[-1], "format_id": "large", "url": f"http://127.0.0.1:{server.server_port}/absent",
                            "height": 1080, "filesize": ImportLimits().max_bytes + 1}
                    info.update(formats=[*formats, high], requested_formats=[high, *formats[:-1]])
                return info
        with AssetStore().attempt() as attempt:
            result = perform({"url": URL, "output_template": str(attempt.directory / "source.%(ext)s"),
                "ffmpeg": binary("ffmpeg"), "limits": asdict(ImportLimits())}, factory=LocalYouTube)
            if not merge:
                assert Path(result["filepath"]).read_bytes() == (media / "landscape_audio.mp4").read_bytes()
            probe = probe_media(result["filepath"], required=("video", "audio"))
            assert probe.video.height == (400 if merge else 180)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def test_youtube_hls_selection_reserves_audio_and_keeps_the_best_estimated_fit():
    from tools.download_source import source_formats

    sound = {"vcodec": "none", "protocol": "m3u8_native"}
    known_audio = {"vcodec": "none", "protocol": "https", "filesize": 2000}
    video = {"height": 480, "vcodec": "h264", "acodec": "none", "protocol": "m3u8_native", "tbr": 32}
    large = {**video, "height": 1080, "tbr": 64}
    direct = {**large, "protocol": "https", "filesize": 5000}
    info = {"duration": 1, "formats": [sound, known_audio, video, large, direct], "requested_formats": [large, sound]}
    assert source_formats(info, 10_000) == [large, sound]
    assert source_formats(info, 0) == [large, sound]
    assert source_formats(info, 9_999) == [direct, known_audio]
    assert source_formats(info, 9_999, hls_only=True) == [video, sound]
    assert source_formats(info, 1) is None


def test_peak_playlist_bandwidth_does_not_downgrade_an_hd_source():
    from tools.download_source import source_formats

    mib = 1024 ** 2
    hd = {"width": 1920, "height": 1080, "fps": 24, "vcodec": "vp9", "acodec": "none",
          "protocol": "https", "filesize": 805 * mib}
    playlist = {**hd, "protocol": "m3u8_native", "vcodec": "vp09.00.40.08", "filesize": None,
                "filesize_approx": 2089 * mib}
    sound = {"vcodec": "none", "acodec": "aac", "protocol": "m3u8_native"}
    audio = {**sound, "protocol": "https", "filesize": 74 * mib}
    low = {**playlist, "width": 426, "height": 240, "filesize_approx": 180 * mib}
    ultra = {**playlist, "width": 3840, "height": 2160, "filesize_approx": 3000 * mib}
    info = {"duration": 4792, "formats": [audio, sound, low, hd, playlist, ultra]}
    picture, selected_audio = source_formats(info, 1024 * mib)
    assert (picture["height"], picture["protocol"], selected_audio) == (1080, "m3u8_native", sound)
    assert hd["filesize"] <= picture["filesize_approx"] < 950 * mib
    assert source_formats(info, 512 * mib) == [low, sound]
    assert source_formats(info, 3200 * mib) == [ultra, sound]


@pytest.mark.parametrize("width,height", [(1920, 1080), (1080, 1920), (1280, 720)])
def test_full_hd_selects_the_best_allowed_picture_and_sound(width, height):
    from tools.download_source import source_formats

    sound = {"format_id": "audio", "vcodec": "none", "acodec": "aac", "protocol": "m3u8_native"}
    picture = {"format_id": "preferred", "width": width, "height": height, "vcodec": "h264",
               "acodec": "none", "protocol": "m3u8_native"}
    lower = {**picture, "format_id": "low", "width": 640, "height": 360}
    excluded = [{**picture, "width": w, "height": h} for w, h in
                [(3840, 2160), (2160, 3840), (2560, 1080), (1440, 1440), (None, 1080)]]
    info = {**INFO, "formats": [sound, lower, picture, *excluded], "requested_formats": [excluded[0], sound]}
    assert source_formats(info, 0, full_hd_only=True) == [picture, sound]
    assert source_formats(info, 0, hls_only=True, full_hd_only=True) == [picture, sound]


def test_only_4k_source_never_starts_a_transfer(environment):
    import yt_dlp
    from tools.download_source import perform

    class Only4K(yt_dlp.YoutubeDL):
        def extract_info(self, url, download):
            assert download is False
            picture = {"format_id": "4k", "width": 3840, "height": 2160, "vcodec": "vp9", "acodec": "aac"}
            return {**INFO, "formats": [picture], "requested_formats": [picture]}

        def process_ie_result(self, info, download):
            pytest.fail("A 4K-only source reached media transfer")

    with AssetStore().attempt() as attempt:
        payload = {"url": URL, "output_template": str(attempt.directory / "source.%(ext)s"), "ffmpeg": binary("ffmpeg"),
                   "limits": asdict(ImportLimits(full_hd_only=True, max_duration_seconds=9000))}
        with pytest.raises(StoreError) as error:
            perform(payload, factory=Only4K)
        assert error.value.code == "youtube_format_unavailable"


@pytest.mark.parametrize("size,duration,error", [
    ("1920x1080", 9000, None), ("1080x1920", 9000, None),
    ("1920x1080", 9001, "import_too_long"), ("3840x2160", 1, "import_resolution_limit"),
])
def test_local_clip_source_boundaries(api, tmp_path, monkeypatch, size, duration, error):
    monkeypatch.setenv("CLIPR_IMPORT_MAX_DURATION_SECONDS", "9000")
    monkeypatch.setenv("CLIPR_CLIP_SOURCE_FULL_HD_ONLY", "true")
    get_settings.cache_clear()
    limits = ImportLimits.configured(youtube=True)
    if error == "import_too_long":
        with pytest.raises(StoreError) as preflight:
            validate_youtube_metadata({**INFO, "duration": duration}, URL, limits)
        assert preflight.value.code == error
    else:
        validate_youtube_metadata({**INFO, "duration": duration}, URL, limits)
    source = tmp_path / "boundary.mkv"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", f"color=s={size}:r=1/{duration}",
                 "-frames:v", "1", "-c:v", "libx264", "-threads", "1", str(source)])
    _, client = api
    reply = client.post("/api/v1/assets/clip-source", content=source.read_bytes(),
                        headers={"Content-Type": "application/octet-stream"})
    if error:
        assert reply.status_code == 413 and reply.json()["error"]["code"] == error
    else:
        assert reply.status_code == 201, reply.text
        assert reply.json()["metadata"]["duration_us"] == duration * 1_000_000


def test_enhanced_bitrate_playlist_does_not_borrow_the_regular_tracks_size():
    from tools.download_source import source_formats

    direct = {"format_id": "248", "width": 1920, "height": 1080, "fps": 25, "vcodec": "vp9",
              "acodec": "none", "protocol": "https", "filesize": 702057527}
    regular = {**direct, "format_id": "614", "vcodec": "vp09.00.40.08", "protocol": "m3u8_native",
               "tbr": 2414.797, "filesize": None}
    premium = {**regular, "format_id": "616", "format_note": "Premium", "tbr": 4040.427}
    audio = {"format_id": "234", "vcodec": "none", "acodec": "aac", "protocol": "m3u8_native"}
    info = {"formats": [audio, regular, direct, premium], "duration": 4909}
    assert [f["format_id"] for f in source_formats(info, 1024 ** 3)] == ["614", "234"]
    assert source_formats(info, 3 * 1024 ** 3)[0]["format_id"] == "616"


@pytest.mark.parametrize("style", [None, "funny"], ids=["legacy", "style"])
def test_failed_import_accepts_original_with_saved_clip_settings(api, media, monkeypatch, style):
    from app.domain.base import new_id
    from app.media import youtube
    from app.providers.retry import ProviderError
    from app.worker.runtime import Worker
    from app.worker.versions import STYLE_SELECTOR_VERSION
    from test_dialogue_ranking import saved_job

    app, client = api
    repo = app.app.state.repository
    reason = "provider_verification_required"
    def blocked(*args, **kwargs):
        raise ProviderError(reason, "YouTube declined this request.", stage="import")
    monkeypatch.setattr(youtube, "download_with_retry", blocked)
    worker = Worker(repo)
    failed = saved_job(client, audience="Comedy", include_captions=False, max_clips=2)
    upload = f"/api/v1/jobs/{failed['id']}/source-upload"
    path = f"/api/v1/projects/{failed['project_id']}/creations"
    body = (media / "landscape_audio.mp4").read_bytes()
    raw = {"Content-Type": "application/octet-stream"}
    assert client.post(upload, content=body, headers=raw).status_code == 409
    assert worker.run_once() and repo.get_job(failed["id"]).state == "failed"
    monkeypatch.setenv("CLIPR_IMPORT_MAX_BYTES", str(len(body) - 1))
    monkeypatch.setenv("CLIPR_YOUTUBE_MAX_BYTES", str(len(body)))
    get_settings.cache_clear()
    assert client.post("/api/v1/assets/upload", content=body, headers=raw).status_code == 413
    assert client.post(upload, content=body + b"x", headers=raw).status_code == 413
    assert client.post(upload, content=png(), headers=raw).status_code == 422
    result = client.post(upload, files={"file": ("original.mp4", body, "video/mp4")})
    assert result.status_code == 201, result.text
    asset = result.json()
    assert asset["provenance"]["source_identity"] == URL and asset["provenance"]["origin"] == "upload"
    assert repo.saved_youtube_source_ids(URL) == []
    request = {"expected_revision": failed["revision"], "idempotency_key": "replacement", "source_job_id": failed["id"],
               "replacement_asset_id": asset["id"]}
    draft_url = f"/api/v1/projects/{failed['project_id']}/draft"
    if style:
        monkeypatch.setenv("CLIPR_STYLE_CLIPS", "true")
        get_settings.cache_clear()
        workspace = client.get(draft_url).json()
        saved = client.put(draft_url, json={"expected_revision": failed["revision"], "save_id": new_id(),
            "name": workspace["project"]["name"], "draft": {**workspace["draft"], "clip_style": style}})
        assert saved.status_code == 200
        request["expected_revision"] = saved.json()["draft_revision"]
    assert client.post(path, json={**request, "source_job_id": None}).status_code == 409
    other = client.post("/api/v1/assets/upload", content=png(), headers=raw).json()
    assert client.post(path, json={**request, "replacement_asset_id": other["id"]}).status_code == 409
    standalone = client.post("/api/v1/assets/clip-source", content=body, headers=raw)
    assert standalone.status_code == 201
    assert client.post(path, json={**request, "replacement_asset_id": standalone.json()["id"]}).status_code == 409
    accepted = client.post(path, json=request)
    assert accepted.status_code == 202, accepted.text
    job = accepted.json()
    assert client.post(path, json=request).json()["id"] == job["id"]
    plan = worker.queue.plan_for(job["id"])
    assert plan.parameters["url"] == URL and plan.parameters["source_asset_id"] == asset["id"]
    assert (plan.parameters["audience"], plan.parameters["include_captions"], plan.parameters["max_clips"]) == ("Comedy", False, 2)
    assert plan.stages == ["import", "transcription", "selection", "render"]
    if style:
        assert plan.versions["clip_selector"] == STYLE_SELECTOR_VERSION
        assert plan.parameters["clip_style"] == plan.parameters["effective_clip_style"] == style
    else:
        assert "clip_style" not in plan.parameters
    assert worker.run_once() and repo.get_job(job["id"]).stages[0].artifact_ids == [asset["id"]]
    assert repo.saved_youtube_source_ids(URL) == [asset["id"]]
    def by_url(url):
        return client.post("/api/v1/assets/youtube", json={"url": url}).json()
    assert by_url(URL)["error"]["code"] == reason
    monkeypatch.setenv("CLIPR_REUSE_SAVED_YOUTUBE_SOURCES", "true")
    get_settings.cache_clear()
    assert by_url(URL + "&t=10")["id"] == asset["id"]
    assert by_url("https://youtu.be/Different_1")["error"]["code"] == reason
    reason = "provider_source_unavailable"
    assert by_url(URL)["error"]["code"] == reason
    reason = "provider_verification_required"
    draft = client.get(draft_url).json()["draft"]
    assert client.put(draft_url, json={"expected_revision": job["revision"], "save_id": new_id(), "name": "Edited source",
                                      "draft": {**draft, "url": "https://www.youtube.com/watch?v=Different_1"}}).status_code == 200
    assert client.post(path, json={**request, "expected_revision": job["revision"] + 1, "idempotency_key": "edited"}).status_code == 409
    _, stored = repo.asset_path(asset["id"])
    stored.write_bytes(b"x" * len(body))
    assert by_url(URL)["error"]["code"] == reason


def test_device_clip_source_uses_video_import_budgets_and_keeps_file_provenance(api, media, monkeypatch):
    from app.storage.resource_service import current_execution
    app, client = api
    body = (media / "landscape_audio.mp4").read_bytes()
    monkeypatch.setenv("CLIPR_IMPORT_MAX_BYTES", str(len(body) - 1))
    monkeypatch.setenv("CLIPR_YOUTUBE_MAX_BYTES", str(len(body)))
    monkeypatch.setenv("CLIPR_YOUTUBE_DOWNLOAD_TIMEOUT_SECONDS", "45")
    monkeypatch.setenv("CLIPR_YOUTUBE_VALIDATION_TIMEOUT_SECONDS", "75")
    get_settings.cache_clear()
    raw = {"Content-Type": "application/octet-stream"}
    path = "/api/v1/assets/clip-source"
    assert client.post("/api/v1/assets/upload", headers=raw, content=body).status_code == 413
    assert client.post(path, headers=raw, content=body + b"x").status_code == 413
    assert client.post(path, headers=raw, content=png()).json()["error"]["code"] == "no_video"
    prepare = AssetService.prepare_import
    def check_budget(self, *args, **kwargs):
        assert current_execution().record.timeout_seconds == 120
        assert kwargs["limits"].timeout_seconds == 75
        return prepare(self, *args, **kwargs)
    monkeypatch.setattr(AssetService, "prepare_import", check_budget)
    result = client.post(path, files={"file": ("original.mp4", body, "video/mp4")})
    assert result.status_code == 201, result.text
    asset = result.json()
    assert asset["provenance"] == {"origin": "upload", "original_name": "original.mp4", "provider": None,
                                   "source_identity": None, "license": None, "parent_asset_ids": []}
    assert asset["sha256"] == hashlib.sha256(body).hexdigest()
    assert client.get(f"/api/v1/assets/{asset['id']}/content").content == body
    assert list(app.settings.directory("tmp").iterdir()) == []


@pytest.mark.parametrize("case", ["match", "no_match", "wrong_hash", "truncated", "redirect", "wrong_duration", "no_audio", "private"])
def test_url_import_uses_only_the_verified_commons_original(api, media, monkeypatch, case):
    import requests
    from app.media import commons, youtube
    from app.providers.retry import ProviderError

    app, client = api
    monkeypatch.setenv("CLIPR_YOUTUBE_COMMONS_FALLBACK", "true")
    get_settings.cache_clear()
    blocked = "provider_source_unavailable" if case == "private" else "provider_verification_required"
    def decline(*args, **kwargs):
        raise ProviderError(blocked, "YouTube declined this request.", stage="import")
    monkeypatch.setattr(youtube, "download_with_retry", decline)
    original = (media / ("narrow_silent.mp4" if case == "no_audio" else "landscape_audio.mp4")).read_bytes()
    media_url = "https://upload.wikimedia.org/wikipedia/commons/7/74/Foo.mp4"
    source = commons.CommonsSource(page_id=17, title="File:Foo.mp4", media_url=media_url, size_bytes=len(original),
        duration_us=10_000_000 if case == "wrong_duration" else 1_200_000,
        sha1="0" * 40 if case == "wrong_hash" else hashlib.sha1(original).hexdigest(),
        license="Public domain — https://commons.wikimedia.org/wiki/Special:Redirect/page/17")
    lookups, downloads = [], []
    def lookup(url, session, limits, started):
        lookups.append(url)
        return None if case == "no_match" else source
    def get_file(self, url, *, stream, allow_redirects, timeout):
        assert stream and not allow_redirects and not self.trust_env
        downloads.append(url)
        response = requests.Response()
        response.status_code = 302 if case == "redirect" else 200
        response.raw = io.BytesIO(original[:-1] if case == "truncated" else original)
        return response
    monkeypatch.setattr(commons, "find_commons_source", lookup)
    monkeypatch.setattr(requests.Session, "get", get_file)
    result = client.post("/api/v1/assets/youtube", json={"url": "https://youtu.be/AbCdEfGhI_1"})
    assert lookups == ([] if case == "private" else [URL])
    assert downloads == ([] if case in {"private", "no_match"} else [media_url])
    if case == "match":
        assert result.status_code == 201, result.text
        asset = result.json()
        assert asset["provenance"] == {"origin": "provider", "provider": "wikimedia_commons", "source_identity": URL,
                                      "license": source.license, "original_name": "Foo.mp4", "parent_asset_ids": []}
        assert asset["metadata"]["has_audio"] and asset["sha256"] == hashlib.sha256(original).hexdigest()
        assert client.get(f"/api/v1/assets/{asset['id']}/content").content == original
    else:
        expected = {"private": blocked, "no_match": blocked, "truncated": "commons_source_changed",
                    "wrong_hash": "commons_source_changed", "redirect": "commons_source_response",
                    "wrong_duration": "commons_duration_mismatch", "no_audio": "commons_audio_missing"}
        assert result.json()["error"]["code"] == expected[case]
        assert list(app.settings.directory("uploads").iterdir()) == []
    assert list(app.settings.directory("tmp").iterdir()) == []


def test_youtube_byte_limit_inherits_explicit_import_caps():
    from app.core.settings import load_settings

    defaults = load_settings({"CLIPR_ENV_FILE": ""})
    assert defaults.youtube_max_bytes == 1024 ** 3 and defaults.import_max_bytes == 512 * 1024 ** 2
    explicit = {"CLIPR_ENV_FILE": "", "CLIPR_IMPORT_MAX_BYTES": "123456"}
    assert load_settings(explicit).youtube_max_bytes == 123456
    separate = load_settings({**explicit, "CLIPR_YOUTUBE_MAX_BYTES": "987654"})
    assert (separate.import_max_bytes, separate.youtube_max_bytes) == (123456, 987654)


def test_hd60_source_prefers_affordable_vp9_and_preserves_av1_quality_fallbacks():
    from tools.download_source import source_formats

    # Published track sizes for QKWJ1DOGBeo. The 1080p60 VP9 picture fits
    # with 249 audio, while the higher bitrate audio and the AVC picture do not.
    video = {"width": 1920, "height": 1080, "fps": 60, "acodec": "none", "protocol": "https"}
    vp9 = {**video, "vcodec": "vp9", "filesize": 1051575277}
    avc = {**video, "vcodec": "avc1.64002A", "filesize": 1310055835}
    av1 = {**video, "vcodec": "av01.0.09M.08", "filesize": 663878077}
    audio = {"vcodec": "none", "acodec": "opus", "protocol": "https", "filesize": 49157640}
    small_audio = {**audio, "filesize": 21427751}
    info = {"duration": 3582, "formats": [small_audio, audio, avc, vp9, av1]}
    assert source_formats(info, 1024 ** 3) == [vp9, small_audio]
    assert source_formats(info, 1000 * 1024 ** 2) == [av1, audio]
    for lower_quality in ({"height": 720, "width": 1280}, {"fps": 30}):
        info["formats"] = [audio, {**vp9, **lower_quality, "filesize": 420000000}, av1]
        assert source_formats(info, 1024 ** 3) == [av1, audio]


def test_supervisor_resource_monitor_terminates_child(environment):
    beat = environment.directory("uploads") / "heartbeat"
    child = f"import time; from pathlib import Path; p=Path({str(beat)!r});\nwhile True:\n p.write_text(str(time.time())); time.sleep(.02)"
    def monitor():
        if beat.exists():
            raise StoreError("import_disk_full", "Synthetic disk limit", 507)
    with pytest.raises(StoreError):
        run_process([sys.executable, "-c", child], timeout=5, monitor=monitor)
    before = beat.read_bytes()
    time.sleep(.1)
    assert beat.read_bytes() == before


@pytest.mark.parametrize("fault", ["none", "once_503", "short_read", "always_503", "missing", "rate_limited"])
def test_youtube_import_uses_complete_hls_tracks_when_direct_download_is_forbidden(environment, media, tmp_path, monkeypatch, fault):
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    from app.media import youtube
    from app.media.probe import validate_media
    from app.providers.retry import ProviderError

    monkeypatch.setenv("CLIPR_CLIP_SOURCE_FULL_HD_ONLY", "true")
    get_settings.cache_clear()
    for track, source in (("video", "narrow_silent.mp4"), ("audio", "audio.m4a")):
        run_process([binary("ffmpeg"), "-v", "error", "-i", str(media / source), "-map", "0:0", "-c", "copy",
                     "-f", "hls", "-hls_time", "0.35", "-hls_playlist_type", "vod", str(tmp_path / f"{track}.m3u8")])
    target = "/audio1.ts"
    paths = []

    class MediaServer(SimpleHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            if self.path == "/direct.mp4":
                self.send_error(403)
            elif self.path == target and fault == "rate_limited":
                self.send_response(429)
                self.send_header("Retry-After", "30")
                self.end_headers()
            elif self.path == target and fault == "missing":
                self.send_error(404)
            elif self.path == target and (fault == "always_503" or (fault == "once_503" and paths.count(target) == 1)):
                self.send_error(503)
            elif self.path == target and fault == "short_read" and paths.count(target) == 1:
                data = (tmp_path / "audio1.ts").read_bytes()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data[:len(data) // 2])
                self.close_connection = True
            else:
                super().do_GET()

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(MediaServer, directory=str(tmp_path))) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"

        info = {**INFO, "extractor": "youtube", "webpage_url": URL, "formats": [
            {"format_id": "4k", "url": base + "/forbidden-4k.m3u8", "ext": "mp4", "width": 3840,
             "height": 2160, "protocol": "m3u8_native", "vcodec": "vp9", "acodec": "none"},
            {"format_id": "direct", "url": base + "/direct.mp4", "ext": "mp4", "width": 1920, "height": 1080,
             "vcodec": "h264", "acodec": "aac"},
            {"format_id": "picture", "url": base + "/video.m3u8", "protocol": "m3u8_native",
             "ext": "mp4", "width": 180, "height": 400, "vcodec": "h264", "acodec": "none"},
            {"format_id": "sound", "url": base + "/audio.m3u8", "protocol": "m3u8_native",
             "ext": "m4a", "acodec": "aac", "vcodec": "none"}]}

        # Substitute only YouTube's metadata endpoint inside the real supervised child.
        local_extractor = """
import json, runpy, sys, time
time.sleep = lambda seconds: None
from yt_dlp import YoutubeDL
info = json.loads(sys.argv.pop())
YoutubeDL.extract_info = lambda self, url, download: info
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        def run_local_child(args, **kwargs):
            return run_process([*args[:2], "-c", local_extractor, *args[2:], json.dumps(info)], **kwargs)

        monkeypatch.setattr(youtube, "run_process", run_local_child)

        try:
            with AssetStore().attempt() as attempt:
                if fault in {"missing", "always_503", "rate_limited"}:
                    with pytest.raises(ProviderError) as caught:
                        download_into(attempt, URL)
                    code, status, count = {"missing": ("provider_source_unavailable", 404, 1),
                                           "always_503": ("provider_unavailable", 503, 11),
                                           "rate_limited": ("provider_rate_limited", 429, 1)}[fault]
                    assert (caught.value.code, caught.value.status_code, paths.count(target)) == (code, status, count)
                    assert caught.value.retryable == (status != 404)
                    assert caught.value.retry_after_us == (30_000_000 if status == 429 else None)
                    assert "/audio2.ts" not in paths
                else:
                    output, _, _ = download_into(attempt, URL)
                    assert validate_media(output, required=("video", "audio")).video.height == 400
                    def audio_hash(source):
                        return run_process([binary("ffmpeg"), "-v", "error", "-i", str(source), "-map", "0:a:0",
                                            "-c:a", "pcm_s16le", "-f", "hash", "-"]).stdout.strip()
                    assert audio_hash(output) == audio_hash(tmp_path / "audio.m3u8")
                    assert paths.count(target) == (1 if fault == "none" else 2)
                assert paths.count("/audio0.ts") == paths.count("/video0.ts") == 1
                assert paths.count("/direct.mp4") == 1
                assert "/forbidden-4k.m3u8" not in paths
        finally:
            server.shutdown()
            thread.join(5)


@pytest.mark.parametrize("kind", ["live", "bytes", "cookies"])
def test_worker_preflight_runtime_limit_and_cookie_preservation(environment, monkeypatch, kind):
    import yt_dlp
    from tools.download_source import perform
    cookie_source = environment.directory("uploads") / "user.cookies"
    cookie_source.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    before = cookie_source.read_bytes()
    class FixtureYouTube(yt_dlp.YoutubeDL):
        def extract_info(self, url, download):
            return {**INFO, **({"is_live": True} if kind == "live" else {})}
        def process_ie_result(self, info, download):
            assert kind != "live", "Live source reached downloading"
            if kind == "bytes":
                self.params["progress_hooks"][0]({"filename": "fixture", "downloaded_bytes": 101})
            from io import StringIO
            assert isinstance(self.params["cookiefile"], StringIO)
            assert not (Path(self.params["outtmpl"]["default"]).parent / "session.cookies").exists()
            path = Path(self.params["outtmpl"]["default"].replace("%(ext)s", "mp4"))
            path.write_bytes(b"test")
            self.run_all_pps("after_move", {**info, "filepath": str(path)})
            return info
    with AssetStore().attempt() as attempt:
        payload = {"url": URL, "output_template": str(attempt.directory / "source.%(ext)s"), "ffmpeg": binary("ffmpeg"),
                   "cookie_file": str(cookie_source), "limits": asdict(replace(ImportLimits(), max_bytes=100))}
        if kind in {"live", "bytes"}:
            with pytest.raises(StoreError) as caught:
                perform(payload, factory=FixtureYouTube)
            assert caught.value.code == {"live": "unsupported_live_video", "bytes": "import_too_large"}[kind]
        else:
            assert Path(perform(payload, factory=FixtureYouTube)["filepath"]).is_file()
    assert cookie_source.read_bytes() == before


def test_youtube_access_error_names_the_source_without_exposing_the_stream_url(tmp_path, monkeypatch):
    from urllib.error import HTTPError

    from tools import download_source

    request_path = tmp_path / "request.json"
    result_path = tmp_path / "result.json"
    request_path.write_text(json.dumps({"result_path": str(result_path)}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["download_source.py", str(request_path)])

    def rejected(payload):
        raise HTTPError("https://example.test/media?sig=private", 403, "Forbidden", None, None)

    monkeypatch.setattr(download_source, "perform", rejected)
    assert download_source.main() == 1
    raw = result_path.read_text(encoding="utf-8")
    detail = json.loads(raw)["error"]
    assert detail["status"] == 403 and detail["stage"] == "import"
    assert detail["retryable"] is False
    assert detail["message"] == "YouTube denied the import request. Clipr could not download the source video."
    assert "sig=private" not in raw


@pytest.mark.parametrize(("cause", "code", "retryable"), [
    (PermissionError, "provider_network_blocked", False),
    (ConnectionResetError, "provider_connection", True),
])
def test_youtube_network_policy_failure_is_distinct_from_a_connection_reset(cause, code, retryable):
    from yt_dlp.networking.exceptions import TransportError
    from yt_dlp.utils import DownloadError, ExtractorError
    from tools.download_source import youtube_failure

    transport = TransportError(cause=cause("https://example.test/media?sig=private"))
    extraction = ExtractorError("Unable to download API page", cause=transport)
    wrapped = DownloadError("YouTube extraction failed", exc_info=(ExtractorError, extraction, None))

    failure = youtube_failure(wrapped)
    assert (failure.code, failure.stage, failure.status_code, failure.retryable) == (code, "import", None, retryable)
    assert "sig=private" not in failure.public()["message"]


@pytest.mark.parametrize("kind,expected_code", [
    ("format", "provider_format_unavailable"), ("unavailable", "provider_source_unavailable"),
    ("verification", "provider_verification_required"),
    ("merge", "provider_media_merge_failed"), ("unknown", "provider_request_failed"),
])
def test_worker_records_youtube_failure_without_inventing_http_status(api, monkeypatch, kind, expected_code):
    from yt_dlp.utils import DownloadError, ExtractorError, PostProcessingError
    from app.media import youtube
    from app.storage.job_service import JobService
    from app.worker.runtime import Worker
    from tools import download_source

    def rejected(payload):
        if kind == "format":
            raise ExtractorError("Requested format is not available. sig=private", expected=True)
        if kind == "unavailable":
            raise ExtractorError("Private video. sig=private", expected=True)
        if kind == "verification":
            raise DownloadError("YouTube refused the request") from ExtractorError(
                "Sign in to confirm you’re not a bot. sig=private", expected=True)
        if kind == "merge":
            raise DownloadError("Postprocessing: sig=private") from PostProcessingError("sig=private")
        raise DownloadError("sig=private")

    def child(args, **kwargs):
        monkeypatch.setattr(sys, "argv", args[2:])
        assert download_source.main() == 1
        payload = json.loads(Path(args[-1]).read_text())
        raw = Path(payload["result_path"]).read_text()
        assert json.loads(raw)["error"]["status"] is None and "sig=private" not in raw
        raise MediaError("process_failed", "Downloader exited")

    monkeypatch.setattr(download_source, "perform", rejected)
    monkeypatch.setattr(youtube, "run_process", child)
    app, _ = api
    repo = app.app.state.repository
    worker = Worker(repo)
    job = JobService(repo).submit_creation("clip_extraction", {"url": URL})
    assert worker.run_once()
    failed = repo.get_job(job.id)
    assert failed.state == "failed" and not failed.artifact_ids
    assert failed.errors[0].code == expected_code and failed.errors[0].stage == "import"
    assert "YouTube" in failed.errors[0].message
    call, = worker.queue.usage(job.id).calls
    assert (call.outcome, call.error_code) == ("unknown", "provider_outcome_unknown")


def test_youtube_standalone_retry_starts_with_clean_download_space(environment, monkeypatch):
    from app.media import youtube
    from app.providers.retry import ProviderError

    transfers = []
    def download(attempt, url, **kwargs):
        if transfers:
            assert not transfers[0].exists()
        transfers.append(attempt.directory)
        if len(transfers) == 1:
            Path(attempt.path(".part")).write_bytes(b"unfinished stream")
            raise ProviderError("provider_unavailable", "Retry the transfer.", status=503, retryable=True)
        path = Path(attempt.path(".mp4"))
        path.write_bytes(b"finished stream")
        return path, INFO, URL

    monkeypatch.setattr(youtube, "download_into", download)
    with AssetStore().attempt() as attempt:
        path, _, _ = youtube.download_with_retry(attempt, URL, limits=ImportLimits(), started=time.monotonic())
        assert attempt.owned(path).read_bytes() == b"finished stream"
        assert len(set(transfers)) == 2 and all(not directory.exists() for directory in transfers)


def test_cancelled_parser_waits_for_its_writer_before_cleanup(environment, monkeypatch):
    from app.api.uploads import MultipartSink
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = MultipartSink.on_part_data
    def slow(self, *args):
        entered.set()
        assert release.wait(5)
        original(self, *args)
        finished.set()
    monkeypatch.setattr(MultipartSink, "on_part_data", slow)
    async def upload():
        async with receive_upload(raw_request([{"type": "http.request", "body": b"data", "more_body": False}]), AssetStore()):
            pytest.fail("Cancelled import published")
    async def scenario():
        task = asyncio.create_task(upload())
        assert await asyncio.to_thread(entered.wait, 2)
        task.cancel()
        await asyncio.sleep(.02)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(scenario())
    assert finished.is_set()
    assert not list(environment.directory("tmp").iterdir())


def test_uncapped_source_imports_long_recording_from_link_and_file(api, tmp_path, monkeypatch):
    from app.media import youtube
    from app.storage.job_service import JobService
    from app.worker.runtime import Worker

    app, client = api
    source = tmp_path / "long-recording.mkv"
    # Three real frames with a one-hour display duration each.
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=1/3600",
                 "-frames:v", "3", "-c:v", "libx264", "-threads", "1", str(source)])
    duration = probe_media(source).duration_us
    assert duration > 7_200_000_000
    raw = {"Content-Type": "application/octet-stream"}
    endpoint = "/api/v1/assets/clip-source"
    assert client.post(endpoint, content=source.read_bytes(), headers=raw).json()["error"]["code"] == "import_too_long"

    for key in ("IMPORT_MAX_DURATION_SECONDS", "IMPORT_MAX_BYTES", "YOUTUBE_MAX_BYTES", "JOB_MAX_BYTES", "LOCAL_MAX_STORAGE_BYTES"):
        monkeypatch.setenv("CLIPR_" + key, "0")
    get_settings.cache_clear()

    def download(attempt, url, *, limits, started):
        info = {**INFO, "duration": duration / 1_000_000, "filesize_approx": 3 * 1024**3}
        validate_youtube_metadata(info, url, limits)
        path = Path(attempt.path(".mkv"))
        shutil.copyfile(source, path)
        return path, info, url

    monkeypatch.setattr(youtube, "download_into", download)
    repo = app.app.state.repository
    job = JobService(repo).submit_creation("clip_extraction", {"url": URL})
    assert Worker(repo).run_once()
    imported = repo.get_job(job.id).stages[0]
    assert imported.state == "completed"
    asset, _ = repo.asset_path(imported.artifact_ids[0])
    assert asset.provenance.provider == "youtube" and asset.metadata.duration_us == duration
    uploaded = client.post(endpoint, files={"file": (source.name, source.read_bytes(), "video/x-matroska")})
    assert uploaded.status_code == 201, uploaded.text
    assert uploaded.json()["metadata"]["duration_us"] == duration
    limits = ImportLimits.configured(youtube=True)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=limits.disk_reserve_bytes - 1))
    with pytest.raises(StoreError) as full:
        limits.check_disk(tmp_path)
    assert full.value.code == "import_disk_full"


def test_long_youtube_project_renders_a_captioned_clip_after_two_hours(api, tmp_path, monkeypatch):
    from app.media.probe import validate_media
    from app.providers.speech import ProviderResponse
    from app.worker.runtime import Worker
    from test_dialogue_ranking import saved_job
    from test_speech import FakeProvider
    from test_worker import finish

    app, client = api
    for key in ("IMPORT_MAX_BYTES", "YOUTUBE_MAX_BYTES", "JOB_MAX_BYTES", "LOCAL_MAX_STORAGE_BYTES"):
        monkeypatch.setenv("CLIPR_" + key, "0")
    monkeypatch.setenv("CLIPR_IMPORT_MAX_DURATION_SECONDS", "9000")
    monkeypatch.setenv("CLIPR_CLIP_SOURCE_FULL_HD_ONLY", "true")
    monkeypatch.setenv("CLIPR_SINGLE_PASS_CLIPS", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(app, "settings", get_settings())
    source = tmp_path / "long-video.mkv"
    duration = 7_709
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=c=navy:s=160x90:r=1",
                 "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono", "-t", str(duration), "-c:v", "libx264",
                 "-threads", "1", "-g", "4", "-c:a", "flac", str(source)], timeout=120)

    def download(attempt, url, *, limits, started):
        assert url == URL
        info = {**INFO, "duration": duration}
        validate_youtube_metadata(info, url, limits)
        path = Path(attempt.path(".mkv"))
        shutil.copyfile(source, path)
        return path, info, url

    monkeypatch.setattr("app.media.youtube.download_into", download)
    late_start, late_end = 7_520, 7_527
    line = "That last decision changed the result."
    speech = FakeProvider()

    def transcribe(audio):
        start = late_start - audio.source_start_us / 1_000_000
        end = late_end - audio.source_start_us / 1_000_000
        segments = [{"start": start, "end": end, "text": line}] if 0 <= start < end <= audio.duration_us / 1_000_000 else []
        return ProviderResponse(json.dumps({"language": "en", "text": line if segments else "", "segments": segments}).encode())

    monkeypatch.setattr(speech, "transcribe", transcribe)
    monkeypatch.setattr("app.storage.speech_service.GroqTranscriptionProvider", lambda: speech)

    def choose(contents, **kwargs):
        passage, = json.loads(contents.split("\nPassages:\n", 1)[1])
        row, = passage["lines"]
        assert row[2] == line
        return SimpleNamespace(text=json.dumps([{"start_line": row[0], "end_line": row[0], "title": "The last decision",
            "why_viral": "The speaker explains the result.", "content_type": "fact", "viral_score": 8}]))

    monkeypatch.setattr("analyzer.generate_text", choose)
    created = saved_job(client, min_duration_seconds=4, max_duration_seconds=12, max_clips=1,
                        include_gameplay=False, include_captions=True)
    repository = app.app.state.repository
    job = finish(Worker(repository), created["id"])
    assert job.state == "completed", job.errors
    status = client.get(f"/status/{job.id}").json()
    original = repository.get_asset(status["source_asset_id"])
    assert original.provenance.provider == "youtube" and original.metadata.duration_us == duration * 1_000_000
    clip, = status["clips"]
    asset = repository.get_asset(clip["asset_id"])
    response = client.get(clip["download_url"])
    assert response.status_code == 200 and hashlib.sha256(response.content).hexdigest() == asset.sha256
    output = tmp_path / "late-clip.mp4"
    output.write_bytes(response.content)
    assert abs(validate_media(output, required=("video", "audio")).duration - (late_end - late_start)) < .1
    recipe = client.get(f"/api/v1/jobs/{job.id}/outputs/{asset.id}/playback?revision={job.revision}").json()
    assert recipe["sequence"]["audio"][0]["source"] == {"start_us": late_start * 1_000_000, "end_us": late_end * 1_000_000}
    assert [group["text"] for group in recipe["captions"]["groups"]] == [line]
