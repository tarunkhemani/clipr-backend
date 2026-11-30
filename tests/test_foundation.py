import asyncio
from dataclasses import replace
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from app.core.capabilities import inspect_capabilities
from app.core.settings import BACKEND_ROOT, initialize_storage, load_settings, media_binary


def local_settings(tmp_path, **overrides):
    return load_settings({"CLIPR_ENV_FILE": "", "CLIPR_DATA_DIR": str(tmp_path / "data"), **overrides})


def test_paths_and_env_are_independent_of_working_directory(tmp_path, monkeypatch):
    env_file = tmp_path / "test.env"
    env_file.write_text("CLIPR_DATA_DIR=relative-data\nGEMINI_API_KEY=file-test-secret\n", encoding="utf-8")
    before = dict(os.environ)
    first = load_settings({"CLIPR_ENV_FILE": str(env_file), "GEMINI_API_KEY": "environment-test-secret"})
    monkeypatch.chdir(tmp_path)
    second = load_settings({"CLIPR_ENV_FILE": str(env_file), "GEMINI_API_KEY": "environment-test-secret"})
    assert first == second
    assert first.data_dir == BACKEND_ROOT / "relative-data"
    assert first.gemini_api_key == "environment-test-secret"
    assert "test-secret" not in repr(first)
    assert dict(os.environ) == before
    assert not first.data_dir.exists()


@pytest.mark.parametrize("cwd", [BACKEND_ROOT, BACKEND_ROOT.parent])
def test_import_is_offline_and_has_no_startup_side_effects(tmp_path, cwd):
    # A fresh interpreter catches transitive import effects and cwd differences.
    code = """
import os, sys, threading, subprocess, socket
from unittest.mock import patch
from google import genai
import groq
from pathlib import Path

def forbidden(*args, **kwargs):
    raise AssertionError('Import attempted a client, process, thread, network call or mkdir')

with patch.object(genai, 'Client', forbidden), patch.object(groq, 'Groq', forbidden), patch.object(threading.Thread, 'start', forbidden), patch.object(subprocess.Popen, '__init__', forbidden), patch.object(socket.socket, 'connect', forbidden), patch.object(os, 'mkdir', forbidden):
    import main
    assert main.DOWNLOADS_DIR == str(Path(os.environ['CLIPR_DATA_DIR']) / 'downloads')
    assert not Path(os.environ['CLIPR_DATA_DIR']).exists()
    assert not hasattr(main, 'cleanup_thread')
print('import-safe')
"""
    env = dict(os.environ, PYTHONPATH=str(BACKEND_ROOT), CLIPR_ENV_FILE="", CLIPR_DATA_DIR=str(tmp_path / "never-created"), CLIPR_FONT_PATH=str(tmp_path / "missing.ttf"))
    for key in ("GEMINI_API_KEY", "GROQ_API_KEY", "PEXELS_API_KEY", "PIXABAY_API_KEY"):
        env[key] = ""
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=cwd, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "import-safe"


def test_missing_capabilities_are_specific_and_redacted(tmp_path):
    settings = local_settings(tmp_path, CLIPR_FFMPEG=str(tmp_path / "missing-ffmpeg"), CLIPR_FFPROBE=str(tmp_path / "missing-ffprobe"), CLIPR_FONT_PATH=str(tmp_path / "missing.ttf"), GEMINI_API_KEY="test-secret")
    report = inspect_capabilities(settings)
    assert report["local_media_ready"] is False
    assert report["binaries"]["ffmpeg"]["code"] == "ffmpeg_unavailable"
    assert report["font"]["available"] is False
    assert report["storage"]["writable"] is False
    assert report["providers"]["gemini"]["configured"] is True
    assert report["providers"]["gemini"]["live_verified"] is False
    assert "test-secret" not in json.dumps(report)
    assert not settings.data_dir.exists()


def test_invalid_font_and_unwritable_data_are_diagnosed(tmp_path):
    bad_font = tmp_path / "fake.ttf"
    bad_font.write_text("invalid font", encoding="utf-8")
    blocked_root = tmp_path / "file-instead-of-directory"
    blocked_root.write_bytes(b"preserve")
    settings = local_settings(tmp_path, CLIPR_DATA_DIR=str(blocked_root), CLIPR_FONT_PATH=str(bad_font), CLIPR_FFMPEG=str(tmp_path / "missing"), CLIPR_FFPROBE=str(tmp_path / "missing"))
    report = inspect_capabilities(settings)
    assert not report["font"]["available"]
    assert not report["storage"]["writable"]
    assert blocked_root.read_bytes() == b"preserve"


def test_binary_paths_and_local_cors(tmp_path):
    with pytest.raises(FileNotFoundError, match="CLIPR_FFMPEG"):
        media_binary("ffmpeg", local_settings(tmp_path, CLIPR_FFMPEG=str(tmp_path / "missing.exe")))
    with pytest.raises(ValueError, match="explicit origins"):
        local_settings(tmp_path, CLIPR_CORS_ORIGINS="*")
    settings = local_settings(tmp_path)
    assert settings.cookie_file is None
    assert settings.cors_origins == ("http://127.0.0.1:5173", "http://localhost:5173")


@pytest.fixture
def application(tmp_path, monkeypatch):
    module = importlib.import_module("main")
    settings = local_settings(tmp_path, CLIPR_FFMPEG=str(tmp_path / "missing-ffmpeg"), CLIPR_FFPROBE=str(tmp_path / "missing-ffprobe"))
    monkeypatch.setattr(module, "settings", settings)
    for name in ("DOWNLOADS", "CLIPS", "SHORTS", "UPLOADS"):
        monkeypatch.setattr(module, f"{name}_DIR", str(settings.directory(name.lower())))
    return module


def test_api_health_voices_and_file_access_without_credentials(application):
    with TestClient(application.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["capabilities"]["storage"]["writable"]
        assert not health.json()["capabilities"]["providers"]["gemini"]["configured"]
        assert len(client.get("/voices").json()) == 6
        assert client.get("/status/not-a-job").status_code == 404
        assert client.get("/capabilities").json() == health.json()["capabilities"]
        # Unvalidated/interrupted output must never be downloadable.
        directory = Path(application.CLIPS_DIR) / "test-id"
        directory.mkdir()
        artifact = directory / "test-id_clip1.mp4"
        artifact.write_bytes(b"transport-fixture")
        assert client.get("/download/clip/test-id/1").status_code == 404
        assert client.get("/download/clip/test-id/2").status_code == 404
        assert client.get("/health", headers={"Origin": "https://example.org"}).headers.get("access-control-allow-origin") is None
        assert client.get("/health", headers={"Origin": "http://127.0.0.1:5173"}).headers["access-control-allow-origin"] == "http://127.0.0.1:5173"


def test_failed_processing_keeps_downloaded_and_uploaded_originals(application, tmp_path, monkeypatch):
    downloaded, uploaded = tmp_path / "original.mp4", tmp_path / "background.mp4"
    downloaded.write_bytes(b"downloaded-original")
    uploaded.write_bytes(b"uploaded-original")
    from app.media.errors import MediaError
    from app.storage.asset_service import AssetService
    from app.storage.database import Database
    from app.storage.job_service import JobService
    from app.storage.repository import Repository
    from app.worker.runtime import Worker
    monkeypatch.setattr(AssetService, "import_youtube", lambda service, url: service.import_source_path(downloaded))
    database = Database(application.settings.data_dir)
    database.upgrade()
    try:
        repo = Repository(database)
        job = JobService(repo, settings=application.settings).submit_creation("clip_extraction", {"url": "https://www.youtube.com/watch?v=AbCdEfGhI_1"})
        assert Worker(repo, settings=application.settings).run_once()
        assert repo.get_job(job.id).state == "failed"
        with pytest.raises(MediaError):
            AssetService(repo).import_source_path(uploaded)
    finally:
        database.close()
    assert downloaded.read_bytes() == b"downloaded-original"
    assert uploaded.read_bytes() == b"uploaded-original"


def test_missing_credentials_fail_only_when_provider_is_used(tmp_path, monkeypatch):
    from app.core import providers
    monkeypatch.setattr(providers, "get_settings", lambda: local_settings(tmp_path))
    providers.get_genai_client.cache_clear()
    providers.get_groq_client.cache_clear()
    from app.media.errors import MediaError
    for factory in (providers.get_genai_client, providers.get_groq_client):
        with pytest.raises(MediaError) as failure:
            factory()
        assert failure.value.code == "provider_configuration" and failure.value.retryable is False


def test_synthetic_media_and_real_capabilities(tmp_path):
    from app.core.settings import get_settings
    from tools.generate_fixtures import generate
    settings = replace(get_settings(), data_dir=tmp_path / "data", model_cache_dir=tmp_path / "data" / "models")
    try:
        media_binary("ffmpeg", settings)
        media_binary("ffprobe", settings)
    except FileNotFoundError:
        pytest.skip("Set CLIPR_FFMPEG/CLIPR_FFPROBE to run the real-media baseline")
    initialize_storage(settings)
    report = inspect_capabilities(settings)
    assert report["local_media_ready"], report
    manifest = generate(tmp_path / "fixtures")
    av = manifest["fixtures"]["landscape_audio.mp4"]
    assert av["decode_passed"] and abs(float(av["duration"]) - 1.2) < 0.1
    assert {stream["codec_type"] for stream in av["streams"]} == {"audio", "video"}
    assert manifest["fixtures"]["narrow_silent.mp4"]["streams"][0]["height"] == 400
    assert len(manifest["fixtures"]["narrow_silent.mp4"]["streams"]) == 1
