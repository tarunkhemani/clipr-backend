import sys

import pytest

import publisher_live
from app.storage import tables as t
from test_publishing_queue import repo, rows


@pytest.fixture
def cli(repo, monkeypatch):
    monkeypatch.setenv("CLIPR_DATA_DIR", str(repo.store.root))
    monkeypatch.setenv("CLIPR_ENV_FILE", "")
    monkeypatch.delenv("CLIPR_PUBLISHER_SEND_ENABLED", raising=False)
    monkeypatch.setattr(publisher_live, "HEARTBEAT", repo.store.root / "test-heartbeat")

    def call(*args):
        monkeypatch.setattr(sys, "argv", ["publisher_live.py", *args])
        publisher_live.main()

    return call


def test_dry_run_never_opens_live_workspace_or_accepts_sending(repo, cli, monkeypatch):
    with pytest.raises(SystemExit, match="2"):
        cli("--dry-run")
    (repo.store.root / publisher_live.DRY_RUN_MARKER).touch()
    with pytest.raises(SystemExit, match="2"):
        cli("--resume")
    monkeypatch.setenv("CLIPR_PUBLISHER_SEND_ENABLED", "true")
    with pytest.raises(SystemExit, match="2"):
        cli("--dry-run")


def test_operator_pause_is_persistent_and_health_expires(repo, cli, monkeypatch):
    cli("--pause")
    assert rows(repo, t.publishing_control)[0].paused is True
    cli("--resume")
    assert rows(repo, t.publishing_control)[0].paused is False
    with pytest.raises(SystemExit, match="1"):
        cli("--health")
    publisher_live.HEARTBEAT.touch()
    cli("--health")
    monkeypatch.setattr(publisher_live.time, "time", lambda: publisher_live.HEARTBEAT.stat().st_mtime + 301)
    with pytest.raises(SystemExit, match="1"):
        cli("--health")


def test_dry_run_wires_only_staging(repo, cli, monkeypatch):
    (repo.store.root / publisher_live.DRY_RUN_MARKER).touch()
    monkeypatch.setenv("CLIPR_PUBLISHING_S3_BUCKET", "test-bucket")
    monkeypatch.setenv("CLIPR_PUBLISHING_S3_BUCKET_OWNER", "123456789012")
    monkeypatch.setattr(publisher_live, "instagram_from_environment", lambda: pytest.fail("Meta opened in staging mode"))
    monkeypatch.setattr(publisher_live, "build_instagram_publisher", lambda *a, **kw: pytest.fail("Live publisher opened"))
    store = object()

    def fake_store(*args, **kwargs):
        assert kwargs["prefix"] == "publishing/dry-run/"
        return store

    def run(instance, stop, *, heartbeat):
        assert instance.providers == {} and instance.staging.store is store
        heartbeat()
        assert publisher_live.HEARTBEAT.is_file()

    monkeypatch.setattr(publisher_live, "S3PublishingStore", fake_store)
    monkeypatch.setattr(publisher_live.Publisher, "run", run)
    monkeypatch.setattr(publisher_live.signal, "signal", lambda *args: None)
    cli("--dry-run")
    assert not publisher_live.HEARTBEAT.exists()
