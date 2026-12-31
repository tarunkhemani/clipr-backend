"""Run the owner Instagram and YouTube publisher or an isolated staging-only dry run."""
import argparse
import os
from pathlib import Path
import signal
import threading
import time

from app.core.observability import configure_logging, log_event
from app.core.settings import get_settings, initialize_storage
from app.publisher.instagram_login import instagram_from_environment
from app.publisher.instagram_runtime import build_instagram_publisher
from app.publisher.runtime import Publisher
from app.publisher.youtube_data import google_from_environment
from app.publisher.s3_media import S3PublishingStore
from app.publisher.simulation import MARKER as SIMULATION_MARKER
from app.storage.database import Database
from app.storage.publishing_dispatch import PublishingDispatch
from app.storage.publishing_staging import DEFAULT_STAGING_BYTES
from app.storage.repository import Repository

DRY_RUN_MARKER = ".clipr-publishing-dry-run"
HEARTBEAT = Path("/tmp/clipr-publisher-heartbeat")
HEARTBEAT_MAX_AGE = 300


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Stage files in the dedicated dry-run workspace")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--health", action="store_true")
    mode.add_argument("--pause", action="store_true")
    mode.add_argument("--resume", action="store_true")
    options = parser.parse_args()
    if options.health:
        if not HEARTBEAT.is_file() or time.time() - HEARTBEAT.stat().st_mtime >= HEARTBEAT_MAX_AGE:
            raise SystemExit(1)
        return

    sending = os.environ.get("CLIPR_PUBLISHER_SEND_ENABLED", "false")
    if sending not in {"true", "false"}:
        parser.error("CLIPR_PUBLISHER_SEND_ENABLED must be true or false.")
    settings = get_settings()
    root = settings.data_dir
    if (root / SIMULATION_MARKER).exists() or (root / DRY_RUN_MARKER).is_file() != options.dry_run:
        parser.error("Use the matching live or marked dry-run workspace.")
    if options.dry_run and (sending == "true" or options.resume or options.pause):
        parser.error("The dry-run workspace only stages media.")
    if not (root / "clipr.sqlite3").is_file():
        parser.error("Initialize the workspace through the API before starting the publisher.")
    configure_logging()
    initialize_storage(settings)
    database = Database(root)
    try:
        database.upgrade()
        repository = Repository(database)
        if options.pause or options.resume:
            PublishingDispatch(repository).set_paused(options.pause)
            return
        if options.dry_run:
            login = google = key = None
        else:
            login, key = instagram_from_environment()
            google = google_from_environment()
            if login is None:
                parser.error("Provision the Instagram Unified Login settings before starting the live publisher.")
        bucket = os.environ.get("CLIPR_PUBLISHING_S3_BUCKET", "")
        owner = os.environ.get("CLIPR_PUBLISHING_S3_BUCKET_OWNER", "")
        if not bucket or not owner:
            parser.error("Set the private publishing S3 bucket and its owner.")
        import boto3

        store = S3PublishingStore(boto3.Session(), bucket=bucket, bucket_owner=owner,
            region=os.environ.get("AWS_REGION", "ap-south-1"),
            prefix="publishing/dry-run/" if options.dry_run else "publishing/live/")
        if options.dry_run:
            publisher = Publisher(repository, store, {}, max_bytes=DEFAULT_STAGING_BYTES)
        else:
            publisher = build_instagram_publisher(repository, store, login, owner="owner", key=key,
                                                  sending_enabled=sending == "true", google=google)
        stop = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.set())
        HEARTBEAT.touch()
        log_event("instagram_publisher_ready", platforms=sorted(publisher.providers), worker_id=publisher.worker_id, sending=sending == "true",
                  dry_run=options.dry_run)
        try:
            publisher.run(stop, heartbeat=HEARTBEAT.touch)
        finally:
            HEARTBEAT.unlink(missing_ok=True)
    finally:
        database.close()


if __name__ == "__main__":
    main()
