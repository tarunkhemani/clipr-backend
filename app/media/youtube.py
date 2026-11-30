"""Canonical single-video YouTube imports in an owned, supervised subprocess."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import sys
import time
from urllib.parse import parse_qs, urlsplit

from app.core.settings import BACKEND_ROOT, get_settings
from app.domain.base import new_id
from app.media.assets import AssetStore
from app.media.errors import MediaError
from app.media.import_limits import ImportLimits
from app.media.process import run_process
from app.media.probe import binary
from app.storage.repository import StoreError

VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")


def canonical_youtube_url(value):
    try:
        value = value.strip()
        if len(value) > 2048 or any(ord(char) < 32 for char in value) or "\\" in value:
            raise ValueError()
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password or parsed.port is not None:
            raise ValueError()
        host = parsed.hostname
        query = parse_qs(parsed.query, keep_blank_values=True)
        if host == "youtu.be":
            identifier = parsed.path.removeprefix("/")
        elif host in {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}:
            parts = parsed.path.split("/")
            if parsed.path == "/watch" and len(query.get("v", [])) == 1:
                identifier = query["v"][0]
            elif len(parts) == 3 and parts[1] in {"shorts", "embed", "live"}:
                identifier = parts[2]
            else:
                raise ValueError()
        else:
            raise ValueError()
        if not VIDEO_ID.fullmatch(identifier):
            raise ValueError()
    except (AttributeError, TypeError, ValueError) as error:
        raise StoreError("invalid_youtube_url", "Use a YouTube link to one video. Playlist-only and channel links are unsupported.", 400) from error
    return f"https://www.youtube.com/watch?v={identifier}"


def validate_youtube_metadata(info, url, limits):
    if not isinstance(info, dict) or info.get("_type", "video") != "video" or info.get("id") != url.rsplit("=", 1)[-1]:
        raise StoreError("unsupported_youtube_source", "YouTube did not return the requested single video.")
    if info.get("is_live") or info.get("is_upcoming") or info.get("live_status") in {"is_live", "is_upcoming", "post_live"}:
        raise StoreError("unsupported_live_video", "Live, upcoming and still-processing streams are unsupported.")
    duration = info.get("duration")
    if not isinstance(duration, (int, float)) or isinstance(duration, bool) or not math.isfinite(duration) or duration <= 0:
        raise StoreError("unknown_source_duration", "YouTube did not provide a usable video duration.")
    limits.check_duration(round(duration * 1_000_000))
    selected = info.get("requested_formats") or [info]
    estimates = [item.get("filesize") or item.get("filesize_approx") or 0 for item in selected]
    if any(not isinstance(size, (int, float)) or not math.isfinite(size) or size < 0 for size in estimates):
        raise StoreError("invalid_source_metadata", "YouTube returned invalid size metadata.")
    limits.check_bytes(sum(estimates))


def download_with_retry(attempt, youtube_url, *, limits, started):
    from app.providers.usage import request_with_retry
    from app.storage.resource_service import current_execution

    def transfer(receipt):
        # A new extraction can select different tracks. Keep failed transfers out
        # of the next attempt's disk budget and keep only a completed file.
        with attempt.store.attempt() as transfer_attempt:
            path, info, url = download_into(transfer_attempt, youtube_url, limits=limits, started=started)
            source = transfer_attempt.owned(path)
            destination = source.replace(attempt.path(source.suffix.lower()))
            return destination, info, url

    try:
        return request_with_retry(transfer, "youtube", "source-download", stage="import",
            requested_input_units=1, timeout_seconds=limits.remaining(started))
    except MediaError as error:
        # Standalone API imports also store the import deadline on their execution.
        context = current_execution()
        standalone_import_expired = (error.code == "job_time_limit" and context is not None
            and context.job_id is None and context.operation in {"import", "youtube_import"}
            and context.record.timeout_seconds == limits.timeout_seconds)
        if error.code not in {"process_timeout", "provider_retry_timeout", "import_timeout"} and not standalone_import_expired:
            raise
        raise StoreError("import_timeout",
            f"The YouTube download exceeded the {limits.timeout_seconds}-second import limit. Try again or use a shorter video.",
            408, stage="import", retryable=True) from error


def download_into(attempt, youtube_url, *, limits=None, started=None):
    from app.providers.retry import ProviderError, retry_timeout
    url = canonical_youtube_url(youtube_url)
    limits, settings = limits or ImportLimits.configured(), get_settings()
    started = started if started is not None else time.monotonic()
    limits.check_disk(attempt.directory)
    if settings.cookie_file and not settings.cookie_file.is_file():
        raise StoreError("cookies_unavailable", "The configured YouTube cookie file is unavailable.", 503)
    request_path, result_path = Path(attempt.path(".json")), Path(attempt.path(".json"))
    template = str(attempt.directory / (new_id() + ".%(ext)s"))
    payload = {"url": url, "output_template": template, "result_path": str(result_path),
               "ffmpeg": binary("ffmpeg"), "cookie_file": str(settings.cookie_file) if settings.cookie_file else None,
               "limits": asdict(limits)}
    request_path.write_text(json.dumps(payload), encoding="utf-8")
    last_check = 0
    def monitor():
        nonlocal last_check
        now = time.monotonic()
        if now - last_check < .2:
            return
        last_check = now
        limits.remaining(started)
        limits.check_disk(attempt.directory)
        # Streams plus the merged file can coexist. The child's progress hook
        # separately enforces the sum of received stream bytes.
        size = 0
        for path in attempt.directory.rglob("*"):
            try:
                if path.is_file():
                    size += path.stat().st_size
            except FileNotFoundError:
                continue  # A finished merge may remove its own input streams.
        if size > 2 * limits.max_bytes + 1024 * 1024:
            raise StoreError("import_too_large", "Download temporary files exceeded the byte limit.", 413)
    process_error = None
    try:
        run_process([sys.executable, "-B", str(BACKEND_ROOT / "tools/download_source.py"), str(request_path)],
                    timeout=retry_timeout(limits.remaining(started)), monitor=monitor)
    except MediaError as error:
        if error.code != "process_failed":
            raise
        process_error = error
    if not result_path.is_file() or result_path.stat().st_size > 64 * 1024:
        raise StoreError("youtube_download_failed", "YouTube import failed before producing a validated result. Retry or upload a local file.", 502) from process_error
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if "error" in result:
            detail = result["error"]
            from app.core.observability import log_event
            provider_failure = detail["code"].startswith("provider_")
            log_event("youtube_import_failed", stage="import", provider="youtube", code=detail["code"],
                      cause=result.get("cause"), status=detail.get("status") if provider_failure else None, outcome="failed")
            if provider_failure:
                raise ProviderError(detail["code"], detail["message"], stage="import", status=detail.get("status"),
                    retryable=detail.get("retryable", False), retry_after_us=detail.get("retry_after_us"))
            raise StoreError(detail["code"], detail["message"], detail["status"], stage="import",
                             retryable=detail.get("retryable", False))
        if process_error:
            raise process_error
        path = attempt.owned(result["filepath"])
        if path.suffix.lower() in {".part", ".ytdl", ".tmp", ".json"} or not path.is_file():
            raise ValueError()
        limits.check_bytes(path.stat().st_size)
        validate_youtube_metadata(result["metadata"], url, limits)
        limits.remaining(started)
        return path, result["metadata"], url
    except (ValueError, KeyError, TypeError) as error:
        raise StoreError("invalid_download_result", "YouTube did not produce a complete media file.", 502) from error


def download_video(youtube_url, output_dir=None):
    """Compatibility adapter; versioned API additionally persists the asset."""
    from app.storage.asset_service import inspect_import, sha256_file
    url = canonical_youtube_url(youtube_url)
    store, limits, started = AssetStore(), ImportLimits.configured(), time.monotonic()
    output_dir = store.check(output_dir or store.root / "downloads")
    with store.attempt() as attempt:
        path, info, _ = download_with_retry(attempt, url, limits=limits, started=started)
        metadata, _, suffix = inspect_import(path, limits, started)
        if metadata.kind != "video":
            raise StoreError("no_video", "The downloaded source has no video stream.")
        unique_id, checksum = new_id(), sha256_file(path)
        destination = output_dir / f"{unique_id}{suffix}"
        def validate(candidate):
            if sha256_file(candidate) != checksum:
                raise StoreError("asset_changed", "Download changed during validation.", 409)
            limits.remaining(started)
        store.publish(attempt, path, destination, validate=validate)
        return {"video_path": str(destination), "title": info.get("title", "video"), "unique_id": unique_id,
                "duration": metadata.duration_us / 1_000_000}
