"""Canonical single-video imports for YouTube links and recorded Twitch and Kick streams."""
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import asdict, replace
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time

from app.core.settings import BACKEND_ROOT, get_settings
from app.domain.base import new_id
from app.domain.replay import ReplaySeries
from app.domain.youtube import linked_part, linked_video, part_link, streaming_site, youtube_video_id
from app.media.assets import AssetStore
from app.media.errors import MediaError
from app.media.import_limits import ImportLimits
from app.media.import_progress import IMPORT_CHECK_FROM, write_pieces
from app.media.process import beside_import, process_scope, run_process, run_supervised
from app.media.probe import binary
from app.media.video_parts import clock
from app.storage.repository import StoreError

MAX_DOWNLOAD_RESULT_BYTES = 64 * 1024
SOURCE_METADATA_FIELDS = ("id", "duration", "title", "live_status", "is_live", "channel", "description")
MAX_DESCRIPTION = 5000  # YouTube's own limit.
# After a site refused something or asked to slow down, its videos come one piece at a time for this long.
CAREFUL_SECONDS = 60 * 60
_careful_until = {}
# The page waits for the length of a video before a job. One is asked at a time, and an answer is kept for a while.
LENGTH_CHECK_SECONDS = 25
LENGTH_KEPT_SECONDS, LENGTHS_KEPT = 30 * 60, 50
_length_check, _lengths = threading.Lock(), {}
STREAM_LINKS = {"twitch": ("Twitch", "https://www.twitch.tv/videos/123456789"),
                "kick": ("Kick", "https://kick.com/channel/videos/ID")}
_early_files = ContextVar("clipr_early_files", default=None)


@contextmanager
def head_start(store, early):
    """Work that needs no picture, done beside the downloads in here, which then fetch the sound first.

    `early.look(video)` gets the title and channel as soon as the site has named them. `early.listen(path, stopped)` gets a
    copy of the sound once the picture arrives. Whatever goes wrong is left to the usual steps, and never harms the import.
    """
    if early is None or not (early.looks or early.listens):
        yield
        return
    from app.core.observability import log_event
    # `stopped`: the import is done, so nothing new is started. `broken`: it failed, so nobody waits for a search either.
    stopped, broken = threading.Event(), threading.Event()
    with store.attempt() as attempt:
        details, sound = Path(attempt.path(".json")), Path(attempt.path(".mka"))

        def arrived(path):
            while not path.exists():
                if stopped.wait(.2):
                    return False
            return True

        def attempted(work, event):
            started = time.monotonic()
            try:
                count = work()
                log_event(event, stage="import", outcome="completed", item_count=count,
                          duration_us=round((time.monotonic() - started) * 1_000_000))
            except Exception as error:
                if not stopped.is_set():
                    log_event(event, stage="import", code=getattr(error, "code", None), cause=type(error).__name__, outcome="skipped")

        def work():
            if early.looks and arrived(details):
                with process_scope(broken):
                    attempted(lambda: early.look(json.loads(details.read_text(encoding="utf-8"))), "web_search_early")
            if early.listens and arrived(sound):
                with process_scope(stopped), beside_import():
                    attempted(lambda: early.listen(sound, stopped), "sound_heard_early")

        thread = threading.Thread(target=copy_context().run, args=(work,), name="clipr-head-start")
        thread.start()
        token = _early_files.set({**({"details_path": str(details)} if early.looks else {}), **({"sound_path": str(sound)} if early.listens else {})})
        try:
            yield
        except BaseException:
            broken.set()
            raise
        finally:
            _early_files.reset(token)
            stopped.set()  # A question that was sent is still answered: the next step needs that answer.
            thread.join()


def pieces_at_once(site="youtube"):
    return 1 if time.monotonic() < _careful_until.get(site, float("-inf")) else get_settings().youtube_pieces


def refused_by_site(error):
    return getattr(error, "status_code", None) in {403, 429} or error.code == "provider_verification_required"


def canonical_youtube_url(value):
    try:
        identifier = youtube_video_id(value)
    except (AttributeError, TypeError, ValueError) as error:
        raise StoreError("invalid_youtube_url", "Use a YouTube link to one video. Playlist-only and channel links are unsupported.", 400) from error
    return f"https://www.youtube.com/watch?v={identifier}"


def canonical_video_url(value):
    """The one address of a linked video, from any site that Clipr downloads from."""
    try:
        return linked_video(value).url
    except (AttributeError, TypeError, ValueError) as error:
        if site := streaming_site(value):
            name, example = STREAM_LINKS[site]
            raise StoreError(f"unsupported_{site}_link", f"Use the link of a recorded {name} stream, such as {example}. "
                f"Links to channels, live streams and {name} clips do not work.", 400) from error
        raise StoreError("invalid_youtube_url", "Use a link to one YouTube video or one recorded Twitch or Kick stream. "
            "Playlist-only and channel links are unsupported.", 400) from error


def require_site(link):
    """Refuse to ask a site that is switched off. Saved jobs and downloads of it do not come here."""
    video = linked_video(link)
    if video.site in get_settings().links_off:
        raise StoreError("link_site_off", f"Links to {video.name} are switched off on this Clipr. Upload the video file instead.", 409, stage="import")


def require_part_length(link, longest):
    if (part := linked_part(link)) and longest and part[1] - part[0] > longest:
        raise StoreError("import_too_long", f"Choose a part of at most {clock(longest)}. This one is {clock(part[1] - part[0])} long.", 413)


def canonical_source_link(value):
    """The canonical link of what a job uses: the video, or `...#t=start-end` for only a part of it."""
    url, part = canonical_video_url(value), linked_part(value)
    if part and part[0] >= part[1]:
        raise StoreError("import_part_invalid", "The end of the chosen part must come after its start.", 422, stage="import")
    return part_link(url, part)


def clip_link(parameters):
    """The canonical link for clip settings that can name a part beside their link."""
    url = parameters.get("url", "")
    start, end = parameters.get("part_start_seconds"), parameters.get("part_end_seconds")
    if start is None and end is None:
        return canonical_source_link(url)
    if end is None:
        raise StoreError("import_part_invalid", "Choose where the part of the video ends.", 422, stage="import")
    return canonical_source_link(part_link(canonical_video_url(url), (start or 0, end)))


def is_live(info):
    """A stream that runs, will come, or that the site still processes."""
    return bool(info.get("is_live") or info.get("is_upcoming") or info.get("live_status") in {"is_live", "is_upcoming", "post_live"})


def validate_youtube_metadata(info, url, limits):
    video = linked_video(url)
    if not isinstance(info, dict) or info.get("_type", "video") != "video" or info.get("id") != video.reported_id:
        raise StoreError("unsupported_youtube_source", f"{video.name} did not return the requested single video.")
    if is_live(info):
        raise StoreError("unsupported_live_video", "Live, upcoming and still-processing streams are unsupported.")
    duration = info.get("duration")
    if not isinstance(duration, (int, float)) or isinstance(duration, bool) or not math.isfinite(duration) or duration <= 0:
        raise StoreError("unknown_source_duration", f"{video.name} did not provide a usable video duration.")
    limits.check_duration(round(duration * 1_000_000))
    selected = info.get("requested_formats") or [info]
    estimates = [item.get("filesize") or item.get("filesize_approx") or 0 for item in selected]
    if any(not isinstance(size, (int, float)) or not math.isfinite(size) or size < 0 for size in estimates):
        raise StoreError("invalid_source_metadata", f"{video.name} returned invalid size metadata.")
    limits.check_bytes(sum(estimates))


def download_with_retry(attempt, youtube_url, *, limits, started, part=None):
    from app.providers.usage import request_with_retry
    video = linked_video(youtube_url)

    def transfer(receipt):
        # A new extraction can select different tracks. Keep failed transfers out
        # of the next attempt's disk budget and keep only a completed file.
        while True:
            pieces = pieces_at_once(video.site)
            try:
                with attempt.store.attempt() as transfer_attempt:
                    path, info, url = download_into(transfer_attempt, youtube_url, limits=limits, started=started,
                                                    **({"pieces": pieces} if pieces > 1 else {}),
                                                    **({"part": part} if part else {}))
                    source = transfer_attempt.owned(path)
                    destination = source.replace(attempt.path(source.suffix.lower()))
                    return destination, info, url
            except MediaError as error:
                if pieces == 1 or not refused_by_site(error):
                    raise
                _careful_until[video.site] = time.monotonic() + CAREFUL_SECONDS
                if getattr(error, "status_code", None) != 403:
                    raise  # "Slow down" keeps its waiting time. The next try fetches one piece at a time.

    try:
        return request_with_retry(transfer, video.site, "source-download", stage="import",
            requested_input_units=1, timeout_seconds=limits.remaining(started))
    except MediaError as error:
        if error.code not in {"process_timeout", "provider_retry_timeout", "import_timeout"}:
            raise
        from app.storage.resource_service import check_execution
        check_execution()  # Report the whole-job deadline if it expired first.
        raise StoreError("import_timeout",
            f"The {video.name} download reached its {limits.timeout_seconds}-second transfer limit before the file was complete.",
            408, stage="import", retryable=True) from error


def download_commons_copy(attempt, url, limits, started):
    """Acquire the Commons original identified by its public record and checksum."""
    import requests
    from app.media.commons import find_commons_source
    from app.providers.http import response_file, transport_timeout
    from app.providers.usage import current_recorder, request_with_retry

    with requests.Session() as session:
        session.trust_env = False
        session.headers.update({"User-Agent": "Freeclip/1.0 (https://freeclip.studio/; video source import)",
                                "Accept-Encoding": "identity"})
        source = request_with_retry(lambda _: find_commons_source(url, session, limits, started),
            "wikimedia_commons", "source-lookup", stage="import", requested_input_units=1,
            timeout_seconds=min(30, limits.remaining(started)))
        if source is None:
            return None
        limits.check_bytes(source.size_bytes)
        limits.check_duration(source.duration_us)
        limits.check_disk(attempt.directory, source.size_bytes)
        recorder = current_recorder()

        def transfer(receipt):
            digest = hashlib.sha1(usedforsecurity=False)  # The checksum published by Commons.
            received = reported_percent = 0
            def observe(chunk):
                nonlocal received, reported_percent
                digest.update(chunk)
                received += len(chunk)
                percent = 100 * received // source.size_bytes
                if recorder and percent >= reported_percent + 2:
                    recorder.report_progress(IMPORT_CHECK_FROM * percent / 100)
                    reported_percent = percent

            with attempt.store.attempt() as scratch:
                path = Path(scratch.path(".bin"))
                with session.get(source.media_url, stream=True, allow_redirects=False,
                                 timeout=transport_timeout(limits.remaining(started))) as response:
                    response.raise_for_status()
                    if response.status_code != 200:
                        raise StoreError("commons_source_response", "Wikimedia Commons did not return the complete original.", 502, stage="import")
                    response_file(response, path, maximum=source.size_bytes, started=started,
                                  seconds=limits.timeout_seconds, on_chunk=observe)
                if received != source.size_bytes or digest.hexdigest() != source.sha1:
                    raise StoreError("commons_source_changed", "The file differs from its Wikimedia Commons record.", 409, stage="import")
                limits.remaining(started)
                receipt.report(output_units=received, unit="bytes")
                return path.replace(attempt.path(".bin"))

        path = request_with_retry(transfer, "wikimedia_commons", "source-download", stage="import",
                                  requested_input_units=1, timeout_seconds=limits.remaining(started))
        return path, source


@contextmanager
def downloaded_video(attempt, youtube_url, *, part=None):
    limits = ImportLimits.configured(youtube=True)
    path, info, url = download_with_retry(attempt, youtube_url, limits=limits, started=time.monotonic(), part=part)
    with source_validation(limits) as (validation_limits, started):
        yield path, info, url, validation_limits, started


@contextmanager
def source_validation(limits):
    """Start the full-file validation budget only after a complete transfer."""
    from app.storage.resource_service import current_execution
    from app.providers.usage import current_recorder
    if recorder := current_recorder():
        recorder.report_progress(IMPORT_CHECK_FROM)
    limits = replace(limits, timeout_seconds=get_settings().youtube_validation_timeout_seconds)
    try:
        yield limits, time.monotonic()
    except MediaError as error:
        if error.code not in {"process_timeout", "import_timeout"}:
            raise
        context = current_execution()
        if context is not None:
            context.remaining()  # Preserve a shorter deadline on the whole job.
        raise StoreError("import_validation_timeout",
            "The source video downloaded, but Clipr ran out of time checking its audio and video. "
            "Try again or upload a smaller copy.", 408, stage="import", retryable=True) from error


def download_into(attempt, youtube_url, *, limits=None, started=None, pieces=1, part=None):
    """`part`: the start and end, in seconds, of the only part to fetch. `info["part"]` then says where it really begins and ends."""
    from app.providers.retry import ProviderError, retry_timeout
    from app.providers.usage import current_recorder
    url = canonical_video_url(youtube_url)
    require_site(url)
    video = linked_video(url)
    limits, settings = limits or ImportLimits.configured(youtube=True), get_settings()
    cookies = settings.cookie_file if video.site == "youtube" else None  # They are YouTube's and go nowhere else.
    started = started if started is not None else time.monotonic()
    limits.check_disk(attempt.directory)
    if cookies and not cookies.is_file():
        raise StoreError("cookies_unavailable", "The configured YouTube cookie file is unavailable.", 503)
    request_path, result_path = Path(attempt.path(".json")), Path(attempt.path(".json"))
    template = str(attempt.directory / (new_id() + ".%(ext)s"))
    payload = {"url": url, "output_template": template, "result_path": str(result_path),
               "ffmpeg": binary("ffmpeg"), "cookie_file": str(cookies) if cookies else None,
               "limits": asdict(limits), "pieces": pieces}
    if part:
        payload["part"] = list(part)
    payload.update(_early_files.get() or {})
    recorder = current_recorder()
    progress_path = Path(attempt.path(".json")) if recorder else None
    if progress_path:
        payload["progress_path"] = str(progress_path)
    request_path.write_text(json.dumps(payload), encoding="utf-8")
    last_check = last_advance = None
    reported_percent, reported, announced = 0, None, None
    media_sizes = {}
    def monitor():
        nonlocal last_check, last_advance, media_sizes, reported_percent, reported, announced
        now = time.monotonic()
        if last_check is not None and now - last_check < .2:
            return
        last_check = now
        limits.remaining(started)
        limits.check_disk(attempt.directory, force=False)
        if progress_path:
            try:
                value = json.loads(progress_path.read_text(encoding="ascii"))
                percent = value["percent"]
            except (OSError, ValueError):
                value, percent = None, 0
            if value and "bytes" in value and (size := value.pop("bytes")) != announced:
                announced = size
                recorder.reserve_download(size)  # Stops the download when the job has to wait for space.
            if value and value != reported:
                write_pieces(recorder.repository.store.root, recorder.claim.attempt_id, value)
                reported = value
            if reported_percent < percent < 100:
                recorder.report_progress(IMPORT_CHECK_FROM * percent / 100)
                reported_percent = percent
        # Streams plus the merged file can coexist. The child's progress hook
        # separately enforces the sum of received stream bytes.
        size = 0
        current_sizes = {}
        for path in attempt.directory.rglob("*"):
            try:
                if path.is_file():
                    length = path.stat().st_size
                    size += length
                    if path.suffix not in {".json", ".cookies"} and ".ytdl" not in path.suffixes:
                        current_sizes[path] = length
            except FileNotFoundError:
                continue  # A finished merge may remove its own input streams.
        if limits.max_bytes and size > 2 * limits.max_bytes + 1024 * 1024:
            raise StoreError("import_too_large", "Download temporary files exceeded the byte limit.", 413)
        # Track each media file: audio and the merged output can grow while a
        # completed video track is removed. Sidecar writes do not renew the clock.
        if last_advance is None or any(length > media_sizes.get(path, 0) for path, length in current_sizes.items()):
            last_advance = now
        elif now - last_advance >= settings.youtube_download_idle_seconds:
            raise StoreError("provider_timeout",
                f"The {video.name} download made no media progress for {settings.youtube_download_idle_seconds} seconds.",
                408, stage="import", retryable=True)
        media_sizes = current_sizes
    process_error = None
    try:
        run_process([sys.executable, "-B", str(BACKEND_ROOT / "tools/download_source.py"), str(request_path)],
                    timeout=retry_timeout(limits.remaining(started)), monitor=monitor,
                    resource="import")  # A long transfer must not keep previews waiting for the render place.
    except MediaError as error:
        if error.code != "process_failed":
            raise
        process_error = error
    if not result_path.is_file() or result_path.stat().st_size > MAX_DOWNLOAD_RESULT_BYTES:
        raise StoreError("youtube_download_failed", f"{video.name} import failed before producing a validated result. Retry or upload a local file.", 502) from process_error
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if "error" in result:
            detail = result["error"]
            from app.core.observability import log_event
            provider_failure = detail["code"].startswith("provider_")
            log_event("youtube_import_failed", stage="import", provider=video.site, code=detail["code"],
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
        info = result["metadata"]
        validate_youtube_metadata(info, url, limits)
        metadata = {key: info.get(key) for key in SOURCE_METADATA_FIELDS}
        if part:
            metadata["part"] = {key: float(info["part"][key]) for key in ("start", "end", "video_duration")}
        if settings.clip_evidence_youtube_replay and "synthetic_replay" in info:
            try:
                replay = ReplaySeries.model_validate(info["synthetic_replay"])
            except ValueError:
                replay = None
            length = metadata["part"]["video_duration"] if part else info["duration"]
            if replay and replay.video_id == info["id"] and replay.duration_us == round(length * 1_000_000):
                metadata["synthetic_replay"] = replay
        limits.remaining(started)
        return path, metadata, url
    except (ValueError, KeyError, TypeError) as error:
        raise StoreError("invalid_download_result", f"{video.name} did not produce a complete media file.", 502) from error


def read_details(attempt, youtube_url, *, timeout=60, run=partial(run_process, resource="import")):
    """Ask the site about a video without downloading it."""
    require_site(youtube_url)
    video, cookies = linked_video(youtube_url), get_settings().cookie_file
    if video.site != "youtube" or not (cookies and cookies.is_file()):
        cookies = None
    request_path, result_path = Path(attempt.path(".json")), Path(attempt.path(".json"))
    request_path.write_text(json.dumps({"url": video.url, "details_only": True, "result_path": str(result_path),
        "output_template": str(attempt.directory / "details"), "ffmpeg": binary("ffmpeg"),
        "cookie_file": str(cookies) if cookies else None,
        "limits": asdict(ImportLimits.configured(youtube=True))}), encoding="utf-8")
    run([sys.executable, "-B", str(BACKEND_ROOT / "tools/download_source.py"), str(request_path)], timeout=timeout)
    try:
        if result_path.stat().st_size > MAX_DOWNLOAD_RESULT_BYTES:
            raise ValueError
        return json.loads(result_path.read_text(encoding="utf-8"))["metadata"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise MediaError("invalid_download_result", f"{video.name} did not return this video's details.", stage="import") from error


def video_length(repository, youtube_url):
    """How long a video is, for the page to know before a job starts. Nothing is downloaded and no job has to wait for it."""
    url = canonical_video_url(youtube_url)
    for asset_id in repository.saved_youtube_source_ids(url):
        asset = repository.get_asset(asset_id)
        if asset.provenance.provider == linked_video(url).site:  # The whole video is or was here. An upload can have another length.
            return {"duration_seconds": max(1, asset.metadata.duration_us // 1_000_000), "live": False, "title": None}
    if not _length_check.acquire(timeout=LENGTH_CHECK_SECONDS):
        raise MediaError("length_check_busy", "Another video is being checked. Try again.", stage="import", retryable=True)
    try:
        known = _lengths.get(url)
        if known and time.monotonic() - known[0] < LENGTH_KEPT_SECONDS:
            return known[1]
        with repository.store.attempt() as attempt:
            info = read_details(attempt, url, timeout=LENGTH_CHECK_SECONDS, run=run_supervised)
        duration, live = info.get("duration"), info.get("live") is True
        usable = isinstance(duration, (int, float)) and not isinstance(duration, bool) and math.isfinite(duration) and duration > 0
        found = {"duration_seconds": max(1, int(duration)) if usable and not live else None, "live": live, "title": info.get("title")}
        if found["duration_seconds"]:
            while len(_lengths) >= LENGTHS_KEPT:
                del _lengths[next(iter(_lengths))]
            _lengths[url] = time.monotonic(), found
        return found
    finally:
        _length_check.release()


def download_video(youtube_url, output_dir=None):
    """Compatibility adapter; versioned API additionally persists the asset."""
    from app.storage.asset_service import inspect_import, sha256_file
    url = canonical_youtube_url(youtube_url)
    store = AssetStore()
    output_dir = store.check(output_dir or store.root / "downloads")
    with store.attempt() as attempt, downloaded_video(attempt, url) as (path, info, _, limits, started):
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
