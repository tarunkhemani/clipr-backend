"""Private yt-dlp child. Its parent owns the deadline, process tree and directory."""
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
import shutil
import sys
from threading import Lock
from time import monotonic, sleep

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.domain.replay import ReplaySeries
from app.domain.youtube import linked_video
from app.media.errors import MediaError
from app.media.import_limits import ImportLimits, fits_full_hd
from app.media.probe import probe_media
from app.media.process import run_supervised
from app.media.video_parts import check_part, scaled_formats, shorten
from app.media.youtube import MAX_DESCRIPTION, MAX_DOWNLOAD_RESULT_BYTES, SOURCE_METADATA_FIELDS, is_live, validate_youtube_metadata
from app.providers.retry import ProviderError, error_chain, provider_error
from app.storage.repository import StoreError


# About three minutes without internet, for each piece. The parent still stops a download that stands still
# for CLIPR_YOUTUBE_DOWNLOAD_IDLE_SECONDS, and yt-dlp is not asked again when YouTube refuses.
TRIES = 10
LONGEST_WAIT = 30
DETAIL_TRIES = 6  # About a minute, before anything was downloaded.
LATE_START_US = 1_000_000  # Sound and picture of an ordinary file begin within a fraction of a second.
PART_MARGIN = .1  # The last packets of a copied part can end a little after the asked length.


def wait_seconds(n):
    """1, 2, 4, 8, 16 and then 30 seconds. yt-dlp counts the failures from 0 and names the argument itself."""
    return min(LONGEST_WAIT, 2 ** n)


def youtube_failure(error, *, transferring=False, site="YouTube"):
    from yt_dlp.networking.exceptions import CertificateVerifyError, HTTPError, TransportError
    from yt_dlp.utils import ContentTooShortError, DownloadError, ExtractorError, PostProcessingError

    chain = list(error_chain(error))
    for item in chain:
        if isinstance(item, MediaError):
            return item
        # Before the HTTP status, which only says that something was refused.
        # Kick answers the question whether this viewer is a subscriber with a refusal.
        if (isinstance(item, ExtractorError) and "subscriber-only" in item.orig_msg.casefold()
                or site == "Kick" and isinstance(item, HTTPError) and item.status in {401, 403} and item.response.url.endswith("/me")):
            return ProviderError("provider_subscribers_only",
                f"This {site} recording is only for subscribers of the channel, so Clipr cannot download it. Choose another recording or upload the video file.",
                stage="import")
    failure = provider_error(error, stage="import")
    status = failure.status_code
    code = failure.code
    if status in {401, 403}:
        message = f"{site} denied the import request. Clipr could not download the source video."
    elif status in {404, 410}:
        code = "provider_source_unavailable"
        message = (f"{site} could not supply a required part of this video. Try importing again or upload the video file."
                   if transferring else f"This {site} video is unavailable. Check that the link opens or upload the video file.")
    elif status == 429:
        message = f"{site} is limiting downloads. Clipr can retry after the waiting period."
    elif status is not None:
        message = f"{site} returned HTTP {status} during import. Try again or upload the video file."
    elif any(isinstance(item, PostProcessingError) for item in chain):
        code = "provider_media_merge_failed"
        message = f"Clipr could not assemble the downloaded {site} audio and video. Try importing again or upload the video file."
    elif any(isinstance(item, CertificateVerifyError) for item in chain):
        return ProviderError("provider_request_failed", f"Clipr could not verify the secure connection to {site}.", stage="import")
    elif (any(isinstance(item, TransportError) for item in chain)
          and any(isinstance(item, PermissionError) for item in chain)):
        return ProviderError("provider_network_blocked",
            f"This Clipr process cannot connect to {site} because its outbound network access is blocked.", stage="import")
    elif code == "provider_timeout":
        message = f"{site} stopped responding during import. Clipr can retry the download."
    elif (code == "provider_connection" or any(isinstance(item, (TransportError, ContentTooShortError, ConnectionError)) for item in chain)
            or (transferring and isinstance(error, DownloadError) and "[download] Got error:" in str(error))):
        # yt-dlp can discard the transport exception after exhausting its read retries.
        return ProviderError("provider_connection", f"The {site} transfer was interrupted before the video was complete.",
                             stage="import", retryable=True)
    elif any(isinstance(item, ExtractorError) and "requested format is not available" in item.orig_msg.lower() for item in chain):
        code = "provider_format_unavailable"
        message = f"{site} did not offer a video format Clipr could import. Upload the video file."
    elif any(isinstance(item, ExtractorError) and "confirm you're not a bot" in
             item.orig_msg.casefold().replace("’", "'") for item in chain):
        return ProviderError("provider_verification_required",
            f"{site} asked this server to verify it is human. Upload a copy of the video to find clips with your saved settings.",
            stage="import")
    elif any(isinstance(item, ExtractorError) and item.expected for item in chain):
        code = "provider_source_unavailable"
        message = f"{site} did not make this video available. Check that the link opens or upload the video file."
    elif transferring:
        message = f"The {site} download ended before Clipr received a complete video. Try importing again or upload the video file."
    else:
        message = f"Clipr could not read the video details from {site}. Try importing again or upload the video file."
    return ProviderError(code, message, stage="import", status=status, retryable=failure.retryable,
                         retry_after_us=failure.retry_after_us)


def is_hls(track):
    return (track.get("protocol") or "").startswith("m3u8")


def picture_encoding(track):
    # YouTube spells VP9 differently in WebM and HLS. Match picture size,
    # codec family, frame rate and dynamic range before comparing byte counts.
    codec = (track.get("vcodec") or "").split(".")[0]
    if not all(track.get(key) for key in ("width", "height", "fps")) or codec in {"", "none", "images"}:
        return None
    # Enhanced-bitrate playlists can be much larger than the regular encode
    # at the same resolution. yt-dlp labels these variants "Premium".
    premium = "premium" in (track.get("format_note") or "").casefold()
    return (track["width"], track["height"], round(track["fps"]), "vp9" if codec == "vp09" else codec,
            track.get("dynamic_range") or "SDR", premium)


def track_size(track, duration):
    for field in ("filesize", "filesize_approx", "tbr"):
        value = track.get(field)
        if isinstance(value, (int, float)) and value > 0:
            return value * 1000 * duration / 8 if field == "tbr" else value
    return 0


def track_kind(track):
    if track.get("vcodec") == "none":
        return "sound"
    return "picture" if track.get("acodec") == "none" else "video"


def track_shares(tracks, duration):
    """Each track's part of the whole download, from its size or from what is usual."""
    sizes = [track_size(track, duration) for track in tracks]
    if not all(sizes):
        sizes = [1 if track_kind(track) == "sound" else 9 for track in tracks]
    return [size / sum(sizes) for size in sizes]


def announced_size(tracks, formats, duration):
    """The bytes of the whole download, or 0 when the picture has no size. Sound in pieces never names its own."""
    sounds = [track_size(track, duration) for track in formats if track_kind(track) == "sound" and track.get("acodec") != "none"]
    largest = max(sounds, default=0) or 256_000 * duration / 8
    sizes = [track_size(track, duration) or (largest if track_kind(track) == "sound" else 0) for track in tracks]
    return round(sum(sizes)) if all(sizes) else 0


def source_formats(info, max_bytes, *, hls_only=False, full_hd_only=False):
    """Choose the largest usable picture that fits together with its sound."""
    if not isinstance(info, dict):
        return None
    formats = info.get("formats") or info.get("requested_formats") or ([info] if info.get("url") else [])
    duration = info.get("duration")
    if not formats or not isinstance(duration, (int, float)) or duration <= 0:
        return None

    def size(track):
        return track_size(track, duration)

    ranked = [f for f in reversed(formats) if f.get("vcodec") != "images" and not f.get("has_drm")]
    if full_hd_only:
        ranked = [f for f in ranked if f.get("vcodec") == "none" or fits_full_hd(f.get("width"), f.get("height"))]
    exact_sizes = {}
    for track in ranked:
        encoding = picture_encoding(track)
        if encoding and track.get("acodec") == "none" and track.get("filesize"):
            exact_sizes[encoding] = max(track["filesize"], exact_sizes.get(encoding, 0))

    audio = [f for f in ranked if f.get("vcodec") == "none" and f.get("acodec") != "none"]
    audio_estimate = max(map(size, audio), default=0)
    if hls_only:
        ranked = [f for f in ranked if is_hls(f)]
        audio = [f for f in audio if is_hls(f)]
    pictures = [f for f in ranked if f.get("vcodec") != "none" and 0 < (f.get("height") or 0) <= 4096
                and (f.get("width") or 0) <= 4096 and min(f.get("width") or f["height"], f["height"]) <= 2160]
    # At equal resolution and frame rate, prefer AVC/VP9 to AV1. FFmpeg builds
    # using the reference AV1 decoder can take longer than the job to read an HD source.
    def picture_priority(track):
        short_side = min(track.get("width") or track["height"], track["height"])
        codec = (track.get("vcodec") or "").split(".")[0]
        fast_decode = codec in {"h264", "avc1", "vp9", "vp09"}
        return short_side, track.get("fps") or 0, fast_decode, is_hls(track)

    pictures.sort(key=picture_priority, reverse=True)
    for picture in pictures:
        exact = exact_sizes.get(picture_encoding(picture))
        if is_hls(picture) and not picture.get("filesize") and picture.get("acodec") == "none" and exact:
            # HLS advertises peak bandwidth. Use its matching video-only encode
            # with headroom for the container; actual transfer bytes remain capped.
            estimate = (exact * 105 + 99) // 100
            picture = {**picture, "filesize_approx": min(size(picture) or estimate, estimate)}
        remaining = (max_bytes or float("inf")) - size(picture)
        if remaining < 0:
            continue
        if picture.get("acodec") != "none":
            return [picture]
        for sound in sorted(audio, key=lambda f: is_hls(f) == is_hls(picture), reverse=True):
            if (size(sound) or audio_estimate) <= remaining:
                return [picture, sound]
    return None


def part_of(info, part, url, limits):
    """The details of the video as if the chosen part were all of it, so that every limit counts the part."""
    validate_youtube_metadata(info, url, replace(limits, max_bytes=0, max_duration_seconds=0))
    start, end = check_part(*part, info["duration"])
    limits.check_duration(round((end - start) * 1_000_000))
    info = {**info, "duration": end - start, "formats": scaled_formats(info.get("formats") or [], (end - start) / info["duration"])}
    info.pop("requested_formats", None)
    return info, start, end


def copied_sound(lead, length):
    """FFmpeg's settings to copy a sound that begins `lead` seconds before its picture, without that beginning.

    The codec settings are made from the first packet that is kept, so the beginning is dropped first.
    """
    return ["-itsoffset", f"{-lead:.6f}"], ["-bsf:a", r"noise=drop=lt(pts\,0),aac_adtstoasc", "-t", f"{length:.6f}"]


def public_details(info):
    return {key: info[key][:MAX_DESCRIPTION] for key in ("title", "channel", "description") if isinstance(info.get(key), str)}


def unlisted_kick_details(ydl, info):
    """yt-dlp reads a Kick recording's title and length in the channel's list, which has only the newest 30. Kick also tells them one by one."""
    from yt_dlp.extractor.kick import KickBaseIE
    from yt_dlp.networking import Request
    from yt_dlp.networking.impersonate import ImpersonateTarget
    address = f"https://web.kick.com/api/v1/channels/{info['channel_id']}/videos/{info['id']}"
    with ydl.urlopen(Request(address, extensions={"impersonate": ImpersonateTarget()})) as response:
        record = json.loads(response.read())["data"]
    return KickBaseIE._extract_vod_metadata(record) if record.get("id") == info["id"] else {}


def start_at_zero(path, ffmpeg, limits):
    """Give a file whose clock begins late, as in pieces of a stream that carry the stream's time, a clock from zero.

    yt-dlp only does so for pieces in MPEG-TS. Otherwise the time before the first picture counts as part of the video.
    """
    try:
        late = (probe_media(path).start_us or 0) >= LATE_START_US
    except MediaError as error:
        if error.code not in {"invalid_media", "invalid_media_metadata"}:
            raise
        return  # The full check after the download names what is wrong with the file.
    if not late:
        return
    limits.check_disk(path.parent, path.stat().st_size)
    draft = path.with_name("clock-" + path.name)
    run_supervised([ffmpeg, "-v", "error", "-y", "-i", str(path), "-map", "0:v?", "-map", "0:a?", "-c", "copy", str(draft)],
                   timeout=limits.timeout_seconds)
    os.replace(draft, path)


def perform(payload, factory=None, *, synthetic_replay=False):
    import yt_dlp
    from yt_dlp.networking import Request
    from yt_dlp.networking.exceptions import HTTPError
    from yt_dlp.postprocessor.common import PostProcessor
    from yt_dlp.postprocessor.ffmpeg import FFmpegMergerPP
    from yt_dlp.utils import DownloadError
    video, limits = linked_video(payload["url"]), ImportLimits(**payload["limits"])
    site_failure = partial(youtube_failure, site=video.name)
    cookie_file = payload.get("cookie_file") if video.site == "youtube" else None  # Never for another site.
    directory = Path(payload["output_template"]).parent
    received, finished = {}, []
    tracks_seen, fractions, shares = [], {}, [1]
    reported = {}
    reported_at = announced = 0
    progress_lock = Lock()  # Pieces that arrive together report from their own threads.
    progress_path = payload.get("progress_path")
    sound_path = Path(payload["sound_path"]) if payload.get("sound_path") else None
    whole_sound = None
    part = payload.get("part")
    lead = length = 0  # Of a part: how much earlier its sound begins than its picture, and how long both are together.

    def hand_over(event):
        """Give the parent its own copy of the sound, once the picture really arrives.

        If the site refuses the picture, other tracks are taken, and their sound can differ.
        """
        nonlocal sound_path, whole_sound
        kind = track_kind(event.get("info_dict") or {})
        if kind == "sound" and event.get("status") == "finished":
            whole_sound = event.get("filename")
        elif kind == "picture" and whole_sound and event.get("downloaded_bytes"):
            draft = sound_path.with_suffix(".tmp")
            try:
                if not sound_path.exists():  # An earlier try of this download may have left one that is being read.
                    limits.check_disk(directory, Path(whole_sound).stat().st_size)
                    if part:
                        before, after = copied_sound(lead, length)
                        run_supervised([payload["ffmpeg"], "-v", "error", "-y", *before, "-i", whole_sound, "-map", "0:a:0", "-c", "copy",
                                        *after, "-f", "matroska", str(draft)])
                    else:
                        shutil.copyfile(whole_sound, draft)
                    os.replace(draft, sound_path)
            except (OSError, MediaError):
                draft.unlink(missing_ok=True)  # The sound is then transcribed after the download, as usual.
            sound_path = None

    def report(event, key):
        nonlocal reported, reported_at
        if key not in tracks_seen:
            tracks_seen.append(key)  # yt-dlp fetches the chosen tracks one after another.
        piece, pieces = event.get("fragment_index"), event.get("fragment_count")
        total = event.get("total_bytes") or event.get("total_bytes_estimate")
        done = event.get("status") == "finished"
        if done:
            fractions[key] = 1
        elif pieces and piece is not None:
            # Count pieces first. When their sizes are not stated, yt-dlp's
            # estimate equals the bytes received, which looks like a finished file.
            fractions[key] = min(1, piece / pieces)
        elif total and total > 0:
            fractions[key] = min(1, received[key] / total)
        percent = min(99, int(100 * sum(share * fractions.get(name, 0) for share, name in zip(shares, tracks_seen)) + 1e-6))
        percent = max(percent, reported.get("percent", 0))
        value = {"percent": percent, "track": track_kind(event.get("info_dict") or {}), "bytes": announced}
        if pieces and piece is not None and not done:
            value.update(piece=min(piece, pieces), pieces=pieces)
        now = monotonic()
        if value != reported and (not reported or done or now - reported_at >= 1):
            try:
                Path(progress_path).write_text(json.dumps(value), encoding="ascii")
            except OSError:
                pass  # Only the page's count is late. The next piece writes it again.
            reported, reported_at = value, now

    def progress(event):
        with progress_lock:
            observe(event)

    def observe(event):
        key = event.get("filename") or event.get("tmpfilename")
        if key:
            received[key] = max(received.get(key, 0), event.get("downloaded_bytes") or 0)
            limits.check_bytes(sum(received.values()))
            if progress_path:
                report(event, key)
            if sound_path:
                hand_over(event)
        limits.check_disk(directory)

    class CaptureResult(PostProcessor):
        def run(self, info):
            finished.append(info["filepath"])
            return [], info

    class QuietLogger:
        def debug(self, message): pass
        def warning(self, message): pass
        def error(self, message): pass

    transferring = False
    http_failures = {}

    class PartMerger(FFmpegMergerPP):
        """Join the picture and the sound of a part. Their pieces can begin at different moments."""
        def run_ffmpeg_multiple_files(self, input_paths, out_path, opts, **kwargs):
            before, after = copied_sound(lead, length)
            return self.real_run_ffmpeg([(input_paths[0], []), (input_paths[1], before)],
                [(out_path, ["-c", "copy", "-map", "0:v:0", "-map", "1:a:0", *after])], **kwargs)

    class SourceDownloader(factory or yt_dlp.YoutubeDL):
        def run_pp(self, pp, info):
            files, tracks = info.get("__files_to_merge"), info.get("requested_formats")
            if isinstance(pp, FFmpegMergerPP) and files and tracks and track_kind(tracks[0]) == "sound":
                # The finished file has its picture first, whichever track was fetched first.
                files, tracks = files[::-1], tracks[::-1]
                info = {**info, "__files_to_merge": files, "requested_formats": tracks}
            if part and isinstance(pp, FFmpegMergerPP):
                pp = PartMerger(self)
            return super().run_pp(pp, info)

        def urlopen(self, request):
            try:
                return super().urlopen(request)
            except HTTPError as error:
                # Metadata extraction can try alternate endpoints. For selected media,
                # leave range negotiation (416) and ordinary transfer retries to yt-dlp.
                if transferring and error.status != 416:
                    failure = http_failures[error.status] = site_failure(error, transferring=True)
                    if not failure.retryable or error.status == 429 or failure.retry_after_us is not None:
                        error.close()
                        raise failure from error
                raise

    source_format = "bestvideo[height<=4096][width<=?4096]+bestaudio/best[height<=4096][width<=?4096]"
    if sound_path:
        source_format = "bestaudio+bestvideo[height<=4096][width<=?4096]/" + source_format
    options = {"format": source_format, "outtmpl": payload["output_template"],
               "js_runtimes": {"deno": {}, "node": {}}, "skip_unavailable_fragments": False,
               "merge_output_format": "mp4/mkv", "noplaylist": True, "quiet": True, "no_warnings": True,
               "logger": QuietLogger(), "ffmpeg_location": payload["ffmpeg"], "cachedir": False,
               "socket_timeout": 15, "retries": TRIES, "fragment_retries": TRIES, "extractor_retries": 0,
               "retry_sleep_functions": {"http": wait_seconds, "fragment": wait_seconds},
               "file_access_retries": 0, "concurrent_fragment_downloads": payload.get("pieces", 1),
               "max_filesize": limits.max_bytes or None, "progress_hooks": [progress], "overwrites": False,
               "postprocessor_args": {"ffmpeg": ["-threads", "2"]}}
    def downloader(params, *, cookies=True):
        if cookies and cookie_file:
            # yt-dlp writes its jar on close. Keep it out of shared media and
            # give each attempt (including the playlist retry) a fresh stream.
            from io import StringIO
            jar = StringIO(Path(cookie_file).read_text(encoding="utf-8-sig"))
            params = {**params, "cookiefile": jar}
        return SourceDownloader(params)

    def ask_details(ydl):
        info = with_retries(lambda: ydl.extract_info(payload["url"], download=False))
        if video.site == "twitch" and isinstance(info, dict) and info.get("uploader"):
            info = {**info, "channel": info["uploader"]}  # Twitch names the streamer only there.
        if video.site == "kick" and isinstance(info, dict) and info.get("channel_id") and info.get("duration") is None:
            try:
                info = {**info, **with_retries(lambda: unlisted_kick_details(ydl, info))}
            except Exception:
                pass  # Without a length the video is refused, with a message of its own.
        return info

    def only_the_part(ydl, tracks):
        """Give each track a playlist with the pieces of the part, which yt-dlp then reads instead of the full one."""
        nonlocal lead, length

        def playlist(track):
            def read():
                with ydl.urlopen(Request(track["url"], headers=track.get("http_headers") or {})) as response:
                    return response.read().decode("utf-8", "replace"), response.url
            return with_retries(read)

        picture, *sounds = sorted(tracks, key=lambda track: track_kind(track) == "sound")
        longest = max(1, limits.max_duration_seconds - PART_MARGIN) if limits.max_duration_seconds else 0
        # With its own sound nothing is cut afterwards, so the pieces themselves must stay within the limit.
        kept = shorten(*playlist(picture), start, end, longest=0 if sounds else longest)
        changed = [{**picture, "hls_media_playlist_data": kept.text}]
        length = kept.end - kept.start
        for sound in sounds:
            # The picture begins with a piece. With the sound cut to it, the part can also end where it was chosen.
            until = min(end, kept.end)
            if longest:
                until = min(until, kept.start + longest)
            heard = shorten(*playlist(sound), kept.start, until)
            lead, length = max(0, kept.start - heard.start), until - kept.start
            changed.append({**sound, "hls_media_playlist_data": heard.text})
        return changed, {"start": kept.start, "end": kept.start + length, "video_duration": whole_duration}

    def download(ydl, info, tracks):
        nonlocal transferring, shares, announced
        tracks_seen.clear()
        fractions.clear()
        formats = info.get("formats") or []
        preflight = {**info, "requested_formats": tracks} if tracks else info
        validate_youtube_metadata(preflight, payload["url"], limits)
        # Only an explicitly injected fixture can supply replay data. The
        # downloader entry point always uses the default extractor settings.
        heatmap = info.get("heatmap") if synthetic_replay and factory is not None else None
        video_id, duration = info["id"], info["duration"]
        chosen = tracks or info.get("requested_formats") or [info]
        if payload.get("sound_path"):
            chosen = sorted(chosen, key=lambda track: track_kind(track) != "sound")
        shares = track_shares(chosen, duration)
        if limits.full_hd_only and not tracks:
            raise StoreError("youtube_format_unavailable",
                f"{video.name} did not offer a video with audio at 1080p or lower within the import limits.", 422, stage="import")
        if part:
            if not tracks:
                raise StoreError("youtube_format_unavailable",
                    f"{video.name} did not offer this video in pieces, so Clipr cannot fetch only a part of it.", 422, stage="import")
            http_failures.clear()
            transferring = True
            try:
                tracks, taken = only_the_part(ydl, tracks)
            except MediaError:
                raise
            except Exception as error:
                raise site_failure(error, transferring=True) from error
        if tracks:
            info = {**info, "formats": tracks}
            info.pop("requested_formats", None)  # yt-dlp reselects from these tracks before transfer.
        if payload.get("details_path"):
            details = Path(payload["details_path"])
            draft = details.with_suffix(".tmp")
            draft.write_text(json.dumps(public_details(info)), encoding="utf-8")
            os.replace(draft, details)
        ydl.add_post_processor(CaptureResult(ydl), when="after_move")
        if progress_path:
            announced = announced_size(tracks or info.get("requested_formats") or [info], formats, duration)
            Path(progress_path).write_text(json.dumps({"percent": 0, "track": "video", "bytes": announced}), encoding="ascii")
        http_failures.clear()
        transferring = True
        try:
            processed = ydl.process_ie_result(info, download=True)
        except MediaError:
            raise
        except Exception as error:
            # The native downloader reduces exhausted HTTP retries to a string.
            # Attach only the matching, actually observed response from this request.
            for status, failure in http_failures.items():
                if isinstance(error, DownloadError) and f"Got error: HTTP Error {status}:" in str(error):
                    raise failure from error
            raise site_failure(error, transferring=True) from error
        if len(finished) != 1:
            raise StoreError("invalid_download_result", f"{video.name} did not finish exactly one media file.", 502)
        start_at_zero(Path(finished[0]), payload["ffmpeg"], limits)
        metadata = {key: processed.get(key) for key in SOURCE_METADATA_FIELDS}
        if isinstance(metadata["description"], str):
            metadata["description"] = metadata["description"][:MAX_DESCRIPTION]
        if part:
            metadata.update(duration=taken["end"] - taken["start"], part=taken)
        result = {"filepath": finished[0], "metadata": metadata}
        if heatmap is not None and metadata["id"] == video_id and (part or metadata["duration"] == duration):
            # Of a part, too, the graph keeps the times of the whole video.
            replay = ReplaySeries.from_heatmap(heatmap, video_id=video_id,
                duration_us=round((whole_duration if part else duration) * 1_000_000))
            if replay is not None:
                metadata["synthetic_replay"] = replay.model_dump(mode="json")
                if len(json.dumps(result)) > MAX_DOWNLOAD_RESULT_BYTES:
                    del metadata["synthetic_replay"]
        return result

    def with_retries(ask):
        for failures in range(DETAIL_TRIES + 1):
            try:
                return ask()
            except Exception as error:
                failure = site_failure(error)
                # Only a lost connection. An answer from the site, also a refusal, is not repeated here.
                if getattr(failure, "code", None) != "provider_connection" or failures >= DETAIL_TRIES:
                    raise
            sleep(wait_seconds(failures))

    with downloader(options) as ydl:
        info = ask_details(ydl)
        if payload.get("details_only"):
            return {"metadata": {**public_details(info), "duration": info.get("duration"), "live": is_live(info)}}
        if part:
            whole_duration = info.get("duration") if isinstance(info, dict) else None
            info, start, end = part_of(info, part, payload["url"], limits)
        # Direct streams are far too slow to begin in the middle.
        tracks = source_formats(info, limits.max_bytes, hls_only=bool(part), full_hd_only=limits.full_hd_only)
        try:
            if tracks or not (part and cookie_file):
                return download(ydl, info, tracks)
            playlists = None
        except ProviderError as error:
            # Some advertised direct streams refuse the media request. Retry
            # once with complete playlists in a distinct path owned by this attempt.
            if error.status_code != 403 or not tracks or all(is_hls(track) for track in tracks):
                raise
            playlists = source_formats(info, limits.max_bytes, hls_only=True, full_hd_only=limits.full_hd_only)
            if not playlists:
                raise
    if not playlists:
        # With cookies YouTube can offer direct streams only, and without them also playlists.
        with downloader(options, cookies=False) as ydl:
            try:
                info, start, end = part_of(ask_details(ydl), part, payload["url"], limits)
                tracks = source_formats(info, limits.max_bytes, hls_only=True, full_hd_only=limits.full_hd_only)
            except Exception:
                tracks = None  # The answer with cookies says more than a refusal without them.
            return download(ydl, info, tracks)
    with downloader({**options, "outtmpl": str(directory / "playlist-%(ext)s")}) as ydl:
        return download(ydl, info, playlists)


def main():
    from yt_dlp.utils import DownloadError

    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        result = perform(payload)
    except Exception as error:
        try:
            site = linked_video(payload["url"]).name
        except (KeyError, ValueError):
            site = "YouTube"
        failure = youtube_failure(error, site=site)
        status = failure.status_code if isinstance(failure, ProviderError) else getattr(failure, "status", 422)
        cause = next((item for item in error_chain(error) if not isinstance(item, (MediaError, DownloadError))), error)
        result = {"error": {**failure.public(), "stage": "import", "status": status}, "cause": type(cause).__name__}
    Path(payload["result_path"]).write_text(json.dumps(result), encoding="utf-8")
    return 1 if "error" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())
