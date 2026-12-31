"""Validated import/publication and database-only artifact resolution."""
from collections import OrderedDict
import os
import threading
import time
from time import monotonic, sleep, time_ns
from dataclasses import asdict, dataclass
from pathlib import Path
import sqlalchemy as sa
from sqlalchemy.exc import SQLAlchemyError

from app.core.settings import get_settings
from app.domain.base import new_id, utc_now
from app.domain.clip_evidence import ADAPTER_VERSIONS, EvidenceFixture, EvidenceSource
from app.domain.records import Asset, MediaMetadata, Provenance
from app.domain.replay import ReplaySeries, replay_peaks
from app.domain.video_background import video_background
from app.domain.youtube import SITE_NAMES, linked_part, linked_video, part_link
from app.media.assets import sha256_file
from app.media.errors import MediaError
from app.media.probe import LIGHT_CHECK_FROM_US, check_media, probe_media, validate_image, validate_media
from app.media.import_limits import ImportLimits
from app.media.video_parts import check_part_upload
from app.storage.repository import StoreError
from app.storage import tables as t
from app.storage.resource_service import bounded_operation

MAX_IMPORT_BYTES = 512 * 1024 * 1024
VALIDATOR_VERSION = "probe-decode-sha256-v1"
# All packets and sound were read, but only samples of the picture were decoded.
LIGHT_VALIDATOR_VERSION = "packets-sound-samples-sha256-v1"
SOURCE_VALIDATORS = (VALIDATOR_VERSION, LIGHT_VALIDATOR_VERSION)
FRAME_MAP_VALIDATOR_VERSION = "frame-map-schema-sha256-v1"
RAW_SPEECH_VALIDATOR_VERSION = "provider-body-sha256-v1"
PLAYBACK_VALIDATOR_VERSION = "playback-schema-sha256-v1"
SHOT_MAP_VALIDATOR_VERSION = "shot-map-schema-sha256-v1"
CAPTION_SIDECAR_VALIDATOR_VERSION = "caption-sidecar-sha256-v1"
ASSET_VALIDATORS = {*SOURCE_VALIDATORS, FRAME_MAP_VALIDATOR_VERSION, RAW_SPEECH_VALIDATOR_VERSION,
                    PLAYBACK_VALIDATOR_VERSION, SHOT_MAP_VALIDATOR_VERSION, CAPTION_SIDECAR_VALIDATOR_VERSION}
IMPORT_FORMATS = ("mov", "matroska", "avi", "mp3", "wav", "flac", "ogg", "aac")


@dataclass(frozen=True)
class PreparedImport:
    temporary: Path
    asset: Asset
    suffix: str
    limits: ImportLimits
    started: float


def inspect_asset(path, *, image=False, require_audio=False, limits=None, started=None, checks=None):
    """Pass a list as `checks` to allow the light check. It receives the version of the check that was done."""
    if image:
        from PIL import Image
        width, height = validate_image(path)
        with Image.open(path) as decoded:
            media_type = Image.MIME.get(decoded.format, "application/octet-stream")
        return MediaMetadata(kind="image", width=width, height=height), media_type
    required = ("video", "audio") if require_audio else ()
    if limits:
        probe = probe_media(path, required=required, allowed_formats=IMPORT_FORMATS, timeout=min(30, limits.remaining(started)))
        limits.check_duration(probe.duration_us)
        for stream in probe.streams:
            if stream.kind == "video" and not stream.attached_picture:
                limits.check_picture(stream.width, stream.height)
        if any(s.width and s.width * s.height > 33_554_432 for s in probe.streams):
            raise StoreError("import_dimensions", "Import exceeds the supported 8K image area.", 413)
        from app.media.import_progress import IMPORT_CHECK_FROM, IMPORT_CHECK_SHARE
        from app.providers.usage import current_recorder
        recorder = current_recorder()
        light = (checks is not None and get_settings().import_check == "light" and probe.video
                 and probe.duration_us > LIGHT_CHECK_FROM_US)
        progress, done, share = None, 0, 50 if light else 100  # The other half shows a full check, if one follows.
        if recorder and recorder.claim.stage == "import":
            last_percent = 0
            def progress(line):
                nonlocal last_percent
                key, _, value = line.strip().partition("=")
                if key == "out_time_us" and value.isdecimal():
                    percent = done + share * min(probe.duration_us, int(value)) // probe.duration_us
                    if percent >= last_percent + 2:
                        recorder.report_progress(IMPORT_CHECK_FROM + IMPORT_CHECK_SHARE * percent / 100)
                        last_percent = percent
        options = {"required": required, "allowed_formats": IMPORT_FORMATS, "metadata": probe,
                   **({"progress": progress} if progress else {})}
        if light and check_media(path, timeout=limits.remaining(started), **options):
            checks.append(LIGHT_VALIDATOR_VERSION)
        else:
            if light:
                from app.core.observability import log_event
                log_event("import_full_check", stage="import", outcome="started")
                done = 50
            validate_media(path, timeout=limits.remaining(started), **options)
    else:
        probe = validate_media(path, required=required)
    return media_record(probe)


def media_record(probe):
    video = probe.video
    if not video and not probe.audio:
        raise StoreError("unsupported_media", "Import a video, image or audio file.")

    def ratio(value):
        return {"numerator": value.numerator, "denominator": value.denominator} if value else None

    streams = []
    for stream in probe.streams:
        record = asdict(stream)
        for key in ("sample_aspect_ratio", "frame_rate", "nominal_frame_rate", "time_base"):
            record[key] = ratio(record[key])
        streams.append(record)

    metadata = MediaMetadata(kind="video" if video else "audio", duration_us=probe.duration_us,
        width=video.width if video else None, height=video.height if video else None,
        frame_rate=ratio(video.frame_rate) if video else None, sample_aspect_ratio=ratio(video.sample_aspect_ratio) if video else None,
        rotation=video.rotation if video else None, has_audio=probe.audio is not None, format_name=probe.format_name, start_us=probe.start_us, streams=streams)
    formats = set(probe.format_name.split(","))
    if "mp4" in formats:
        media_type = "video/mp4" if video else "audio/mp4"
    elif "matroska" in formats:
        media_type = "video/x-matroska" if video else "audio/x-matroska"
    elif "wav" in formats:
        media_type = "audio/wav"
    elif "mp3" in formats:
        media_type = "audio/mpeg"
    else:
        media_type = "application/octet-stream"
    return metadata, media_type


def inspect_import(path, limits, started, checks=None):
    """Only content selects the decoder; extension/MIME never select a format."""
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(path) as decoded:
            image_format = decoded.format
            if decoded.width * decoded.height > 33_554_432:
                raise StoreError("import_dimensions", "Import exceeds the supported 8K image area.", 413)
    except UnidentifiedImageError:
        image_format = None
    except (OSError, Image.DecompressionBombError) as error:
        raise StoreError("invalid_image", "The image could not be decoded.") from error
    if image_format:
        if image_format not in {"PNG", "JPEG", "WEBP"}:
            raise StoreError("unsupported_media", "Supported image formats are PNG, JPEG and WebP.")
        metadata, media_type = inspect_asset(path, image=True)
        suffix = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}[image_format]
    else:
        metadata, media_type = inspect_asset(path, limits=limits, started=started, checks=checks)
        formats = set(metadata.format_name.split(","))
        suffix = next((extension for kind, extension in (("mp4", ".mp4"), ("matroska", ".mkv"),
            ("avi", ".avi"), ("mp3", ".mp3"), ("wav", ".wav"), ("flac", ".flac"), ("ogg", ".ogg"), ("aac", ".aac")) if kind in formats), None)
        if suffix is None:
            raise StoreError("unsupported_media", "Choose a supported video, audio or image file.")
        if "matroska" in formats:
            with open(path, "rb") as source:
                header = source.read(4096)
            if b"\x42\x82\x84webm" in header:
                suffix = ".webm"
                media_type = "video/webm" if metadata.kind == "video" else "audio/webm"
    limits.remaining(started)
    return metadata, media_type, suffix


def _file_signature(path, info):
    changed = info.st_ctime_ns
    if os.name == "nt":
        # Windows st_ctime is creation time. FILE_BASIC_INFO also exposes
        # ChangeTime, which changes even when a writer restores LastWriteTime.
        import ctypes
        import msvcrt
        basic = (ctypes.c_int64 * 5)()
        with open(path, "rb") as stream:
            handle = ctypes.c_void_p(msvcrt.get_osfhandle(stream.fileno()))
            if not ctypes.windll.kernel32.GetFileInformationByHandleEx(
                    handle, 0, ctypes.byref(basic), ctypes.sizeof(basic)):
                return None
        if basic[3] <= 0:
            return None  # This disk does not record changes.
        changed = (basic[3] - 116_444_736_000_000_000) * 100  # From 100 ns since 1601 to ns since 1970.
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, changed


class FileChecks:
    """Files whose checksum was read and that have not changed since: same place, size, times and identity."""
    KEEP, SECONDS = 4096, 6 * 60 * 60  # Reading again now and then still finds a silent disk fault.
    SETTLE_NS, WAIT_FROM_BYTES = 100_000_000, 16 * 1024 * 1024

    def __init__(self):
        self._known, self._lock = OrderedDict(), threading.Lock()
        self._reading = [threading.Lock() for _ in range(16)]  # Two requests for one long video read it once.

    def matches(self, path, expected, info):
        with self._reading[hash(str(path)) % len(self._reading)]:
            with self._lock:
                known = self._known.get(str(path))
            if (known and known[0] == expected and monotonic() - known[2] < self.SECONDS
                    and known[1] == _file_signature(path, info)):
                return True
            return self.read(path, info) == expected

    def read(self, path, info=None):
        """The checksum of the file now, or None when the file changed while it was read."""
        path = Path(path)
        info = info or path.stat()
        signature = _file_signature(path, info)
        if signature is None:
            return sha256_file(path)
        # Clocks move in steps, so a second change right after the first can carry the same time.
        # Wait that long for a big file. A small one is just read again next time.
        young = self.SETTLE_NS - (time_ns() - signature[-1])
        if 0 < young <= self.SETTLE_NS and info.st_size >= self.WAIT_FROM_BYTES:
            sleep(young / 1e9)
            young = 0
        checksum = sha256_file(path)
        if _file_signature(path, path.stat()) != signature:
            return None
        if young <= 0:
            with self._lock:
                self._known[str(path)] = checksum, signature, monotonic()
                self._known.move_to_end(str(path))
                while len(self._known) > self.KEEP:
                    self._known.popitem(last=False)
        return checksum


_process_checks = FileChecks()


class AssetService:
    def __init__(self, repository, *, reuse_checkpoint_hashes=False):
        self.repository, self.store = repository, repository.store
        # One memory for the whole program. Switched off, only a walk through saved checkpoints remembers.
        self._checks = _process_checks if get_settings().reuse_file_checks else FileChecks() if reuse_checkpoint_hashes else None
        self.early = None  # What a job can do while its picture is still on its way: see `head_start`.
        self.video_details = None  # What the site said about the last video this service downloaded.
        self.video_part = None  # Where that download really begins and ends, when it is only a part of its video.

    def _record(self, path, metadata, media_type, provenance, *, validator_version=VALIDATOR_VERSION):
        now = utc_now()
        checksum = (self._checks.read(path) if self._checks else None) or sha256_file(path)
        return Asset(id=new_id(), sha256=checksum, size_bytes=Path(path).stat().st_size,
                     metadata=metadata, media_type=media_type, provenance=provenance, created_at=now,
                     validated_at=now, validator_version=validator_version,
                     retain_original=provenance.origin != "derived")

    @bounded_operation("import", resource="import", busy_code="imports_busy")
    def import_stream(self, stream, filename=None):
        limits, started = ImportLimits.configured(), time.monotonic()
        with self.store.attempt() as attempt:
            temporary = attempt.path(".bin")
            size = 0
            with open(temporary, "xb") as output:
                while chunk := stream.read(1024 * 1024):
                    size += len(chunk)
                    limits.check_bytes(size)
                    limits.check_disk(attempt.directory, len(chunk))
                    limits.remaining(started)
                    output.write(chunk)
            return self.import_owned(attempt, temporary, filename, limits=limits, started=started)

    @bounded_operation("import")
    def import_source_path(self, path):
        """Compatibility path import: reuse byte-identical, validated originals."""
        path = Path(path)
        ImportLimits.configured().check_bytes(path.stat().st_size)
        existing = self.repository.find_source_asset(sha256_file(path))
        if existing:
            return self.resolve(existing.id)[0]
        with path.open("rb") as stream:
            return self.import_stream(stream, path.name)

    @bounded_operation("import", resource="import", busy_code="imports_busy")
    def import_owned(self, attempt, temporary, filename=None, *, limits=None, started=None, provenance=None, require_video=False):
        prepared = self.prepare_import(attempt, temporary, filename, limits=limits, started=started,
                                       provenance=provenance, require_video=require_video)
        if provenance and provenance.origin == "upload" and (part := linked_part(provenance.source_identity)):
            check_part_upload(prepared.asset.metadata.duration_us, part)
        return self.publish_import(attempt, prepared)

    def prepare_import(self, attempt, temporary, filename=None, *, limits=None, started=None, provenance=None, require_video=False):
        limits, started = limits or ImportLimits.configured(), started if started is not None else time.monotonic()
        temporary = attempt.owned(temporary)
        limits.check_bytes(temporary.stat().st_size)
        if not temporary.stat().st_size:
            raise StoreError("empty_upload", "The uploaded file is empty.")
        checks = []
        metadata, media_type, suffix = inspect_import(temporary, limits, started, checks)
        if require_video and metadata.kind != "video":
            raise StoreError("no_video", "Choose a file containing a video stream.")
        name = filename.replace("\\", "/").rsplit("/", 1)[-1][:255] if filename else None
        asset = self._record(temporary, metadata, media_type, provenance or Provenance(origin="upload", original_name=name),
                             validator_version=checks[0] if checks else VALIDATOR_VERSION)
        return PreparedImport(temporary, asset, suffix, limits, started)

    def publish_import(self, attempt, prepared, *, connection=None):
        temporary, asset, limits, started = prepared.temporary, prepared.asset, prepared.limits, prepared.started
        destination = self.import_destination(prepared)
        def validate(path):
            if not self._matches_hash(path, asset.sha256, path.stat()):
                raise StoreError("asset_changed", "Import changed during validation.", 409)
            limits.remaining(started)
        self.store.publish(attempt, temporary, destination, validate=validate)
        try:
            return self.repository.register_asset(asset, destination, connection=connection)
        except BaseException:
            self.discard_unregistered_import(prepared)
            raise

    def import_destination(self, prepared):
        return self.store.check(self.store.root / "uploads" / f"{prepared.asset.id}{prepared.suffix}")

    def discard_unregistered_import(self, prepared):
        """An error is not proof of rollback: a committed source must survive."""
        destination = self.import_destination(prepared)
        try:
            with self.repository.engine.connect() as connection:
                registered = connection.execute(sa.select(t.assets.c.id).where(t.assets.c.id == prepared.asset.id)).first()
            if registered is not None:
                return False
            destination.unlink(missing_ok=True)
            return True
        except (SQLAlchemyError, OSError):
            # Unknown commit/cleanup outcome: preserve the owned file for
            # recovery and later reference-aware retention, never guess.
            return False

    def register_legacy_output(self, path, kind, legacy_id, item=0):
        from app.media.assets import safe_id
        safe_id(legacy_id)
        if kind not in {"clip", "short"} or not isinstance(item, int) or (kind == "clip" and not 1 <= item <= 1000) or (kind == "short" and item != 0):
            raise StoreError("invalid_alias", "Invalid legacy artifact reference.")
        path = self.store.check(path)
        metadata, media_type = inspect_asset(path, require_audio=kind == "short")
        if metadata.kind != "video":
            raise StoreError("invalid_export", "Legacy outputs must be videos.")
        record = self._record(path, metadata, media_type, Provenance(origin="legacy_output"))
        return self.repository.register_asset(record, path, alias=(kind, legacy_id, item))

    @bounded_operation("youtube_import", resource="import", busy_code="imports_busy")
    def import_youtube(self, youtube_url, *, allow_fallback=True):
        from app.core.settings import get_settings
        from app.media.youtube import canonical_source_link, download_commons_copy, downloaded_video, head_start, source_validation
        from app.providers.retry import ProviderError

        # Sources are matched by their whole link, so the part stays in it. The site is only asked for the video.
        link = canonical_source_link(youtube_url)
        video, part = linked_video(link), linked_part(link)
        url = video.url
        started = time.monotonic()
        try:
            with (self.store.attempt() as attempt, head_start(self.store, self.early),
                  downloaded_video(attempt, url, **({"part": part} if part else {})) as (path, info, canonical, limits, validation_started)):
                asset = self.import_owned(attempt, path, limits=limits, started=validation_started, require_video=True,
                    provenance=Provenance(origin="provider", provider=video.site, source_identity=part_link(canonical, part)))
                if part:
                    taken = info["part"]
                    self.video_part = {f"{name}_us": round(taken[name] * 1_000_000) for name in ("start", "end", "video_duration")}
                self._save_replay_fixture(attempt, asset, info.get("synthetic_replay"), self.video_part)
                self.video_details = video_background(info.get("title"), info.get("channel"), info.get("description"))
                return asset
        except ProviderError as error:
            if not allow_fallback or error.code != "provider_verification_required":
                raise
            settings = get_settings()
            limits = ImportLimits.configured(youtube=True)
            if settings.reuse_saved_youtube_sources:
                saved = self._saved_youtube_source(link, limits)
                if saved is not None:
                    return saved
            if settings.youtube_commons_fallback and video.site == "youtube" and not part:  # The copy there is always the whole video.
                with self.store.attempt() as attempt:
                    result = download_commons_copy(attempt, url, limits, started)
                    if result is not None:
                        path, source = result
                        provenance = Provenance(origin="provider", provider="wikimedia_commons", source_identity=url,
                                                original_name=source.title.removeprefix("File:")[:255], license=source.license)
                        with source_validation(limits) as (checks, validation_started):
                            prepared = self.prepare_import(attempt, path, require_video=True, limits=checks,
                                                           started=validation_started, provenance=provenance)
                            if not prepared.asset.metadata.has_audio:
                                raise StoreError("commons_audio_missing", "The Wikimedia Commons copy has no audio track. Upload the original video to continue.", 422, stage="import")
                            # Commons durations can be rounded to whole seconds.
                            if abs(prepared.asset.metadata.duration_us - source.duration_us) > 1_000_000:
                                raise StoreError("commons_duration_mismatch", "The video duration differs from its Wikimedia Commons record.", 422, stage="import")
                            return self.publish_import(attempt, prepared)
            raise

    def fetch_details(self, youtube_url):
        """Title, channel and description of a video that is already here. Without them the job goes on."""
        from app.media.youtube import read_details
        try:
            with self.store.attempt() as attempt:
                info = read_details(attempt, youtube_url)
        except MediaError as error:
            if error.code == "process_cancelled":
                raise
            from app.core.observability import log_event
            log_event("youtube_details_unavailable", stage="import", code=error.code, outcome="skipped")
            return None
        return video_background(info.get("title"), info.get("channel"), info.get("description"))

    def _save_replay_fixture(self, attempt, asset, replay, part=None):
        if part and isinstance(replay, ReplaySeries):
            replay = replay.cut(part["start_us"], asset.metadata.duration_us)
        if (not isinstance(replay, ReplaySeries) or asset.metadata.duration_us != replay.duration_us
                or (asset.provenance.source_identity or "").partition("#")[0] != f"https://www.youtube.com/watch?v={replay.video_id}"):
            return
        observations = replay_peaks(replay)
        if not observations:
            return
        adapter = "youtube_replay"
        fixture = EvidenceFixture(source=EvidenceSource.for_asset(asset, video_id=replay.video_id),
            adapter_version=ADAPTER_VERSIONS[adapter], access="synthetic", retention="job",
            availability="available", observations=observations)
        try:
            destination = self.store.check(self.store.root / "clip-evidence" / adapter / f"{asset.id}.json")
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(attempt.path(".json"))
            temporary.write_text(fixture.model_dump_json(), encoding="utf-8")
            temporary.replace(self.store.check(destination))
        except (OSError, MediaError):
            from app.core.observability import log_event
            log_event("synthetic_replay_fixture_unavailable", stage="import", asset_id=asset.id, outcome="skipped")

    def interrupted_youtube_source(self, job_id, url):
        """Only recover registered originals published by this job before it lost its lease."""
        paths, assets = t.execution_paths, t.assets
        query = (sa.select(assets.c.id).join(paths, paths.c.path == assets.c.storage_key)
                 .where(paths.c.execution_id == job_id, paths.c.directory.is_(False),
                        assets.c.record["provenance"]["source_identity"].as_string() == url,
                        assets.c.record["provenance"]["provider"].as_string().in_(SITE_NAMES),
                        assets.c.record["provenance"]["origin"].as_string() == "provider",
                        assets.c.record["metadata"]["kind"].as_string() == "video",
                        assets.c.record["validator_version"].as_string().in_(SOURCE_VALIDATORS))
                 .order_by(assets.c.record["created_at"].as_string().desc()))
        with self.repository.engine.connect() as connection:
            candidates = connection.execute(query).scalars().all()
        return self._validated_youtube_source(candidates, ImportLimits.configured(youtube=True))

    def _saved_youtube_source(self, url, limits):
        return self._validated_youtube_source(self.repository.saved_youtube_source_ids(url), limits)

    def _validated_youtube_source(self, candidates, limits):
        from app.core.observability import log_event
        for asset_id in candidates:
            try:
                asset, _ = self.resolve(asset_id)
                limits.check_bytes(asset.size_bytes)
                limits.check_duration(asset.metadata.duration_us)
                limits.check_picture(asset.metadata.width, asset.metadata.height)
            except StoreError as unavailable:
                if unavailable.code in {"asset_missing", "asset_changed", "asset_expired", "import_too_large", "import_too_long", "import_resolution_limit"}:
                    continue
                raise
            log_event("youtube_saved_source_reused", stage="import", asset_id=asset.id, outcome="completed")
            return asset
        return None

    def resolve(self, asset_id, *, connection=None):
        if connection is None:
            asset, path = self.repository.asset_path(asset_id)
        else:
            asset, key = self.repository._asset(connection, asset_id)
            from app.storage.retention_service import assert_available
            assert_available(self.repository, connection, asset_id)
            path = self.repository._path(key)
            if not path.is_file():
                raise StoreError("asset_missing", "The stored asset is missing. Reimport the original.", 404)
        path = self.store.check(path)
        try:
            info = path.stat()
            valid = (asset.validator_version in ASSET_VALIDATORS and info.st_size == asset.size_bytes
                     and self._matches_hash(path, asset.sha256, info))
        except FileNotFoundError as error:
            raise StoreError("asset_missing", "The stored asset is missing. Reimport the original.", 404) from error
        if not valid:
            raise StoreError("asset_changed", "The artifact no longer matches its validated bytes. Reimport it.", 409)
        return asset, self.store.check(path)

    def _matches_hash(self, path, expected, info):
        return self._checks.matches(path, expected, info) if self._checks else sha256_file(path) == expected

    def discard_unregistered_asset(self, asset, path):
        """A lost commit acknowledgement cannot authorize deleting a checkpoint."""
        path = self.store.check(path)
        if path.stem != asset.id or path.parent.name not in {"uploads", "downloads", "clips", "shorts"}:
            raise StoreError("unowned_temporary_path", "Only this newly generated artifact can be discarded.")
        try:
            with self.repository.engine.connect() as connection:
                registered = connection.execute(sa.select(t.assets.c.id).where(
                    sa.or_(t.assets.c.id == asset.id, t.assets.c.storage_key == path.relative_to(self.store.root).as_posix()))).first()
        except SQLAlchemyError:
            return False  # Unknown commit/storage outcomes preserve the owned file.
        if registered:
            return False
        path.unlink(missing_ok=True)
        return True
