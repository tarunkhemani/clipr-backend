"""Build/reuse a validated proxy plus frame map without changing its source."""
from fractions import Fraction
import json
from pathlib import Path
import time

from app.domain.base import new_id, utc_now
from app.domain.hashing import digest
from app.domain.proxy import AnalysisProxy, FrameMap, MAX_FRAMES, ProxySpec, mapped_source_indices, round_fraction
from app.domain.records import MediaMetadata, Provenance
from app.media.import_limits import ImportLimits
from app.media.normalization import NORMALIZER_VERSION, fail, geometry_for, proxy_arguments, rational, read_frame_timing
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.storage.asset_service import AssetService, FRAME_MAP_VALIDATOR_VERSION, inspect_asset, sha256_file
from app.storage.repository import StoreError
from app.storage.resource_service import bounded_operation, capacity


class ProxyService:
    def __init__(self, repository):
        self.repository = repository
        self.assets = AssetService(repository)
        self.store = repository.store

    def resolve(self, proxy_id):
        proxy = self.repository.get_proxy(proxy_id)
        for asset_id in (proxy.source_asset_id, proxy.proxy_asset_id, proxy.frame_map_asset_id):
            self.assets.resolve(asset_id)
        return proxy

    @bounded_operation("proxy")
    def create(self, source_asset_id, spec=None):
        spec = ProxySpec.model_validate((spec or ProxySpec()).model_dump(mode="json"))
        source_asset, path = self.assets.resolve(source_asset_id)
        if source_asset.metadata.kind != "video":
            raise StoreError("no_video", "Analysis proxies require a video source.")
        with capacity("render", busy_code="normalization_busy"):
            version = run_process([binary("ffmpeg"), "-version"], timeout=10).stdout.splitlines()[0]
        input_hash = digest({"source_id": source_asset_id, "sha256": source_asset.sha256, "spec": spec.model_dump(mode="json"),
                             "normalizer": NORMALIZER_VERSION, "ffmpeg": version})
        existing = self.repository.find_proxy(input_hash)
        if existing:
            return self.resolve(existing.id)
        with capacity("cache", key=f"proxy:{input_hash}", busy_code="normalization_busy"), capacity("render", busy_code="normalization_busy"):
            existing = self.repository.find_proxy(input_hash)
            if existing:
                return self.resolve(existing.id)
            return self._create(source_asset, path, spec, version, input_hash)

    def _create(self, source_asset, source_path, spec, version, input_hash):
        limits, started = ImportLimits.configured(), time.monotonic()
        source = probe_media(source_path, required=("video",), timeout=min(30, limits.remaining(started)))
        limits.check_duration(source.duration_us)
        if source.video.time_base is None:
            raise fail("missing_time_base", "Source video has no usable time base.")
        origin = source.start_us
        if origin is None:
            origin = min((s.start_us for s in source.streams if s.kind in {"video", "audio"} and s.start_us is not None), default=None)
        if origin is None:
            raise fail("missing_time_origin", "Source media has no measured timeline origin.")
        geometry = geometry_for(source.video, spec)
        rate = spec.frame_rate.fraction()
        count = -(-source.duration_us * rate.numerator // (1_000_000 * rate.denominator))
        if count > MAX_FRAMES:
            raise fail("frame_map_too_large", "Proxy frame count exceeds the supported analysis limit.")
        warnings = []
        if source.video.sample_aspect_ratio is None:
            warnings.append("Source sample aspect ratio is unspecified; square pixels were assumed.")
        with self.store.attempt() as attempt:
            limits.check_disk(attempt.directory)
            pts, durations = read_frame_timing(source_path, source.video.index, attempt, limits, started)
            base = rational(source.video.time_base)
            frame_times = [round_fraction(p * source.video.time_base * 1_000_000) - origin for p in (pts[0], pts[-1])]
            if frame_times[0] >= source.duration_us or frame_times[1] >= source.duration_us:
                raise fail("source_timing_bounds", "Source frame timestamps exceed the measured media duration.")
            if frame_times[0] > 0:
                warnings.append("The first video frame is held before the video stream begins.")
            video_end = round_fraction((pts[-1] + durations[-1]) * source.video.time_base * 1_000_000) - origin if durations[-1] else None
            if video_end is not None and video_end < source.duration_us:
                warnings.append("The last video frame is held through the remaining source duration.")
            if spec.fit == "cover":
                warnings.append("Cover crops the source to fill the analysis canvas.")
            temporary = Path(attempt.path(".mp4"))
            def monitor():
                limits.check_disk(attempt.directory)
                if temporary.exists():
                    limits.check_bytes(temporary.stat().st_size)
            arguments = proxy_arguments(source_path, source, spec, geometry, origin, source.duration_us, count)
            run_process([binary("ffmpeg"), "-hide_banner", "-v", "error", "-xerror", "-nostdin", "-filter_threads", "2", "-filter_complex_threads", "2",
                         *arguments, "-threads", "2", str(temporary)], timeout=limits.remaining(started), monitor=monitor)
            monitor()
            metadata, media_type = inspect_asset(temporary, limits=limits, started=started)
            if (metadata.width, metadata.height) != (spec.width, spec.height) or metadata.rotation not in (None, 0) or metadata.sample_aspect_ratio is None or metadata.sample_aspect_ratio.fraction() != 1:
                raise fail("proxy_geometry_mismatch", "The encoded proxy does not match its declared geometry.")
            if metadata.has_audio != (source.audio is not None):
                raise fail("proxy_audio_mismatch", "The encoded proxy did not preserve the required audio stream.")
            measured = probe_media(temporary)
            proxy_pts, _ = read_frame_timing(temporary, measured.video.index, attempt, limits, started)
            if len(proxy_pts) != count or any(Fraction(p) * measured.video.time_base != Fraction(i) / rate for i, p in enumerate(proxy_pts)):
                raise fail("proxy_timing_mismatch", "The encoded proxy does not match its measured frame schedule.")
            expected_duration = spec.frame_rate.frame_time_us(count)
            if abs(metadata.duration_us - expected_duration) > 1000:
                raise fail("proxy_duration_mismatch", "The encoded proxy duration does not match its frame schedule.")
            if source.audio:
                audio = measured.audio
                if audio.start_us is None or abs(audio.start_us) > 1000 or audio.duration_us is None or abs(audio.duration_us - source.duration_us) > 2000:
                    raise fail("proxy_audio_timing_mismatch", "The proxy audio does not cover the source timeline.")
            provenance = Provenance(origin="derived", parent_asset_ids=[source_asset.id])
            video_asset = self.assets._record(temporary, metadata, media_type, provenance)
            audio_start = source.audio.start_us - origin if source.audio and source.audio.start_us is not None else None
            audio_end = audio_start + source.audio.duration_us if audio_start is not None and source.audio.duration_us is not None else None
            frame_map = FrameMap(source_asset_id=source_asset.id, proxy_asset_id=video_asset.id, source_stream_index=source.video.index,
                source_time_base=base, source_origin_us=origin, source_duration_us=source.duration_us, source_pts=pts,
                source_frame_duration_ticks=durations, proxy_frame_rate=spec.frame_rate,
                proxy_source_frames=list(mapped_source_indices(pts, base, origin, spec.frame_rate, count)),
                audio_start_us=audio_start, audio_end_us=audio_end, source_video_end_us=video_end)
            map_path = Path(attempt.path(".json"))
            map_path.write_text(frame_map.model_dump_json(), encoding="utf-8")
            limits.check_bytes(map_path.stat().st_size)
            map_asset = self.assets._record(map_path, MediaMetadata(kind="data"), "application/json", provenance, validator_version=FRAME_MAP_VALIDATOR_VERSION)
            # Source bytes and all generated bytes must still match at publication.
            self.assets.resolve(source_asset.id)
            artifacts = []
            for asset, candidate, suffix in ((video_asset, temporary, ".mp4"), (map_asset, map_path, ".json")):
                destination = self.store.root / "uploads" / f"{asset.id}{suffix}"
                def validate(path, checksum=asset.sha256):
                    if sha256_file(path) != checksum:
                        raise StoreError("asset_changed", "An analysis artifact changed before publication.", 409)
                    limits.remaining(started)
                self.store.publish(attempt, candidate, destination, validate=validate, inputs=(source_path,))
                artifacts.append((asset, destination))
            record = AnalysisProxy(id=new_id(), source_asset_id=source_asset.id, proxy_asset_id=video_asset.id, frame_map_asset_id=map_asset.id,
                input_hash=input_hash, normalizer_version=NORMALIZER_VERSION, ffmpeg_version=version, spec=spec, geometry=geometry,
                source_origin_us=origin, source_duration_us=source.duration_us, proxy_duration_us=metadata.duration_us,
                source_frame_count=len(pts), proxy_frame_count=count, audio_state="present" if source.audio else "absent",
                speech_state="not_analyzed" if source.audio else "unavailable", warnings=warnings, created_at=utc_now())
            return self.repository.register_proxy(record, artifacts)
