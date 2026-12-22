"""Validate and reuse source shot maps across clip jobs and worker restarts."""
from pathlib import Path

from app.domain.hashing import digest
from app.domain.proxy import FrameMap, ProxySpec
from app.domain.records import MediaMetadata, Provenance
from app.domain.shots import SHOT_DETECTOR_VERSION, ShotMap
from app.domain.timeline import Interval
from app.media.shot_detection import detect_shots
from app.storage.asset_service import SHOT_MAP_VALIDATOR_VERSION, AssetService, sha256_file
from app.storage.cache_service import CacheService
from app.storage.proxy_service import ProxyService
from app.storage.repository import StoreError
from app.storage.resource_service import bounded_operation, capacity

SHOT_PROXY = ProxySpec(width=320, height=320)


class ShotService:
    def __init__(self, repository):
        self.repository = repository
        self.assets, self.cache = AssetService(repository), CacheService(repository)

    @bounded_operation("shot_analysis")
    def create(self, source, spec=SHOT_PROXY):
        proxy = ProxyService(self.repository).create(source.id, spec)
        video, path = self.assets.resolve(proxy.proxy_asset_id)
        timing, map_path = self.assets.resolve(proxy.frame_map_asset_id)
        frame_map = FrameMap.model_validate_json(map_path.read_bytes())
        expected = (source.id, video.id, proxy.source_origin_us, proxy.source_duration_us, proxy.proxy_frame_count)
        if (frame_map.source_asset_id, frame_map.proxy_asset_id, frame_map.source_origin_us,
                frame_map.source_duration_us, len(frame_map.proxy_source_frames)) != expected or spec.fit != "contain":
            raise StoreError("shot_proxy_mismatch", "Shot analysis requires a matching whole-picture proxy.", 409)
        parents = [source.id, video.id, timing.id]
        input_hash = digest({"original": source.sha256, "proxy": proxy.input_hash, "video": video.sha256,
                             "frame_map": timing.sha256, "detector": SHOT_DETECTOR_VERSION})
        with capacity("cache", key=f"shot-map:{input_hash}", busy_code="normalization_busy"):
            asset = self.cache.find("shot_map", input_hash)
            if asset is None:
                with capacity("render"):
                    asset = self._create(source, proxy, path, frame_map, parents, input_hash)
        _, record_path = self.assets.resolve(asset.id)
        record = ShotMap.model_validate_json(record_path.read_bytes())
        if (record.input_hash, record.source_asset_id, record.proxy_id, record.detector, record.duration_us) != (
                input_hash, source.id, proxy.id, SHOT_DETECTOR_VERSION, frame_map.source_duration_us):
            raise StoreError("shot_map_mismatch", "The stored shot map has different analysis inputs.", 409)
        for cut in record.cuts:
            if (cut.proxy_frame >= len(frame_map.proxy_source_frames) or
                    frame_map.proxy_source_frames[cut.proxy_frame] != cut.source_frame or
                    frame_map.source_frame_time_us(cut.source_frame) != cut.source_us or cut.proxy_frame == 0 or
                    frame_map.proxy_source_frames[cut.proxy_frame - 1] != cut.source_frame - 1):
                raise StoreError("shot_map_mismatch", "A stored shot boundary disagrees with its frame map.", 409)
        return asset.id, record, proxy, path, frame_map

    def _create(self, source, proxy, path, frame_map, parents, input_hash):
        cuts, uncertain = detect_shots(path, proxy, frame_map)
        times = [0, *(cut.source_us for cut in cuts), frame_map.source_duration_us]
        record = ShotMap(input_hash=input_hash, source_asset_id=source.id, proxy_id=proxy.id,
            detector=SHOT_DETECTOR_VERSION, duration_us=frame_map.source_duration_us, cuts=cuts, uncertain=uncertain,
            shots=[Interval(start_us=start, end_us=end) for start, end in zip(times, times[1:])])
        store = self.repository.store
        with store.attempt() as attempt:
            temporary = Path(attempt.path(".json"))
            temporary.write_text(record.model_dump_json(), encoding="utf-8")
            asset = self.assets._record(temporary, MediaMetadata(kind="data"), "application/json",
                Provenance(origin="derived", source_identity=input_hash, parent_asset_ids=parents),
                validator_version=SHOT_MAP_VALIDATOR_VERSION)
            destination = store.root / "uploads" / f"{asset.id}.json"

            def validate(candidate):
                if sha256_file(candidate) != asset.sha256:
                    raise StoreError("asset_changed", "Shot evidence changed before it was published.", 409)

            store.publish(attempt, temporary, destination, validate=validate, inputs=(path,))
            try:
                cache = CacheService.for_publication(self.repository, parents)
                with self.repository.publication() as connection:
                    self.repository.register_asset(asset, destination, connection=connection)
                    cache.register("shot_map", input_hash, asset, connection=connection)
            except BaseException:
                self.assets.discard_unregistered_asset(asset, destination)
                raise
        return asset
