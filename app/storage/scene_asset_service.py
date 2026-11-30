"""Persist each validated scene original independently of narration and assembly."""
from pathlib import Path
import shutil

from app.domain.base import new_id, utc_now
from app.domain.cache import SceneAsset
from app.domain.hashing import digest
from app.domain.records import Provenance
from app.storage import tables as t
from app.storage.asset_service import AssetService, inspect_asset, sha256_file
from app.storage.cache_service import CacheService
from app.storage.repository import StoreError
from app.storage.resource_service import bounded_operation, capacity, current_execution
from app.core.settings import get_settings

SCENE_ASSET_VERSION = "scene-originals-v1"
IMAGE_REQUEST_VERSION = "pollinations-visual-prompt-v1"
STOCK_REQUEST_VERSION = "stock-lexical-ranking-v1"


def scene_input_hash(scene, settings):
    return digest({"version": SCENE_ASSET_VERSION, "schema": "1",
        "image_request": IMAGE_REQUEST_VERSION, "image_model": settings.image_model,
        "stock_request": STOCK_REQUEST_VERSION, "description": scene["visual_description"],
        "queries": scene.get("search_queries", []), "text": scene.get("text", ""),
        "mood": scene.get("mood", "calm"), "motion_index": int(scene["scene_id"]),
        "language": scene.get("language", "en")})


class SceneAssetService:
    def __init__(self, repository):
        self.repository, self.store = repository, repository.store
        self.assets, self.cache = AssetService(repository), CacheService(repository)

    def _resolved(self, record):
        asset, path = self.assets.resolve(record.asset_id)
        if (asset.metadata.kind, asset.metadata.width, asset.metadata.height) != (record.kind, record.width, record.height):
            raise StoreError("cache_result_invalid", "The saved scene visual does not match its original.", 409)
        return {"path": str(path), "asset_id": asset.id, "kind": record.kind, "effect": record.effect,
                "width": record.width, "height": record.height, "loop": record.kind == "video"}

    @bounded_operation("scene_assets")
    def create(self, scene, acquire):
        execution = current_execution()
        settings = execution.service.settings if execution is not None else get_settings()
        input_hash = scene_input_hash(scene, settings)
        cached = self.cache.find("scene", input_hash)
        if cached:
            return self._resolved(cached)
        with capacity("cache", key=f"scene:{input_hash}", busy_code="scene_assets_busy"):
            cached = self.cache.find("scene", input_hash)
            if cached:
                return self._resolved(cached)
            candidate = acquire()
            source = self.store.check(candidate["path"])
            with self.store.attempt() as attempt:
                temporary = Path(attempt.path(".jpg" if candidate["kind"] == "image" else ".mp4"))
                shutil.copyfile(source, temporary)
                metadata, media_type = inspect_asset(temporary, image=candidate["kind"] == "image")
                if metadata.kind != candidate["kind"]:
                    raise StoreError("invalid_scene_asset", "The acquired scene visual has the wrong media type.")
                asset = self.assets._record(temporary, metadata, media_type,
                    Provenance(origin="provider", provider="pollinations" if metadata.kind == "image" else "stock"))
                destination = self.store.root / "uploads" / f"{asset.id}{temporary.suffix}"
                def validate(path):
                    if sha256_file(path) != asset.sha256:
                        raise StoreError("asset_changed", "Scene visual changed before publication.", 409)
                self.store.publish(attempt, temporary, destination, validate=validate, inputs=(source,))
                record = SceneAsset(id=new_id(), input_hash=input_hash, asset_id=asset.id, kind=metadata.kind,
                    effect=candidate.get("effect") if metadata.kind == "image" else None,
                    width=metadata.width, height=metadata.height, created_at=utc_now())
                with self.repository.publication() as connection:
                    self.repository.register_asset(asset, destination, connection=connection)
                    connection.execute(t.scene_assets.insert().values(id=record.id, asset_id=asset.id,
                        input_hash=input_hash, record=record.model_dump(mode="json")))
                    self.cache.register("scene", input_hash, record, connection=connection)
                return self._resolved(record)
