"""Private, immutable evidence for reusable processing results."""
from datetime import datetime
from typing import Literal

from pydantic import Field

from app.domain.base import Contract, Digest, Id, Versioned

CACHE_VERSION = "validated-cache-v2"


class CachedAsset(Contract):
    id: Id
    record_hash: Digest
    sha256: Digest
    size_bytes: int = Field(strict=True, gt=0)
    validator_version: str


class CachedRecord(Contract):
    kind: Literal["proxy", "speech", "narration", "export", "asset", "scene"]
    id: Id
    record_hash: Digest


class CacheEntry(Versioned):
    version: Literal["validated-cache-v2"] = CACHE_VERSION
    namespace: Literal["proxy", "speech", "narration", "narration_audio", "preview", "export", "creation", "scene", "shot_map"]
    scope: str = "local"
    input_hash: Digest
    record: CachedRecord
    dependencies: list[CachedRecord] = Field(default_factory=list)
    assets: list[CachedAsset] = Field(default_factory=list)
    validated_at: datetime


class SceneAsset(Versioned):
    id: Id
    input_hash: Digest
    asset_id: Id
    kind: Literal["image", "video"]
    effect: Literal["zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up"] | None = None
    width: int = Field(strict=True, gt=0)
    height: int = Field(strict=True, gt=0)
    created_at: datetime
