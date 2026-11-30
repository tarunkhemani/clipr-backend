"""Public retention diagnostics contain no storage paths or deletion manifests."""
from datetime import datetime
from typing import Literal

from pydantic import Field

from app.domain.base import Id, PositiveInt, Versioned


class AssetLifecycle(Versioned):
    asset_id: Id
    state: Literal["retained", "scheduled", "deleting", "expired"] = "retained"
    availability: Literal["available", "missing", "expiring", "expired"]
    expires_at: datetime | None = None
    expired_at: datetime | None = None


class RetentionStatus(Versioned):
    enabled: bool
    worker_managed: bool = True
    grace_seconds: PositiveInt
    interval_seconds: PositiveInt
    batch_size: PositiveInt
    scheduled_objects: int = Field(default=0, strict=True, ge=0)
    deleting_objects: int = Field(default=0, strict=True, ge=0)
    expired_objects: int = Field(default=0, strict=True, ge=0)
    blocked_objects: int = Field(default=0, strict=True, ge=0)
    active_downloads: int = Field(default=0, strict=True, ge=0)
    last_activity_at: datetime | None = None
    policy: str = "Preserve originals, all saved revisions and referenced artifacts; expire only unreferenced derivatives and terminal execution-owned files."
