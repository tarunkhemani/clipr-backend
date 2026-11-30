"""Measured execution limits, separate from admission estimates and remote prices."""
from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field

from app.domain.base import Id, PositiveInt, Versioned
from app.domain.records import Usage

Count = Annotated[int, Field(strict=True, ge=0, le=9_007_199_254_740_991)]


class ExecutionCall(Versioned):
    id: Id
    execution_id: Id
    provider: str
    model: str
    outcome: Literal["pending", "completed", "failed", "unknown"] = "pending"
    requested_input_units: Count = 0
    input_unit: Literal["tokens", "characters", "audio_us", "requests"] = "requests"
    started_at: datetime
    finished_at: datetime | None = None
    usage: Usage | None = None
    error_code: str | None = Field(default=None, max_length=128)


class ExecutionUsage(Versioned):
    id: Id
    job_id: Id | None = None
    operation: str
    state: Literal["active", "completed", "failed", "cancelled", "interrupted"] = "active"
    waiting_for: Literal["render", "provider", "import", "cache"] | None = None
    started_at: datetime
    deadline_at: datetime
    finished_at: datetime | None = None
    elapsed_us: Count = 0
    timeout_seconds: PositiveInt
    max_generated_bytes: Count
    generated_bytes: Count = 0
    peak_generated_bytes: Count = 0
    max_provider_calls: PositiveInt
    provider_call_count: Count = 0
    reserved_cost_microunits: Count | None = 0
    currency: str
    known_cost_microunits: Count = 0
    held_cost_microunits: Count = 0
    cost_complete: bool = False
    calls: list[ExecutionCall] = Field(default_factory=list)
    storage_basis: Literal["owned_temporary_and_published_media"] = "owned_temporary_and_published_media"


class ResourceStatus(Versioned):
    active_renders: Count = 0
    active_provider_calls: Count = 0
    active_imports: Count = 0
    waiting_jobs: Count = 0
    stored_media_bytes: Count = 0
    active_executions: list[ExecutionUsage] = Field(default_factory=list)
