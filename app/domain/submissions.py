"""Admission estimates and provider observations are separate persisted contracts."""
from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field

from app.core.settings import Settings
from app.domain.base import ClientId, Contract, Id, PositiveInt, TimeUs, Versioned
from app.domain.records import Usage
from app.domain.execution import ExecutionUsage
from app.domain.retry import RetryPolicy

Count = Annotated[int, Field(strict=True, ge=0, le=9_007_199_254_740_991)]


class ResourceEstimate(Contract):
    storage_bytes: Count
    runtime_seconds: PositiveInt
    source_duration_us: TimeUs | None = None
    source_duration_limit_us: TimeUs
    provider_cost_microunits: Count | None = None
    currency: str
    basis: Literal["configured_reservation"] = "configured_reservation"


class JobAdmission(Versioned):
    job_id: Id
    client_id: ClientId
    state: Literal["reserved", "released"] = "reserved"
    estimate: ResourceEstimate
    created_at: datetime
    released_at: datetime | None = None


class ProviderCall(Versioned):
    id: Id
    job_id: Id
    attempt_id: Id
    stage: str
    provider: str
    model: str
    outcome: Literal["pending", "completed", "failed", "unknown"] = "pending"
    requested_input_units: Count = 0
    input_unit: Literal["tokens", "characters", "audio_us", "requests"] = "requests"
    started_at: datetime
    finished_at: datetime | None = None
    usage: Usage | None = None
    error_code: str | None = Field(default=None, max_length=128)


class JobUsage(Versioned):
    job_id: Id
    admission: JobAdmission | None = None
    calls: list[ProviderCall] = Field(default_factory=list)
    known_cost_microunits: Count = 0
    held_cost_microunits: Count = 0
    currency: str
    cost_complete: bool = False
    execution: ExecutionUsage | None = None


class LocalLimits(Versioned):
    max_pending_jobs: PositiveInt
    max_storage_bytes: Count
    max_reserved_seconds: PositiveInt
    job_reserve_seconds: PositiveInt
    job_reserve_bytes: Count
    daily_job_limit: Count
    spend_limit_microunits: Count
    job_cost_reserve_microunits: Count
    currency: str
    max_source_duration_us: TimeUs
    max_active_stages: PositiveInt = 1
    max_concurrent_renders: PositiveInt = 1
    max_concurrent_provider_calls: PositiveInt = 2
    max_concurrent_imports: PositiveInt = 2
    max_scene_threads: PositiveInt = 3
    execution_timeout_seconds: PositiveInt = 1800
    youtube_job_timeout_seconds: PositiveInt = Settings.youtube_job_timeout_seconds
    execution_max_generated_bytes: Count = 2147483648
    execution_max_provider_calls: PositiveInt = 256
    retry_policy: RetryPolicy | None = None
