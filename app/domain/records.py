from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, model_validator

from app.domain.base import ClientId, Contract, Digest, Id, PositiveInt, Rational, Text, TimeUs, UnitFloat, Versioned
from app.domain.timeline import EditSnapshot
from app.domain.export import ExportSpec
from app.domain.preview import PreviewMode
from app.domain.retry import RetryPolicy


class StreamMetadata(Contract):
    index: int = Field(strict=True, ge=0)
    kind: str
    codec: str | None = None
    duration_us: TimeUs | None = None
    start_us: int | None = Field(default=None, strict=True, ge=-9_007_199_254_740_991, le=9_007_199_254_740_991)
    width: PositiveInt | None = None
    height: PositiveInt | None = None
    rotation: float | None = None
    sample_aspect_ratio: Rational | None = None
    frame_rate: Rational | None = None
    nominal_frame_rate: Rational | None = None
    time_base: Rational | None = None
    sample_rate: PositiveInt | None = None
    channels: PositiveInt | None = None
    attached_picture: bool = False
    display_matrix: str | None = None
    pixel_format: str | None = Field(default=None, max_length=64)


class MediaMetadata(Contract):
    kind: Literal["video", "audio", "image", "data"]
    duration_us: TimeUs | None = None
    width: PositiveInt | None = None
    height: PositiveInt | None = None
    frame_rate: Rational | None = None
    sample_aspect_ratio: Rational | None = None
    rotation: float | None = None
    has_audio: bool = False
    format_name: str | None = None
    start_us: int | None = Field(default=None, strict=True, ge=-9_007_199_254_740_991, le=9_007_199_254_740_991)
    streams: list[StreamMetadata] = Field(default_factory=list)
    # Legacy optional forward links. New derivatives use immutable AnalysisProxy
    # records so creating a proxy never rewrites an original asset.
    frame_timestamps_asset_id: Id | None = None
    normalized_asset_id: Id | None = None

    @model_validator(mode="after")
    def required_metadata(self):
        if self.kind in {"video", "audio"} and not self.duration_us:
            raise ValueError("Timed media requires actual positive duration")
        if self.kind in {"video", "image"} and not (self.width and self.height):
            raise ValueError("Visual media requires dimensions")
        return self


class Provenance(Contract):
    origin: Literal["upload", "legacy_output", "provider", "derived"]
    original_name: str | None = Field(default=None, max_length=255)
    provider: str | None = None
    source_identity: str | None = None
    license: str | None = None
    parent_asset_ids: list[Id] = Field(default_factory=list)


class Asset(Versioned):
    id: Id
    sha256: Digest
    size_bytes: int = Field(strict=True, ge=1, le=9_007_199_254_740_991)
    media_type: str
    metadata: MediaMetadata
    provenance: Provenance
    availability: Literal["available", "missing", "expiring", "expired"] = "available"
    created_at: datetime
    validated_at: datetime
    validator_version: str
    retain_original: bool = True


class ProjectCreate(Versioned):
    name: Text
    kind: Literal["clips", "story", "template"] = "clips"
    content_profile: Literal["dialogue", "cricket", "general"] = "general"
    language: str = Field(default="en", min_length=2, max_length=35)


class Project(ProjectCreate):
    id: Id
    current_revision: PositiveInt
    created_at: datetime
    updated_at: datetime
    archived: bool = False


class ProjectRevision(Versioned):
    project_id: Id
    revision: PositiveInt
    snapshot: EditSnapshot
    content_hash: Digest
    created_at: datetime


class RevisionSave(Versioned):
    expected_revision: PositiveInt
    snapshot: EditSnapshot
    restore_from_revision: PositiveInt | None = None


class ProjectUpdate(Versioned):
    expected_revision: PositiveInt
    name: Text | None = None
    archived: bool | None = None


class AssetReference(Versioned):
    asset_id: Id
    expected_revision: PositiveInt


class ErrorDetail(Contract):
    code: str
    stage: str
    message: str
    retryable: bool
    trace_id: str
    retry_after_us: TimeUs | None = None


class ErrorResponse(Versioned):
    error: ErrorDetail
    current_revision: PositiveInt | None = None


class Usage(Contract):
    provider: str
    model: str
    request_id: str | None = None
    call_id: Id | None = None
    input_units: int | None = Field(default=None, strict=True, ge=0, le=9_007_199_254_740_991)
    output_units: int | None = Field(default=None, strict=True, ge=0, le=9_007_199_254_740_991)
    unit: str | None = Field(default=None, max_length=32)
    cost_microunits: TimeUs | None = Field(default=None, description="Provider currency microunits; not time")
    currency: str | None = None


class Attempt(Contract):
    id: Id
    trace_id: Id | None = None
    number: PositiveInt
    state: Literal["running", "completed", "failed", "cancelled", "stale"]
    started_at: datetime
    finished_at: datetime | None = None
    heartbeat_at: datetime | None = None
    lease_expires_at: datetime | None = None
    worker_id: Id | None = None
    error: ErrorDetail | None = None
    usage: list[Usage] = Field(default_factory=list)
    retry_scheduled_at: datetime | None = None
    retry_reason: Literal["automatic", "manual"] | None = None


class Stage(Contract):
    name: str
    input_hash: Digest
    checkpoint_hash: Digest | None = None
    checkpoint_version: str | None = Field(default=None, max_length=64)
    state: Literal["pending", "running", "waiting_retry", "completed", "failed", "cancelled", "skipped"] = "pending"
    progress: UnitFloat = 0
    artifact_ids: list[Id] = Field(default_factory=list)
    attempts: list[Attempt] = Field(default_factory=list)
    retry_at: datetime | None = None
    model_repair_count: Annotated[int, Field(strict=True, ge=0, le=2)] = 0


JobKind = Literal["analysis", "preview", "export", "clip_extraction", "template_video", "script_video"]


class JobRequest(Versioned):
    project_id: Id
    revision: PositiveInt
    kind: JobKind
    sequence_id: Id | None = None
    idempotency_key: str = Field(min_length=1, max_length=128)
    client_id: ClientId = "local"
    preview_mode: PreviewMode | None = None
    export_spec: ExportSpec | None = None

    @model_validator(mode="after")
    def render_options(self):
        if self.kind in {"preview", "export"} and self.sequence_id is None:
            raise ValueError("Rendering requires a sequence ID")
        if self.preview_mode is not None and self.kind != "preview":
            raise ValueError("Preview mode belongs to a preview job")
        if self.export_spec is not None and self.kind not in {"preview", "export"}:
            raise ValueError("Export specifications belong to render jobs")
        return self


class Job(JobRequest):
    id: Id
    input_hash: Digest
    state: Literal["queued", "running", "completed", "partial", "failed", "cancelled"] = "queued"
    waiting_for: Literal["render", "provider", "import", "cache"] | None = None
    cancel_requested_at: datetime | None = None
    stages: list[Stage] = Field(default_factory=list)
    artifact_ids: list[Id] = Field(default_factory=list)
    export_ids: list[Id] = Field(default_factory=list)
    transcription_ids: list[Id] = Field(default_factory=list)
    narration_ids: list[Id] = Field(default_factory=list)
    errors: list[ErrorDetail] = Field(default_factory=list)
    outcome: Literal["no_candidates", "manual_ready"] | None = None
    created_at: datetime
    updated_at: datetime
    retry_policy: RetryPolicy | None = None

    @model_validator(mode="after")
    def result(self):
        from app.domain.base import unique
        unique(self.artifact_ids, "job artifacts")
        unique(self.export_ids, "job exports")
        unique(self.transcription_ids, "job transcriptions")
        unique(self.narration_ids, "job narrations")
        unique((stage.name for stage in self.stages), "job stage names")
        unique((attempt.id for stage in self.stages for attempt in stage.attempts), "attempt IDs")
        if self.cancel_requested_at is not None and self.state not in {"running", "cancelled"}:
            raise ValueError("Accepted cancellation can only be stopping or cancelled")
        if self.state in {"completed", "partial"} and self.kind != "analysis" and not self.outcome and not self.artifact_ids:
            raise ValueError("Successful render jobs require validated artifacts")
        if self.state == "partial" and not (self.artifact_ids and self.errors):
            raise ValueError("Partial means usable artifacts plus explicit failures")
        if self.state == "completed" and self.errors:
            raise ValueError("Completed job cannot contain failures")
        if self.outcome == "no_candidates" and (self.kind not in {"analysis", "clip_extraction"} or self.state != "completed" or self.artifact_ids):
            raise ValueError("No candidates means completed analysis without render artifacts")
        if self.outcome == "manual_ready":
            if self.kind != "clip_extraction" or self.state != "completed" or self.artifact_ids:
                raise ValueError("Manual review requires a completed source preparation with no rendered clips")
            if self.transcription_ids and (len(self.transcription_ids) != 1 or not any(
                    s.name == "transcription" and s.state == "completed" for s in self.stages)):
                raise ValueError("Captions for an uploaded source require its completed transcription")
        if self.kind in {"preview", "export"} and self.sequence_id is None:
            raise ValueError("Rendering requires a sequence ID")
        return self


class JobEvent(Versioned):
    id: PositiveInt
    job_id: Id
    stage: str | None = None
    attempt_id: Id | None = None
    kind: Literal["queued", "claimed", "completed", "failed", "recovered", "waiting", "resumed", "cancel_requested", "cancelled", "retry_scheduled", "retry_requested", "model_repair"]
    created_at: datetime
    message: str
    error: ErrorDetail | None = None


CaptionSidecarFormat = Literal["ass", "srt"]


class CaptionSidecars(Contract):
    ass: Id
    srt: Id


class Export(Versioned):
    id: Id
    project_id: Id
    revision: PositiveInt
    sequence_id: Id
    asset_id: Id
    kind: Literal["preview", "export"] = "export"
    renderer_version: Text
    preset_version: Text
    input_hash: Digest
    dependency_versions: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime
    preview_mode: PreviewMode | None = None
    preview_label: Literal["Draft preview (reduced resolution)", "Exact render preview"] | None = None
    export_spec: ExportSpec | None = None
    render_spec: ExportSpec | None = None
    # Omitting an absent field preserves the identity of earlier cached records.
    caption_sidecars: CaptionSidecars | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def preview_metadata(self):
        if self.caption_sidecars is not None:
            if self.kind != "export" or len({self.asset_id, self.caption_sidecars.ass, self.caption_sidecars.srt}) != 3:
                raise ValueError("Caption sidecars require distinct assets of a final export")
        if self.preview_mode is not None:
            if self.kind != "preview" or self.export_spec is None or self.render_spec is None:
                raise ValueError("Preview mode requires a preview with both export and render specifications")
            expected = "Draft preview (reduced resolution)" if self.preview_mode == "draft" else "Exact render preview"
            if self.preview_label != expected:
                raise ValueError("Preview label must identify its fidelity")
            if self.preview_mode == "exact" and self.render_spec != self.export_spec:
                raise ValueError("Exact preview must use the final export specification")
        return self
