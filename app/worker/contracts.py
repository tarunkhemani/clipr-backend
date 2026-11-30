"""Private, versioned worker plans and checkpoint results. No filesystem paths."""
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import Field

from app.domain.base import Contract, Id
from app.domain.records import ErrorDetail, Job

WORKFLOW_VERSION = "local-worker-v1"


class WorkPlan(Contract):
    version: Literal[1] = 1
    workflow: Literal["analysis", "preview", "export", "clip_extraction", "template_video", "script_video"]
    parameters: dict[str, Any] = Field(default_factory=dict)
    versions: dict[str, str] = Field(default_factory=dict)
    stages: list[str] = Field(min_length=1, max_length=256)


class StageOutput(Contract):
    artifact_ids: list[Id] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)
    errors: list[ErrorDetail] = Field(default_factory=list)
    # An upstream limitation can affect the job even when every requested file renders.
    upstream_errors: list[ErrorDetail] = Field(default_factory=list, exclude_if=lambda value: not value)
    export_ids: list[Id] = Field(default_factory=list)
    transcription_ids: list[Id] = Field(default_factory=list)
    narration_ids: list[Id] = Field(default_factory=list)
    no_candidates: bool = False
    outcome: Literal["manual_ready"] | None = Field(default=None, exclude_if=lambda value: value is None)


@dataclass(frozen=True)
class Claim:
    job: Job
    plan: WorkPlan
    stage: str
    attempt_id: str
    worker_id: str
    results: dict[str, StageOutput]
