"""Revision-bound draft/exact preview requests, independent of durable jobs."""
from typing import Literal

from app.domain.base import Id, PositiveInt, Versioned
from app.domain.export import ExportSpec

PreviewMode = Literal["draft", "exact"]
DRAFT_MAX_SIDE = 640


class PreviewRequest(Versioned):
    revision: PositiveInt
    sequence_id: Id
    mode: PreviewMode = "draft"
    export_spec: ExportSpec | None = None
