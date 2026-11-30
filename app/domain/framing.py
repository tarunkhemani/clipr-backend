"""Public editing contracts expose captured media identities and resolved plans."""
from pydantic import Field

from app.domain.base import Digest, Id, PositiveInt, Versioned
from app.domain.records import Asset, Export, Job
from app.domain.timeline import FramingOverride, ProtectedArea, Sequence

FRAMING_EDIT_VERSION = "shot-edit-v1"


class FramingSubject(Versioned):
    item_id: Id
    subject_id: str = Field(min_length=1, max_length=128)
    box: ProtectedArea


class FramingWorkspace(Versioned):
    job_id: Id
    project_id: Id
    job_revision: PositiveInt
    output_asset_id: Id
    cut_id: Id
    recipe_hash: Digest
    edit_revision: PositiveInt
    current_revision: PositiveInt
    saved: bool
    source_asset: Asset
    sequence: Sequence
    automatic_sequence: Sequence
    subjects: list[FramingSubject] = Field(default_factory=list, max_length=256)
    preview: Export | None = None
    export_job: Job | None = None


class FramingSave(Versioned):
    revision: PositiveInt
    expected_revision: PositiveInt
    cut_id: Id
    recipe_hash: Digest
    item_id: Id
    override: FramingOverride | None
    save_id: Id
