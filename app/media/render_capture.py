"""Capture render decisions and validated bytes within the owning worker."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from app.media.assets import sha256_file
from app.media.errors import MediaError
from app.media.probe import MediaProbe

_renders = ContextVar("clipr_render_capture", default=None)
_clip_validation = ContextVar("clipr_capture_clip_validation", default=False)


@dataclass(frozen=True)
class RenderValidation:
    """The complete decode and export checks ran on these exact bytes."""

    version: str
    required: tuple[str, ...]
    sha256: str
    metadata: MediaProbe

    def verify(self, path):
        try:
            value = sha256_file(path)
        except FileNotFoundError as error:
            raise MediaError("media_missing", "The rendered file is missing.", stage="validation") from error
        self.verify_hash(value)

    def verify_hash(self, value):
        if value != self.sha256:
            raise MediaError("asset_changed", "The rendered file changed after validation.", stage="validation")


def path_key(path):
    return str(Path(path).resolve()).casefold()


@contextmanager
def capture_renders(*, clip_validation=False):
    records = {}
    token = _renders.set(records)
    validation = _clip_validation.set(clip_validation)
    try:
        yield records
    finally:
        _clip_validation.reset(validation)
        _renders.reset(token)


def captures_clip_validation():
    return _clip_validation.get()


def record_validation(path, validation):
    _renders.get().setdefault(path_key(path), {})["validation"] = validation


def render_validation(path, version, *, required=None):
    records = _renders.get()
    checked = records.get(path_key(path), {}).get("validation") if records is not None else None
    if checked and checked.version == version and (required is None or checked.required == required):
        return checked


@contextmanager
def checked_render(path, version):
    """Yield a function that returns what is known of a render made inside, or None when it was not checked."""
    with capture_renders(clip_validation=True):
        yield lambda: render_validation(path, version)


def record_render(path, sequence, paths, spec, *, captions, fit, loop_asset_ids, image_asset_ids, crop_x, caption_exclusions, gameplay_rate="1/1"):
    records = _renders.get()
    if records is not None:
        records.setdefault(path_key(path), {}).update(sequence=sequence.model_copy(deep=True), paths=dict(paths),
            spec=spec.model_copy(deep=True), captions=captions.model_copy(deep=True) if captions else None,
            fit=fit, gameplay_rate=gameplay_rate, loop_asset_ids=list(loop_asset_ids), image_asset_ids=list(image_asset_ids),
            caption_exclusions=[area.model_copy(deep=True) for area in caption_exclusions],
            crop_x=str(crop_x).replace("\\,", ",") if crop_x is not None else None)


def relocated_render(before, after, *, keep_validation=False):
    records = _renders.get()
    if records is not None and path_key(before) in records:
        record = records.pop(path_key(before))
        if not keep_validation:
            record.pop("validation", None)
        records[path_key(after)] = record
