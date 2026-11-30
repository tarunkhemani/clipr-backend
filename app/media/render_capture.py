"""Capture successful render decisions in the owning worker's context only."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_renders = ContextVar("clipr_render_capture", default=None)


def path_key(path):
    return str(Path(path).resolve()).casefold()


@contextmanager
def capture_renders():
    records = {}
    token = _renders.set(records)
    try:
        yield records
    finally:
        _renders.reset(token)


def record_render(path, sequence, paths, spec, *, captions, fit, loop_asset_ids, image_asset_ids, crop_x, caption_exclusions):
    records = _renders.get()
    if records is not None:
        records[path_key(path)] = dict(sequence=sequence.model_copy(deep=True), paths=dict(paths),
            spec=spec.model_copy(deep=True), captions=captions.model_copy(deep=True) if captions else None,
            fit=fit, loop_asset_ids=list(loop_asset_ids), image_asset_ids=list(image_asset_ids),
            caption_exclusions=[area.model_copy(deep=True) for area in caption_exclusions],
            crop_x=str(crop_x).replace("\\,", ",") if crop_x is not None else None)


def relocated_render(before, after):
    records = _renders.get()
    if records is not None and path_key(before) in records:
        records[path_key(after)] = records.pop(path_key(before))
