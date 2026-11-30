"""Preview fidelity changes encoding/canvas only; edits, audio and clocks are shared."""
from fractions import Fraction

from app.domain.export import ExportSpec
from app.domain.preview import DRAFT_MAX_SIDE
from app.media.errors import MediaError
from app.media.export import render_sequence

PREVIEW_VERSION = "revision-preview-v1"


def preview_spec(export_spec, mode):
    export_spec = ExportSpec.model_validate(export_spec.model_dump(mode="json"))
    if mode == "exact":
        return export_spec
    if mode != "draft":
        raise MediaError("invalid_preview_mode", "Choose a draft or exact render preview.", stage="preview")
    scale = min(Fraction(1), Fraction(DRAFT_MAX_SIDE, max(export_spec.width, export_spec.height)))
    def even(value):
        return max(16, 2 * (value * scale // 2))
    return ExportSpec.model_validate({**export_spec.model_dump(mode="json"), "width": even(export_spec.width),
                                     "height": even(export_spec.height), "crf": 26, "preset": "ultrafast"})


def render_preview(sequence, paths, output_path, *, mode="draft", export_spec=None, **options):
    final = export_spec or ExportSpec.from_sequence(sequence)
    if (sequence.width, sequence.height, sequence.frame_rate.fraction(), sequence.duration_us) != (
            final.width, final.height, final.frame_rate.fraction(), final.duration_us):
        raise MediaError("export_spec_mismatch", "The preview export specification must match the saved sequence.", stage="preview")
    spec = preview_spec(final, mode)
    if sequence.captured_clip and "caption_canvas" not in options:
        options["caption_canvas"] = (final.width, final.height)
    if options.get("crop_x") is not None and (spec.width, spec.height) != (final.width, final.height):
        from types import SimpleNamespace
        from app.media.normalization import geometry_for
        from app.media.probe import probe_media
        source = probe_media(paths[sequence.items[0].asset_id]).video
        original = geometry_for(source, SimpleNamespace(width=final.width, height=final.height, fit="cover"))
        reduced = geometry_for(source, SimpleNamespace(width=spec.width, height=spec.height, fit="cover"))
        before, after = original.scaled_width - final.width, reduced.scaled_width - spec.width
        options["crop_x"] = f"({options['crop_x']})*{after}/{before}" if before else "0"
    sequence = sequence.model_copy(deep=True, update={"width": spec.width, "height": spec.height})
    return render_sequence(sequence, paths, output_path, spec=spec, **options)
