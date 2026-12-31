"""Bounded local preview execution with immutable revision/artifact persistence."""
from pathlib import Path

from app.domain.base import new_id, utc_now
from app.domain.export import ExportSpec
from app.domain.hashing import digest
from app.domain.output_transform import OutputClock, retime_captions
from app.domain.preview import PreviewRequest
from app.domain.records import CaptionSidecars, Export, MediaMetadata, Provenance
from app.media.ass_captions import left_out_note, render_srt
from app.media.captions import track_from_sequence
from app.media.export import EXPORT_VALIDATOR_VERSION, EXPORT_VERSION
from app.media.render_capture import checked_render
from app.media.preview import PREVIEW_VERSION, preview_spec, render_preview
from app.media.versions import render_fingerprints
from app.storage.asset_service import AssetService, CAPTION_SIDECAR_VALIDATOR_VERSION, inspect_asset, media_record, sha256_file
from app.storage.repository import StoreError
from app.storage.resource_service import bounded_operation, capacity


def _render_progress(report, frame_count):
    last_percent = 0

    def update(line):
        nonlocal last_percent
        key, _, value = line.strip().partition("=")
        value = value.strip()
        if key != "frame" or not value.isdecimal():
            return
        # Preserve the remaining progress for decoding and publication checks.
        percent = min(99, int(value) * 100 // frame_count)
        if percent >= last_percent + 2:
            report(percent / 100)
            last_percent = percent

    return update


class PreviewService:
    def __init__(self, repository):
        self.repository, self.store = repository, repository.store
        self.assets = AssetService(repository)

    def _cached(self, project_id, request, input_hash, *, kind, with_sidecars, record_export):
        result = self.repository.find_cached_export(project_id, input_hash, kind=kind)
        if result is None or (with_sidecars and result.caption_sidecars is None):
            return None
        if result.revision != request.revision:
            # Bind reused bytes to the newly requested revision.
            result = result.model_copy(update={"id": new_id(), "revision": request.revision, "created_at": utc_now()})
            return record_export(result)
        return result

    def _publish(self, attempt, temporary, asset, paths, published):
        destination = self.store.root / "clips" / f"{asset.id}{Path(temporary).suffix}"
        published.append((asset, destination))

        def validate(path):
            if sha256_file(path) != asset.sha256:
                raise StoreError("asset_changed", "Render bytes changed before publication.", 409)

        self.store.publish(attempt, temporary, destination, validate=validate, inputs=paths.values())

    def prepare(self, project_id, request, *, kind="preview"):
        request = PreviewRequest.model_validate(request.model_dump(mode="json"))
        revision = self.repository.get_revision(project_id, request.revision)
        sequence = next((s for s in revision.snapshot.sequences if s.id == request.sequence_id), None)
        if sequence is None:
            raise StoreError("sequence_missing", "Sequence not found in this revision.", 404)
        from app.storage.framing_service import captured_encoding
        final = request.export_spec or ExportSpec.from_sequence(sequence, **captured_encoding(self.repository, sequence))
        if (sequence.width, sequence.height, sequence.frame_rate.fraction(), sequence.duration_us) != (
                final.width, final.height, final.frame_rate.fraction(), final.duration_us):
            raise StoreError("export_spec_mismatch", "The preview export specification must match the saved sequence.")
        spec = preview_spec(final, request.mode)
        paths, images = {}, set()
        ids = {i.asset_id for i in sequence.items if i.asset_id} | {a.asset_id for a in sequence.audio}
        for asset_id in sorted(ids):
            asset, path = self.assets.resolve(asset_id)
            paths[asset_id] = str(path)
            if asset.metadata.kind == "image":
                images.add(asset_id)
        captions, warnings = track_from_sequence(sequence, revision.snapshot.transcripts)
        if captions and (note := left_out_note(captions)):
            warnings = [*warnings, note]
        if sequence.captured_clip:
            from app.storage.framing_service import captured_render_options
            captured_render_options(self.repository, sequence)
        preset = PREVIEW_VERSION + ":" + digest({"mode": request.mode, "export": final.model_dump(mode="json"),
                                                "render": spec.model_dump(mode="json")})
        if kind == "export":
            preset = "timeline-mp4-v1:" + digest(final)
        input_hash = self.repository.hashes(project_id, request.revision,
            {**render_fingerprints(), "renderer": EXPORT_VERSION, "preset": preset})[f"render:{sequence.id}"]
        return request, sequence, final, spec, paths, images, captions, warnings, preset, input_hash

    def create(self, project_id, request, *, record_export=None):
        return self._create(project_id, request, record_export=record_export)

    def create_export(self, project_id, request, *, record_export=None, report_progress=None):
        request = request.model_copy(update={"mode": "exact"})
        return self._create(project_id, request, kind="export", record_export=record_export, report_progress=report_progress)

    @bounded_operation("preview")
    def _create(self, project_id, request, *, kind="preview", record_export=None, report_progress=None):
        from app.storage.framing_service import captured_render_options

        request, sequence, final, spec, paths, images, captions, warnings, preset, input_hash = self.prepare(project_id, request, kind=kind)
        record_export = record_export or self.repository.record_export
        rates = self.repository.output_rates(project_id, request.revision, sequence.id)
        clock = OutputClock(spec, rates.clip_rate)
        sidecar_track = retime_captions(captions, clock) if kind == "export" and (sequence.reviewed_cut or sequence.captured_clip) else None
        with_sidecars = sidecar_track is not None
        cache_options = dict(kind=kind, with_sidecars=with_sidecars, record_export=record_export)
        cached = self._cached(project_id, request, input_hash, **cache_options)
        if cached is not None:
            return cached
        with capacity("cache", key=f"preview:{input_hash}", busy_code="preview_busy"), capacity("render", busy_code="preview_busy"):
            cached = self._cached(project_id, request, input_hash, **cache_options)
            if cached is not None:
                return cached
            with self.store.attempt() as attempt:
                temporary = attempt.path(".mp4")
                options = captured_render_options(self.repository, sequence)
                options.update(clip_rate=rates.clip_rate, gameplay_rate=rates.gameplay_rate)
                if report_progress is not None:
                    options["progress"] = _render_progress(report_progress, clock.frame_count)
                if with_sidecars:
                    ass_path = Path(attempt.path(".ass"))
                    options["capture_ass"] = ass_path.write_bytes
                with checked_render(temporary, EXPORT_VALIDATOR_VERSION) as validation:
                    render_preview(sequence, paths, temporary, mode=request.mode, export_spec=final,
                                   captions=captions, image_asset_ids=images, **options)
                    checked = validation()
                metadata, media_type = media_record(checked.metadata) if checked else inspect_asset(temporary)
                asset = self.assets._record(temporary, metadata, media_type,
                    Provenance(origin="derived", parent_asset_ids=sorted(paths)))
                if checked:
                    checked.verify_hash(asset.sha256)
                published, sidecars = [], {}
                try:
                    self._publish(attempt, temporary, asset, paths, published)
                    if with_sidecars:
                        srt_path = Path(attempt.path(".srt"))
                        srt_path.write_bytes(render_srt(sidecar_track).encode("utf-8"))
                        for path, subtitle_type in ((ass_path, "text/x-ssa"), (srt_path, "application/x-subrip")):
                            format_name = path.suffix[1:]
                            subtitle = self.assets._record(path, MediaMetadata(kind="data", format_name=format_name),
                                subtitle_type, Provenance(origin="derived", parent_asset_ids=[asset.id]),
                                validator_version=CAPTION_SIDECAR_VALIDATOR_VERSION)
                            self._publish(attempt, path, subtitle, paths, published)
                            sidecars[format_name] = subtitle.id
                    result = Export(id=new_id(), project_id=project_id, revision=request.revision,
                        sequence_id=sequence.id, asset_id=asset.id, kind=kind, renderer_version=EXPORT_VERSION,
                        preset_version=preset, input_hash=input_hash, warnings=warnings, created_at=utc_now(),
                        dependency_versions=render_fingerprints(),
                        preview_mode=request.mode if kind == "preview" else None,
                        preview_label=("Draft preview (reduced resolution)" if request.mode == "draft" else "Exact render preview") if kind == "preview" else None,
                        export_spec=final, render_spec=spec,
                        caption_sidecars=CaptionSidecars(**sidecars) if sidecars else None)
                    return record_export(result, artifact=published[0], sidecar_artifacts=published[1:])
                except BaseException:
                    for owned_asset, destination in published:
                        self.assets.discard_unregistered_asset(owned_asset, destination)
                    raise
