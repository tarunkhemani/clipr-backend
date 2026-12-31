"""Output-bound interactive previews reuse saved render decisions, never providers.

Recipes and prepared manifests are immutable validated data assets. Existing
artifact aliases/reference-aware retention protect them and their source graph;
no revision, job result, cache evidence or historical record is rewritten.
"""
from pathlib import Path

from pydantic import ValidationError
import sqlalchemy as sa

from app.core.settings import get_settings
from app.domain.base import new_id, utc_now
from app.domain.hashing import digest
from app.domain.output_transform import NORMAL_RATE, OutputClock, retime_captions
from app.domain.playback import (PLAYBACK_VERSION, PlaybackManifest, PlaybackSource, PlaybackThumbnail, RenderRecipe)
from app.domain.records import MediaMetadata, Provenance
from app.domain.timeline import BIG_LOOK, Sequence
from app.media.arcade_split import picture_spec
from app.media.ass_captions import left_out_note
from app.media.captions import entries_from_transcript, track_from_entries, track_from_sequence
from app.media.export import EXPORT_VALIDATOR_VERSION, EXPORT_VERSION, LEGACY_EXPORT_VERSION, render_sequence
from app.media.frames import extract_source_frame
from app.media.framing import resized_crop_x
from app.media.preview import preview_spec
from app.media.probe import probe_media
from app.media.render_capture import checked_render, path_key
from app.media.versions import render_fingerprints
from app.storage import tables as t
from app.storage.asset_service import AssetService, PLAYBACK_VALIDATOR_VERSION, inspect_asset, media_record, sha256_file
from app.storage.repository import StoreError
from app.storage.resource_service import bounded_operation, capacity, check_execution
from app.storage.retention_service import assert_output_current

MAX_RECORD_BYTES = 8 * 1024 * 1024


def source_ids(sequence):
    return {i.asset_id for i in sequence.items if i.asset_id} | {a.asset_id for a in sequence.audio}


def clip_sequence_for_output(sequence, output_asset_id):
    sequence_id = digest({"clip_output": output_asset_id})[:32]
    if sequence.id == sequence_id:
        return sequence

    def rekey(entry):
        return entry.model_copy(update={"id": digest({"sequence": sequence_id, "entry": entry.id})[:32]})

    return sequence.model_copy(update={"id": sequence_id, "items": [rekey(item) for item in sequence.items],
        "audio": [rekey(item) for item in sequence.audio], "captions": [rekey(cue) for cue in sequence.captions]})


def clip_edit_sequence(recipe, sequences):
    """Resolve the edit base without changing an already published recipe."""
    base = clip_sequence_for_output(recipe.sequence, recipe.output_asset_id)
    saved = next((entry for entry in sequences if entry.id == base.id), None)
    if saved is not None or base.id == recipe.sequence.id:
        return base, saved
    legacy = next((entry for entry in sequences if entry.id == recipe.sequence.id), None)
    capture = legacy.captured_clip if legacy is not None else None
    if capture and capture.job_id != recipe.job_id and capture.output_asset_id != recipe.output_asset_id:
        # Older saved-video retries could copy all the IDs of another output.
        return base, None
    return recipe.sequence, legacy


def playback_alias(recipe):
    # Older readers can keep their own prepared, source-clock previews.
    return "playback_clip_rate_v1" if recipe.clip_rate != NORMAL_RATE else "playback"


def has_captioned_preview(recipe):
    return bool((recipe.caption_exclusions or recipe.sequence.arcade_loop
                 or (recipe.captions and recipe.captions.style.look == BIG_LOOK))
                and retime_captions(recipe.captions, OutputClock(recipe.spec, recipe.clip_rate)))


def write_playback_data(repository, record):
    assets, store = AssetService(repository), repository.store
    record = type(record).model_validate(record.model_dump(mode="json"))
    data = record.model_dump_json().encode("utf-8")
    if len(data) > MAX_RECORD_BYTES:
        raise StoreError("playback_too_large", "The saved playback description exceeds the local record limit.", 413)
    parents = source_ids(record.sequence) | {record.output_asset_id}
    if isinstance(record, PlaybackManifest):
        parents.update(asset_id for asset_id in (record.clean_asset_id, record.captioned_asset_id) if asset_id)
        parents.update(thumbnail.asset_id for thumbnail in record.thumbnails)
    with store.attempt() as attempt:
        temporary = Path(attempt.path(".json"))
        temporary.write_bytes(data)
        asset = assets._record(temporary, MediaMetadata(kind="data"), "application/json",
            Provenance(origin="derived", parent_asset_ids=sorted(parents)), validator_version=PLAYBACK_VALIDATOR_VERSION)
        destination = store.root / "clips" / f"{asset.id}.json"
        store.publish(attempt, temporary, destination,
            validate=lambda path: type(record).model_validate_json(Path(path).read_bytes()))
    return asset, destination


def captured_recipe(repository, job, output_asset_id, records, path):
    captured = records.get(path_key(path))
    if captured is None:
        return None
    mapped = {}
    with repository.engine.connect() as connection:
        for ephemeral_id, source_path in captured["paths"].items():
            source_path = repository.store.check(source_path)
            key = source_path.relative_to(repository.store.root).as_posix()
            asset_id = connection.execute(sa.select(t.assets.c.id).where(t.assets.c.storage_key == key)).scalar_one_or_none()
            if asset_id is None:
                # Compatibility adapters may consume an owned, byte-identical
                # working copy. Point the recipe at its validated retained
                # original; path names alone never identify equivalent media.
                retained = repository.find_source_asset(sha256_file(source_path))
                if retained is None:
                    raise StoreError("playback_source_missing", "A render source has no retained asset record.", 409)
                AssetService(repository).resolve(retained.id)
                asset_id = retained.id
            mapped[ephemeral_id] = asset_id
    sequence = captured["sequence"].model_dump(mode="json")
    for item in [*sequence["items"], *sequence["audio"]]:
        if item.get("asset_id"):
            item["asset_id"] = mapped[item["asset_id"]]
    return RenderRecipe(job_id=job.id, project_id=job.project_id, revision=job.revision,
        output_asset_id=output_asset_id, sequence=Sequence.model_validate(sequence), spec=captured["spec"],
        captions=captured["captions"], caption_exclusions=captured["caption_exclusions"],
        fit=captured["fit"], crop_x=captured["crop_x"], gameplay_rate=captured["gameplay_rate"],
        loop_asset_ids=sorted({mapped[i] for i in captured["loop_asset_ids"]}),
        image_asset_ids=sorted({mapped[i] for i in captured["image_asset_ids"]}),
        renderer_version=EXPORT_VERSION, dependency_versions=render_fingerprints())


class PlaybackService:
    def __init__(self, repository):
        self.repository, self.store = repository, repository.store
        self.assets = AssetService(repository)

    def _output(self, job_id, asset_id, revision):
        job = self.repository.get_job(job_id)
        render = next((s for s in job.stages if s.name == "render"), None)
        if job.revision != revision:
            raise StoreError("playback_revision_mismatch", "The selected playback belongs to another saved revision.", 409)
        if (job.state not in {"completed", "partial"} or render is None
                or render.state not in ({"completed", "failed"} if job.state == "partial" else {"completed"})
                or asset_id not in render.artifact_ids or asset_id not in job.artifact_ids):
            raise StoreError("playback_output_mismatch", "Select a validated video output of this saved job.", 409)
        try:
            asset, _ = self.assets.resolve(asset_id)
        except StoreError as error:
            # An expired MP4 is still the identity of a saved cut. Editing
            # validates the separate recipe and the original source bytes.
            if error.code != "asset_expired" or job.kind != "clip_extraction":
                raise
            asset = self.repository.get_asset(asset_id)
        if asset.metadata.kind != "video":
            raise StoreError("playback_output_mismatch", "The selected output is not a video.", 409)
        return job

    def _data(self, asset_id, model):
        asset, path = self.assets.resolve(asset_id)
        if asset.metadata.kind != "data" or asset.validator_version != PLAYBACK_VALIDATOR_VERSION or asset.size_bytes > MAX_RECORD_BYTES:
            raise StoreError("playback_invalid", "The saved playback record has no matching validation.", 409)
        try:
            return model.model_validate_json(path.read_bytes())
        except ValidationError as error:
            raise StoreError("playback_invalid", "The saved playback record needs recovery.", 409) from error

    def _recipe(self, job, asset_id):
        try:
            linked = self.repository.resolve_alias("playback_recipe", asset_id)
        except StoreError as error:
            if error.code != "asset_missing":
                raise
            linked = None
        if linked:
            recipe = self._data(linked, RenderRecipe)
        elif job.kind in {"preview", "export"}:
            exports = [self.repository.get_export(eid) for eid in job.export_ids]
            export = next((e for e in exports if e.asset_id == asset_id and e.revision == job.revision), None)
            if export is None:
                raise StoreError("playback_unavailable", "No playback description was saved for this output. The exact output is still available.", 409)
            revision = self.repository.get_revision(job.project_id, job.revision)
            sequence = next((s for s in revision.snapshot.sequences if s.id == export.sequence_id), None)
            if sequence is None or export.render_spec is None:
                raise StoreError("playback_unavailable", "No playback description was saved for this output. The exact output is still available.", 409)
            captions, _ = track_from_sequence(sequence, revision.snapshot.transcripts)
            spec = export.render_spec
            sequence = sequence.model_copy(update={"width": spec.width, "height": spec.height})
            images = [aid for aid in source_ids(sequence) if self.repository.get_asset(aid).metadata.kind == "image"]
            from app.storage.framing_service import captured_render_options
            from app.media.framing_regions import project_sequence_regions
            from app.media.framing import reserved_panels
            options = captured_render_options(self.repository, sequence)
            videos = {item.asset_id: probe_media(self.assets.resolve(item.asset_id)[1]).video
                      for item in sequence.items if item.protected_regions}
            rates = self.repository.exported_rates(export)
            clock = OutputClock(spec, rates.clip_rate)
            exclusions = project_sequence_regions(sequence, picture_spec(spec, sequence.arcade_loop), videos,
                                                  captions, source_fps=clock.source_fps) if captions else []
            if captions:
                exclusions.extend(reserved_panels(sequence.items))
            recipe = RenderRecipe(job_id=job.id, project_id=job.project_id, revision=job.revision,
                output_asset_id=asset_id, sequence=sequence, spec=spec, captions=captions, caption_exclusions=exclusions, **options,
                clip_rate=rates.clip_rate, gameplay_rate=rates.gameplay_rate,
                image_asset_ids=sorted(images), renderer_version=export.renderer_version,
                dependency_versions=export.dependency_versions)
        else:
            raise StoreError("playback_unavailable", "Interactive playback was not saved for this earlier render. You can play or download its exact output.", 409)
        if (recipe.job_id, recipe.project_id, recipe.revision, recipe.output_asset_id) != (job.id, job.project_id, job.revision, asset_id):
            raise StoreError("playback_output_mismatch", "The playback description belongs to another output or revision.", 409)
        return recipe

    def _hidden_transcript(self, recipe):
        sequence = recipe.sequence
        item = sequence.items[0]
        if item.source is None or any(i.source is None or i.asset_id != item.asset_id or
                i.source.start_us != item.source.start_us + i.timeline.start_us for i in sequence.items):
            return None
        job = self.repository.get_job(recipe.job_id)
        if sequence.reviewed_cut:
            transcripts = self.repository.get_revision(job.project_id, job.revision).snapshot.transcripts
            if sequence.captions:
                return track_from_sequence(sequence, transcripts, include_hidden=True)[0]
            analysis_id = sequence.reviewed_cut.analysis_id
        elif job.kind == "clip_extraction" and len(job.transcription_ids) == 1:
            analysis_id = job.transcription_ids[0]
        else:
            return None
        if not analysis_id:
            return None
        transcript = self.repository.get_speech_analysis(analysis_id).transcript
        if (not transcript or transcript.asset_id != item.asset_id or transcript.timing_granularity == "none"
                or transcript.timing_granularity == "segment" and not transcript.segment_texts):
            return None
        start = item.source.start_us
        entries = [entry for entry in entries_from_transcript(transcript)
                   if entry["start_us"] < start + sequence.duration_us and entry["end_us"] > start]
        return track_from_entries(entries, sequence.duration_us, source_start_us=start) if entries else None

    def _manifest(self, recipe):
        warnings = list(dict.fromkeys(item.framing_review for item in recipe.sequence.items if item.framing_review))
        clock = OutputClock(recipe.spec, recipe.clip_rate)
        captions = retime_captions(recipe.captions or self._hidden_transcript(recipe), clock)
        if captions is None:
            warnings.append("No timed transcript was saved for this output.")
        elif any(not group.words for group in captions.groups):
            warnings.append("Some text uses phrase timing. Select a phrase to seek to its measured start.")
        if recipe.captions and (note := left_out_note(recipe.captions)):
            warnings.append(note)
        sources = [PlaybackSource(asset_id=aid, kind=(asset := self.repository.get_asset(aid)).metadata.kind,
            duration_us=asset.metadata.duration_us, availability=asset.availability) for aid in sorted(source_ids(recipe.sequence))]
        return PlaybackManifest(job_id=recipe.job_id, project_id=recipe.project_id, revision=recipe.revision,
            output_asset_id=recipe.output_asset_id, recipe_hash=digest(recipe), sequence=recipe.sequence,
            clip_rate=recipe.clip_rate, output_duration_us=clock.duration_us(bool(recipe.sequence.audio))
                if recipe.clip_rate != NORMAL_RATE else None,
            captions=captions, captions_burned=bool(recipe.captions and captions), sources=sources,
            loop_asset_ids=recipe.loop_asset_ids, warnings=warnings)

    def _prepared(self, recipe):
        with self.repository.engine.connect() as connection:
            ids = connection.execute(sa.select(t.aliases.c.asset_id).where(t.aliases.c.kind == playback_alias(recipe),
                t.aliases.c.legacy_id == recipe.output_asset_id).order_by(t.aliases.c.item.desc())).scalars().all()
        for asset_id in ids:
            try:
                record = self._data(asset_id, PlaybackManifest)
                if (record.job_id, record.project_id, record.revision, record.output_asset_id, record.recipe_hash) != (
                        recipe.job_id, recipe.project_id, recipe.revision, recipe.output_asset_id, digest(recipe)):
                    raise StoreError("playback_output_mismatch", "The prepared preview belongs to another output.", 409)
                if not record.clean_asset_id:
                    raise StoreError("playback_invalid", "The prepared preview has no clean video.", 409)
                clean, _ = self.assets.resolve(record.clean_asset_id)
                if clean.metadata.kind != "video" or clean.provenance.parent_asset_ids != sorted(source_ids(recipe.sequence)):
                    raise StoreError("playback_invalid", "The clean preview does not match its retained sources.", 409)
                if bool(record.captioned_asset_id) != has_captioned_preview(recipe):
                    raise StoreError("playback_invalid", "The prepared preview does not match its saved caption protection.", 409)
                if record.captioned_asset_id:
                    captioned, _ = self.assets.resolve(record.captioned_asset_id)
                    if (captioned.metadata != clean.metadata or captioned.provenance.parent_asset_ids !=
                            sorted(source_ids(recipe.sequence) | {recipe.output_asset_id})):
                        raise StoreError("playback_invalid", "The captioned preview does not match the saved output.", 409)
                for thumbnail in record.thumbnails:
                    image, _ = self.assets.resolve(thumbnail.asset_id)
                    if image.metadata.kind != "image" or image.provenance.parent_asset_ids != [clean.id]:
                        raise StoreError("playback_invalid", "The preview thumbnail does not match its clean video.", 409)
                # Availability is a current observation, never a rewrite of the saved manifest.
                current = self._manifest(recipe)
                return record.model_copy(update={"sources": current.sources, "captions": current.captions,
                    "captions_burned": current.captions_burned, "warnings": current.warnings})
            except StoreError as error:
                if error.code not in {"asset_missing", "asset_expired"}:
                    raise
        return None

    def _playable_output(self, job_id, asset_id, revision):
        # Source-based editing also uses _output. Gate playback separately so
        # that an expired download does not prevent recreating a saved edit.
        with self.repository.engine.connect() as connection:
            assert_output_current(connection, job_id, get_settings(), utc_now())
        return self._output(job_id, asset_id, revision)

    def read(self, job_id, asset_id, revision):
        job = self._playable_output(job_id, asset_id, revision)
        recipe = self._recipe(job, asset_id)
        return self._prepared(recipe) or self._manifest(recipe)

    def _publish_media(self, attempt, temporary, *, parents, image=False, checked=None):
        metadata, media_type = media_record(checked.metadata) if checked else inspect_asset(temporary, image=image)
        asset = self.assets._record(temporary, metadata, media_type,
            Provenance(origin="derived", parent_asset_ids=sorted(parents)))
        if checked:
            checked.verify_hash(asset.sha256)
        destination = self.store.root / "clips" / f"{asset.id}{Path(temporary).suffix}"
        def validate(path):
            if sha256_file(path) != asset.sha256:
                raise StoreError("asset_changed", "Prepared preview bytes changed before publication.", 409)
        self.store.publish(attempt, temporary, destination, validate=validate)
        return asset, destination

    @bounded_operation("preview")
    def prepare(self, job_id, asset_id, revision):
        job = self._playable_output(job_id, asset_id, revision)
        recipe = self._recipe(job, asset_id)
        versions = render_fingerprints()
        if "caption_fallback" not in recipe.dependency_versions:
            versions.pop("caption_fallback", None)
        if (recipe.renderer_version not in {EXPORT_VERSION, LEGACY_EXPORT_VERSION}
                or any(recipe.dependency_versions.get(k) != value for k, value in versions.items())):
            raise StoreError("playback_renderer_changed", "The renderer changed since this output was saved. Its exact output remains available.", 409)
        record = self._prepared(recipe)
        if record:
            return record
        input_hash = digest({"version": PLAYBACK_VERSION, "recipe": recipe.model_dump(mode="json"), "dependencies": versions})
        published = []
        try:
            with capacity("cache", key=f"playback:{input_hash}", busy_code="preview_busy"), capacity("render", busy_code="preview_busy"):
                record = self._prepared(recipe)
                if record:
                    return record
                paths = {aid: str(self.assets.resolve(aid)[1]) for aid in source_ids(recipe.sequence)}
                spec = preview_spec(recipe.spec, "draft")
                record = self._manifest(recipe)
                duration_us = record.output_duration_us or recipe.spec.duration_us
                sequence = recipe.sequence.model_copy(deep=True, update={"width": spec.width, "height": spec.height,
                    "captions_required": False, "captions": []})
                crop_x = recipe.crop_x
                if crop_x is not None:
                    crop_x = resized_crop_x(paths[sequence.items[0].asset_id], crop_x,
                        picture_spec(recipe.spec, sequence.arcade_loop), picture_spec(spec, sequence.arcade_loop))
                with self.store.attempt() as attempt:
                    temporary = attempt.path(".mp4")
                    with checked_render(temporary, EXPORT_VALIDATOR_VERSION) as validation:
                        render_sequence(sequence, paths, temporary, spec=spec, captions=None, fit=recipe.fit,
                            loop_asset_ids=recipe.loop_asset_ids, image_asset_ids=recipe.image_asset_ids, crop_x=crop_x,
                            clip_rate=recipe.clip_rate, gameplay_rate=recipe.gameplay_rate)
                        checked = validation()
                    clean = self._publish_media(attempt, temporary, parents=source_ids(recipe.sequence), checked=checked)
                    published.append(clean)
                    captioned_id = None
                    if has_captioned_preview(recipe):
                        temporary = attempt.path(".mp4")
                        with checked_render(temporary, EXPORT_VALIDATOR_VERSION) as validation:
                            render_sequence(sequence, paths, temporary, spec=spec, captions=recipe.captions, fit=recipe.fit,
                                loop_asset_ids=recipe.loop_asset_ids, image_asset_ids=recipe.image_asset_ids, crop_x=crop_x,
                                caption_exclusions=recipe.caption_exclusions, caption_canvas=(recipe.spec.width, recipe.spec.height),
                                clip_rate=recipe.clip_rate, gameplay_rate=recipe.gameplay_rate)
                            checked = validation()
                        captioned = self._publish_media(attempt, temporary, checked=checked,
                                                        parents=source_ids(recipe.sequence) | {recipe.output_asset_id})
                        published.append(captioned)
                        captioned_id = captioned[0].id
                    thumbnails = []
                    count = min(8, OutputClock(spec, recipe.clip_rate).frame_count)
                    for index in range(count):
                        check_execution()
                        time_us = min(duration_us - 1, index * duration_us // count)
                        image_path = attempt.path(".png")
                        extract_source_frame(str(clean[1]), time_us, image_path, max_side=160)
                        image = self._publish_media(attempt, image_path, parents=[clean[0].id], image=True)
                        published.append(image)
                        thumbnails.append(PlaybackThumbnail(asset_id=image[0].id, time_us=time_us))
                record = record.model_copy(update={"clean_asset_id": clean[0].id,
                    "captioned_asset_id": captioned_id, "thumbnails": thumbnails})
                saved = write_playback_data(self.repository, record)
                published.append(saved)
                check_execution()
                with self.repository.publication() as connection:
                    # Atomic registration protects every derivative and its source graph.
                    for asset, path in published:
                        self.repository.register_asset(asset, path, connection=connection)
                    next_item = connection.execute(sa.select(sa.func.coalesce(sa.func.max(t.aliases.c.item), -1) + 1).where(
                        t.aliases.c.kind == playback_alias(recipe), t.aliases.c.legacy_id == asset_id)).scalar_one()
                    self.repository.register_asset(saved[0], saved[1], alias=(playback_alias(recipe), asset_id, next_item), connection=connection)
                    if connection.scalar(sa.select(t.clip_output_windows.c.mode).where(
                            t.clip_output_windows.c.job_id == job_id)):
                        assert_output_current(connection, job_id, get_settings(), utc_now())
                        connection.execute(t.clip_output_links.insert(), [
                            dict(job_id=job_id, asset_id=asset.id, export_id="") for asset, _ in published])
                return record
        except BaseException:
            for asset, path in reversed(published):
                self.assets.discard_unregistered_asset(asset, path)
            raise
