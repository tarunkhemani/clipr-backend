"""Correct a clip output without mutating its captured job, source or sibling.

Only the selected item is replaced in a new project revision. The immutable
recipe supplies reset and the original caption occurrences; no selection,
transcription, detector or provider runs as part of a framing edit.
"""
from collections import defaultdict
from types import SimpleNamespace

import sqlalchemy as sa

from app.domain.base import Rational
from app.domain.clip_review import clip_picture_and_sound_hash
from app.domain.framing import FramingSave, FramingSubject, FramingWorkspace
from app.domain.hashing import digest
from app.domain.playback import RenderRecipe
from app.domain.output_transform import OutputRates
from app.domain.export import ExportSpec
from app.domain.timeline import (CapturedClip, CropKeyframe, FramingRegion, FramingSaveReceipt,
                                 Interval, ProtectedArea, Sequence, SequenceItem, Transcript, Word)
from app.media.ass_captions import render_ass
from app.media.arcade_split import picture_spec
from app.media.captions import track_from_sequence
from app.core.settings import get_settings
from app.media.clip_edit import added_ids, caption_cues, continued_crop, rebase_shot, reviewed_shots
from app.media.errors import MediaError
from app.media.export import layout_item
from app.media.framing import fills_picture, framing_filters, layout_mode, panel_filters, reserved_panels, resized_crop_x
from app.media.framing_regions import project_sequence_regions
from app.media.probe import probe_media
from app.media.shot_framing import compose_faces, face_regions, full_height_width, panel_crop, union_boxes
from app.storage.asset_service import AssetService
from app.storage.playback_service import PlaybackService, clip_edit_sequence
from app.storage.repository import StoreError
from app.storage import tables as t
from app.worker.queue import JobQueue


MAX_ITEMS = 60  # An export takes at most 64 parts.


def matches(sequence, capture):
    saved = sequence.captured_clip
    identity = {"receipts", "original_sequence_hash"}
    return saved is not None and saved.model_dump(exclude=identity) == capture.model_dump(exclude=identity)


def _saved_sequence(revision, automatic):
    sequence = next((entry for entry in revision.snapshot.sequences if entry.id == automatic.id), None)
    if sequence is not None and not matches(sequence, automatic.captured_clip):
        raise StoreError("framing_sequence_mismatch", "The saved sequence belongs to a different clip.", 409)
    return sequence


def geometry_for_asset(asset):
    media = asset.metadata
    return SimpleNamespace(source_width=media.width, source_height=media.height,
        source_sar=media.sample_aspect_ratio or Rational(numerator=1, denominator=1),
        rotation_degrees=round((media.rotation or 0) / 90) * 90 % 360)


def people_in(item, shots):
    """The shot that was planned for an item of a clip, with the people Clipr followed in it, or None."""
    return next((shot for shot in shots if shot["source"]["start_us"] <= item.source.start_us
                 and item.source.end_us <= shot["source"]["end_us"]), None)


def planned_shots(repository, capture):
    """What was saved about each shot when a clip was planned: its people, the crop for the other picture and the rows that were used."""
    render = JobQueue(repository).results(capture.job_id).get("render")
    clip = next((clip for clip in (render.data.get("clips", []) if render else []) if clip.get("asset_id") == capture.output_asset_id), None)
    return render.data.get("shot_people", {}).get(str(clip["clip_number"]), []) if clip else []


def used_rows(shots):
    """The upper part of the picture that a clip shows, without the subtitles that are part of the video."""
    return next((shot["kept"] for shot in shots if "kept" in shot), 1)


def _subjects(items, samples, shots=()):
    subjects = []
    for item in items:
        if shot := people_in(item, shots):
            subjects.extend(FramingSubject(item_id=item.id, subject_id=person["id"], box=ProtectedArea.model_validate(person["box"]))
                            for person in shot["people"])
            continue
        boxes = defaultdict(list)
        for sample in samples:
            if item.source.start_us <= sample["source_us"] < item.source.end_us:
                for subject in sample.get("subjects", []):
                    boxes[subject["id"]].append(subject["box"])
        subjects.extend(FramingSubject(item_id=item.id, subject_id=identity,
            box=ProtectedArea.model_validate(union_boxes(positions))) for identity, positions in sorted(boxes.items()))
    return subjects


def _reset_sequence(repository, automatic, saved):
    if not saved or not saved.reviewed_cut:
        return automatic
    source = saved.reviewed_cut.source
    items = reviewed_shots(automatic.items, source, automatic.id, saved.reviewed_cut.source_asset_id)
    items = shaped_shots(repository, automatic, items, saved.arcade_loop)
    items = _reset_added(repository, automatic, items, saved)
    return saved.model_copy(update={"items": items, "captured_clip": automatic.captured_clip})


def has_shot_crops(repository, job_id):
    plan = JobQueue(repository).plan_for(job_id)
    return bool(plan and "clip_shot_crop" in plan.versions)


def shaped_shots(repository, automatic, items, arcade_loop):
    """Automatic crops of `items` for a picture with or without gameplay. Earlier jobs keep theirs."""
    if bool(arcade_loop) == bool(automatic.arcade_loop) or not has_shot_crops(repository, automatic.captured_clip.job_id):
        return items
    from app.media.clip_framing import refit_crops
    _, path = AssetService(repository).resolve(automatic.captured_clip.source_asset_id)
    video, shots = probe_media(path, required=("video",)).video, planned_shots(repository, automatic.captured_clip)
    picture, result = picture_spec(ExportSpec.from_sequence(automatic), arcade_loop), []
    for item in items:
        shot = people_in(item, shots)
        if shot and shot.get("other"):
            planned = layout_item({"source": shot["source"], "crop": [], **shot["other"]}, item.asset_id, shot["source"]["start_us"])
            planned = planned.model_copy(update={"id": item.id})
            result.append(rebase_shot(planned, item.source, item.source.start_us - item.timeline.start_us))
        else:  # Added seconds, and clips from before both crops were saved.
            result.extend(refit_crops([item], video, picture, kept=used_rows(shots)))
    return result


def captions_beside_faces(repository, sequence, spec, video, captions):
    """Keep captions off faces after an edit, in clips that were planned that way. Only where they find room."""
    from app.media.clip_framing import marked_items, without_marks
    capture = sequence.captured_clip
    plan = JobQueue(repository).plan_for(capture.job_id) if capture else None
    if not plan or "clip_caption_faces" not in plan.versions:
        return sequence
    recipe = PlaybackService(repository)._data(capture.recipe_asset_id, RenderRecipe)
    items = marked_items(sequence.items, planned_shots(repository, capture), captions, video, picture_spec(spec, sequence.arcade_loop),
                         spec.height, other=bool(sequence.arcade_loop) != bool(recipe.sequence.arcade_loop))
    marked = sequence.model_copy(update={"items": items})
    try:
        validate_clip_layout(marked, spec, video, captions)
    except (StoreError, MediaError):
        return sequence.model_copy(update={"items": [without_marks(item) for item in items]})
    return marked


def plans_added_seconds(repository, job_id):
    return get_settings().plan_added_seconds and has_shot_crops(repository, job_id)


def framed_additions(repository, automatic, items, source, arcade_loop):
    """Find the shots in seconds that were added to a clip. Returns the items and, by id, the neighbour a part continues."""
    from app.media.clip_framing import plan_added
    sides, result, continues = added_ids(automatic.id), [], {}
    asset, path = AssetService(repository).resolve(automatic.captured_clip.source_asset_id)
    kept = used_rows(planned_shots(repository, automatic.captured_clip))
    picture = picture_spec(ExportSpec.from_sequence(automatic), arcade_loop)
    for number, item in enumerate(items):
        if item.id not in sides:
            result.append(item)
            continue
        beside = number + 1 if sides[item.id] == "after" else number - 1
        neighbour = items[beside] if 0 <= beside < len(items) else None
        parts = plan_added(path, asset.sha256, source, picture, item, neighbour=sides[item.id] if neighbour else None, kept=kept)
        if len(items) + len(parts) > MAX_ITEMS:
            parts = [(item.model_copy(update={"framing": "fill"}), neighbour is not None)]
        # Count away from the clip, so that a correction stays with its shot when the clip gets longer again.
        order = -1 if sides[item.id] == "after" else 1
        named = [(part.model_copy(update={"id": digest({"added": item.id, "part": count})[:32] if count else item.id}), joined)
                 for count, (part, joined) in enumerate(parts[::order])]
        result.extend(part for part, _ in named[::order])
        continues.update({part.id: neighbour.id for part, joined in named if joined})
    return result, continues


def continue_neighbours(items, continues):
    """Parts of the same shot are shown alike, also when the neighbour was corrected by hand."""
    by_id, places = {item.id: item for item in items}, {item.id: number for number, item in enumerate(items)}
    return [continued_crop(item, by_id[continues[item.id]], at_end=places[continues[item.id]] < places[item.id])
            if item.id in continues and item.framing_override is None else item for item in items]


def _reset_added(repository, automatic, items, saved):
    """The automatic framing of added seconds. It is what was saved, except where somebody corrected it."""
    captured = {item.id: item for item in items if item.id not in added_ids(automatic.id)}
    if not captured.keys() <= {item.id for item in saved.items}:
        return items
    replaced, planned = {}, None
    for item in saved.items:
        if item.id in captured:
            continue
        if item.framing_override is None:
            replaced[item.id] = item
            continue
        if planned is None:
            planned = {}
            if plans_added_seconds(repository, automatic.captured_clip.job_id):
                parts, continues = framed_additions(repository, automatic, items, saved.reviewed_cut.source, saved.arcade_loop)
                shown = {item.id: item for item in saved.items if item.id in captured}
                planned = {part.id: part for part in continue_neighbours([shown.get(part.id, part) for part in parts], continues)}
        found = planned.get(item.id)
        replaced[item.id] = found if found and found.source == item.source else SequenceItem(
            id=item.id, asset_id=item.asset_id, source=item.source, timeline=item.timeline, framing="fit")
    return [captured.get(item.id) or replaced[item.id] for item in saved.items]


def halves_clear_of_captions(sequence, spec, video, captions, kept=1):
    """Show one crop in shots where the captions would cover somebody in the two automatic halves."""
    from app.media.clip_framing import crowded_halves, refit_crops
    picture = picture_spec(spec, sequence.arcade_loop)
    items = list(sequence.items)
    for number in crowded_halves(items, captions, video, picture, spec.height):
        if items[number].framing_override is None:
            items[number], = refit_crops([items[number]], video, picture, both_sides=False, kept=kept)
    return sequence.model_copy(update={"items": items})


def validate_clip_layout(sequence, spec, video, captions):
    canvas, spec = spec, picture_spec(spec, sequence.arcade_loop)
    if len(sequence.items) > 64:
        raise StoreError("export_track_limit", "This edit contains more than 64 picture intervals.", 422)
    for item in sequence.items:
        if spec.frame_boundary(item.timeline.start_us) == spec.frame_boundary(item.timeline.end_us):
            raise StoreError("edit_shorter_than_frame", "An edited shot has no output frame. Move the boundary by a frame.", 422)
    for item in sequence.items:
        if item.panels:
            panel_filters(video, spec, item.panels, "video", "picture")
        else:
            framing_filters(video, spec, item.framing, crop=item.crop)
    exclusions = project_sequence_regions(sequence, spec, {sequence.items[0].asset_id: video}, captions)
    if captions:
        exclusions.extend(reserved_panels(sequence.items))
        render_ass(captions, canvas.width, canvas.height, layout_height=spec.height, exclusions=exclusions)


KEPT_WHOLE = "These people do not fit in two halves. The full picture is kept; check both people at phone size."


def shown_halves(sequence, item, spec, video, captions):
    """Halves chosen by hand stay, also when the captions find no place clear of the faces."""
    from app.media.clip_framing import crowded_halves, without_faces
    if not crowded_halves([item], captions, video, picture_spec(spec, sequence.arcade_loop), spec.height):
        return sequence
    item = item.model_copy(update={"protected_regions": without_faces(item), "framing_review": "Captions can cover part of a face in this shot."})
    return sequence.model_copy(update={"items": [item if entry.id == item.id else entry for entry in sequence.items]})


class FramingService:
    def __init__(self, repository):
        self.repository = repository
        self.assets = AssetService(repository)
        self.playback = PlaybackService(repository)

    def _capture(self, job_id, output_id, revision, cut_id, *, edit_revision=None):
        job = self.playback._output(job_id, output_id, revision)
        results = JobQueue(self.repository).results(job.id)
        render = results.get("render")
        clip = next((clip for clip in (render.data.get("clips", []) if render else []) if clip.get("asset_id") == output_id), None)
        recommendation = clip.get("recommendation") if clip else None
        if job.kind != "clip_extraction" or clip is None:
            raise StoreError("framing_cut_mismatch", "Open framing from this clip's captured cut.", 409)
        recipe = self.playback._recipe(job, output_id)
        recipe_id = self.repository.resolve_alias("playback_recipe", output_id)
        if recommendation:
            source = Interval.model_validate(recommendation["source"])
            captured_cut = recommendation.get("cut_id")
        else:
            from app.storage.clip_review_service import ClipReviewService
            review = ClipReviewService(self.repository)
            asset, analysis = review._source(job, results)
            source, captured_cut, _ = review.captured_output(output_id, results, recipe, asset, analysis)
        if captured_cut != cut_id:
            raise StoreError("framing_cut_mismatch", "Open framing from this clip's captured cut.", 409)
        source_ids = {item.asset_id for item in recipe.sequence.items}
        if len(source_ids) != 1 or None in source_ids or any(item.source is None for item in recipe.sequence.items):
            raise StoreError("framing_source_mismatch", "This clip has no single captured source clock.", 409)
        source_id, = source_ids
        asset, _ = self.assets.resolve(source_id)
        capture = CapturedClip(job_id=job.id, job_revision=revision, output_asset_id=output_id,
            recipe_asset_id=recipe_id, recipe_hash=digest(recipe), cut_id=cut_id, source_asset_id=source_id, source=source)
        edit = self.repository.get_revision(job.project_id, edit_revision)
        base, _ = clip_edit_sequence(recipe, edit.snapshot.sequences)
        evidence = next((entry for entry in render.data.get("shot_analysis", {}).get("clips", [])
                         if entry.get("clip_number") == clip["clip_number"] and entry.get("cut_id", cut_id) == cut_id), {})
        samples = [sample for shot in evidence.get("shots", []) for sample in shot.get("samples", [])]
        items = []
        for original in base.items:
            regions = []
            for layout in evidence.get("layouts", []):
                if layout["source"]["start_us"] >= original.source.end_us or layout["source"]["end_us"] <= original.source.start_us:
                    continue
                for region in layout.get("caption_regions", []):
                    start, end = max(region["source"]["start_us"], original.source.start_us), min(region["source"]["end_us"], original.source.end_us)
                    if start >= end:
                        continue
                    required = next((entry for entry in layout.get("required_regions", []) if entry["box"] == region["box"]), {})
                    regions.append(FramingRegion(timeline=Interval(start_us=start - original.source.start_us, end_us=end - original.source.start_us),
                        box=ProtectedArea.model_validate(region["box"]), origin="automatic",
                        role=required.get("role", "region"), subject_id=required.get("subject_id")))
            items.append(original.model_copy(deep=True, update={"framing": original.framing or layout_mode(recipe.fit),
                                                                "protected_regions": [*original.protected_regions, *regions]}))
        cues = caption_cues(recipe.captions, base.id)
        sequence = Sequence.model_validate(base.model_copy(deep=True, update={"items": items, "captured_clip": capture,
            "captions": cues, "captions_required": bool(cues),
            **({"caption_style": recipe.captions.style, "protected_areas": recipe.captions.protected_areas} if recipe.captions else {})}).model_dump())
        sequence.captured_clip.original_sequence_hash = clip_picture_and_sound_hash(sequence)
        transcript = None
        speech = results.get("transcription")
        if speech and speech.data.get("analysis_id"):
            transcript = self.repository.get_speech_analysis(speech.data["analysis_id"]).transcript
        needed = {word_id for cue in cues for word_id in cue.word_ids}
        if needed and (transcript is None or not needed <= {word.id for word in transcript.words}):
            tokens = [word for group in recipe.captions.groups for word in group.words]
            if needed != {word.id for word in tokens}:
                raise StoreError("framing_caption_unavailable", "The captured caption occurrences cannot be restored. Keep the saved output available for review.", 409)
            transcript = Transcript(id=digest({"captured_transcript": source_id})[:32], asset_id=source_id, timing_granularity="word",
                text=" ".join(word.text for word in tokens), words=[Word(id=word.id, text=word.text,
                    source=Interval(start_us=source.start_us + word.timeline.start_us, end_us=source.start_us + word.timeline.end_us)) for word in tokens])
        # Phrase-timed captions have no invented word occurrences.
        if not needed and transcript is None:
            transcript = None
        if recipe.captions:
            restored, _ = track_from_sequence(sequence, [transcript] if transcript else [])
            if [(group.text, group.timeline, group.word_ids, group.words) for group in restored.groups] != [
                    (group.text, group.timeline, group.word_ids, group.words) for group in recipe.captions.groups]:
                raise StoreError("framing_caption_mismatch", "The captured caption words or timing disagree with the saved transcript.", 409)
        shots = render.data.get("shot_people", {}).get(str(clip["clip_number"]), [])
        return job, recipe, sequence, asset, transcript, (samples, shots), edit.revision

    def _workspace(self, capture_data, edit_revision=None):
        job, recipe, automatic, asset, _, (samples, shots), captured_revision = capture_data
        project = self.repository.get_project(job.project_id)
        revision = self.repository.get_revision(job.project_id, edit_revision or captured_revision)
        sequence = _saved_sequence(revision, automatic) or automatic
        saved = sequence is not automatic
        automatic = _reset_sequence(self.repository, automatic, sequence)
        preview = export_job = None
        if saved:
            with self.repository.engine.connect() as connection:
                row = connection.execute(sa.select(t.exports.c.record).where(t.exports.c.project_id == job.project_id,
                    t.exports.c.revision == revision.revision, t.exports.c.record["sequence_id"].as_string() == sequence.id,
                    t.exports.c.record["preview_mode"].as_string() == "draft")
                    .order_by(t.exports.c.record["created_at"].as_string().desc()).limit(1)).scalar_one_or_none()
                if row:
                    from app.domain.records import Export
                    preview = Export.model_validate(row)
                row = connection.execute(sa.select(t.jobs.c.record).where(t.jobs.c.project_id == job.project_id,
                    t.jobs.c.revision == revision.revision, t.jobs.c.record["kind"].as_string() == "export",
                    t.jobs.c.record["sequence_id"].as_string() == sequence.id)
                    .order_by(t.jobs.c.record["created_at"].as_string().desc()).limit(1)).scalar_one_or_none()
                if row:
                    from app.domain.records import Job
                    export_job = Job.model_validate(row)
        return FramingWorkspace(job_id=job.id, project_id=job.project_id, job_revision=job.revision,
            output_asset_id=recipe.output_asset_id, cut_id=automatic.captured_clip.cut_id, recipe_hash=digest(recipe),
            edit_revision=revision.revision, current_revision=project.current_revision, saved=saved,
             source_asset=asset, sequence=sequence, automatic_sequence=automatic, subjects=_subjects(sequence.items, samples, shots)[:256],
            preview=preview, export_job=export_job)

    def read(self, job_id, output_id, revision, cut_id, *, edit_revision=None):
        return self._workspace(self._capture(job_id, output_id, revision, cut_id, edit_revision=edit_revision))

    def _people_layout(self, original, override, shot, asset, spec, kept):
        """One person, or everybody, as Clipr followed them when it planned the clip."""
        from app.media.clip_framing import keep_both, refit_crops
        video = probe_media(self.assets.resolve(asset.id)[1], required=("video",)).video
        if override.mode == "both":
            found = keep_both(shot["people"], video, spec, kept=kept)
            if found is None:
                return {"framing": "fit", "crop": [], "panels": [], "framing_review": KEPT_WHOLE}
            layout, faces = found
            whole = Interval(start_us=0, end_us=original.timeline.end_us - original.timeline.start_us)
            return {**layout, "framing_review": None, "protected_regions": [FramingRegion(timeline=whole, role="face", origin="automatic",
                box=ProtectedArea(x=x0, y=y0, width=x1 - x0, height=y1 - y0)) for x0, y0, x1, y1 in faces]}
        person = next((person for person in shot["people"] if person["id"] == override.subject_id), None)
        if person is None:
            raise StoreError("framing_subject_mismatch", "Choose a subject observed in this captured shot.", 409)
        source = Interval.model_validate(shot["source"])
        item = SequenceItem(id=original.id, asset_id=original.asset_id, source=source, framing="manual", crop=person["crop"],
                            timeline=Interval(start_us=0, end_us=source.end_us - source.start_us))
        item, = refit_crops([rebase_shot(item, original.source, original.source.start_us)], video, spec, kept=kept)
        return {"framing": item.framing, "crop": item.crop, "panels": [], "framing_review": None, "protected_regions": []}

    def _resolve(self, original, override, asset, subjects, samples, spec, shots=()):
        if override is None:
            return original.model_copy(deep=True)
        duration = original.timeline.end_us - original.timeline.start_us
        from app.media.clip_framing import without_marks
        original = without_marks(original)  # The marks belong to the automatic crop.
        if fills_picture(original.panels):
            if override.mode == "both":
                return original.model_copy(deep=True, update={"framing_override": override})
            # The faces were marked for the two halves. Another choice need not keep both of them.
            original = original.model_copy(update={"protected_regions": [
                region for region in original.protected_regions if (region.role, region.origin) != ("face", "automatic")]})
        shot = people_in(original, shots) if override.mode in {"both", "subject"} else None
        if shot and len(shot["people"]) > (override.mode == "both") and not override.regions and not original.protected_regions:
            layout = self._people_layout(original, override, shot, asset, spec, used_rows(shots))
            return SequenceItem.model_validate({**original.model_dump(), **layout, "framing_override": override})
        screen = [region for region in original.protected_regions if region.role == "screen_result"]
        regions = [*original.protected_regions, *override.regions] if override.mode in {"fit", "fill"} else [*screen, *override.regions]
        framing, crop, panels, review = "fit", [], [], None
        geometry = geometry_for_asset(asset)
        if override.mode in {"fit", "fill", "manual"}:
            framing = override.mode
            crop = override.crop
        elif override.mode == "both":
            item_samples = [sample for sample in samples if original.source.start_us <= sample["source_us"] < original.source.end_us]
            shot = {"source": original.source.model_dump(), "samples": item_samples}
            faces, tracks = face_regions(shot)
            layout = {"source": shot["source"], "framing": "fit", "crop": [], "reason": "creator_keep_both"}
            if tracks:
                layout = compose_faces(shot, geometry, spec, faces, tracks, layout)
            else:
                layout["review"] = "Subject observations were unavailable. The full picture is kept; check both people at phone size."
            framing, crop, panels, review = layout["framing"], layout["crop"], layout.get("panels", []), layout.get("review")
            regions.extend(FramingRegion(timeline=Interval(start_us=0, end_us=duration), origin="automatic", role="face",
                subject_id=face["subject_id"], box=ProtectedArea.model_validate(face["box"])) for face in faces)
        else:
            if override.mode == "subject":
                subject = next((subject for subject in subjects if subject.item_id == original.id and subject.subject_id == override.subject_id), None)
                if subject is None:
                    raise StoreError("framing_subject_mismatch", "Choose a subject observed in this captured shot.", 409)
                regions.append(FramingRegion(timeline=Interval(start_us=0, end_us=duration), role="face", origin="automatic",
                                             subject_id=subject.subject_id, box=subject.box))
            box = union_boxes([region.box.model_dump() for region in regions])
            width, _, _, _ = full_height_width(geometry, spec)
            if box["width"] + .05 <= width:
                rect = ProtectedArea(x=min(1 - width, max(0, box["x"] + box["width"] / 2 - width / 2)), y=0, width=width, height=1)
            else:
                from app.media.shot_framing import display_pixels
                sw, sh, sar = display_pixels(geometry)
                rect = panel_crop(box, sw, sh, sar, spec)
            framing, crop = "manual", [CropKeyframe(time_us=0, **rect.model_dump())]
        return SequenceItem.model_validate({**original.model_dump(), "framing": framing, "crop": crop,
            "panels": panels, "protected_regions": regions, "framing_review": review, "framing_override": override})

    def save(self, job_id, output_id, request, *, client_id="local"):
        request = FramingSave.model_validate(request.model_dump())
        data = self._capture(job_id, output_id, request.revision, request.cut_id)
        job, recipe, automatic, asset, transcript, (samples, shots), _ = data
        if request.recipe_hash != digest(recipe):
            raise StoreError("framing_recipe_mismatch", "This correction belongs to another captured render. Reopen this clip's framing.", 409)
        request_hash = digest({"request": request.model_dump(mode="json"), "client_id": client_id})
        with self.repository.engine.begin() as connection:
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            current = self.repository._revision(connection, job.project_id)
            existing = _saved_sequence(current, automatic)
            receipt = next((receipt for receipt in existing.captured_clip.receipts if receipt.save_id == request.save_id and receipt.client_id == client_id), None) if existing else None
            if receipt:
                if receipt.request_hash != request_hash:
                    raise StoreError("idempotency_conflict", "This save key already identifies different framing. Check the saved shot before retrying.", 409)
                saved_revision = receipt.revision
            else:
                if current.revision != request.expected_revision:
                    raise StoreError("revision_conflict", "Newer edits exist. Reload the saved framing before applying your correction.", 409, current_revision=current.revision)
                reset = _reset_sequence(self.repository, automatic, existing)
                sequence = (existing or reset).model_copy(deep=True)
                if [item.id for item in sequence.items] != [item.id for item in reset.items] or sequence.audio != reset.audio:
                    raise StoreError("framing_item_mismatch", "The saved sequence changed its captured shots or audio. Reopen the original clip for review.", 409)
                original = next((item for item in reset.items if item.id == request.item_id), None)
                if original is None:
                    raise StoreError("framing_item_mismatch", "This correction belongs to another captured shot.", 409)
                spec = ExportSpec.from_sequence(sequence)
                resolved = self._resolve(original, request.override, asset, _subjects(reset.items, samples, shots), samples,
                                         picture_spec(spec, sequence.arcade_loop), shots)
                # Resolve from the automatic shot, never from an accumulating crop.
                sequence.items = [resolved if item.id == original.id else item for item in sequence.items]
                receipts = [*sequence.captured_clip.receipts, FramingSaveReceipt(save_id=request.save_id, client_id=client_id,
                    request_hash=request_hash, revision=current.revision + 1)][-64:]
                sequence.captured_clip = sequence.captured_clip.model_copy(update={"receipts": receipts})
                sequence = Sequence.model_validate(sequence.model_dump())
                snapshot = current.snapshot.model_copy(deep=True)
                if existing:
                    snapshot.sequences = [sequence if entry.id == existing.id else entry for entry in snapshot.sequences]
                else:
                    snapshot.sequences.append(sequence)
                if transcript:
                    prior = next((entry for entry in snapshot.transcripts if entry.id == transcript.id), None)
                    if prior is None:
                        snapshot.transcripts.append(transcript)
                    elif prior != transcript:
                        if prior.asset_id != transcript.asset_id or prior.timing_granularity != "word" or transcript.timing_granularity != "word":
                            raise StoreError("framing_caption_mismatch", "The captured occurrences conflict with the saved transcript.", 409)
                        words = {word.id: word for word in prior.words}
                        for word in transcript.words:
                            previous = words.get(word.id)
                            if previous and (previous.text != word.text or previous.source != word.source):
                                raise StoreError("framing_caption_mismatch", "A captured word changed its measured source time. Review the original cut.", 409)
                            words[word.id] = word
                        merged = sorted(words.values(), key=lambda word: (word.source.start_us, word.source.end_us, word.id))
                        combined = prior.model_copy(update={"words": merged, "text": " ".join(word.text for word in merged)})
                        snapshot.transcripts = [combined if entry.id == prior.id else entry for entry in snapshot.transcripts]
                needed = {asset.id, output_id, automatic.captured_clip.recipe_asset_id}
                needed.update(item.asset_id for item in sequence.audio)
                if transcript and transcript.raw_asr_asset_id:
                    needed.add(transcript.raw_asr_asset_id)
                snapshot.asset_ids = sorted(set(snapshot.asset_ids) | needed)
                captions, _ = track_from_sequence(sequence, snapshot.transcripts)
                video = probe_media(self.assets.resolve(asset.id)[1], required=("video",)).video
                if request.override and request.override.mode == "both":
                    sequence = shown_halves(sequence, resolved, spec, video, captions)
                    snapshot.sequences = [sequence if entry.id == sequence.id else entry for entry in snapshot.sequences]
                marked = sequence
                try:
                    validate_clip_layout(sequence, spec, video, captions)
                except (StoreError, MediaError):
                    # The new framing leaves no room to go around faces in the shots beside it.
                    from app.media.clip_framing import without_marks
                    sequence = sequence.model_copy(update={"items": [without_marks(item) for item in sequence.items]})
                    if sequence == marked:
                        raise
                    validate_clip_layout(sequence, spec, video, captions)
                    snapshot.sequences = [sequence if entry.id == sequence.id else entry for entry in snapshot.sequences]
                initial_rates = None if existing else (sequence.id, OutputRates(recipe.clip_rate, recipe.gameplay_rate))
                saved_revision = self.repository.save(job.project_id, current.revision, snapshot,
                    output_rates_change=initial_rates, connection=connection).revision
        return self._workspace(data, saved_revision)


def captured_encoding(repository, sequence):
    """An edited clip is compressed like the clip it was made from."""
    if sequence.captured_clip is None:
        return {}
    spec = PlaybackService(repository)._data(sequence.captured_clip.recipe_asset_id, RenderRecipe).spec
    return {"preset": spec.preset, "crf": spec.crf}


def captured_render_options(repository, sequence):
    """Restore opaque legacy crop decisions only from their trusted recipe."""
    capture = sequence.captured_clip
    if capture is None:
        return {}
    playback = PlaybackService(repository)
    recipe = playback._data(capture.recipe_asset_id, RenderRecipe)
    if (recipe.job_id, recipe.project_id, recipe.revision, recipe.output_asset_id, digest(recipe)) != (
            capture.job_id, repository.get_job(capture.job_id).project_id, capture.job_revision, capture.output_asset_id, capture.recipe_hash):
        raise StoreError("framing_recipe_mismatch", "The saved framing does not match its captured recipe.", 409)
    if (len(sequence.items) == 1 and sequence.items[0].framing_override is None
            and sequence.items[0].source == capture.source):
        crop_x = recipe.crop_x
        if crop_x is not None and bool(sequence.arcade_loop) != bool(recipe.sequence.arcade_loop):
            original = picture_spec(recipe.spec, recipe.sequence.arcade_loop)
            target = picture_spec(ExportSpec.from_sequence(sequence), sequence.arcade_loop)
            crop_x = resized_crop_x(repository.asset_path(capture.source_asset_id)[1], crop_x, original, target, changed_aperture=True)
        return {"fit": recipe.fit, "crop_x": crop_x}
    return {"fit": recipe.fit}
