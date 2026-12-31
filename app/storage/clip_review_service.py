"""Review and revise a cut using the original retained by a clip job."""
from bisect import bisect_left, bisect_right
from functools import lru_cache
import time

from pydantic import ValidationError

from app.domain.clip_review import ClipReview, ClipReviewEdit, ClipReviewFrames, transcript_cut_id
from app.domain.dialogue import dialogue_boundaries
from app.domain.export import ExportSpec
from app.domain.hashing import digest
from app.domain.output_transform import NORMAL_RATE, OutputRates
from app.domain.proxy import round_fraction
from app.domain.timeline import AudioItem, CaptionStyle, ClipReviewDecision, Interval, ReviewedCut, Sequence, caption_style_for
from app.media.captions import captions_for_fit_clip, fit_clip_phrases, reflow_fit_captions, seconds_us, track_from_sequence
from app.media.arcade_split import default_gameplay_rate, gameplay_choice, loop_identity, picture_spec
from app.media.clip_edit import caption_cues, retimed_cues, reviewed_shots, saved_shots
from app.media.export import media_origin
from app.media.import_limits import ImportLimits
from app.media.normalization import read_frame_timing
from app.media.probe import probe_media
from app.storage.asset_service import AssetService
from app.storage.playback_service import PlaybackService, clip_edit_sequence
from app.storage.repository import StoreError
from app.storage.resource_service import bounded_operation, capacity
from app.worker.queue import JobQueue
from app.worker.versions import planned_caption_look


def _manual_sequence_id(job_id, source_id):
    return digest({"manual_cut": job_id, "source": source_id})[:32]


def _neighboring_turns(analysis, interval):
    if analysis is None or interval is None:
        return None, None
    dialogue = dialogue_boundaries(analysis)
    usable = [unit for unit, section in zip(dialogue.units, dialogue.coverage_sections, strict=True) if section is not None]
    before = next((unit for unit in reversed(usable) if unit.source.end_us <= interval.start_us), None)
    after = next((unit for unit in usable if unit.source.start_us >= interval.end_us), None)
    return before, after


@lru_cache(maxsize=2)
def _frame_bounds(store, path, sha256):
    # The caller verifies the bytes. Key by content as well as location.
    limits, started = ImportLimits.configured(), time.monotonic()
    media = probe_media(path, required=("video",))
    if media.video.time_base is None:
        raise StoreError("clip_frames_unavailable", "The source has no measured video frame clock.", 422)
    origin = media_origin(path, media)
    with store.attempt() as attempt:
        points, _ = read_frame_timing(path, media.video.index, attempt, limits, started)
    ticks = (round_fraction(point * media.video.time_base * 1_000_000) - origin for point in points)
    return (0, *dict.fromkeys(point for point in ticks if 0 < point < media.duration_us), media.duration_us)


class ClipReviewService:
    def __init__(self, repository):
        self.repository = repository
        self.assets = AssetService(repository)
        self.playback = PlaybackService(repository)
        self.queue = JobQueue(repository)

    def _source(self, job, results):
        source = results.get("import") or results.get("prepare_source")
        speech = results.get("transcription")
        source_id = source.data.get("source_asset_id") if source else None
        analysis_id = speech.data.get("analysis_id") if speech else None
        if not source_id or not analysis_id or analysis_id not in job.transcription_ids:
            raise StoreError("clip_review_source_missing", "This job is missing the saved source or speech analysis.", 409)
        asset, _ = self.assets.resolve(source_id)
        analysis = self.repository.get_speech_analysis(analysis_id)
        if (asset.metadata.kind != "video" or analysis.source_asset_id != source_id or analysis.transcript is None
                or analysis.transcript.asset_id != source_id or speech.data.get("source_asset_id") != source_id):
            raise StoreError("clip_review_source_mismatch", "The saved analysis does not match this job's source video.", 409)
        return asset, analysis

    def _uploaded_source(self, job, results):
        plan = self.queue.plan_for(job.id)
        prepared = results.get("prepare_source")
        source_id = prepared.data.get("source_asset_id") if prepared else None
        if (not source_id or not plan or not plan.parameters.get("manual_source")
                or plan.parameters.get("source_asset_id") != source_id
                or source_id not in self.repository.get_revision(job.project_id, job.revision).snapshot.asset_ids):
            raise StoreError("clip_review_source_mismatch", "The uploaded video does not match the saved job.", 409)
        asset, _ = self.assets.resolve(source_id)
        if asset.metadata.kind != "video":
            raise StoreError("clip_review_source_mismatch", "The uploaded source has no video stream.", 409)
        return asset

    def captured_output(self, output_id, results, recipe, asset, analysis):
        selection, render = results.get("selection"), results.get("render")
        clips = [clip for clip in render.data.get("clips", []) if clip.get("asset_id") == output_id] if render else []
        matches = [candidate for candidate in selection.data.get("candidates", [])
                   if len(clips) == 1 and candidate.get("clip_number") == clips[0]["clip_number"]] if selection else []
        if len(matches) != 1:
            raise StoreError("clip_review_output_mismatch", "The saved output does not identify one selected cut.", 409)
        clip, candidate = clips[0], matches[0]
        captured = selection.data.get("selection_source", {})
        if captured and (captured.get("source_asset_id"), captured.get("analysis_id"), captured.get("transcript_id")) != (
                asset.id, analysis.id, analysis.transcript.id):
            raise StoreError("clip_review_source_mismatch", "The saved cut belongs to another source analysis.", 409)
        try:
            interval = Interval(start_us=candidate["start_us"] if "start_us" in candidate else seconds_us(candidate["start_time"]),
                                end_us=candidate["end_us"] if "end_us" in candidate else seconds_us(candidate["end_time"]))
        except (KeyError, ValueError, TypeError) as error:
            raise StoreError("clip_review_interval_mismatch", "The saved cut has no measured source interval.", 409) from error
        start, end = interval.start_us, interval.end_us
        recommendation = clip.get("recommendation")
        audio = recipe.sequence.audio
        if (end > asset.metadata.duration_us or recipe.sequence.duration_us != end - start
                or any(item.asset_id != asset.id or item.source is None or item.transition_in_us
                       or item.source.start_us != start + item.timeline.start_us
                       or item.source.end_us != start + item.timeline.end_us for item in recipe.sequence.items)
                or (asset.metadata.has_audio and (len(audio) != 1 or audio[0].role != "original"
                    or audio[0].asset_id != asset.id or audio[0].source != interval
                    or audio[0].timeline != Interval(start_us=0, end_us=end - start)))
                or (recommendation and (recommendation != candidate.get("recommendation")
                                        or recommendation.get("source") != interval.model_dump()))):
            raise StoreError("clip_review_interval_mismatch", "The output recipe and saved cut disagree about its source interval.", 409)
        cut_id = recommendation["cut_id"] if recommendation else candidate.get("cut_id")
        if cut_id is None:
            cut_id = transcript_cut_id(asset.id, analysis.id, interval)
        method = "reviewed" if recommendation else clip.get("selection_method", "legacy")
        return interval, cut_id, method

    def _workspace(self, job_id, revision, output_id):
        job = self.repository.get_job(job_id)
        if job.kind != "clip_extraction" or job.revision != revision or job.state not in {"completed", "partial"}:
            raise StoreError("clip_review_job_mismatch", "Choose a finished clip job and its saved revision.", 409)
        results = self.queue.results(job_id)
        uploaded = job.outcome == "manual_ready"
        if uploaded:
            asset, analysis = self._uploaded_source(job, results), None
            speech = results.get("transcription")
            if speech and speech.data.get("outcome") not in {"no_audio", "no_speech"}:
                asset, analysis = self._source(job, results)
        else:
            asset, analysis = self._source(job, results)
        analysis_id = analysis.id if analysis else None
        proposed = cut_id = recipe = None
        method = "manual"
        if output_id is not None:
            self.playback._output(job_id, output_id, revision)
            recipe = self.playback._recipe(job, output_id)
            proposed, cut_id, method = self.captured_output(output_id, results, recipe, asset, analysis)
        elif not uploaded and (job.outcome != "no_candidates" or job.artifact_ids
                              or not results.get("selection") or not results["selection"].no_candidates):
            raise StoreError("clip_review_manual_unavailable", "Choose a manual interval from a job that finished without suggested clips.", 409)
        current = self.repository.get_revision(job.project_id)
        decision = next((entry for entry in current.snapshot.clip_reviews
                         if (entry.job_id, entry.output_asset_id) == (job_id, output_id)), None)
        if decision and (decision.cut_id != cut_id or decision.source_asset_id != asset.id or decision.analysis_id != analysis_id
                         or (proposed and decision.source != proposed)
                         or decision.source.end_us > asset.metadata.duration_us):
            raise StoreError("clip_review_decision_mismatch", "The saved review belongs to a different cut or source interval.", 409)
        if recipe:
            automatic, sequence = clip_edit_sequence(recipe, current.snapshot.sequences)
        else:
            sequence_id = _manual_sequence_id(job_id, asset.id)
            sequence = next((entry for entry in current.snapshot.sequences if entry.id == sequence_id), None)
        if sequence:
            capture, edit = sequence.captured_clip, sequence.reviewed_cut
            if ((recipe and (not capture or (capture.job_id, capture.job_revision, capture.output_asset_id, capture.cut_id,
                          capture.source_asset_id, capture.source, capture.recipe_hash) !=
                          (job_id, revision, output_id, cut_id, asset.id, proposed, digest(recipe))))
                    or (not recipe and (capture or not edit))
                    or (edit and (edit.job_id, edit.analysis_id, edit.source_asset_id) != (job_id, analysis_id, asset.id))):
                raise StoreError("clip_review_sequence_mismatch", "The saved sequence belongs to a different clip or analysis.", 409)
            captions, _ = track_from_sequence(sequence, current.snapshot.transcripts)
        elif recipe and recipe.captions:
            cues = caption_cues(recipe.captions, automatic.id)
            captions = recipe.captions.model_copy(update={"groups": [
                group.model_copy(update={"id": cue.id}) for group, cue in zip(recipe.captions.groups, cues, strict=True)]})
        else:
            captions = None
        if recipe:
            original_loop = recipe.sequence.arcade_loop
            include_captions = bool(recipe.captions)
        else:
            plan = self.queue.plan_for(job_id)
            original_loop = plan.parameters.get("arcade_loop") if plan else None
            include_captions = analysis is not None and (not plan or plan.parameters.get("include_captions", True))
        if sequence and sequence.reviewed_cut:
            include_captions = sequence.reviewed_cut.captions_enabled
        current_loop = sequence.arcade_loop if sequence else original_loop
        rates = (self.repository.output_rates(job.project_id, current.revision, sequence.id) if sequence
                 else OutputRates(gameplay_rate=default_gameplay_rate(original_loop)))
        before, after = _neighboring_turns(analysis, proposed or (decision.source if decision else None))
        return ClipReview(project_id=job.project_id, job_id=job_id, job_revision=revision, current_revision=current.revision,
            source_asset=asset, analysis_id=analysis_id, output_asset_id=output_id, cut_id=cut_id, selection_method=method,
            proposed=proposed, before=before, after=after, decision=decision, sequence=sequence, captions=captions,
            include_gameplay=bool(current_loop), gameplay=gameplay_choice(current_loop), include_captions=include_captions,
            clip_rate=rates.clip_rate, gameplay_rate=rates.gameplay_rate), current, analysis, recipe, original_loop

    def read(self, job_id, revision, output_id=None):
        return self._workspace(job_id, revision, output_id)[0]

    def save(self, job_id, request):
        if request.choice == "manual":
            return self.edit(job_id, ClipReviewEdit(revision=request.revision, expected_revision=request.expected_revision,
                                                   interval=request.interval))
        workspace, current, *_ = self._workspace(job_id, request.revision, request.output_asset_id)
        decision = ClipReviewDecision(job_id=job_id, source_asset_id=workspace.source_asset.id, analysis_id=workspace.analysis_id,
            output_asset_id=workspace.output_asset_id,
            cut_id=workspace.cut_id, source=workspace.proposed, choice=request.choice)
        if decision == workspace.decision:
            return workspace
        if request.expected_revision != current.revision:
            raise StoreError("revision_conflict", "Newer edits exist. Reload the review before saving.", 409,
                             current_revision=current.revision)
        reviews = [entry for entry in current.snapshot.clip_reviews
                   if (entry.job_id, entry.output_asset_id) != (job_id, request.output_asset_id)]
        assets = [*current.snapshot.asset_ids, decision.source_asset_id]
        if decision.output_asset_id is not None:
            assets.append(decision.output_asset_id)
        snapshot = current.snapshot.model_copy(update={"clip_reviews": [*reviews, decision], "asset_ids": list(dict.fromkeys(assets))})
        saved = self.repository.save(workspace.project_id, current.revision, snapshot)
        return workspace.model_copy(update={"decision": decision, "current_revision": saved.revision})

    def edit(self, job_id, request):
        return self._edit(job_id, request, self._workspace(job_id, request.revision, request.output_asset_id))

    def change_options(self, job, output_id, options, *, require_sequence=False):
        context = self._workspace(job.id, job.revision, output_id)
        review = context[0]
        changes = options.model_dump(exclude={"expected_revision"}, exclude_none=True)
        if (review.sequence or not require_sequence) and all(getattr(review, field) == value for field, value in changes.items()):
            return review
        if options.expected_revision != review.current_revision:
            previous = self.repository.get_revision(job.project_id, options.expected_revision)
            prior = next((s for s in previous.snapshot.sequences if s.captured_clip and
                          s.captured_clip.output_asset_id == output_id), None)
            prior_rates = self.repository.output_rates(job.project_id, previous.revision, prior.id) if prior else OutputRates(
                gameplay_rate=default_gameplay_rate(context[-1]))
            if prior != review.sequence or prior_rates != OutputRates(review.clip_rate, review.gameplay_rate):
                raise StoreError("revision_conflict", "This clip has newer edits. Check its saved version and try again.",
                                 409, current_revision=review.current_revision)
        interval = review.sequence.reviewed_cut.source if review.sequence and review.sequence.reviewed_cut else review.proposed
        return self._edit(job.id, ClipReviewEdit(revision=job.revision, expected_revision=review.current_revision,
                                                 output_asset_id=output_id, interval=interval, **changes), context)

    def _edit(self, job_id, request, context):
        from app.storage.framing_service import (FramingService, captions_beside_faces, continue_neighbours, framed_additions, halves_clear_of_captions,
                                                 has_shot_crops, planned_shots, plans_added_seconds, shaped_shots, used_rows,
                                                 validate_clip_layout)

        workspace, current, analysis, recipe, original_loop = context
        source, asset = request.interval, workspace.source_asset
        if source.end_us > asset.metadata.duration_us:
            raise StoreError("clip_review_interval_outside_source", "Use a start and end within the saved source duration.", 422)
        framing = FramingService(self.repository)
        automatic = previous = workspace.sequence
        # A picture above gameplay has another shape, so the automatic crops are made again from the captured ones.
        reshape = (recipe is not None and request.include_gameplay not in (None, workspace.include_gameplay)
                   and has_shot_crops(self.repository, job_id))
        if not recipe:
            automatic = None
        elif reshape or previous is None or previous.reviewed_cut and previous.reviewed_cut.source != source:
            _, _, automatic, *_ = framing._capture(job_id, request.output_asset_id, request.revision, workspace.cut_id,
                                                   edit_revision=current.revision)
        base = previous or automatic
        enabled = workspace.include_captions if request.include_captions is None else request.include_captions
        if enabled and analysis is None:
            raise StoreError("clip_captions_unavailable", "This video has no timed transcript for captions.", 422)
        cut = ReviewedCut(job_id=job_id, analysis_id=workspace.analysis_id, source_asset_id=asset.id, source=source,
                          captions_enabled=enabled)
        previous_source = (previous.reviewed_cut.source if previous and previous.reviewed_cut else workspace.proposed)
        sequence_id = base.id if base else _manual_sequence_id(job_id, asset.id)
        duration = source.end_us - source.start_us
        arcade_loop = base.arcade_loop if base else original_loop
        if request.include_gameplay is False:
            arcade_loop = None
        elif request.gameplay:
            arcade_loop = loop_identity(request.gameplay)
        elif request.include_gameplay and not arcade_loop:
            arcade_loop = original_loop or loop_identity()
        if not arcade_loop and request.gameplay_rate not in (None, NORMAL_RATE):
            raise StoreError("gameplay_speed_without_panel", "Enable gameplay before changing its speed.", 422)
        clip_rate = request.clip_rate or workspace.clip_rate
        rate = (workspace.gameplay_rate if workspace.include_gameplay and gameplay_choice(arcade_loop) == workspace.gameplay
                else default_gameplay_rate(arcade_loop))
        gameplay_rate = (request.gameplay_rate or rate) if arcade_loop else NORMAL_RATE
        style = request.caption_style or (base.caption_style if base else CaptionStyle())
        cues = base.captions if base else []
        look_changed = request.caption_look is not None and request.caption_look != style.look
        if look_changed:
            original = recipe.captions.style if recipe and recipe.captions else None
            # Switching back restores where this clip's captions were first placed.
            style = original if original and original.look == request.caption_look else caption_style_for(request.caption_look)
        elif enabled and not cues and request.caption_style is None and style == CaptionStyle():
            # First captions on this clip. Use the look its job was submitted with.
            style = caption_style_for(request.caption_look or planned_caption_look(self.queue.plan_for(job_id)))
        try:
            spec = ExportSpec.from_sequence(base).model_copy(update={"duration_us": duration}) if base else ExportSpec(duration_us=duration)
            picture = picture_spec(spec, arcade_loop)
            if set(request.caption_text) - {cue.id for cue in cues}:
                raise StoreError("clip_caption_changed", "The selected caption changed. Reload the review before editing its text.", 409)
            cues = [cue.model_copy(update={"text": request.caption_text.get(cue.id, cue.text)}) for cue in cues]
            same_bounds = previous_source == source
            new_cues = enabled and not cues
            if analysis and (new_cues or (not same_bounds and (enabled or cues))):
                cues = retimed_cues(analysis.transcript, source, sequence_id, style, previous_source, cues)
            if request.include_captions is True and not cues:
                raise StoreError("clip_captions_unavailable", "There is no timed speech in this interval.", 422)
            kept = base and same_bounds and not reshape
            items = base.items if kept else reviewed_shots(automatic.items if automatic else [], source, sequence_id, asset.id)
            if automatic and not kept:
                items = shaped_shots(self.repository, automatic, items, arcade_loop)
            continues = {}
            if automatic and not kept and plans_added_seconds(self.repository, job_id):
                items, continues = framed_additions(self.repository, automatic, items, source, arcade_loop)
            if not kept and previous:
                items = saved_shots(items, previous.items, source.start_us)
            items = continue_neighbours(items, continues)
            if request.manual_framing:
                items = [framing._resolve(items[0], request.manual_framing, asset, [], [],
                                          picture)]
            timeline = Interval(start_us=0, end_us=duration)
            original = base.audio[0] if base and base.audio else None
            audio = [AudioItem(id=original.id if original else digest({"sequence": sequence_id, "audio": asset.id})[:32],
                asset_id=asset.id, source=source, timeline=timeline, role="original", gain=original.gain if original else 1)
                ] if asset.metadata.has_audio else []
            values = base.model_dump() if base else {"id": sequence_id}
            sequence = Sequence.model_validate({**values, "reviewed_cut": cut, "items": items, "duration_us": duration, "arcade_loop": arcade_loop,
                "audio": audio, "captions": cues, "caption_style": style, "captions_required": enabled and bool(cues)})
            transcripts = current.snapshot.transcripts
            if analysis:
                prior = next((entry for entry in transcripts if entry.id == analysis.transcript.id), None)
                if prior is None:
                    transcripts = [*transcripts, analysis.transcript]
                elif prior != analysis.transcript:
                    raise StoreError("clip_review_transcript_mismatch", "The measured transcript changed. Reopen the captured source.", 409)
            captions, _ = track_from_sequence(sequence, transcripts)
        except ValidationError as error:
            raise StoreError("invalid_clip_edit", "The trim, crop or captions exceed the supported timeline limits.", 422) from error
        decision = workspace.decision
        reviews = current.snapshot.clip_reviews
        if not recipe:
            decision = ClipReviewDecision(job_id=job_id, source_asset_id=asset.id, analysis_id=workspace.analysis_id, choice="manual", source=source)
            reviews = [entry for entry in reviews if (entry.job_id, entry.output_asset_id) != (job_id, None)] + [decision]
        rates = OutputRates(clip_rate, gameplay_rate)
        if sequence == previous and decision == workspace.decision and rates == OutputRates(workspace.clip_rate, workspace.gameplay_rate):
            return workspace
        if request.expected_revision != current.revision:
            raise StoreError("revision_conflict", "Newer edits exist. Reload the review before saving.", 409,
                             current_revision=current.revision)
        _, path = self.assets.resolve(asset.id)
        video = probe_media(path, required=("video",)).video
        if captions and request.caption_style is None and (new_cues or look_changed) and style == caption_style_for(style.look):
            captions = (captions_for_fit_clip(captions, video, picture, canvas_height=spec.height) if all(item.framing == "fit" for item in items)
                        else fit_clip_phrases(captions, picture.width, picture.height))
            sequence = sequence.model_copy(update={"caption_style": captions.style})
        elif (base and base.arcade_loop != arcade_loop and captions and request.caption_style is None
              and all(item.framing == "fit" for item in sequence.items)):
            captions = reflow_fit_captions(captions, video, picture_spec(spec, base.arcade_loop), picture, canvas_height=spec.height)
            sequence = sequence.model_copy(update={"caption_style": captions.style})
        if not kept and not request.manual_framing:
            kept_rows = used_rows(planned_shots(self.repository, sequence.captured_clip)) if sequence.captured_clip else 1
            sequence = halves_clear_of_captions(sequence, spec, video, captions, kept_rows)
        sequence = captions_beside_faces(self.repository, sequence, spec, video, captions)
        validate_clip_layout(sequence, spec, video, captions)
        needed = {asset.id}
        if sequence.captured_clip:
            needed.update((sequence.captured_clip.output_asset_id, sequence.captured_clip.recipe_asset_id))
        if analysis and analysis.transcript.raw_asr_asset_id:
            needed.add(analysis.transcript.raw_asr_asset_id)
        snapshot = current.snapshot.model_copy(update={"asset_ids": sorted(set(current.snapshot.asset_ids) | needed),
            "transcripts": transcripts, "clip_reviews": reviews, "sequences": [
                entry for entry in current.snapshot.sequences if entry.id != sequence_id] + [sequence]})
        saved = self.repository.save(workspace.project_id, current.revision, snapshot,
                                     output_rates_change=(sequence.id, rates))
        before, after = (workspace.before, workspace.after) if recipe else _neighboring_turns(analysis, source)
        return workspace.model_copy(update={"current_revision": saved.revision, "decision": decision, "before": before,
                                            "after": after, "sequence": sequence, "captions": captions,
                                            "include_gameplay": bool(arcade_loop), "gameplay": gameplay_choice(arcade_loop),
                                            "include_captions": enabled,
                                            "clip_rate": clip_rate, "gameplay_rate": gameplay_rate})

    @bounded_operation("proxy")
    def frames(self, job_id, revision, output_id, at_us):
        workspace = self.read(job_id, revision, output_id)
        asset, path = self.assets.resolve(workspace.source_asset.id)
        if at_us > asset.metadata.duration_us:
            raise StoreError("clip_review_interval_outside_source", "Choose a time within the saved source.", 422)
        with capacity("render", busy_code="clip_frames_busy"):
            bounds = _frame_bounds(self.repository.store, path, asset.sha256)
        before, after = bisect_left(bounds, at_us), bisect_right(bounds, at_us)
        return ClipReviewFrames(source_asset_id=asset.id, at_us=at_us,
            previous_us=bounds[before - 1] if before else None, next_us=bounds[after] if after < len(bounds) else None)
