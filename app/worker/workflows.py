"""Stage adapters reuse the proven P03/P04 services and legacy editorial choices."""
from itertools import chain
from uuid import UUID, uuid5

from app.domain.dialogue import (
    DialogueOptions, LEGACY_TRANSCRIPT_PROMPT_VERSION, PASSAGE_PROMPTS, PASSAGE_PROMPT_VERSION, TRANSCRIPT_SELECTOR_VERSION,
    dialogue_boundaries,
)
from app.domain.dialogue_discovery import RANK_VERSION, REVIEW_VERSIONS, SOURCE_SCAN_VERSIONS
from app.domain.narration import NarrationRequest
from app.domain.preview import PreviewRequest
from app.domain.records import ErrorDetail, Provenance, Stage
from app.domain.speech import TranscriptionRequest
from app.domain.timeline import Interval, ScriptWord
from app.domain.hashing import digest
from app.media.errors import MediaError, public_error
from app.media.export import EXPORT_VERSION, LEGACY_EXPORT_VERSION
from app.media.subject_tracking import SHOT_REGIONS_VERSION
from app.storage.asset_service import AssetService, inspect_asset
from app.storage.narration_service import NarrationService
from app.storage.preview_service import PreviewService
from app.storage.repository import StoreError
from app.storage.speech_service import SpeechService
from app.worker.contracts import StageOutput
from app.worker.queue import retry_error
from app.storage.cache_service import CacheService
from app.worker.versions import workflow_versions


def narration(context):
    parameters = context.claim.plan.parameters
    script = parameters.get("script") or context.result("script").data["script"]
    revision = context.repository.get_revision(context.claim.job.project_id, context.claim.job.revision)
    words = revision.snapshot.script or [ScriptWord(id=uuid5(UUID(context.claim.job.id), f"word:{i}:{word}").hex, text=word)
                                        for i, word in enumerate(script.split())]
    request = NarrationRequest(text=script, script=words, voice=parameters["voice"])
    result = NarrationService(context.repository).create(request)
    artifacts = [aid for aid in (result.audio_asset_id, result.raw_timing_asset_id) if aid]
    entries = []
    if result.alignment:
        if result.outcome == "aligned":
            entries = [{"id": w.id, "word": w.text, "start_us": w.source.start_us, "end_us": w.source.end_us,
                        "timing_granularity": "word"} for w in result.alignment.words]
        else:
            entries = [{"id": uuid5(UUID(context.claim.job.id), f"phrase:{i}").hex, "text": p.text,
                        "word_ids": p.script_word_ids, "start_us": p.source.start_us, "end_us": p.source.end_us,
                        "timing_granularity": "segment"} for i, p in enumerate(result.alignment.phrases)]
    return StageOutput(artifact_ids=artifacts, narration_ids=[result.id], errors=[result.error] if result.error else [],
        data={"script": script, "audio_asset_id": result.audio_asset_id, "duration_us": result.duration_us,
              "entries": entries, "caption_timing": "word" if result.outcome == "aligned" else "phrase"})


def speech(context, asset_id, *, clips=False):
    parameters = context.claim.plan.parameters
    service = SpeechService(context.repository)
    retained = parameters.get("retained_analysis_id") if clips else None
    if retained:
        result = service.resolve(retained)
        if result.source_asset_id != asset_id or result.transcript is None:
            raise MediaError("invalid_clip_transcript", "The retained transcript does not match the saved source.", stage="transcription")
    else:
        request = TranscriptionRequest(language=parameters.get("language", "en"))
        result = service.create(asset_id, request)
    artifacts = [asset_id]
    for record in [result, *(context.repository.get_speech_analysis(cid) for cid in result.chunk_analysis_ids)]:
        if record.raw_response_asset_id:
            artifacts.append(record.raw_response_asset_id)
    errors = [result.error] if result.error else []
    if (clips and (context.claim.plan.versions.get("clip_selector") in SOURCE_SCAN_VERSIONS or parameters.get("single_pass_clips"))
            and result.has_only_boundary_conflicts):
        # The selector partitions dialogue at these gaps and excludes intersecting cuts.
        errors = []
    if clips and result.outcome in {"no_audio", "no_speech"}:
        error = MediaError(result.outcome, "The source has no audio stream." if result.outcome == "no_audio" else "No speech was found in the source audio.", stage="transcription")
        errors.append(ErrorDetail(**error.public()))
    return StageOutput(artifact_ids=list(dict.fromkeys(artifacts)), transcription_ids=[result.id], errors=errors,
                       data={"analysis_id": result.id, "source_asset_id": asset_id, "outcome": result.outcome})


def caption_segments(transcript):
    from transcriber import TranscribedSegments
    if transcript.segments:
        values = [{"start": interval.start_us / 1_000_000, "end": interval.end_us / 1_000_000, "text": text}
                  for interval, text in zip(transcript.segments, transcript.segment_texts)]
    else:
        values = [{"start": word.source.start_us / 1_000_000, "end": word.source.end_us / 1_000_000, "text": word.text}
                  for word in transcript.words]
    return TranscribedSegments(values, transcript)


def clip_speech(context):
    return SpeechService(context.repository).resolve(context.result("transcription").data["analysis_id"])


def clip_ranking_settings(plan):
    return {"profile": plan.parameters["clip_profile"], "audience": plan.parameters["clip_audience"]} if (
        plan.versions.get("clip_selector") == RANK_VERSION or plan.parameters.get("single_pass_clips")) else None


def select_clips(context, source, path):
    from analyzer import find_viral_clips
    plan = context.claim.plan
    analysis = clip_speech(context)
    if analysis.source_asset_id != source.id or analysis.transcript is None:
        raise MediaError("invalid_clip_transcript", "The saved transcript does not match the clip source.", stage="selection")
    duration = source.metadata.duration_us / 1_000_000
    if "clip_selector" not in plan.versions:
        candidates = find_viral_clips(caption_segments(analysis.transcript), duration, str(path))
        return StageOutput(data={"candidates": candidates}, no_candidates=not candidates)

    options = DialogueOptions.model_validate(plan.parameters["dialogue_options"])
    phrase_review = "clip_phrase_review" in plan.versions
    dialogue = dialogue_boundaries(analysis, phrase_edges=phrase_review)
    coverage = dialogue.coverage.model_dump(mode="json")
    audio_inputs = {"audio": plan.versions["clip_audio"], "ffmpeg": plan.versions["ffmpeg"]} if "clip_audio" in plan.versions else {}
    source_hash = digest({"asset": source.id, "sha256": source.sha256, "analysis": analysis.id,
                          "speech_input": analysis.input_hash, "transcript": analysis.transcript.model_dump(mode="json"),
                          "coverage": coverage, "boundaries": plan.versions["dialogue_boundaries"], **audio_inputs})
    ranking_settings = clip_ranking_settings(plan)
    selection_versions = {key: value for key, value in plan.versions.items()
                          if key not in {"shot_detection", "subject_tracking", "shot_composition", "shot_regions",
                                         "shot_caption_clearance", "shot_panels", "transcript_framing", "fit_caption_band", "clip_framing",
                                         "caption_fallback"}}
    if selection_versions.get("renderer") == EXPORT_VERSION:
        # Keep saved selection hashes stable across the crop-only renderer update.
        selection_versions["renderer"] = LEGACY_EXPORT_VERSION
    selection_hash = digest({"source": source_hash, "options": options.model_dump(mode="json"),
                             "versions": selection_versions, "model": plan.parameters.get("text_model", plan.parameters.get("gemini_model")),
                             **({"provider": plan.parameters["text_provider"]} if "text_provider" in plan.parameters else {}),
                             "model_output": plan.parameters["model_output_version"],
                             **({"ranking": ranking_settings} if ranking_settings else {})})
    if prior_id := plan.parameters.get("retained_selection_job_id"):
        prior = context.repository.get_job(prior_id)
        previous = context.queue.results(prior_id)
        if prior.project_id != context.claim.job.project_id or not any(
                stage.name == "selection" and stage.state == "completed" and stage.checkpoint_hash for stage in prior.stages):
            raise StoreError("clip_source_job_mismatch", "The saved selection does not belong to this project.", 409)
        context.queue._validate_checkpoints(prior, previous)
        if previous["selection"].data.get("selection_input_hash") == selection_hash:
            return previous["selection"]
    errors = []
    if dialogue.untimed_text is not None:
        error = MediaError("clip_transcript_timing_unavailable", "Parts of the saved transcript have no usable source timing.", stage="selection")
        errors.append(ErrorDetail(**error.public()))
    audio_evidence = None
    source_evidence = {}
    if audio_inputs and not errors:
        from audio_analyzer import DialogueAudioEvidence, measure_source_energy
        energy = measure_source_energy(path, context.repository.store)
        audio_evidence = DialogueAudioEvidence(energy, analysis.transcript, dialogue.coverage)
        source_evidence["audio"] = {"version": audio_inputs["audio"], **energy.summary()}
    data = {"candidates": [], "selection_input_hash": selection_hash,
        **({"ranking_settings": ranking_settings, "dialogue_options": options.model_dump(mode="json")} if ranking_settings else {}),
        "selection_source": {"source_asset_id": source.id, "analysis_id": analysis.id, "transcript_id": analysis.transcript.id,
                             "input_hash": source_hash, "timing": dialogue.timing, "coverage": coverage,
                             "untimed_text_present": dialogue.untimed_text is not None, **source_evidence}}
    if errors:
        return StageOutput(data=data, errors=errors)
    if plan.versions["clip_selector"] in SOURCE_SCAN_VERSIONS:
        from app.worker.dialogue_selection import select_dialogue
        return select_dialogue(context, dialogue, options, source.metadata.duration_us, audio_evidence, data)
    if plan.versions["clip_selector"] == TRANSCRIPT_SELECTOR_VERSION:
        from app.worker.whole_transcript import select_transcript
        return select_transcript(context, dialogue, options, source.metadata.duration_us, data)
    single_pass = plan.parameters.get("single_pass_clips", False)
    try:
        data["candidates"] = find_viral_clips(caption_segments(analysis.transcript), duration, str(path),
            dialogue=dialogue, options=options, audio_evidence=audio_evidence,
            **({"audience": plan.parameters["clip_audience"]} if single_pass else {}),
            **({"passage_shortlist": True} if plan.versions["clip_prompt"] in PASSAGE_PROMPTS else {}),
            **({"numbered_passages": True} if plan.versions["clip_prompt"] == PASSAGE_PROMPT_VERSION else {}),
            **({"review_coverage": data.setdefault("passage_review", {})} if phrase_review else {}))
    except MediaError as error:
        stage = next(s for s in context.claim.job.stages if s.name == "selection")
        if (not single_pass or error.code != "provider_rate_limited" or
                (error.retryable and len(stage.attempts) < context.claim.job.retry_policy.max_attempts)):
            raise
        from app.worker.transcript_drafts import transcript_drafts
        drafts = transcript_drafts(dialogue, options, source.metadata.duration_us, [])
        if not drafts:
            raise
        data.update(candidates=drafts, selection_method="transcript_draft", finalists=[], coverage_warning={
            **error.public(), "retryable": False, "message": "The model reached its usage limit. Showing unranked transcript drafts."})
    if single_pass and "selection_method" not in data:
        for candidate in data["candidates"]:
            candidate.update(selection_method="model_shortlist", hook=candidate["units"][0]["text"])
        if data.get("passage_review", {}).get("unverified_choices"):
            data["selection_warning"] = MediaError("unverified_clip_suggestions",
                "Some proposed clips could not be verified against the offered transcript lines.",
                stage="selection").public()
        if dialogue.coverage.gaps:
            gaps = dialogue.coverage.gaps
            seconds = sum(gap.interval.end_us - gap.interval.start_us for gap in gaps) / 1_000_000
            data["coverage_warning"] = MediaError("dialogue_coverage_incomplete",
                f"Skipped {seconds:.1f} seconds of uncertain transcript timing across {len(gaps)} "
                f"{'interval' if len(gaps) == 1 else 'intervals'}.", stage="selection").public()
    return StageOutput(data=data, no_candidates=not data["candidates"])


def creation_cache_hash(context, item=0, *, job=None):
    stage = next(s for s in (job or context.claim.job).stages if s.name == context.claim.stage)
    return digest({"stage_input": stage.input_hash, "versions": context.claim.plan.versions,
                   "renderer": "creation-publication-v1", "item": item})


def cached_creation(context, kind, item=0, *, job=None):
    job = job or context.claim.job
    try:
        existing = context.repository.resolve_alias(kind, job.id, item)
    except StoreError as error:
        if error.code != "asset_missing":
            raise
        return None
    cached = CacheService(context.repository).find("creation", creation_cache_hash(context, item, job=job), scope=job.id)
    if cached is None or cached.id != existing:
        # Never repeat provider work or serve a damaged/unversioned alias while
        # pretending it matches the current immutable render request.
        AssetService(context.repository).resolve(existing)
        raise StoreError("cache_result_unvalidated", "The saved creation output has no matching validation evidence. Start a new submission after reviewing it.", 409)
    return cached


def publish_creation(context, path, kind, item=0, clip_card=None, shot_analysis=None, saved_recipe=None):
    context.check()
    assets = AssetService(context.repository)
    job = context.claim.job
    cached = cached_creation(context, kind, item)
    if cached:
        return cached
    path = context.repository.store.check(path)
    from app.media.export import EXPORT_VALIDATOR_VERSION
    from app.media.render_capture import render_validation
    from app.storage.asset_service import media_record
    checked = render_validation(path, EXPORT_VALIDATOR_VERSION) if kind == "clip" else None
    metadata, media_type = media_record(checked.metadata) if checked else inspect_asset(path, require_audio=kind == "short")
    if metadata.kind != "video":
        raise StoreError("invalid_export", "Creation outputs must be validated videos.")
    parents = sorted({aid for stage, result in context.claim.results.items() if stage != context.claim.stage
                      for aid in result.artifact_ids})
    try:
        asset = assets._record(path, metadata, media_type, Provenance(origin="derived", parent_asset_ids=parents))
    except FileNotFoundError as error:
        raise StoreError("asset_missing", "The rendered file is missing.", 404) from error
    if checked:
        checked.verify_hash(asset.sha256)
    from app.storage.playback_service import captured_recipe, write_playback_data
    if saved_recipe is None:
        recipe = captured_recipe(context.repository, job, asset.id, getattr(context, "render_recipes", {}), path)
    else:
        recipe = saved_recipe.model_copy(update={"job_id": job.id, "project_id": job.project_id,
                                                 "revision": job.revision, "output_asset_id": asset.id})
    if recipe:
        from app.storage.playback_service import source_ids
        asset = asset.model_copy(update={"provenance": asset.provenance.model_copy(update={
            "parent_asset_ids": sorted(set(parents) | source_ids(recipe.sequence))})})
    linked = write_playback_data(context.repository, recipe) if recipe else None
    try:
        return context.queue.register_asset(context.claim, asset, path, alias=(kind, job.id, item),
            cache_hash=creation_cache_hash(context, item), playback_recipe=linked,
            clip_card=clip_card, shot_analysis=shot_analysis)
    except BaseException:
        if linked:
            assets.discard_unregistered_asset(*linked)
        raise


def clip_results(context, processed, *, shot_analysis=None):
    clips, failures, errors = [], [], []
    for clip in processed:
        if clip["status"] == "success":
            try:
                card = {"clip_number": clip["clip_number"],
                    "title": clip.get("title", "Untitled clip"), "hook": clip.get("hook", ""),
                    "why_viral": clip.get("why_viral", ""), "viral_score": clip.get("viral_score", 0),
                    "duration": clip["duration"], "download_url": f"/download/clip/{context.claim.job.id}/{clip['clip_number']}",
                    **({"selection_method": clip["selection_method"]} if "selection_method" in clip else {}),
                    **({"recommendation": clip["recommendation"]} if "recommendation" in clip else {})}
                asset = publish_creation(context, clip["output_path"], "clip", clip["clip_number"], card, shot_analysis,
                                         saved_recipe=clip.get("saved_recipe"))
                clips.append({**card, "asset_id": asset.id})
                continue
            except Exception as error:
                detail = public_error(error, "storage")
        else:
            detail = clip.get("error_detail") or public_error(RuntimeError(), "clip_render")
        errors.append(ErrorDetail(**detail))
        failures.append({"clip_number": clip.get("clip_number"), "error": detail,
            **({"recommendation": clip["recommendation"]} if "recommendation" in clip else {})})
    clips.sort(key=lambda card: card["clip_number"])
    return StageOutput(artifact_ids=[card["asset_id"] for card in clips], errors=errors, data={"clips": clips, "failures": failures})


def recover_rendered_clips(context, candidates, directory):
    """Carry checked MP4s into a saved-selection retry with revision-bound playback."""
    from shutil import copyfile
    from app.media.versions import render_fingerprints
    from app.storage.asset_service import sha256_file
    from app.storage.playback_service import PlaybackService
    from app.storage.resource_service import before_write

    repo, plan = context.repository, context.claim.plan
    prior = repo.get_job(plan.parameters["retained_selection_job_id"])
    prior_plan = context.queue.plan_for(prior.id)
    render = next((s for s in prior.stages if s.name == "render"), None)
    if (prior.project_id != context.claim.job.project_id or prior.kind != "clip_extraction" or prior.state != "partial"
            or not render or render.state != "failed" or not prior_plan or prior_plan.versions != plan.versions):
        return {}, None
    # The retained source and transcript are verified through their stage outputs.
    # Compare every other plan input, including captions, framing and gameplay.
    bindings = {"source_asset_id", "retained_analysis_id", "retained_selection_job_id", "transcription_model"}
    def preferences(parameters):
        return {k: v for k, v in parameters.items() if k not in bindings}
    if preferences(prior_plan.parameters) != preferences(plan.parameters):
        return {}, None
    previous = context.queue.results(prior.id)
    if (not previous.get("render") or any(previous.get(stage) != context.result(stage)
            for stage in ("import", "transcription", "selection"))):
        return {}, None
    output = previous["render"].data
    cards = {card["clip_number"]: card for card in output.get("clips", [])
             if isinstance(card, dict) and isinstance(card.get("clip_number"), int) and card.get("asset_id")}
    restored = {}
    for candidate in candidates:
        number = candidate["clip_number"]
        card = cards.get(number, {})
        asset_id = card.get("asset_id")
        if asset_id not in prior.artifact_ids or asset_id not in render.artifact_ids:
            continue
        try:
            asset = cached_creation(context, "clip", number, job=prior)
            if asset is None or asset.id != asset_id:
                continue
            recipe = PlaybackService(repo)._recipe(prior, asset_id)
            if recipe.renderer_version != EXPORT_VERSION or recipe.dependency_versions != render_fingerprints():
                continue
            _, path = repo.asset_path(asset_id)
        except StoreError as error:
            if error.code in {"asset_changed", "asset_missing", "asset_expired", "cache_result_unvalidated",
                              "playback_unavailable", "playback_invalid", "playback_output_mismatch"}:
                continue
            raise
        destination = directory / f"{context.claim.job.id}_clip{number}.mp4"
        with repo.store.attempt() as attempt:
            temporary = attempt.path(".mp4")
            before_write(temporary, asset.size_bytes)
            copyfile(path, temporary)
            def validate(copy):
                if sha256_file(copy) != asset.sha256:
                    raise StoreError("asset_changed", "The saved clip changed while it was being recovered.", 409)
            repo.store.publish(attempt, temporary, destination, validate=validate, inputs=(path,))
        restored[number] = {**candidate, "output_path": str(destination), "status": "success",
                            "duration": card.get("duration", asset.metadata.duration_us / 1_000_000), "saved_recipe": recipe}
    return restored, (output.get("shot_analysis") if restored else None)


def execute(context):
    from app.media.render_capture import capture_renders
    from app.media.versions import caption_fallback_enabled
    fonts = caption_fallback_enabled.set("caption_fallback" in context.claim.plan.versions)
    try:
        with capture_renders(clip_validation=context.claim.stage == "render" and
                             context.claim.plan.workflow == "clip_extraction") as records:
            context.render_recipes = records
            return _execute(context)
    finally:
        caption_fallback_enabled.reset(fonts)


def visual_citations(clip, selection):
    """Use only occurrence-backed citations that belong to this selected cut."""
    refs = set(clip["review"]["fidelity"]["decision"]["evidence_refs"])
    for moment in selection["moments"]:
        if moment["moment_id"] == clip["moment_id"]:
            for telling in moment["tellings"]:
                refs.update((telling["anchor"], telling["payoff"]))
            break
    return [{"ref": unit["occurrence_ids"][0], "source": unit["source"]}
            for unit in clip["units"] if unit["occurrence_ids"][0] in refs]


def shot_evidence(context, source, pending, selection):
    from app.domain.clip_review import transcript_cut_id
    from app.domain.export import ExportSpec
    from app.media.shot_framing import plan_clip
    from app.media.subject_tracking import observe_cuts
    from app.storage.shot_service import ShotService

    try:
        asset_id, record, proxy, path, frame_map = ShotService(context.repository).create(source)
    except MediaError as error:
        if error.code not in {"frame_map_too_large", "shot_scan_timeout"}:
            raise
        return {"unavailable": error.code}
    spans = [Interval(start_us=clip["start_us"], end_us=clip["end_us"]) for clip in pending]
    versions = context.claim.plan.versions
    legacy = "shot_regions" not in versions
    citations = [visual_citations(clip, selection) if not legacy and clip.get("review") else [] for clip in pending]
    observations = observe_cuts(path, proxy, frame_map, record, spans, citations=citations, legacy=legacy,
                                screen_regions=versions.get("shot_regions") == SHOT_REGIONS_VERSION)
    clips = []
    for clip, span, shots, cited in zip(pending, spans, observations, citations, strict=True):
        evidence = {"clip_number": clip["clip_number"], "shots": shots}
        if not legacy:
            cut_id = clip.get("cut_id") or transcript_cut_id(source.id, selection["selection_source"]["analysis_id"], span)
            evidence.update(cut_id=cut_id, citations=cited)
        if "shot_composition" in versions:
            from app.media.arcade_split import picture_spec
            spec = picture_spec(ExportSpec(duration_us=span.end_us - span.start_us), context.claim.plan.parameters.get("arcade_loop"))
            evidence["layouts"] = plan_clip(shots, proxy.geometry, spec, record.uncertain, legacy=legacy,
                                            protect_screen_result="shot_caption_clearance" in versions,
                                            multi_region="shot_panels" in versions)
        clips.append(evidence)
    return {"shot_map_asset_id": asset_id, "clips": clips}


def _execute(context):
    job, plan, stage = context.claim.job, context.claim.plan, context.claim.stage
    parameters = plan.parameters
    assets = AssetService(context.repository)
    legacy_selection = "clip_selector" not in plan.versions and "dialogue_options" not in parameters
    if plan.versions and plan.versions != workflow_versions(plan.workflow, context.queue.settings,
            legacy_selection=legacy_selection, audio_evidence="clip_audio" in plan.versions,
            source_scan=plan.versions.get("clip_selector") in SOURCE_SCAN_VERSIONS,
            whole_transcript=plan.versions.get("clip_selector") == TRANSCRIPT_SELECTOR_VERSION,
            transcript_payoffs=plan.versions.get("clip_prompt") != LEGACY_TRANSCRIPT_PROMPT_VERSION,
            passage_shortlist=plan.versions.get("clip_prompt") in PASSAGE_PROMPTS,
            passage_prompt=plan.versions.get("clip_prompt"),
            phrase_review="clip_phrase_review" in plan.versions,
            independent_review=plan.versions.get("clip_selector") in REVIEW_VERSIONS,
            audience_ranking=plan.versions.get("clip_selector") == RANK_VERSION,
            shot_analysis="shot_detection" in plan.versions, shot_composition="shot_composition" in plan.versions,
            shot_regions="shot_regions" in plan.versions,
            screen_regions=plan.versions.get("shot_regions") == SHOT_REGIONS_VERSION,
            shot_caption_clearance="shot_caption_clearance" in plan.versions, shot_panels="shot_panels" in plan.versions,
            transcript_framing="transcript_framing" in plan.versions, fit_caption_band="fit_caption_band" in plan.versions,
            fill_frame="clip_framing" in plan.versions):
        raise MediaError("worker_configuration_changed", "The processing implementation, renderer binary or caption font changed after submission. Submit again with the intended settings.", stage=stage)
    if "gemini_model" in parameters and context.queue.settings.text_provider != "gemini":
        raise MediaError("worker_configuration_changed", "This job uses Gemini. Submit a new job to use the configured provider.", stage=stage)
    for field in ("transcription_model", "gemini_model", "text_provider", "text_model", "image_model"):
        if field in parameters and parameters[field] != getattr(context.queue.settings, field):
            raise MediaError("worker_configuration_changed", "The worker model settings changed after this job was submitted. Submit again with the intended settings.", stage=stage)
    from app.providers.model_output import OUTPUT_VERSION
    if parameters.get("model_output_version", OUTPUT_VERSION) != OUTPUT_VERSION:
        raise MediaError("worker_configuration_changed", "The model response contract changed after submission. Submit again with the intended implementation.", stage=stage)
    if plan.workflow in {"preview", "export"}:
        request = PreviewRequest.model_validate(parameters["preview_request"])
        service = PreviewService(context.repository)
        if stage == "prepare":
            prepared = service.prepare(job.project_id, request, kind=plan.workflow)
            if prepared[-1] != parameters["render_input_hash"]:
                raise MediaError("render_inputs_changed", "The render implementation changed after submission. Submit this revision again.", stage="render")
            return StageOutput(artifact_ids=sorted(prepared[4]), data={"input_hash": prepared[-1]})
        if plan.workflow == "preview":
            result = service.create(job.project_id, request, record_export=context.record_export)
        else:
            result = service.create_export(job.project_id, request, record_export=context.record_export,
                                           report_progress=context.report_progress)
        return StageOutput(artifact_ids=[result.asset_id], export_ids=[result.id])
    if plan.workflow == "analysis":
        return speech(context, stage.split(":", 1)[1])
    if stage == "prepare_source" and parameters.get("manual_source"):
        source, _ = assets.resolve(parameters["source_asset_id"])
        return StageOutput(data={"source_asset_id": source.id}, outcome="manual_ready")
    if stage == "import":
        if parameters.get("source_asset_id"):
            source, _ = assets.resolve(parameters["source_asset_id"])
        else:
            source = assets.import_youtube(parameters["url"])
        return StageOutput(artifact_ids=[source.id], data={"source_asset_id": source.id})
    if stage == "transcription":
        if parameters.get("manual_source"):
            return speech(context, parameters["source_asset_id"])
        return speech(context, context.result("import").data["source_asset_id"], clips=True)
    if stage == "selection":
        source, path = assets.resolve(context.result("import").data["source_asset_id"])
        return select_clips(context, source, path)
    if stage == "script":
        from script_generator import generate_script
        script = generate_script(parameters["template"], parameters["topic"])
        if not isinstance(script, str) or not script.strip() or len(script) > 20_000 or len(script.split()) > 2000:
            raise MediaError("invalid_script_response", "The generated script is empty or exceeds the narration limits.", stage="script")
        return StageOutput(data={"script": script.strip()})
    if stage == "narration":
        return narration(context)
    if stage == "scene_planning":
        from scene_analyzer import analyze_script_into_scenes
        audio = context.result("narration").data
        scenes = analyze_script_into_scenes(audio["script"], audio["duration_us"] / 1_000_000)
        return StageOutput(data={"scenes": scenes})
    if stage != "render":
        raise MediaError("unsupported_worker_stage", "This worker does not support the requested stage.", stage="worker")
    if plan.workflow in {"template_video", "script_video"}:
        cached = cached_creation(context, "short")
        if cached:
            return StageOutput(artifact_ids=[cached.id], data={"download_url": f"/download/short/{job.id}", "asset_id": cached.id})
    store = context.repository.store
    # Every render attempt gets fresh generated output names. A restarted stage
    # never overwrites the previous attempt or any source/narration file.
    directory = store.check(store.root / ("clips" if plan.workflow == "clip_extraction" else "shorts") / context.claim.attempt_id)
    directory.mkdir(parents=True, exist_ok=False)
    if plan.workflow == "clip_extraction":
        from clipper import iter_clips
        source_record, source = assets.resolve(context.result("import").data["source_asset_id"])
        selection = context.result("selection").data
        candidates = selection["candidates"]
        draft_selection = selection.get("selection_method") == "transcript_draft"
        if plan.versions.get("clip_selector") == TRANSCRIPT_SELECTOR_VERSION:
            from app.worker.whole_transcript import transcript_render_candidates
            analysis = clip_speech(context)
            candidates = transcript_render_candidates(selection, dialogue_boundaries(analysis),
                DialogueOptions.model_validate(parameters["dialogue_options"]), source_record, analysis, clip_ranking_settings(plan))
        elif draft_selection:
            from app.worker.transcript_drafts import transcript_drafts
            analysis = clip_speech(context)
            if (analysis.source_asset_id != source_record.id or candidates != transcript_drafts(
                    dialogue_boundaries(analysis, phrase_edges="clip_phrase_review" in plan.versions),
                    DialogueOptions.model_validate(parameters["dialogue_options"]),
                    source_record.metadata.duration_us, selection["finalists"])):
                raise MediaError("invalid_clip_selection", "Draft excerpts no longer match the captured transcript.", stage="render")
        elif plan.versions.get("clip_selector") in REVIEW_VERSIONS:
            from app.worker.dialogue_selection import reviewed_render_candidates
            candidates = reviewed_render_candidates(selection, source_record,
                DialogueOptions.model_validate(parameters["dialogue_options"]), ranking_settings=clip_ranking_settings(plan))
        pending, processed = [], []
        for candidate in candidates:
            cached = cached_creation(context, "clip", candidate["clip_number"])
            if cached is None:
                pending.append(candidate)
            else:
                _, path = assets.resolve(cached.id)
                processed.append({**candidate, "status": "success", "output_path": str(path),
                                  "duration": candidate["duration"] if "recommendation" in candidate
                                  else cached.metadata.duration_us / 1_000_000})
        evidence = context.claim.results.get("render")
        evidence = evidence.data.get("shot_analysis") if evidence else None
        if pending and parameters.get("retained_selection_job_id"):
            restored, prior_evidence = recover_rendered_clips(context, pending, directory)
            processed.extend(restored.values())
            pending = [item for item in pending if item["clip_number"] not in restored]
            evidence = evidence or prior_evidence
        if pending:
            layouts = {}
            if "shot_detection" in plan.versions and (not draft_selection or "transcript_framing" in plan.versions):
                fresh = shot_evidence(context, source_record, pending, selection)
                layouts = {clip["clip_number"]: clip["layouts"] for clip in fresh.get("clips", []) if "layouts" in clip}
                if evidence and fresh.get("shot_map_asset_id") == evidence.get("shot_map_asset_id") and "clips" in fresh:
                    numbers = {clip["clip_number"] for clip in fresh["clips"]}
                    fresh["clips"] = sorted([*(clip for clip in evidence["clips"] if clip["clip_number"] not in numbers),
                        *fresh["clips"]], key=lambda clip: clip["clip_number"])
                evidence = fresh
            renders = iter_clips(str(source), pending, caption_segments(clip_speech(context).transcript),
                str(directory), job.id, parameters.get("include_captions", True),
                clip_numbers=[candidate["clip_number"] for candidate in pending], layouts=layouts,
                fit_caption_band="fit_caption_band" in plan.versions,
                fill_frame="clip_framing" in plan.versions,
                arcade_loop=parameters.get("arcade_loop"))
            processed = chain(processed, renders)
        result = clip_results(context, processed, shot_analysis=evidence)
        if selection.get("coverage_warning"):
            result.upstream_errors.append(ErrorDetail.model_validate(selection["coverage_warning"]))
        if selection.get("selection_warning"):
            result.upstream_errors.append(ErrorDetail.model_validate(selection["selection_warning"]))
        if evidence is not None:
            result.data["shot_analysis"] = evidence
        return result
    from caption_builder import build_caption_chunks, track_from_chunks
    audio = context.result("narration").data
    _, audio_path = assets.resolve(audio["audio_asset_id"])
    chunks = build_caption_chunks(audio["entries"], words_per_chunk=4)
    output = str(directory / "video.mp4")
    if plan.workflow == "template_video":
        from short_composer import compose_short
        _, background = assets.resolve(parameters["source_asset_id"])
        compose_short(str(background), str(audio_path), chunks, output, audio["duration_us"] / 1_000_000)
    else:
        from scene_video_builder import build_script_video
        build_script_video(context.result("scene_planning").data["scenes"], str(audio_path), str(directory), output,
                           captions=track_from_chunks(chunks, audio["duration_us"]))
    asset = publish_creation(context, output, "short")
    return StageOutput(artifact_ids=[asset.id], data={"download_url": f"/download/short/{job.id}", "asset_id": asset.id})


def creation_status(queue, job):
    results = queue.results(job.id)
    plan = queue.plan_for(job.id)
    data = {key: value for key, value in (plan.parameters if plan else {}).items() if key in {"script", "source_asset_id"}}
    for stage in job.stages:
        if stage.name in results:
            data.update(results[stage.name].data)
    current = next((s for s in job.stages if s.state in {"running", "pending", "waiting_retry", "failed"}),
                   job.stages[-1] if job.stages else Stage(name="processing", input_hash=job.input_hash))
    terminal = job.state in {"completed", "partial", "failed", "cancelled"}
    state = {"queued": "pending", "running": "processing", "completed": "done", "partial": "partial", "failed": "error", "cancelled": "cancelled"}[job.state]
    detail = job.errors[0].model_dump(mode="json") if job.errors else None
    if job.state == "cancelled":
        message = "Processing cancelled. Your source and completed earlier work are preserved."
    elif job.cancel_requested_at:
        message = "Cancellation requested. Waiting for active processing to stop. Provider outcomes or charges may remain unknown."
    elif job.outcome == "manual_ready":
        message = "Choose an interval from the uploaded video."
        if plan.parameters.get("include_captions") and (
                "transcription" not in results or results["transcription"].data.get("outcome") in {"no_audio", "no_speech"}):
            message += " No timed speech was found for captions."
    elif job.outcome == "no_candidates":
        review = data.get("passage_review") or {}
        if review.get("unverified_choices"):
            message = "None of the proposed clips had verifiable selections. Run selection again or choose a manual interval."
        elif review.get("mode") == "no_eligible_interval":
            message = "No continuous passage with verified timing fits the requested clip length."
        elif review.get("mode") == "shortlist":
            message = f"No self-contained clip met your settings in the {review['offered_lines']} shortlisted lines."
        elif review.get("mode") == "covered_transcript":
            message = "No self-contained clip met your settings in the verified portions of the transcript."
        else:
            message = "Analysis finished without suggested clips."
        if data.get("coverage_warning"):
            message += " " + data["coverage_warning"]["message"]
    elif job.state in {"completed", "partial"}:
        message = f"{len(data.get('clips', []))} clips ready." if job.kind == "clip_extraction" else "Your video is ready!"
        if job.state == "partial" and data.get("failures"):
            message += f" {len(data.get('failures', []))} clips failed."
        if data.get("selection_warning"):
            message += " " + data["selection_warning"]["message"]
        if data.get("coverage_warning"):
            message += " " + data["coverage_warning"]["message"]
        if data.get("caption_timing") == "phrase":
            message += " Phrase captions are used because precise word timing was unavailable."
    elif detail:
        message = detail["message"]
    elif current.state == "waiting_retry":
        message = "Waiting before retrying " + current.name.replace("_", " ") + ". Completed earlier work is preserved."
    elif job.state == "queued" and not queue.status()["running"]:
        message = "Queued. Start the local processing worker to continue."
    elif current.name == "import" and current.state == "running":
        if plan.parameters.get("source_asset_id"):
            message = "Checking the saved video."
        elif current.progress >= 0.7:
            message = "Download complete. Checking the video and audio."
        else:
            message = "Downloading video from YouTube."
    else:
        message = ("Queued for " if job.state == "queued" else "Processing ") + current.name.replace("_", " ") + "."
    if job.waiting_for and not job.cancel_requested_at:
        state, message = "pending", f"Waiting for {job.waiting_for} capacity. Processing will resume automatically."
    return {"job_id": job.id, "project_id": job.project_id, "revision": job.revision, "status": state,
        "client_id": job.client_id, "idempotency_key": job.idempotency_key,
        "usage_url": f"/api/v1/jobs/{job.id}/usage",
        "progress": 100 if terminal and job.state in {"completed", "partial"} else int(100 * sum(
            1 if s.state == "completed" else s.progress if s.state == "running" else 0 for s in job.stages) / max(1, len(job.stages))),
        "message": message, "stage": current.name, "clips": data.get("clips", []),
        "waiting_for": job.waiting_for,
        "retry_at": current.retry_at.isoformat() if current.retry_at else None,
        "retry_attempt_id": current.attempts[-1].id if current.attempts else None,
        "can_retry": bool(retry_error(job, current) and current.state == "failed" and current.attempts
            and current.attempts[-1].state == "failed"
            and len(current.attempts) < (job.retry_policy.max_attempts if job.retry_policy else queue.settings.provider_retry_attempts)),
        "cancel_requested_at": job.cancel_requested_at.isoformat() if job.cancel_requested_at else None,
        "download_url": data.get("download_url", ""), "script": data.get("script", ""),
        "error": detail["message"] if detail else "", "error_detail": detail, "failures": data.get("failures", []),
        **({"source_asset_id": data["source_asset_id"]} if "source_asset_id" in data else {}),
        **({"caption_timing": data["caption_timing"]} if "caption_timing" in data else {}),
        **({"outcome": job.outcome} if job.outcome else {})}
