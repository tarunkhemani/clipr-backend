"""Stage adapters reuse the proven P03/P04 services and legacy editorial choices."""
from array import array
from base64 import b64decode, b64encode
from itertools import chain
import json
from uuid import UUID, uuid5

from sqlalchemy.exc import OperationalError

from app.core.observability import log_event
from app.domain.dialogue import (
    DialogueOptions, LEGACY_TRANSCRIPT_PROMPT_VERSION, PASSAGE_PROMPTS, PASSAGE_PROMPT_VERSION, TRANSCRIPT_SELECTOR_VERSION,
    dialogue_boundaries, planned_boundaries,
)
from app.domain.dialogue_discovery import RANK_VERSION, REVIEW_VERSIONS, SOURCE_SCAN_VERSIONS
from app.domain.narration import NarrationRequest
from app.domain.preview import PreviewRequest
from app.domain.records import ErrorDetail, Provenance, Stage
from app.domain.speech import TranscriptionRequest
from app.domain.timeline import Interval, ScriptWord
from app.domain.video_background import spelling_hint, video_background, with_note
from app.domain.youtube import linked_part, linked_video
from app.domain.hashing import digest
from app.media.errors import MediaError, public_error
from app.media.export import EXPORT_VERSION, LEGACY_EXPORT_VERSION
from app.media.import_progress import IMPORT_CHECK_FROM, IMPORT_CHECK_SHARE, read_pieces
from app.media.subject_tracking import SHOT_REGIONS_VERSION
from app.providers.retry import ProviderError
from app.storage.admission_service import STORAGE_WAIT, gigabytes
from app.storage.asset_service import AssetService, inspect_asset
from app.storage.narration_service import NarrationService
from app.storage.preview_service import PreviewService
from app.storage.repository import StoreError
from app.storage.speech_service import SpeechService
from app.worker.clip_evidence import captured_adapters, evidence_selection_hash
from app.worker.contracts import StageOutput
from app.worker.queue import LIMITS, USAGE_LIMIT, counted_attempts, retry_error
from app.storage.cache_service import CacheService
from app.worker.versions import STYLE_SELECTOR_VERSION, planned_caption_look, planned_clip_output, planned_selection, planned_shot_crop, style_discovery_versions, workflow_versions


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


def clip_background(context):
    """What the job knows about its video: the site's details and the owner's note."""
    plan = context.claim.plan
    if "clip_background" not in plan.versions:
        return None
    known = context.result("import").data
    return with_note(known.get("video"), plan.parameters.get("about"), known.get("web_notes"))


def clip_web_notes(context, video):
    """Search once for each job. A render retry keeps the notes its accepted selection was made with."""
    plan = context.claim.plan
    if "clip_web_notes" not in plan.versions:
        return {}
    if prior_id := plan.parameters.get("retained_selection_job_id"):
        prior = context.queue.results(prior_id)["import"].data
        return {key: prior[key] for key in ("web_notes", "web_search") if key in prior}
    if not video:
        return {}
    from app.worker.web_notes import look_up
    notes, receipt = look_up(context, video)
    return {**({"web_notes": notes} if notes else {}), "web_search": receipt}


def chatgpt_ready(context):
    """Stop before the long steps when the clips cannot be chosen afterwards."""
    plan, settings = context.claim.plan, context.queue.settings
    if (plan.parameters.get("text_provider") != "codex" or "selection" not in plan.stages or not settings.check_chatgpt_login
            or plan.parameters.get("retained_selection_job_id")):
        return
    from app.providers.codex_text import MODEL_REFUSED, SIGN_IN, require_login
    require_login(settings)
    stage = next(s for s in context.claim.job.stages if s.name == context.claim.stage)
    searched = context.claim.results["import"].data.get("web_search", {}) if "import" in context.claim.results else {}
    refused = {"provider_authentication": SIGN_IN, "provider_model_unavailable": MODEL_REFUSED}.get(searched.get("error_code"))
    if refused and len(stage.attempts) == 1:
        # The program holds a login that ChatGPT just refused, or a model it does not offer. After Retry the owner has seen to it.
        code = searched["error_code"]
        raise ProviderError(code, refused, stage="model", retryable=code == "provider_authentication")


def speech_request(parameters):
    return TranscriptionRequest(language=parameters.get("language", "en"))


class EarlyWork:
    """What a job does with a link while its picture is on its way.

    Groq's replies and the web notes wait where a repeated video finds them too, so a job needs nothing new to survive a restart.
    """
    def __init__(self, context):
        self.context, plan, settings = context, context.claim.plan, context.queue.settings
        # The download itself takes one of the places for providers.
        allowed = settings.transcribe_while_downloading and settings.provider_concurrency > 1 and plan.workflow == "clip_extraction"
        self.listens = bool(allowed and settings.keep_transcripts_days and "transcription" in plan.stages
                            and not any(plan.parameters.get(name) for name in ("manual_source", "retained_analysis_id", "transcribe_again")))
        self.looks = bool(allowed and "clip_web_notes" in plan.versions and not plan.parameters.get("retained_selection_job_id"))
        self.video = self.found = None

    def look(self, details):
        video = video_background(*(details.get(name) for name in ("title", "channel", "description")))
        self.video, self.found = video, clip_web_notes(self.context, video)

    def web_notes(self, video):
        """The result of the early search, also when it found nothing, if it was about these details."""
        return self.found if self.found is not None and self.video == video else clip_web_notes(self.context, video)

    def listen(self, path, stopped):
        return SpeechService(self.context.repository).listen_ahead(path, speech_request(self.context.claim.plan.parameters), stopped)


def speech(context, asset_id, *, clips=False):
    parameters = context.claim.plan.parameters
    service = SpeechService(context.repository)
    retained = parameters.get("retained_analysis_id") if clips else None
    if retained:
        result = service.resolve(retained)
        if parameters.get("about") and "retained_selection_job_id" not in parameters and result.source_asset_id == asset_id:
            # The note may have been written after this transcript.
            result = service.correct_names(retained, spelling_hint(clip_background(context)))
        if result.source_asset_id != asset_id or result.transcript is None:
            raise MediaError("invalid_clip_transcript", "The retained transcript does not match the saved source.", stage="transcription")
    else:
        request = speech_request(parameters)
        result = service.create(asset_id, request, hint=spelling_hint(clip_background(context)) if clips else None,
                                hindi={"hi-en": True, "en": False}.get(parameters.get("spoken_language")) if clips else None,
                                again=context.claim.job.id if parameters.get("transcribe_again") else None)
    artifacts = [asset_id]
    for record in [result, *(context.repository.get_speech_analysis(cid) for cid in result.chunk_analysis_ids)]:
        if record.raw_response_asset_id:
            artifacts.append(record.raw_response_asset_id)
    errors = [result.error] if result.error else []
    selector = context.claim.plan.versions.get("clip_selector")
    if (clips and (selector == STYLE_SELECTOR_VERSION or selector in SOURCE_SCAN_VERSIONS or parameters.get("single_pass_clips"))
            and result.has_only_boundary_conflicts):
        # The selector partitions dialogue at these gaps and excludes intersecting cuts.
        errors = []
    if clips and result.outcome in {"no_audio", "no_speech"}:
        error = MediaError(result.outcome, "The source has no audio stream." if result.outcome == "no_audio" else "No speech was found in the source audio.", stage="transcription")
        errors.append(ErrorDetail(**error.public()))
    loudness = None
    if prior_id := parameters.get("retained_selection_job_id") if clips else None:
        # A render retry has the same results as the job it repeats, or its finished clips would be made again.
        loudness = context.queue.results(prior_id)["transcription"].data.get("loudness")
    elif clips and "clip_audio" in context.claim.plan.versions and service.energy:
        loudness = pack_energy(service.energy)
    return StageOutput(artifact_ids=list(dict.fromkeys(artifacts)), transcription_ids=[result.id], errors=errors,
                       data={"analysis_id": result.id, "source_asset_id": asset_id, "outcome": result.outcome,
                             **({"loudness": loudness} if loudness else {})})


def pack_energy(energy):
    """The loudness of every second, so that choosing moments need not decode the sound again."""
    if not energy.windows:
        return {"reason": energy.unavailable_reason}
    return {"start_us": energy.windows[0].start_us, "end_us": energy.windows[-1].end_us,
            "power": b64encode(array("d", (w.mean_square for w in energy.windows)).tobytes()).decode()}


def saved_energy(data):
    from audio_analyzer import EnergyWindow, SECOND_US, SourceEnergy
    if "power" not in data:
        return SourceEnergy(unavailable_reason=data["reason"])
    power = array("d", b64decode(data["power"]))
    return SourceEnergy(tuple(EnergyWindow(start, min(start + SECOND_US, data["end_us"]), value)
                              for index, value in enumerate(power) for start in [data["start_us"] + index * SECOND_US]))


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
    selector = plan.versions.get("clip_selector")
    if selector == STYLE_SELECTOR_VERSION:
        return {"profile": plan.parameters["clip_profile"], "audience": plan.parameters["clip_audience"],
                "style": plan.parameters["effective_clip_style"]}
    if selector == RANK_VERSION or plan.parameters.get("single_pass_clips"):
        return {"profile": plan.parameters["clip_profile"], "audience": plan.parameters["clip_audience"]}
    return None


def selection_identity(plan, source, analysis, dialogue, options, ranking_settings, *, passage_input_hash=None, background=None):
    coverage = dialogue.coverage.model_dump(mode="json")
    audio_inputs = {"audio": plan.versions["clip_audio"], "ffmpeg": plan.versions["ffmpeg"]} if "clip_audio" in plan.versions else {}
    source_hash = digest({"asset": source.id, "sha256": source.sha256, "analysis": analysis.id,
                          "speech_input": analysis.input_hash, "transcript": analysis.transcript.model_dump(mode="json"),
                          "coverage": coverage, "boundaries": plan.versions["dialogue_boundaries"], **audio_inputs})
    selection_versions = {key: value for key, value in plan.versions.items()
                          if key not in {"shot_detection", "subject_tracking", "shot_composition", "shot_regions",
                                         "shot_caption_clearance", "shot_panels", "transcript_framing", "fit_caption_band", "clip_framing",
                                         "clip_shot_crop", "clip_encoding", "clip_loudness", "clip_own_subtitles", "clip_caption_faces", "caption_fallback", "caption_look"}}
    if "clip_scan" in plan.versions:
        selection_versions = style_discovery_versions(plan.versions)
    elif selection_versions.get("renderer") == EXPORT_VERSION:
        # Keep saved selection hashes stable across the crop-only renderer update.
        selection_versions["renderer"] = LEGACY_EXPORT_VERSION
    # Existing AgentRouter selections used the direct Chat Completions endpoint.
    if plan.parameters.get("agentrouter_transport", "chat") != "chat":
        selection_versions["agentrouter_transport"] = plan.parameters["agentrouter_transport"]
    selection_hash = digest({"source": source_hash, "options": options.model_dump(mode="json"),
                             "versions": selection_versions, "model": plan.parameters.get("text_model", plan.parameters.get("gemini_model")),
                             **({"provider": plan.parameters["text_provider"]} if "text_provider" in plan.parameters else {}),
                             "model_output": plan.parameters["model_output_version"],
                             **({"passage_inputs": passage_input_hash} if passage_input_hash is not None else {}),
                             **({"scan_context_tokens": plan.parameters["clip_scan_context_tokens"]} if "clip_scan" in plan.versions else {}),
                             **({"token_profile": plan.parameters["clip_token_profile"]} if "clip_token_profile" in plan.parameters else {}),
                             **({"background": background} if background else {}),
                             **({"ranking": ranking_settings} if ranking_settings else {})})
    scan_hash = selection_hash
    if "clip_cuts" in plan.versions:
        # A different cut builder changes the selection identity while keeping the discovery request keys.
        selection_hash = digest({"discovery": scan_hash, "cuts": plan.versions["clip_cuts"]})
    if "clip_style_review" in plan.versions:
        selection_hash = digest({"construction": selection_hash, "review": plan.versions["clip_style_review"],
                                 **({"look": plan.versions["clip_look"]} if "clip_look" in plan.versions else {})})
    binding = {"source_asset_id": source.id, "analysis_id": analysis.id, "transcript_id": analysis.transcript.id,
               "input_hash": source_hash, "timing": dialogue.timing, "coverage": coverage,
               "untimed_text_present": dialogue.untimed_text is not None}
    return binding, scan_hash, selection_hash


def measure_clip_audio(context, path, transcript, dialogue):
    from audio_analyzer import DialogueAudioEvidence, measure_source_energy

    saved = context.result("transcription").data.get("loudness")
    energy = saved_energy(saved) if saved else measure_source_energy(path, context.repository.store)
    return DialogueAudioEvidence(energy, transcript, dialogue.coverage)


def style_passage_inputs(context, transcript, dialogue, options, duration_us, path):
    from analyzer import prepare_candidate_review
    from app.worker.style_selection import MANIFEST_KEY, PASSAGE_INPUTS_KEY, saved_part

    plan = context.claim.plan
    parts = context.queue.selection_parts(context.claim)
    if PASSAGE_INPUTS_KEY in parts:
        return saved_part(parts, PASSAGE_INPUTS_KEY)
    if MANIFEST_KEY in parts:
        raise StoreError("checkpoint_mismatch", "The saved style passage inputs are missing.", 409)

    audio = None
    audio_summary = None
    if "clip_audio" in plan.versions:
        audio = measure_clip_audio(context, path, transcript, dialogue)
        audio_summary = {"version": plan.versions["clip_audio"], **audio.source.summary()}
    review = {}
    _, payload, _ = prepare_candidate_review(caption_segments(transcript), str(path), duration_us,
        dialogue=dialogue, options=options, audio_evidence=audio, audience=plan.parameters["clip_audience"],
        passage_shortlist=True, review_coverage=review, numbered_passages=True)
    cues = [{"id": index, "rows": [passage["lines"][0][0], passage["lines"][-1][0]],
             **({"audio": passage["audio"]} if "audio" in passage else {})}
            for index, passage in enumerate(json.loads(payload) if payload else [], 1)]
    inputs = {"review": review, "audio": audio_summary, "cues": cues}
    context.queue.save_selection_part(context.claim, PASSAGE_INPUTS_KEY, inputs)
    return inputs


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
    dialogue = planned_boundaries(analysis, plan.versions)
    ranking_settings = clip_ranking_settings(plan)
    background = clip_background(context)
    if prior_id := plan.parameters.get("retained_selection_job_id"):
        prior = context.repository.get_job(prior_id)
        previous = context.queue.results(prior_id)
        if prior.project_id != context.claim.job.project_id or not any(
                stage.name == "selection" and stage.state == "completed" and stage.checkpoint_hash for stage in prior.stages):
            raise StoreError("clip_source_job_mismatch", "The saved selection does not belong to this project.", 409)
        context.queue._validate_checkpoints(prior, previous)
        retained = previous["selection"].data
        _, _, selection_hash = selection_identity(plan, source, analysis, dialogue, options, ranking_settings, background=background,
            passage_input_hash=retained.get("passage_review", {}).get("input_hash") if "clip_passages" in plan.versions else None)
        expected = evidence_selection_hash(selection_hash, plan.versions, retained.get("clip_evidence"))
        if retained.get("selection_input_hash") == expected:
            return previous["selection"]
        if plan.versions.get("clip_selector") == STYLE_SELECTOR_VERSION:
            raise MediaError("invalid_clip_selection", "The accepted style selection no longer matches this render retry.", stage="selection")
    errors = []
    if dialogue.untimed_text is not None:
        error = MediaError("clip_transcript_timing_unavailable", "Parts of the saved transcript have no usable source timing.", stage="selection")
        errors.append(ErrorDetail(**error.public()))
    audio_evidence = None
    source_evidence = {}
    passage_inputs = None
    if not errors:
        if "clip_passages" in plan.versions:
            passage_inputs = style_passage_inputs(context, analysis.transcript, dialogue, options, source.metadata.duration_us, path)
        elif "clip_audio" in plan.versions:
            audio_evidence = measure_clip_audio(context, path, analysis.transcript, dialogue)
            source_evidence["audio"] = {"version": plan.versions["clip_audio"], **audio_evidence.source.summary()}
    passage_input_hash = digest(passage_inputs) if passage_inputs is not None else None
    binding, scan_hash, selection_hash = selection_identity(plan, source, analysis, dialogue, options, ranking_settings, background=background,
                                                            passage_input_hash=passage_input_hash)
    data = {"candidates": [], "selection_input_hash": selection_hash,
        **({"ranking_settings": ranking_settings, "dialogue_options": options.model_dump(mode="json")} if ranking_settings else {}),
        **({"background": background} if background else {}),
        "selection_source": {**binding, **source_evidence}}
    if errors:
        return StageOutput(data=data, errors=errors)
    if plan.versions["clip_selector"] == STYLE_SELECTOR_VERSION:
        if "clip_scan" in plan.versions:
            from app.worker.style_selection import discover_style
            if passage_inputs is not None:
                data["passage_review"] = {**passage_inputs["review"], "audio": passage_inputs["audio"], "input_hash": passage_input_hash}
            result = discover_style(context, dialogue, source.metadata.duration_us, data, scan_hash=scan_hash, source=source,
                                    passages=passage_inputs["cues"] if passage_inputs is not None else None,
                                    language=analysis.transcript.language)
            if result.data.get("style_review", {}).get("ranked"):
                from app.worker.style_delivery import resolve_style_candidates
                result.data["candidates"] = resolve_style_candidates(result.data, dialogue, options,
                    source.metadata.duration_us, plan.versions)
            stage = next(s for s in context.claim.job.stages if s.name == "selection")
            if ("clip_style_review" in plan.versions and result.errors and not result.data["candidates"]
                    and not context.queue.runs_again(context.claim.job, stage, result.errors[0])):
                from app.worker.style_delivery import PICKED_DRAFTS_VERSION, picked_drafts
                failure = result.errors[0]
                drafts = (picked_drafts(result.data, dialogue, options, source.metadata.duration_us, plan.versions)
                          if "style_review" in result.data else [])
                reason = {
                    "provider_rate_limited": "The model reached its usage limit.",
                    "provider_usage_limit": "Your ChatGPT limit is used up.",
                    "invalid_model_output": "The model returned an answer Clipr could not use.",
                }.get(failure.code, failure.message)
                if drafts:
                    checked = all(draft["draft_review"] == "checked" for draft in drafts)
                    notice = (" These clips passed the transcript checks but were not ranked." if checked else
                              " These clips are the AI's own picks and their review did not finish.")
                    warning = failure.model_copy(update={"retryable": False,
                        "message": reason + notice + " Watch each one before you share it."})
                    result.data.update(candidates=drafts, selection_method="transcript_draft",
                                       draft_policy=PICKED_DRAFTS_VERSION, selection_warning=warning.model_dump(mode="json"))
                    result.errors = []
                else:
                    result.errors = [failure.model_copy(update={"message": reason + " There were no picks to make clips from."}),
                                     *result.errors[1:]]
            return result
        error = MediaError("clip_style_unavailable", "The style selector is not available for processing.", stage="selection")
        return StageOutput(data=data, errors=[ErrorDetail(**error.public())])
    if plan.versions["clip_selector"] in SOURCE_SCAN_VERSIONS:
        from app.worker.dialogue_selection import select_dialogue
        return select_dialogue(context, dialogue, options, source.metadata.duration_us, audio_evidence, data)
    if plan.versions["clip_selector"] == TRANSCRIPT_SELECTOR_VERSION:
        from app.worker.whole_transcript import select_transcript
        return select_transcript(context, dialogue, options, source.metadata.duration_us, data)
    single_pass = plan.parameters.get("single_pass_clips", False)
    data["candidates"] = find_viral_clips(caption_segments(analysis.transcript), duration, str(path),
        dialogue=dialogue, options=options, audio_evidence=audio_evidence,
        **({"audience": plan.parameters["clip_audience"]} if single_pass else {}),
        **({"passage_shortlist": True} if plan.versions["clip_prompt"] in PASSAGE_PROMPTS else {}),
        **({"numbered_passages": True} if plan.versions["clip_prompt"] == PASSAGE_PROMPT_VERSION else {}),
        **({"review_coverage": data.setdefault("passage_review", {})} if phrase_review else {}))
    if single_pass:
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


def publish_creation(context, path, kind, item=0, clip_card=None, shot_analysis=None, saved_recipe=None, shot_people=None):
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
    from app.storage.playback_service import captured_recipe, clip_sequence_for_output, write_playback_data
    if saved_recipe is None:
        recipe = captured_recipe(context.repository, job, asset.id, getattr(context, "render_recipes", {}), path)
    else:
        recipe = saved_recipe.model_copy(update={"job_id": job.id, "project_id": job.project_id,
            "revision": job.revision, "output_asset_id": asset.id,
            "sequence": clip_sequence_for_output(saved_recipe.sequence, asset.id)})
    if recipe:
        from app.storage.playback_service import source_ids
        asset = asset.model_copy(update={"provenance": asset.provenance.model_copy(update={
            "parent_asset_ids": sorted(set(parents) | source_ids(recipe.sequence))})})
    linked = write_playback_data(context.repository, recipe) if recipe else None
    try:
        return context.queue.register_asset(context.claim, asset, path, alias=(kind, job.id, item),
            cache_hash=creation_cache_hash(context, item), playback_recipe=linked,
            clip_card=clip_card, shot_analysis=shot_analysis, shot_people=shot_people)
    except BaseException:
        if linked:
            assets.discard_unregistered_asset(*linked)
        raise


def counted(context, clips, total):
    """Pass the clips on and save how many are finished after each one."""
    for done, clip in enumerate(clips, 1):
        yield clip
        if done < total:
            try:
                context.report_progress(done / total)
            except OperationalError as error:
                # The count is only for the page. A busy database must not cost the clips.
                log_event("clip_count_not_saved", cause=type(error).__name__)


def clip_results(context, processed, *, shot_analysis=None):
    clips, failures, errors = [], [], []
    # The people in each shot, for choosing one by hand. They are not part of the card, which the page gets again and again.
    earlier = context.claim.results.get("render")
    people = dict(earlier.data.get("shot_people", {})) if earlier else {}
    for clip in processed:
        if clip["status"] == "success":
            try:
                card = {"clip_number": clip["clip_number"],
                    "title": clip.get("title", "Untitled clip"), "hook": clip.get("hook", ""),
                    "why_viral": clip.get("why_viral", ""), "viral_score": clip.get("viral_score", 0),
                    "duration": clip["duration"], "download_url": f"/download/clip/{context.claim.job.id}/{clip['clip_number']}",
                    **({"selection_method": clip["selection_method"]} if "selection_method" in clip else {}),
                    **({"draft_review": clip["draft_review"]} if "draft_review" in clip else {}),
                    **({"needs_media": True} if clip.get("needs_media") is True else {}),
                    **({"seen": clip["seen"]} if "seen" in clip else {}),
                    **({"captions_left_out": clip["captions_left_out"]} if "captions_left_out" in clip else {}),
                    **({"recommendation": clip["recommendation"]} if "recommendation" in clip else {})}
                if clip.get("shot_people"):
                    people[str(clip["clip_number"])] = clip["shot_people"]
                asset = publish_creation(context, clip["output_path"], "clip", clip["clip_number"], card, shot_analysis,
                                         saved_recipe=clip.get("saved_recipe"), shot_people=people)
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
    return StageOutput(artifact_ids=[card["asset_id"] for card in clips], errors=errors,
                       data={"clips": clips, "failures": failures, **({"shot_people": people} if people else {})})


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
                            "duration": card.get("duration", asset.metadata.duration_us / 1_000_000), "saved_recipe": recipe,
                            "shot_people": output.get("shot_people", {}).get(str(number))}
    return restored, (output.get("shot_analysis") if restored else None)


def execute(context):
    from app.media.render_capture import capture_renders
    from app.media.versions import REEL_EXPORT, caption_fallback_enabled, reel_export_enabled
    plan = context.claim.plan
    clip_render = context.claim.stage == "render" and plan.workflow == "clip_extraction"
    if clip_render and "post_clip" in plan.parameters:
        from app.worker.clip_post import make_copy
        return make_copy(context)
    reel = reel_export_enabled.set(clip_render and plan.parameters.get("publishing_export") == REEL_EXPORT)
    fonts = caption_fallback_enabled.set("caption_fallback" in context.claim.plan.versions)
    try:
        with capture_renders(clip_validation=clip_render) as records:
            context.render_recipes = records
            return _execute(context)
    finally:
        caption_fallback_enabled.reset(fonts)
        reel_export_enabled.reset(reel)


def visual_citations(clip, selection):
    """Use only occurrence-backed citations that belong to this selected cut."""
    refs = set(clip["review"]["fidelity"]["decision"]["evidence_refs"])
    refs.update(clip[key] for key in ("anchor_ref", "payoff_ref") if key in clip)
    for moment in selection.get("moments", []):
        if moment["moment_id"] == clip["moment_id"]:
            for telling in moment["tellings"]:
                refs.update((telling["anchor"], telling["payoff"]))
            break
    return [{"ref": unit["occurrence_ids"][0], "source": unit["source"]}
            for unit in clip["units"] if unit["occurrence_ids"][0] in refs]


def style_render_candidates(context, selection, source, analysis):
    from app.worker.style_delivery import resolve_style_candidates
    from app.worker.transcript_drafts import transcript_drafts

    plan = context.claim.plan
    if analysis.source_asset_id != source.id or analysis.transcript is None or analysis.transcript.asset_id != source.id:
        raise MediaError("invalid_clip_selection", "The saved transcript does not belong to the captured source.", stage="render")
    options = DialogueOptions.model_validate(plan.parameters["dialogue_options"])
    settings = clip_ranking_settings(plan)
    dialogue = planned_boundaries(analysis, plan.versions)
    binding, _, selection_hash = selection_identity(plan, source, analysis, dialogue, options, settings, background=clip_background(context),
        passage_input_hash=selection.get("passage_review", {}).get("input_hash") if "clip_passages" in plan.versions else None)
    selection_hash = evidence_selection_hash(selection_hash, plan.versions, selection.get("clip_evidence"))
    if (selection.get("selection_source") != binding or selection.get("selection_input_hash") != selection_hash
            or selection.get("ranking_settings") != settings or selection.get("dialogue_options") != options.model_dump(mode="json")):
        raise MediaError("invalid_clip_selection", "The saved selection does not match the captured source and preferences.", stage="render")
    duration_us = source.metadata.duration_us
    if selection.get("selection_method") == "transcript_draft":
        from app.worker.style_delivery import PICKED_DRAFTS_VERSION, picked_drafts, reviewed_drafts
        if policy := selection.get("draft_policy"):
            if policy != PICKED_DRAFTS_VERSION:
                raise MediaError("invalid_clip_selection", "The worker cannot check drafts saved by a different version.", stage="render")
            candidates = picked_drafts(selection, dialogue, options, duration_us, plan.versions)
        elif selection["selection_warning"]["code"] == "style_review_incomplete":
            candidates = reviewed_drafts(selection, dialogue, options, duration_us, plan.versions)
        else:
            candidates = transcript_drafts(dialogue, options, duration_us, [])
    else:
        candidates = resolve_style_candidates(selection, dialogue, options, duration_us, plan.versions)
    if not candidates or candidates != selection.get("candidates"):
        raise MediaError("invalid_clip_selection", "The saved clip numbers or intervals changed after selection.", stage="render")
    return candidates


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
            style_clips=plan.versions.get("clip_selector") == STYLE_SELECTOR_VERSION,
            style_scan="clip_scan" in plan.versions,
            style_cuts="clip_cuts" in plan.versions,
            style_review="clip_style_review" in plan.versions,
            clip_evidence_adapters=captured_adapters(plan.versions),
            source_scan=plan.versions.get("clip_selector") in SOURCE_SCAN_VERSIONS,
            whole_transcript=plan.versions.get("clip_selector") == TRANSCRIPT_SELECTOR_VERSION,
            transcript_payoffs=plan.versions.get("clip_prompt") != LEGACY_TRANSCRIPT_PROMPT_VERSION,
            passage_shortlist="clip_passages" in plan.versions or plan.versions.get("clip_prompt") in PASSAGE_PROMPTS,
            passage_prompt=plan.versions.get("clip_prompt"),
            phrase_review="clip_phrase_review" in plan.versions,
            independent_review=plan.versions.get("clip_selector") in REVIEW_VERSIONS,
            audience_ranking=plan.versions.get("clip_selector") == RANK_VERSION,
            shot_analysis="shot_detection" in plan.versions, shot_composition="shot_composition" in plan.versions,
            shot_regions="shot_regions" in plan.versions,
            screen_regions=plan.versions.get("shot_regions") == SHOT_REGIONS_VERSION,
            shot_caption_clearance="shot_caption_clearance" in plan.versions, shot_panels="shot_panels" in plan.versions,
            transcript_framing="transcript_framing" in plan.versions, fit_caption_band="fit_caption_band" in plan.versions,
            fill_frame="clip_framing" in plan.versions, big_captions="caption_look" in plan.versions,
            shot_crop=planned_shot_crop(plan) or False, **planned_clip_output(plan), **planned_selection(plan),
            background="clip_background" in plan.versions, fan_viewer="clip_viewer" in plan.versions,
            web_notes="clip_web_notes" in plan.versions, moment_look="clip_look" in plan.versions,
            doubtful="clip_doubtful" in plan.versions):
        raise MediaError("worker_configuration_changed", "The processing implementation, renderer binary or caption font changed after submission. Submit again with the intended settings.", stage=stage)
    if "gemini_model" in parameters and context.queue.settings.text_provider != "gemini":
        raise MediaError("worker_configuration_changed", "This job uses Gemini. Submit a new job to use the configured provider.", stage=stage)
    if (parameters.get("text_provider") == "agentrouter"
            and parameters.get("agentrouter_transport", "chat") != context.queue.settings.agentrouter_transport):
        raise MediaError("worker_configuration_changed",
            "The AgentRouter connection changed after submission. Submit again with the intended settings.", stage=stage)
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
        chatgpt_ready(context)  # Before a long download, not after it.
        early = EarlyWork(context)
        if parameters.get("source_asset_id"):
            source, _ = assets.resolve(parameters["source_asset_id"])
        else:
            attempts = next(s for s in job.stages if s.name == stage).attempts
            source = None
            if any(a.state == "stale" for a in attempts):
                source = assets.interrupted_youtube_source(job.id, parameters["url"])
            if source is None:
                assets.early = early
                if parameters.get("publishing_direct_import"):
                    source = assets.import_youtube(parameters["url"], allow_fallback=False)
                else:
                    source = assets.import_youtube(parameters["url"])
        data = {"source_asset_id": source.id}
        if part := assets.video_part or context.repository.source_part(source.id):
            data["part"] = part
        if "clip_background" in plan.versions:
            # A reused source keeps the details saved when it was downloaded.
            video = assets.video_details or context.repository.video_background(source.id)
            if prior_id := parameters.get("retained_selection_job_id"):
                video = context.queue.results(prior_id)["import"].data.get("video")  # What the accepted choice was made with.
            elif not video and parameters.get("url") and source.provenance.source_identity == parameters["url"]:
                video = assets.fetch_details(parameters["url"])  # An upload for this link, or downloaded before Clipr kept them.
            if video:
                data["video"] = video
            data.update(early.web_notes(video))
        return StageOutput(artifact_ids=[source.id], data=data)
    if stage == "transcription":
        if parameters.get("manual_source"):
            return speech(context, parameters["source_asset_id"])
        chatgpt_ready(context)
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
        elif plan.versions.get("clip_selector") == STYLE_SELECTOR_VERSION:
            candidates = style_render_candidates(context, selection, source_record, clip_speech(context))
        elif draft_selection:
            from app.worker.transcript_drafts import transcript_drafts
            analysis = clip_speech(context)
            if (analysis.source_asset_id != source_record.id or candidates != transcript_drafts(
                    planned_boundaries(analysis, plan.versions),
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
                caption_look=planned_caption_look(plan), shot_crop=planned_shot_crop(plan),
                **{name: True for name, planned in planned_clip_output(plan).items() if planned},
                arcade_loop=parameters.get("arcade_loop"))
            processed = chain(processed, renders)
        result = clip_results(context, counted(context, processed, len(candidates)), shot_analysis=evidence)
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


STYLE_EMPTY_MESSAGES = {
    "no_eligible_interval": "No continuous passage with verified timing fits the requested clip length.",
    "no_style_proposals": "The transcript scan found no moments matching this style.",
    "no_feasible_style_cut": "No proposed moment fit the requested length with complete, verified timing.",
    "no_matching_style_cuts": "The reviewed clips did not match this style closely enough.",
    "no_faithful_style_cuts": "No cut preserved enough context to pass source review.",
}


def youtube_evidence_notes(evidence):
    notes = []
    for adapter, label, kind in (("youtube_comments", "Comment timestamps", "comment_cluster"),
                                 ("youtube_replay", "Replay peaks", "replay_peak")):
        availability = evidence.get("adapters", {}).get(adapter)
        if availability is None or availability == "unsupported_source":
            continue
        if availability == "available":
            if evidence.get("reviewed_neighborhoods") and any(kind in item["kinds"] for item in evidence["neighborhoods"]):
                notes.append(f"Checked dialogue near {label.lower()}.")
            elif evidence["status"].endswith("_budget"):
                notes.append(f"Skipped review of {label.lower()} due to job limits.")
            elif evidence["status"] in {"request_failed", "interrupted"}:
                notes.append(f"Review of {label.lower()} could not finish.")
            else:
                notes.append(f"No eligible dialogue near {label.lower()}.")
            continue
        notes.append({
            "no_usable_timestamp": "The supplied comments had no usable timestamps.",
            "comments_disabled": "Comments are disabled on this video.",
            "no_graph": "No replay graph was supplied.",
            "no_replay_peak": "The supplied graph had no usable replay peaks.",
        }.get(availability, f"{label} were unavailable for this source."))
    return notes


def style_summary(plan, selection, terminal, detail):
    data = selection.data if selection else {}
    scan, review = data.get("discovery", {}), data.get("style_review", {})
    gaps = data.get("selection_source", {}).get("coverage", {}).get("gaps", [])
    reason = STYLE_EMPTY_MESSAGES.get(data.get("no_candidates_reason"))
    status = "pending"
    if selection and (selection.errors or data.get("selection_warning")):
        status = "incomplete"
        reason = (data.get("selection_warning") or selection.errors[0].model_dump())["message"]
    elif review.get("complete"):
        status = "complete"
    elif reason:
        status = "not_required"
    elif terminal:
        status = "unfinished"
        reason = detail["message"] if detail else None
    if scan.get("excluded_timing_us"):
        timing = f"Excluded {scan['excluded_timing_us'] / 1_000_000:.1f} seconds with uncertain transcript timing."
        reason = f"{reason} {timing}" if reason else timing
    evidence = data.get("clip_evidence", {})
    notes = youtube_evidence_notes(evidence) if "reviewed_neighborhoods" in evidence else []
    return {"style": plan.parameters["effective_clip_style"], "eligible_lines": scan.get("eligible_lines"),
        "examined_lines": len(scan["examined_focus"]) if "examined_focus" in scan else None,
        "timing_excluded_lines": len(scan["excluded_timing"]) if "excluded_timing" in scan else None,
        "timing_excluded_us": scan.get("excluded_timing_us"), "timing_gap_count": len(gaps) if data else None,
        "reviewed_cuts": sum("fidelity" in record for record in review.get("reviews", {}).values()),
        "ranked_cuts": len(review.get("ranked", [])), "review_status": status, "reason": reason,
        **({"compared_cuts": review["compared"]} if review.get("compared") else {}),
        **({"youtube_evidence_notes": notes} if notes else {})}


def progress_detail(queue, job, stage, results):
    """How far the running step is, in the units the user would count."""
    if stage.state != "running" or job.waiting_for or job.cancel_requested_at:
        return None
    if stage.name == "import":
        if stage.progress >= IMPORT_CHECK_FROM:
            checked = round(100 * (stage.progress - IMPORT_CHECK_FROM) / IMPORT_CHECK_SHARE)
            return f"{min(99, checked)}% checked" if checked else None
        counted_pieces = read_pieces(queue.repository.store.root, stage.attempts[-1].id)
        if counted_pieces:
            track, piece, pieces = counted_pieces
            return f"{'Sound: ' if track == 'sound' else ''}{piece:,} of {pieces:,} pieces"
        downloaded = round(100 * stage.progress / IMPORT_CHECK_FROM)
        return f"{downloaded}% downloaded" if downloaded else None
    if stage.name == "render" and "selection" in results:
        total = len(results["selection"].data.get("candidates") or [])
        return f"Clip {min(total, round(stage.progress * total) + 1)} of {total}" if total else None
    return None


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
    last_error = current.attempts[-1].error if current.attempts else None
    limit_wait = (("reset" if last_error.retry_after_us else "check")
                  if current.state == "waiting_retry" and last_error and last_error.code in LIMITS else None)
    state = {"queued": "pending", "running": "processing", "completed": "done", "partial": "partial", "failed": "error", "cancelled": "cancelled"}[job.state]
    detail = job.errors[0].model_dump(mode="json") if job.errors else None
    if detail and detail["code"] in LIMITS:
        detail["message"] += " Press Retry after it has reset. Everything done so far is saved."
    summary = (style_summary(plan, results.get("selection"), terminal, detail)
               if plan and plan.versions.get("clip_selector") == STYLE_SELECTOR_VERSION else None)
    speech = results.get("transcription")
    selection_source = None
    if (job.state in {"completed", "partial"} and plan and plan.workflow == "clip_extraction"
            and "selection" in plan.stages and speech and speech.data.get("analysis_id") in job.transcription_ids):
        if plan.parameters.get("file_mode") == "automatic":
            selection_source = {"source_asset_id": plan.parameters["source_asset_id"]}
        elif plan.parameters.get("url"):
            selection_source = {"url": plan.parameters["url"]}
    part = linked_part(plan.parameters.get("url")) if plan else None
    source_part = part and {"start_seconds": part[0], "end_seconds": part[1],
                            # Once it is here: where it really begins, up to a few seconds early.
                            **{key: data["part"][key] for key in ("start_us", "end_us", "video_duration_us") if data.get("part")}}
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
        if summary and summary["reason"]:
            message = summary["reason"] + " Run selection again or choose a manual interval."
        elif review.get("unverified_choices"):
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
        if summary and summary["reason"]:
            message += " " + summary["reason"]
        elif data.get("selection_warning"):
            message += " " + data["selection_warning"]["message"]
        if data.get("coverage_warning"):
            message += " " + data["coverage_warning"]["message"]
        if data.get("caption_timing") == "phrase":
            message += " Phrase captions are used because precise word timing was unavailable."
    elif detail:
        message = detail["message"]
    elif limit_wait and last_error.code != USAGE_LIMIT:
        message = last_error.message + (" Clipr continues by itself." if limit_wait == "reset" else
                                        " Groq did not say when it resets, so Clipr asks again every 30 minutes.")
    elif limit_wait:
        message = ("Your ChatGPT limit is used up. Clipr continues by itself when it resets. Everything done so far is saved."
                   if limit_wait == "reset" else
                   "Your ChatGPT limit is used up. ChatGPT did not say when it resets, so Clipr asks again every 30 minutes. "
                   "Everything done so far is saved.")
    elif current.state == "waiting_retry":
        message = "Waiting before retrying " + current.name.replace("_", " ") + ". Completed earlier work is preserved."
    elif job.state == "queued" and not queue.status()["running"]:
        message = "Queued. Start the local processing worker to continue."
    elif current.name == "import" and current.state == "running":
        if plan.parameters.get("source_asset_id"):
            message = "Checking the saved video."
        elif current.progress >= IMPORT_CHECK_FROM:
            message = "Download complete. Checking the video and audio."
        else:
            message = f"Downloading video from {linked_video(plan.parameters['url']).name}."
    else:
        message = ("Queued for " if job.state == "queued" else "Processing ") + current.name.replace("_", " ") + "."
    waiting_for = job.waiting_for
    if job.state == "queued" and not job.cancel_requested_at and queue.waiting_for_space(job.id):
        waiting_for, message = "storage", "Waiting for free space. The job starts by itself when there is room."
        if last_error and last_error.code == STORAGE_WAIT:  # The site has named the size.
            message = message.replace(" The job", f" This video needs about {gigabytes(queue.admission.needed_bytes(job.id))} while it downloads. The job", 1)
    elif message == f"Queued for {current.name.replace('_', ' ')}." and (ahead := queue.jobs_ahead(job.id)):
        message = f"In line. {ahead} other job{'s go' if ahead > 1 else ' goes'} first, then this one starts by itself."
    if job.waiting_for and not job.cancel_requested_at:
        state, message = "pending", f"Waiting for {job.waiting_for} capacity. Processing will resume automatically."
    can_retry = bool(retry_error(job, current) and current.state == "failed" and current.attempts
        and current.attempts[-1].state == "failed"
        and counted_attempts(current) < (job.retry_policy.max_attempts if job.retry_policy else queue.settings.provider_retry_attempts))
    retry_expired = can_retry and queue.retry_expired(job, current)
    progressed = progress_detail(queue, job, current, results)
    return {"job_id": job.id, "project_id": job.project_id, "revision": job.revision, "status": state,
        "client_id": job.client_id, "idempotency_key": job.idempotency_key,
        "usage_url": f"/api/v1/jobs/{job.id}/usage",
        "progress": 100 if terminal and job.state in {"completed", "partial"} else int(100 * sum(
            1 if s.state == "completed" else s.progress if s.state == "running" else 0 for s in job.stages) / max(1, len(job.stages))),
        "message": message, "stage": current.name, "clips": data.get("clips", []),
        "waiting_for": waiting_for,
        "retry_at": current.retry_at.isoformat() if current.retry_at else None,
        "retry_attempt_id": current.attempts[-1].id if current.attempts else None,
        "can_retry": can_retry and not retry_expired,
        **({"retry_expired": True} if retry_expired else {}),
        **({"progress_detail": progressed} if progressed else {}),
        **({("chatgpt_wait" if last_error.code == USAGE_LIMIT else "groq_wait"): limit_wait} if limit_wait else {}),
        "cancel_requested_at": job.cancel_requested_at.isoformat() if job.cancel_requested_at else None,
        "download_url": data.get("download_url", ""), "script": data.get("script", ""),
        "error": detail["message"] if detail else "", "error_detail": detail, "failures": data.get("failures", []),
        **({"source_asset_id": data["source_asset_id"]} if "source_asset_id" in data else {}),
        **({"caption_timing": data["caption_timing"]} if "caption_timing" in data else {}),
        **({"selection_summary": summary} if summary else {}),
        **({"selection_source": selection_source} if selection_source else {}),
        **({"source_part": source_part} if source_part else {}),
        **({"outcome": job.outcome} if job.outcome else {})}
