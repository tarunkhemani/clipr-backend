"""Validate immutable inputs and enqueue work without running a provider or renderer."""
from dataclasses import asdict
from datetime import timedelta

from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.base import ClientId
from app.domain.dialogue import DialogueOptions, PASSAGE_PROMPTS, SELECTOR_VERSION, TRANSCRIPT_SELECTOR_VERSION
from app.domain.dialogue_discovery import RANK_VERSION, SOURCE_SCAN_VERSIONS
from app.domain.drafts import ClipPreferences, DEFAULT_CLIP_AUDIENCE, FAN_CLIP_AUDIENCE, ProjectCreationRequest, TemplateDraft
from app.domain.hashing import digest
from app.domain.narration import VOICES
from app.domain.preview import PreviewRequest
from app.domain.publishing import InstagramBinding, PublishingDestination, PublishingInstruction, SimulationBinding
from app.domain.records import JobRequest, ProjectCreate
from app.domain.timeline import EditSnapshot, ProjectSettings, ScriptWord
from app.domain.youtube import linked_part
from app.media.versions import CAPTION_LOOK_VERSION
from app.media.video_parts import clock
from app.media.youtube import clip_link, require_site
from app.storage.asset_service import AssetService, sha256_file
from app.storage.preview_service import PreviewService
from app.storage.publishing_originals import conflict, declared_original, original_for, original_identity, verify_original, video_key
from app.storage.publishing_service import authorized_accounts, save_intent
from app.storage.publishing_staging import RECOVERY_MARGIN, STAGED_MAX_AGE
from app.storage.repository import StoreError
from app.worker.contracts import WorkPlan
from app.worker.queue import JobQueue, time_us
from app.worker.versions import STYLE_SELECTOR_VERSION, workflow_versions
from pydantic import TypeAdapter, ValidationError


def submission_identity(client_id="local", key=None):
    try:
        client_id = TypeAdapter(ClientId).validate_python(client_id)
    except ValidationError as error:
        raise StoreError("invalid_client_id", "Use a valid local client identifier.") from error
    key = new_id() if key is None else key
    if not isinstance(key, str) or not 1 <= len(key) <= 128 or not key.strip() or any(ord(c) < 32 or ord(c) == 127 for c in key):
        raise StoreError("invalid_submission_key", "Use a nonempty submission key of at most 128 characters without control characters.")
    return client_id, key


def saved_creation_hash(project_id, request):
    return digest({"project_id": project_id, "request": request.model_dump(mode="json")})


class JobService:
    def __init__(self, repository, *, settings=None, publishing_owner=None, publishing_approval=None,
                 publishing_simulation=False):
        self.publishing_simulation = publishing_simulation
        self.repository, self.settings = repository, settings or get_settings()
        self.queue = JobQueue(repository, settings=self.settings)
        self.publishing_approval = publishing_approval
        self.publishing_owner = publishing_owner

    def submit(self, request):
        request = JobRequest.model_validate(request.model_dump(mode="json"))
        if request.kind == "preview":
            request = request.model_copy(update={"preview_mode": request.preview_mode or "draft"})
        request_hash = digest(request)
        submission_identity(request.client_id, request.idempotency_key)
        prior = self.queue.find_submission(request.client_id, request.project_id, request.idempotency_key, request_hash=request_hash)
        if prior:
            return prior
        revision = self.repository.get_revision(request.project_id, request.revision)
        source_duration = None
        if request.kind == "analysis":
            sources = []
            for asset_id in revision.snapshot.asset_ids:
                asset, _ = AssetService(self.repository).resolve(asset_id)
                if asset.metadata.kind in {"video", "audio"}:
                    sources.append(asset_id)
            if not sources:
                raise StoreError("analysis_source_missing", "Attach a video or audio source before starting analysis.")
            if len(sources) > 256:
                raise StoreError("analysis_source_limit", "Analyze at most 256 sources in one job.")
            source_duration = sum(self.repository.get_asset(aid).metadata.duration_us for aid in sources)
            plan = WorkPlan(workflow="analysis", stages=[f"transcription:{aid}" for aid in sorted(sources)],
                parameters={"source_asset_ids": sorted(sources), "language": self.repository.get_project(request.project_id).language,
                            "transcription_model": self.settings.transcription_model})
        elif request.kind in {"preview", "export"}:
            mode = (request.preview_mode or "draft") if request.kind == "preview" else "exact"
            if request.kind == "preview":
                request = request.model_copy(update={"preview_mode": mode})
            preview = PreviewRequest(revision=request.revision, sequence_id=request.sequence_id,
                mode=mode, export_spec=request.export_spec)
            prepared = PreviewService(self.repository).prepare(request.project_id, preview, kind=request.kind)
            source_duration = next(s.duration_us for s in revision.snapshot.sequences if s.id == request.sequence_id)
            plan = WorkPlan(workflow=request.kind, stages=["prepare", "render"],
                parameters={"preview_request": preview.model_dump(mode="json"), "render_input_hash": prepared[-1]})
        else:
            raise StoreError("unsupported_job_submission", "Use the creation tool to submit this kind of job.")
        estimate = self.queue.admission.estimate(request.kind, source_duration_us=source_duration)
        plan.versions = workflow_versions(request.kind, self.settings)
        return self.queue.submit(request, plan, request_hash=request_hash, estimate=estimate)

    def recover(self, client_id, key, *, project_id=None):
        client_id, key = submission_identity(client_id, key)
        job = self.queue.find_submission(client_id, project_id or "creation", key)
        if job is None:
            raise StoreError("submission_missing", "This submission has not been accepted. Retry the same input with the same key.", 404)
        return job

    def submit_instagram_link(self, project_id, link, *, sequence, approved_us, request_hash):
        approval = link.approval
        video_id = video_key(approval.source_url)
        with self.repository.engine.connect() as connection:
            original = declared_original(connection, self.publishing_owner, video_id)
        # An explicitly approved direct import is bound to this job's validated checkpoint.
        if link.original is not None and (original is None or link.original != original_identity(original)):
            raise StoreError("publishing_original_required", "Attach an authorized original before publishing.", 409)
        consent = approval.consent
        instruction = PublishingInstruction(enabled=True, source_eligible=True,
            destinations=tuple(PublishingDestination(account=account, authorized=True) for account in consent.accounts),
            interval_minutes=consent.interval_minutes, instagram=InstagramBinding(owner_id=self.publishing_owner,
                sequence=sequence, approved_us=approved_us, video_id=video_id, original=link.original, consent=consent))
        parameters = link.draft.model_dump(exclude={"kind", "file_mode", "url"})
        if link.original:
            parameters["source_asset_id"] = original.asset_id
        else:
            parameters["url"] = approval.source_url
        return self.submit_creation("clip_extraction", parameters, client_id=approval.client_id,
            idempotency_key=approval.idempotency_key, project_id=project_id, expected_revision=approval.expected_revision,
            saved_request_hash=request_hash, automatic_file=link.original is not None, intake_sequence=sequence,
            publishing_intent=(approval, instruction, original if link.original else None))

    def submit_saved_creation(self, project_id, request, *, intake_sequence=None):
        from app.storage.draft_service import DraftService
        request = ProjectCreationRequest.model_validate(request.model_dump(mode="json"))
        client_id, key = submission_identity(request.client_id, request.idempotency_key)
        request_hash = saved_creation_hash(project_id, request)
        # Recover an accepted job even after edits or a missing source file.
        prior = self.queue.find_submission(client_id, project_id, key, request_hash=request_hash)
        if prior:
            return prior
        workspace = DraftService(self.repository).get(project_id)
        if workspace.project.current_revision != request.expected_revision:
            raise StoreError("revision_conflict", "Newer edits exist. Save the current draft before starting processing.", 409,
                current_revision=workspace.project.current_revision)
        draft = workspace.draft
        automatic_file = request.file_mode == "automatic"
        binding = None
        if request.publishing and request.publishing.enabled:
            if draft.kind != "clips" or (draft.source_asset_id and not automatic_file):
                raise StoreError("publishing_requires_final_clips", "Publishing requires automatic clip creation.")
            binding = original_for(self.repository, self.publishing_owner, draft)
            # Resolve even a link-only draft as a local file. No URL reaches the worker.
            draft = draft.model_copy(update={"source_asset_id": binding.asset_id, "url": "", "file_mode": "automatic"})
            automatic_file = True
        if automatic_file and (draft.kind != "clips" or not draft.source_asset_id):
            raise StoreError("clip_file_required", "Choose a source video before finding clips from a file.")
        if draft.kind == "clips":
            workflow, parameters = "clip_extraction", draft.model_dump(exclude={"kind", "file_mode"})
        elif isinstance(draft, TemplateDraft):
            if not draft.background_asset_id:
                raise StoreError("background_missing", "Upload a background video before creating a short.")
            workflow, parameters = "template_video", {"topic": draft.topic, "template": draft.template,
                "voice": draft.voice, "source_asset_id": draft.background_asset_id}
        else:
            if len(draft.script.split()) < 20:
                raise StoreError("invalid_script", "Write at least 20 words before creating a video.")
            workflow, parameters = "script_video", {"script": draft.script, "voice": draft.voice}
        retained_source, retained_analysis, retained_selection_job_id = None, None, None
        new_style = request.selection_mode == "new_style"
        transcribe_again = request.selection_mode == "transcribe_again"
        if new_style or transcribe_again:
            if not request.source_job_id or request.replacement_asset_id:
                raise StoreError("clip_source_job_mismatch", "Choose a finished clip job to "
                                 + ("try another style." if new_style else "transcribe its video again."), 409)
            if new_style and not self.settings.style_clips_enabled:
                raise StoreError("clip_style_unavailable", "This server has not enabled clip styles.")
        if request.replacement_asset_id and not request.source_job_id:
            raise StoreError("clip_source_job_mismatch", "Choose the clip job whose video download failed.", 409)
        if request.source_job_id is not None:
            prior_job = self.repository.get_job(request.source_job_id)
            prior_plan = self.queue.plan_for(prior_job.id)
            if (workflow != "clip_extraction" or prior_job.project_id != project_id or prior_job.kind != workflow
                    or prior_job.state not in {"completed", "partial", "failed"} or prior_plan is None):
                raise StoreError("clip_source_job_mismatch", "Use a finished clip job for the same saved video.", 409)
            if prior_plan.parameters.get("file_mode") == "automatic":
                if (not draft.source_asset_id or prior_plan.parameters.get("source_asset_id") != draft.source_asset_id
                        or request.replacement_asset_id or ((new_style or transcribe_again) and draft.file_mode != "automatic")):
                    raise StoreError("clip_source_job_mismatch", "Select the same uploaded video to retry this job.", 409)
                automatic_file = True
            elif draft.source_asset_id or prior_plan.parameters.get("url") != clip_link(parameters):
                raise StoreError("clip_source_job_mismatch", "Use a finished clip job for the same saved video.", 409)
            results = self.queue.results(prior_job.id)
            states = {stage.name: stage.state for stage in prior_job.stages}
            if (new_style or transcribe_again) and (prior_job.state not in {"completed", "partial"}
                              or "selection" not in states or states.get("transcription") != "completed"):
                raise StoreError("clip_source_job_mismatch", "Choose an automatic clip job with saved speech analysis.", 409)
            retry_render = states.get("render") == "failed" and states.get("selection") == "completed"
            if prior_job.state == "failed" or retry_render:
                self.queue._validate_checkpoints(prior_job, results)
            retry_selection = states.get("selection") == "failed" and states.get("transcription") == "completed"
            if request.replacement_asset_id:
                if prior_job.state != "failed" or states.get("import") != "failed":
                    raise StoreError("clip_source_job_mismatch", "Choose a clip job whose video download failed.", 409)
                retained_source = self.repository.get_asset(request.replacement_asset_id)
                if (retained_source.provenance.origin != "upload" or retained_source.metadata.kind != "video"
                        or retained_source.provenance.source_identity != prior_plan.parameters["url"]):
                    raise StoreError("clip_source_job_mismatch", "Upload the video for this failed link.", 409)
            elif prior_job.state == "failed" and not (retry_selection or retry_render):
                imported = results.get("import")
                source_id = imported.data.get("source_asset_id") if imported else None
                if (states.get("import") != "completed" or states.get("transcription") != "failed"
                        or not source_id or imported.artifact_ids != [source_id]):
                    raise StoreError("clip_source_job_mismatch", "This job has no completed import to retry from.", 409)
                retained_source = self.repository.get_asset(source_id)
            else:
                from app.storage.clip_review_service import ClipReviewService
                retained_source, retained_analysis = ClipReviewService(self.repository)._source(prior_job, results)
                # Early clip plans implicitly forced English on every recording. A failed
                # selection can start over with language detection from the saved audio.
                if retry_selection and "language" not in prior_plan.parameters and retained_analysis.request.language == "en":
                    retained_analysis = None
                relabelled = (not retry_render or new_style) and draft.spoken_language != prior_plan.parameters.get("spoken_language")
                if transcribe_again or relabelled:  # Another language was chosen, so the saved words do not fit it.
                    retained_analysis = None
                elif retry_render and not new_style and results["selection"].data.get("selection_input_hash"):
                    retained_selection_job_id = prior_job.id
        publishing_intent = None
        if binding is not None:
            if retained_source and retained_source.id != binding.asset_id:
                raise conflict()
            # Connecting an account is separate from consenting to a batch.
            accounts = self.publishing_approval(workspace, request) if self.publishing_approval else ()
            consent = request.publishing.simulation
            simulation = None
            if consent:
                if not self.publishing_simulation:
                    raise StoreError("publishing_unavailable", "Publishing simulation is disabled.", 403)
                now = self.queue.clock()
                first = consent.start_at or now
                gap = timedelta(minutes=consent.interval_minutes)
                last = max(first, now) + gap * ((draft.max_clips or 5) - 1)
                if ((intake_sequence is None and first < now)
                        or last + RECOVERY_MARGIN > now + STAGED_MAX_AGE):
                    raise StoreError("publishing_window", "Choose future slots within the private copy’s recovery window.", 409)
                simulation = SimulationBinding(owner_id=self.publishing_owner, original_id=binding.asset_id, consent=consent)
                accounts = request.publishing.destinations
            instruction = PublishingInstruction(enabled=True, source_eligible=True, simulation=simulation,
                start_at=consent.start_at if consent else None, interval_minutes=consent.interval_minutes if consent else 60,
                destinations=tuple(
                PublishingDestination(account=account, authorized=account in accounts)
                for account in request.publishing.destinations))
            publishing_intent = request, instruction, binding
        return self.submit_creation(workflow, parameters, client_id=client_id, idempotency_key=key,
            project_id=project_id, expected_revision=request.expected_revision, saved_request_hash=request_hash,
            automatic_file=automatic_file, retained_source=retained_source, retained_analysis=retained_analysis,
            retained_selection_job_id=retained_selection_job_id, publishing_intent=publishing_intent,
            intake_sequence=intake_sequence, transcribe_again=transcribe_again)

    def submit_creation(self, workflow, parameters, *, client_id="local", idempotency_key=None, upload=None,
                        project_id=None, expected_revision=None, saved_request_hash=None, retained_source=None, retained_analysis=None,
                        retained_selection_job_id=None, arcade_split=False, check_visitor_limit=None, automatic_file=False,
                        publishing_intent=None, intake_sequence=None, transcribe_again=False):
        # These adapters preserve the existing three creation forms. Their
        # generated decisions remain checkpoints until the project editor lands.
        parameters = dict(parameters)
        client_id, key = submission_identity(client_id, idempotency_key)
        if (project_id is None) != (expected_revision is None):
            raise StoreError("revision_required", "A saved-project submission requires its expected revision.")
        scope = project_id or "creation"
        instagram = publishing_intent and publishing_intent[1].instagram
        assets = AssetService(self.repository)
        retry_plan = self.queue.plan_for(retained_selection_job_id) if retained_selection_job_id else None
        style_render_retry = retry_plan and retry_plan.versions.get("clip_selector") == STYLE_SELECTOR_VERSION
        source, prepared = None, None
        file_id = parameters.pop("source_asset_id", None) if workflow == "clip_extraction" else None
        manual_source_id = file_id if not automatic_file else None
        if manual_source_id:
            source = self.repository.get_asset(manual_source_id)
            preferences = ClipPreferences(include_gameplay=parameters.get("include_gameplay"),
                                          gameplay=parameters.get("gameplay"),
                                          include_captions=parameters.get("include_captions"))
            parameters = {"manual_source": True, "source_asset_id": source.id, **preferences.model_dump()}
            kind, name, stages = "clips", "Uploaded video", ["prepare_source"]
            if preferences.include_captions and source.metadata.has_audio:
                stages.insert(0, "transcription")
        elif workflow == "clip_extraction":
            chosen = {name: parameters.pop(name, None) for name in ("url", "part_start_seconds", "part_end_seconds")}
            source = retained_source
            if automatic_file:
                if not file_id:
                    raise StoreError("clip_file_required", "Choose a source video before finding clips from a file.")
                source = retained_source or self.repository.get_asset(file_id)
                if source.id != file_id or source.provenance.origin != "upload":
                    raise StoreError("clip_source_job_mismatch", "Choose the uploaded video for this project.", 409)
                # Text left in the URL field is not evidence of this file's origin.
                source_input = {"file_mode": "automatic", "source_asset_id": file_id}
            else:
                source_input = {"url": clip_link({**chosen, "url": chosen["url"] or ""})}
                if source is None:
                    require_site(source_input["url"])
                longest = self.settings.import_max_duration_seconds
                if (part := linked_part(source_input["url"])) and longest and part[1] - part[0] > longest:
                    raise StoreError("import_too_long", f"Choose a part of at most {clock(longest)}. This one is {clock(part[1] - part[0])} long.", 413)
            try:
                clip_inputs = parameters
                if style_render_retry:
                    clip_inputs = {key: value for key, value in retry_plan.parameters.items() if key in ClipPreferences.model_fields}
                preferences = ClipPreferences.model_validate(clip_inputs)
                options = preferences.effective_options()
            except ValidationError as error:
                raise StoreError("invalid_clip_preferences", "Choose a minimum clip length at or below the maximum and use the supported limits.") from error
            audience = (preferences.audience or "").strip()
            preferences = preferences.model_copy(update={"audience": audience or None,
                                                         "about": (preferences.about or "").strip() or None})
            parameters = {**source_input, **preferences.model_dump()}
            if retained_analysis is not None:
                parameters["retained_analysis_id"] = retained_analysis.id
            if retained_selection_job_id is not None:
                parameters["retained_selection_job_id"] = retained_selection_job_id
            if transcribe_again:
                parameters["transcribe_again"] = True
            kind, name, stages = "clips", "Imported video clips", ["import", "transcription", "selection", "render"]
        elif workflow in {"template_video", "script_video"}:
            voice = parameters.get("voice", "christopher")
            if voice not in VOICES:
                raise StoreError("invalid_voice", "Choose an available narration voice.")
            if workflow == "template_video":
                topic, template = parameters.get("topic", "").strip(), parameters.get("template", "").strip()
                if not topic or not template or len(topic) > 20_000 or len(template) > 100:
                    raise StoreError("invalid_topic", "Provide a topic and template within the supported limits.")
                if upload is None:
                    source = self.repository.get_asset(parameters["source_asset_id"])
                    checksum, size = source.sha256, source.size_bytes
                else:
                    checksum, size = sha256_file(upload.path), upload.path.stat().st_size
                parameters = {"topic": topic, "template": template, "voice": voice,
                              "source_sha256": checksum, "source_size_bytes": size}
                kind, name, stages = "template", topic[:120], ["script", "narration", "render"]
            else:
                script = parameters.get("script", "").strip()
                if not script or len(script) > 20_000 or len(script.split()) > 2000:
                    raise StoreError("invalid_script", "Provide a script within the supported narration limits.")
                parameters = {"script": script, "voice": voice}
                kind, name, stages = "story", "Script video", ["narration", "scene_planning", "render"]
        else:
            raise ValueError("Unknown creation workflow")
        # Preserve retry identities for clients that explicitly requested the old beta layout.
        from app.media.arcade_split import LEGACY_ID, loop_identity
        hash_parameters = {**parameters, "arcade_loop": LEGACY_ID} if arcade_split else parameters
        request_hash = saved_request_hash or digest({"workflow": workflow, "parameters": hash_parameters,
            **({"project_id": project_id, "expected_revision": expected_revision} if project_id else {})})
        prior = self.queue.find_submission(client_id, scope, key, request_hash=request_hash)
        if prior:
            return prior
        if workflow == "clip_extraction" and not manual_source_id and not style_render_retry:
            if preferences.clip_style not in (None, "best") and not self.settings.style_clips_enabled:
                raise StoreError("clip_style_unavailable", "This server has not enabled the selected clip style.")
            if preferences.clip_style == "custom" and not audience:
                raise StoreError("clip_style_audience_required", "Describe what to look for in custom clips.")
        if upload is not None:
            prepared = assets.prepare_import(upload.attempt, upload.path, upload.filename,
                limits=upload.limits, started=upload.started, require_video=True)
            source = prepared.asset
            if source.sha256 != parameters["source_sha256"] or source.size_bytes != parameters["source_size_bytes"]:
                raise StoreError("asset_changed", "The uploaded bytes changed during validation.", 409)
        elif source is not None:
            source, _ = assets.resolve(source.id)
        if source is not None and source.metadata.kind != "video":
            message = "Choose a file containing a video stream." if file_id else "Choose a video background."
            raise StoreError("no_video", message)
        download = workflow == "clip_extraction" and source is None and bool(parameters.get("url"))
        estimate = self.queue.admission.estimate("analysis" if manual_source_id and "transcription" in stages else workflow,
                                                 source_duration_us=source.metadata.duration_us if source else None,
                                                 local_only=bool(manual_source_id and "transcription" not in stages),
                                                 download=download)
        if workflow == "clip_extraction":
            # This path admits before publication and passes admission_checked
            # to the queue, including for manual cuts with transcription.
            estimate = self.queue.admission.for_clip_output(estimate, download=download)
        versions = {} if manual_source_id else workflow_versions(workflow, self.settings)
        if retry_plan:
            previous_versions = retry_plan.versions
            if style_render_retry:
                versions = previous_versions
            if versions.get("clip_selector") == previous_versions.get("clip_selector") == SELECTOR_VERSION:
                versions["clip_prompt"] = previous_versions["clip_prompt"]
                versions["dialogue_boundaries"] = previous_versions["dialogue_boundaries"]
                if "clip_phrase_review" not in previous_versions:
                    versions.pop("clip_phrase_review", None)
        published = None
        try:
            with self.queue.transaction() as connection:
                prior = self.queue.find_submission(client_id, scope, key, request_hash=request_hash, connection=connection)
                if prior:
                    return prior
                if intake_sequence is not None:
                    from app.storage.publishing_intake import record_job, require_turn
                    require_turn(connection, intake_sequence, time_us(self.queue.clock()))
                if check_visitor_limit is not None:
                    check_visitor_limit(connection, client_id, self.queue.clock())
                previous = None
                if project_id:
                    project = self.repository._project(connection, project_id)
                    if not instagram and project.current_revision != expected_revision:
                        raise StoreError("revision_conflict", "Newer edits exist. Review the saved draft before starting processing.", 409,
                            current_revision=project.current_revision)
                    if project.kind != kind:
                        raise StoreError("draft_kind_mismatch", "This creation tool belongs to another project type.")
                    if not instagram:
                        previous = self.repository._revision(connection, project_id).snapshot
                self.queue.admission.check(connection, estimate, self.queue.clock(), additional_input_bytes=source.size_bytes if prepared else 0,
                                           whole=intake_sequence is not None)
                plan_parameters = dict(parameters)
                if workflow == "clip_extraction" and not style_render_retry:
                    include_gameplay = preferences.include_gameplay is not False
                    plan_parameters.update(include_gameplay=include_gameplay,
                        arcade_loop=loop_identity(preferences.gameplay) if include_gameplay else None)
                    plan_parameters["include_captions"] = (preferences.include_captions is True if manual_source_id
                                                          else preferences.include_captions is not False)
                    if manual_source_id:
                        plan_parameters["caption_look"] = CAPTION_LOOK_VERSION  # These plans carry no versions.
                    if manual_source_id and "transcription" in stages:
                        plan_parameters.update(language=None, transcription_model=self.settings.transcription_model)
                if prepared:
                    source = assets.publish_import(upload.attempt, prepared, connection=connection)
                    published = assets.import_destination(prepared)
                if source:
                    plan_parameters.pop("source_sha256", None)
                    plan_parameters.pop("source_size_bytes", None)
                    plan_parameters["source_asset_id"] = source.id
                if not manual_source_id and not style_render_retry:
                    from app.providers.model_output import OUTPUT_VERSION
                    plan_parameters.update(text_provider=self.settings.text_provider, text_model=self.settings.text_model,
                                           model_output_version=OUTPUT_VERSION, image_model=self.settings.image_model)
                    if self.settings.text_provider == "agentrouter":
                        plan_parameters["agentrouter_transport"] = self.settings.agentrouter_transport
                if style_render_retry:
                    plan_parameters = {**retry_plan.parameters, "source_asset_id": source.id,
                        "retained_analysis_id": retained_analysis.id, "retained_selection_job_id": retained_selection_job_id}
                    plan_parameters.pop("transcription_model", None)
                elif workflow == "clip_extraction" and not manual_source_id:
                    plan_parameters["language"] = (retained_analysis.request.language if retained_analysis
                                                   else "en" if preferences.spoken_language == "en" else None)
                    if retained_analysis is None:
                        plan_parameters["transcription_model"] = self.settings.transcription_model
                    selector = versions.get("clip_selector")
                    single_pass = selector == TRANSCRIPT_SELECTOR_VERSION or (
                        selector == SELECTOR_VERSION and versions.get("clip_prompt") in PASSAGE_PROMPTS)
                    style_selection = selector == STYLE_SELECTOR_VERSION
                    if single_pass:
                        plan_parameters["single_pass_clips"] = True
                    if selector == RANK_VERSION or single_pass or style_selection:
                        plan_parameters["clip_profile"] = "dialogue"
                        plan_parameters["clip_audience"] = audience or (
                            FAN_CLIP_AUDIENCE if "clip_viewer" in versions else DEFAULT_CLIP_AUDIENCE)
                    if style_selection:
                        plan_parameters["effective_clip_style"] = preferences.clip_style or "best"
                        plan_parameters["clip_scan_context_tokens"] = self.settings.style_clip_context_tokens
                        if self.settings.style_token_profile is not None:
                            plan_parameters["clip_token_profile"] = asdict(self.settings.style_token_profile)
                    plan_parameters["dialogue_options"] = (
                        options if style_selection or single_pass or selector in SOURCE_SCAN_VERSIONS
                        else DialogueOptions()).model_dump(mode="json")
                # A saved selection can be reused without inheriting its publishing settings.
                plan_parameters.pop("publishing_export", None)
                if publishing_intent and any(a.platform == "instagram" for a in authorized_accounts(publishing_intent[1])):
                    from app.media.versions import REEL_EXPORT
                    plan_parameters["publishing_export"] = REEL_EXPORT
                if instagram and instagram.original is None:
                    plan_parameters["publishing_direct_import"] = True
                if not project_id:
                    project = self.repository.create_project(ProjectCreate(name=name, kind=kind), connection=connection)
                if instagram:
                    # The saved link can start after the owner moves on to another draft.
                    revision_number = expected_revision
                else:
                    script_text = parameters.get("script", "").split()
                    script = previous.script if previous and [w.text for w in previous.script] == script_text else [
                        ScriptWord(id=new_id(), text=word) for word in script_text]
                    settings = previous.settings.model_copy(update={"voice": parameters.get("voice", "christopher")}) if previous else ProjectSettings(
                        voice=parameters.get("voice", "christopher"))
                    snapshot = EditSnapshot(asset_ids=list(dict.fromkeys([*(previous.asset_ids if previous else []),
                        *([source.id] if source else [])])), script=script, settings=settings)
                    if workflow == "clip_extraction" and previous is not None:
                        snapshot = previous.model_copy(update={"asset_ids": snapshot.asset_ids})
                    revision_number = self.repository.save(project.id, project.current_revision, snapshot, connection=connection).revision
                request = JobRequest(project_id=project.id, revision=revision_number, kind=workflow, idempotency_key=key, client_id=client_id)
                job = self.queue.submit(request, WorkPlan(workflow=workflow, parameters=plan_parameters, versions=versions, stages=stages),
                    request_hash=request_hash, scope=scope, estimate=estimate, connection=connection, admission_checked=True)
                if publishing_intent:
                    creation, instruction, binding = publishing_intent
                    if binding is not None:
                        verify_original(connection, binding, source)
                    save_intent(connection, job.id, creation, instruction)
                if intake_sequence is not None:
                    record_job(connection, intake_sequence, job.id)
                return job
        except BaseException:
            if published is not None:
                assets.discard_unregistered_import(prepared)
            raise
