"""Resolve the selected MP4 for a generated clip and reuse its saved exports."""
from app.domain.clip_review import ClipOutput, clip_picture_and_sound_hash
from app.domain.output_transform import OutputRates
from app.domain.records import JobRequest
from app.media.arcade_split import default_gameplay_rate
from app.storage.clip_review_service import ClipReviewService
from app.storage.repository import StoreError
from app.storage.retention_service import lifecycle, output_expired


class ClipOutputService:
    def __init__(self, jobs):
        self.jobs = jobs
        self.repo = jobs.repository

    def _matching_export(self, job, sequence, rates):
        offset = 0
        while True:
            page = self.repo.list_jobs(job.project_id, kind="export", sequence_id=sequence.id, limit=20, offset=offset)
            for render in page:
                if (render.client_id != job.client_id
                        or self.repo.output_rates(job.project_id, render.revision, sequence.id) != rates
                        or sequence not in self.repo.get_revision(job.project_id, render.revision).snapshot.sequences):
                    continue
                if (render.state == "completed" and rates != OutputRates()
                        and self.repo.exported_rates(self.repo.get_export(render.export_ids[0])) != rates):
                    continue
                return render
            if len(page) < 20:
                return None
            offset += len(page)

    def _expired(self, job, asset_id):
        with self.repo.engine.connect() as connection:
            if output_expired(connection, job.id, self.jobs.settings, self.jobs.queue.clock()):
                return True
            entry = lifecycle(self.repo, connection, asset_id)
            return entry is not None and entry["state"] in {"deleting", "expired"}

    def _output(self, job, output_id, revision, parameters):
        if job.kind != "clip_extraction" or output_id not in job.artifact_ids or not any(
                stage.name == "render" and output_id in stage.artifact_ids for stage in job.stages):
            raise StoreError("clip_missing", "Clip not found.", 404)
        sequence = next((s for s in revision.snapshot.sequences if s.captured_clip and
                         (s.captured_clip.job_id, s.captured_clip.output_asset_id) == (job.id, output_id)), None)
        try:
            recipe = self.repo.resolve_alias("playback_recipe", output_id)
            editable = (bool(job.transcription_ids) and job.state in {"completed", "partial"}
                        and self.repo.get_asset(recipe).availability == "available")
        except StoreError as error:
            if error.code != "asset_missing":
                raise
            editable = False
        defaults = OutputRates(gameplay_rate=default_gameplay_rate(parameters.get("arcade_loop")))
        original = ClipOutput(project_id=job.project_id, job_id=job.id, output_asset_id=output_id,
            gameplay_rate=defaults.gameplay_rate,
            current_revision=revision.revision, editable=editable, include_captions=parameters.get("include_captions", True),
            include_gameplay=bool(parameters.get("arcade_loop")), state="ready",
            media_job_id=job.id, media_revision=job.revision, media_asset_id=output_id)
        if sequence is None:
            if self._expired(job, output_id):
                return original.model_copy(update={"state": "unscheduled"}), None
            return original, None
        original.include_gameplay = bool(sequence.arcade_loop)
        rates = self.repo.output_rates(job.project_id, revision.revision, sequence.id)
        original.clip_rate, original.gameplay_rate = rates.clip_rate, rates.gameplay_rate
        original.include_captions = sequence.reviewed_cut.captions_enabled if sequence.reviewed_cut else bool(sequence.captions)
        if (rates == defaults and not self._expired(job, output_id)
                and sequence.captured_clip.original_sequence_hash == clip_picture_and_sound_hash(sequence)):
            return original, None
        render = self._matching_export(job, sequence, rates)
        if render and render.state == "completed":
            export = self.repo.get_export(render.export_ids[0])
            if self._expired(render, export.asset_id):
                # Keep the previous render ID in the next submission key.
                return original.model_copy(update={"state": "unscheduled"}), render
            duration_us = self.repo.get_asset(export.asset_id).metadata.duration_us
            return original.model_copy(update={"media_job_id": render.id, "media_revision": render.revision,
                "media_asset_id": export.asset_id, "export_id": export.id, "media_duration_us": duration_us}), render
        return original.model_copy(update={"state": render.state if render else "unscheduled"}), render

    def read(self, job, output_id, *, revision=None, parameters=None):
        revision = revision or self.repo.get_revision(job.project_id)
        if parameters is None:
            parameters = self.jobs.queue.plan_for(job.id).parameters
        output, render = self._output(job, output_id, revision, parameters)
        if self.jobs.settings.clip_output_retention_mode == "enforce":
            import sqlalchemy as sa
            from app.storage.tables import clip_output_windows as windows
            from app.storage.resource_service import time_us
            window_job = render.id if render and render.state == "completed" else output.media_job_id
            with self.repo.engine.connect() as connection:
                deadline = connection.scalar(sa.select(windows.c.expires_us).where(
                    windows.c.job_id == window_job, windows.c.mode == "enforce"))
            if deadline is not None:
                output.expires_us = deadline
                output.server_time_us = time_us(self.jobs.queue.clock())
        return output

    def change(self, job, output_id, options):
        review = ClipReviewService(self.repo).change_options(job, output_id, options, require_sequence=self._expired(job, output_id))
        revision = self.repo.get_revision(job.project_id, review.current_revision)
        parameters = self.jobs.queue.plan_for(job.id).parameters
        output, render = self._output(job, output_id, revision, parameters)
        if output.state in {"unscheduled", "failed", "partial", "cancelled"} and review.sequence:
            self.jobs.submit(JobRequest(project_id=job.project_id, revision=revision.revision,
                kind="export", sequence_id=review.sequence.id, client_id=job.client_id,
                idempotency_key=f"layout:{output_id}:{revision.revision}:{render.id if render else 'first'}"))
        return self.read(job, output_id, parameters=parameters)
