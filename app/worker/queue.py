"""SQLite transactions arbitrate a single local execution slot across processes."""
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
import json
import sqlite3

import sqlalchemy as sa

from app.core.settings import get_settings
from app.core.observability import committed_logs, current_trace_id, log_event
from app.domain.base import new_id, utc_now
from app.domain.hashing import digest
from app.domain.records import Attempt, Export, ErrorDetail, Job, JobEvent, JobRequest, Stage
from app.domain.retry import JobRetryRequest, RetryPolicy
from app.domain.submissions import ProviderCall
from app.domain.execution import ExecutionCall
from app.media.errors import JobCancelled, MediaError
from app.providers.retry import automatic, delay_us
from app.providers.groq_speech import SPEECH_LIMIT
from app.storage import tables as t
from app.storage.asset_service import AssetService
from app.storage.admission_service import AdmissionService, SPACE_ERRORS, STORAGE_WAIT, downloads
from app.storage.database import begin_writing
from app.storage.publishing_service import capture_batch
from app.storage.repository import StoreError
from app.storage.retention_service import assert_output_current
from app.storage.resource_service import ResourceService, current_execution, storage_transaction
from app.worker.contracts import Claim, StageOutput, WorkPlan, WORKFLOW_VERSION

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
SLOT = "local-processing"
CHECKPOINT_VERSION = "validated-stage-v1"
OUTPUT_WINDOW_SECONDS = 20 * 60
OUTPUT_WORKFLOWS = {"clip_extraction", "preview", "export"}
SELECTION_PARTS = "_selection_parts"
USAGE_LIMIT = "provider_usage_limit"
LIMITS = {USAGE_LIMIT: "ChatGPT", SPEECH_LIMIT: "Groq"}  # A job waits for these by itself.
WORKER_STOPPED = "worker_stopped"
# When a used-up limit names no time, ask again this often.
LIMIT_CHECK_US = 30 * 60 * 1_000_000
# A download without enough free space looks again this often, for at most a day.
SPACE_CHECK_US = 10 * 1_000_000
SPACE_WAIT_US = 24 * 3600 * 1_000_000
# Only the owner can end these, so the job's clock stands still until Retry.
OWNER_PAUSES = {*LIMITS, "provider_authentication", *SPACE_ERRORS}


def stage_results(values):
    return {name: StageOutput.model_validate(value) for name, value in values.items() if name != SELECTION_PARTS}


def time_us(value):
    delta = value - EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def counted_attempts(stage):
    """Attempts that say something about the step. Waiting for a limit or for space, or restarting the worker, does not."""
    return sum(attempt.error is None or attempt.error.code not in {*LIMITS, WORKER_STOPPED, STORAGE_WAIT} for attempt in stage.attempts)


def limit_waited_us(stage):
    """How long this step has waited by itself for a limit since the owner last pressed Retry."""
    total, following = 0, None
    for attempt in reversed(stage.attempts):
        if attempt.retry_reason == "manual":
            break
        if following and attempt.error and attempt.error.code in LIMITS and attempt.finished_at:
            total += max(0, time_us(following.started_at) - time_us(attempt.finished_at))
        following = attempt
    return total


def paused_us(detail, attempt, now):
    """How long a failed step has been standing still for a reason only the owner can end."""
    return max(0, time_us(now) - time_us(attempt.finished_at)) if detail.code in OWNER_PAUSES and attempt.finished_at else 0


def retry_error(job, stage):
    if job.state == "partial" and job.kind == "clip_extraction" and stage.name == "render":
        return max((detail for detail in job.errors if detail.retryable),
                   key=lambda detail: detail.retry_after_us or 0, default=None)
    if job.state == "failed":
        detail = job.errors[0] if job.errors else stage.attempts[-1].error if stage.attempts else None
        return detail if detail and detail.retryable else None
    return None


class LeaseLost(MediaError):
    def __init__(self):
        super().__init__("worker_lease_lost", "This processing attempt no longer owns the stage.", stage="worker", retryable=True)


class JobQueue:
    def __init__(self, repository, *, settings=None, clock=utc_now):
        self.repository, self.engine = repository, repository.engine
        self.settings, self.clock = settings or get_settings(), clock
        self.admission = AdmissionService(repository, self.settings)
        self.resources = ResourceService(repository, self.settings, lambda: self.clock())
        self._space_checked = {}

    @contextmanager
    def transaction(self):
        # Acquire SQLite's writer reservation before reading mutable job state.
        # This works between independently started API/worker processes, too.
        with committed_logs(), self.engine.connect() as connection:
            begin_writing(connection)
            try:
                with storage_transaction(connection):
                    yield connection
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def _job(self, connection, job_id):
        row = connection.execute(sa.select(t.jobs.c.record).where(t.jobs.c.id == job_id)).scalar_one_or_none()
        if row is None:
            raise StoreError("job_missing", "Job not found.", 404)
        return Job.model_validate(row)

    def _save(self, connection, job):
        if job.state != "running":
            job.waiting_for = None
        job = Job.model_validate(job.model_dump(mode="json"))
        connection.execute(t.jobs.update().where(t.jobs.c.id == job.id).values(record=job.model_dump(mode="json")))
        # Use the transition timestamp, even if a different worker finishes the
        # job. A retry of a usable partial cannot renew its existing window.
        published = job.state in {"completed", "partial"} and bool(job.artifact_ids)
        if job.kind in OUTPUT_WORKFLOWS and job.state in {"completed", "partial", "failed"}:
            windows = t.clip_output_windows
            completed = time_us(job.updated_at)
            if (job.state == "failed" and self.settings.stopped_job_keep_hours
                    and {error.code for error in job.errors} & OWNER_PAUSES):
                # Only the owner can end this. Keep the download, so that Retry is still possible afterwards.
                connection.execute(windows.update().where(
                    windows.c.job_id == job.id, windows.c.completed_us.is_(None), windows.c.policy_version == 2
                ).values(window_seconds=self.settings.stopped_job_keep_hours * 3600))
            connection.execute(windows.update().where(
                windows.c.job_id == job.id, windows.c.completed_us.is_(None),
                sa.or_(published, windows.c.policy_version == 2)
            ).values(completed_us=completed, expires_us=completed + windows.c.window_seconds * 1_000_000))
            if published and connection.scalar(sa.select(windows.c.mode).where(windows.c.job_id == job.id)):
                self._link_outputs(connection, job)
        if (job.kind == "clip_extraction" and job.state in {"completed", "partial"}
                and self.repository.database.publishing_ready):
            capture_batch(connection, job)
        return job

    @staticmethod
    def _link_outputs(connection, job, *, published=None):
        # Keep previous partial results bound even if a retry replaces them.
        links = set() if published else {(aid, "") for aid in job.artifact_ids}
        export_ids = [published.id] if published else job.export_ids
        if export_ids:
            records = connection.scalars(sa.select(t.exports.c.record).where(t.exports.c.id.in_(export_ids)))
            for record in records:
                export = Export.model_validate(record)
                links.add((export.asset_id, export.id))
                if export.caption_sidecars:
                    for aid in export.caption_sidecars.model_dump().values():
                        links.add((aid, export.id))
        connection.execute(t.clip_output_links.insert().prefix_with("OR IGNORE"), [
            dict(job_id=job.id, asset_id=aid, export_id=eid) for aid, eid in sorted(links)])

    def _event(self, connection, job_id, kind, message, *, stage=None, attempt_id=None, error=None):
        record = {"schema_version": 1, "job_id": job_id, "stage": stage, "attempt_id": attempt_id,
                  "kind": kind, "created_at": self.clock().isoformat(), "message": message,
                  "error": error.model_dump(mode="json") if error else None}
        connection.execute(t.job_events.insert().values(job_id=job_id, record=record))
        job = self._job(connection, job_id)
        current = next((s for s in job.stages if s.name == stage), None)
        attempt = next((a for a in current.attempts if a.id == attempt_id), None) if current else None
        now = self.clock()
        queued = connection.execute(sa.select(t.job_queue.c.enqueued_us).where(t.job_queue.c.job_id == job_id)).scalar_one_or_none()
        log_event("job_" + kind, job_id=job.id, project_id=job.project_id, revision=job.revision,
            stage=stage, attempt_id=attempt_id, worker_id=attempt.worker_id if attempt else None,
            trace_id=error.trace_id if error else (attempt.trace_id or attempt.id) if attempt else None,
            request_trace_id=current_trace_id(),
            outcome=job.state, code=error.code if error else None,
            queue_age_us=max(0, time_us(now) - queued) if queued is not None and kind == "claimed" else None,
            stage_duration_us=max(0, time_us(attempt.finished_at) - time_us(attempt.started_at)) if attempt and attempt.finished_at else None,
            retry_count=attempt.number - 1 if attempt else None,
            retry_delay_us=max(0, time_us(current.retry_at) - time_us(now)) if current and current.retry_at else None,
            input_hash=current.input_hash if current else job.input_hash,
            checkpoint_hash=current.checkpoint_hash if current else None, resource=job.waiting_for)

    def find_submission(self, client_id, scope, key, *, request_hash=None, connection=None):
        with (self.engine.connect() if connection is None else nullcontext(connection)) as connection:
            row = connection.execute(sa.select(t.submissions).where(t.submissions.c.client_id == client_id,
                t.submissions.c.scope == scope, t.submissions.c.key == key)).mappings().one_or_none()
            if row is None:
                return None
            if request_hash is not None and row["request_hash"] != request_hash:
                raise StoreError("idempotency_conflict", "This submission key already identifies different inputs. Recover that job or use a new key for a new request.", 409)
            return self._job(connection, row["job_id"])

    def submit(self, request, plan, *, request_hash=None, scope=None, estimate=None, connection=None, admission_checked=False):
        request = JobRequest.model_validate(request.model_dump(mode="json"))
        plan = WorkPlan.model_validate(plan.model_dump(mode="json"))
        if plan.workflow != request.kind or len(set(plan.stages)) != len(plan.stages):
            raise ValueError("A job requires matching workflow and distinct stages")
        # Enforce JSON's finite-number contract even for private provider payloads.
        json.dumps(plan.model_dump(mode="json"), allow_nan=False)
        scope = scope or request.project_id
        request_hash = request_hash or digest({"request": request.model_dump(mode="json"), "plan": plan.model_dump(mode="json")})
        if not request.idempotency_key.strip() or any(ord(c) < 32 or ord(c) == 127 for c in request.idempotency_key):
            raise StoreError("invalid_submission_key", "Use a nonempty submission key without control characters.")
        with (self.transaction() if connection is None else nullcontext(connection)) as connection:
            recovered = self.find_submission(request.client_id, scope, request.idempotency_key,
                request_hash=request_hash, connection=connection)
            if recovered:
                return recovered
            revision = self.repository._revision(connection, request.project_id, request.revision)
            inputs = self.repository.hashes(request.project_id, request.revision, connection=connection)
            input_hash = digest({"request": request.model_dump(mode="json"), "plan": plan.model_dump(mode="json"),
                "revision": revision.content_hash, "dependencies": inputs, "worker": WORKFLOW_VERSION})
            # The legacy jobs uniqueness column stays compatible with old DBs;
            # new client scopes use an internal digest, never a user path/key.
            storage_key = digest({"client": request.client_id, "key": request.idempotency_key})
            prior = connection.execute(sa.select(t.jobs.c.record).where(t.jobs.c.project_id == request.project_id,
                t.jobs.c.idempotency_key == storage_key)).scalar_one_or_none()
            if prior:
                job = Job.model_validate(prior)
                if job.input_hash != input_hash:
                    raise StoreError("idempotency_conflict", "This submission key already identifies different inputs.", 409)
                return job
            now = self.clock()
            estimate = estimate or self.admission.estimate(plan.workflow, download=downloads(plan))
            mode = self.settings.clip_output_retention_mode
            capture_window = (mode != "off" and request.kind in OUTPUT_WORKFLOWS
                              and self.repository._project(connection, request.project_id).kind == "clips")
            if capture_window:
                estimate = self.admission.for_clip_output(estimate, download=downloads(plan))
            if not admission_checked:
                self.admission.check(connection, estimate, now)
            stages, previous = [], input_hash
            for name in plan.stages:
                previous = digest({"stage": name, "workflow": WORKFLOW_VERSION, "inputs": previous})
                stages.append(Stage(name=name, input_hash=previous))
            job = Job(**request.model_dump(), id=new_id(), input_hash=input_hash, stages=stages,
                      created_at=now, updated_at=now, retry_policy=RetryPolicy.configured(self.settings))
            connection.execute(t.jobs.insert().values(id=job.id, project_id=job.project_id, revision=job.revision,
                idempotency_key=storage_key, record=job.model_dump(mode="json")))
            if capture_window:
                expire_source = (self.settings.expire_youtube_sources and request.kind == "clip_extraction"
                                 and bool(plan.parameters.get("url")))
                connection.execute(t.clip_output_windows.insert().values(
                    job_id=job.id, policy_version=2 if expire_source else 1, mode=mode, window_seconds=OUTPUT_WINDOW_SECONDS))
            connection.execute(t.job_queue.insert().values(job_id=job.id, workflow=plan.workflow,
                payload=plan.model_dump(mode="json"), results={}, state="queued", enqueued_us=time_us(now)))
            self._event(connection, job.id, "queued", "Processing queued.")
            connection.execute(t.submissions.insert().values(client_id=request.client_id, scope=scope, key=request.idempotency_key,
                request_hash=request_hash, job_id=job.id))
            self.admission.reserve(connection, job, estimate, time_us(now))
            log_event("admission_reserved", job_id=job.id, estimated_cost_microunits=estimate.provider_cost_microunits,
                      currency=estimate.currency)
            return job

    def _clear_lease(self, connection, job_id, state):
        connection.execute(t.job_queue.update().where(t.job_queue.c.job_id == job_id).values(
            state=state, worker_id=None, attempt_id=None, lease_expires_us=None))
        connection.execute(t.worker_slots.delete().where(t.worker_slots.c.job_id == job_id))
        if state in {"completed", "partial", "failed", "cancelled"}:
            self._unknown_calls(connection, job_id)
            self.admission.release(connection, job_id, self.clock())
            self.resources.finish_job(connection, job_id, state)

    def usage(self, job_id):
        with self.engine.connect() as connection:
            self._job(connection, job_id)
            return self.admission.usage(connection, job_id)

    def get_job(self, job_id):
        job = self.repository.get_job(job_id)
        if job.state == "queued" and any(stage.state == "waiting_retry" for stage in job.stages):
            with self.transaction() as connection:
                self._reconcile(connection, self.clock())
                return self._job(connection, job_id)
        if job.state == "running" and job.cancel_requested_at is not None:
            with self.engine.connect() as connection:
                expires = connection.execute(sa.select(t.job_queue.c.lease_expires_us).where(
                    t.job_queue.c.job_id == job_id, t.job_queue.c.state == "running")).scalar_one_or_none()
            if expires is not None and expires <= time_us(self.clock()):
                # Polling can confirm a durable stop after a worker disappears;
                # it never claims another attempt or resets an execution budget.
                return self.cancel(job_id)
        return job

    def _cancelled(self, connection, job, *, message="Processing cancelled; completed earlier work retained."):
        now = self.clock()
        active = next((stage for stage in job.stages if stage.state == "running"), None)
        attempt_id = active.attempts[-1].id if active and active.attempts else None
        for stage in job.stages:
            if stage.state in {"pending", "running", "waiting_retry"}:
                stage.state = "cancelled"
                stage.retry_at = None
                for attempt in stage.attempts:
                    if attempt.state == "running":
                        attempt.state, attempt.finished_at, attempt.error = "cancelled", now, None
        job.state, job.updated_at, job.waiting_for = "cancelled", now, None
        job.errors, job.artifact_ids, job.outcome = [], [], None
        saved = self._save(connection, job)
        self._clear_lease(connection, job.id, "cancelled")
        self._event(connection, job.id, "cancelled", message, stage=active.name if active else None, attempt_id=attempt_id)
        return saved

    def cancel(self, job_id):
        with self.transaction() as connection:
            job = self._job(connection, job_id)
            if job.state in {"completed", "partial", "failed", "cancelled"}:
                return job
            row = connection.execute(sa.select(t.job_queue).where(t.job_queue.c.job_id == job.id)).mappings().one_or_none()
            if row is None and job.state == "running":
                raise StoreError("job_not_managed", "This stored job has no managed worker attempt to cancel.", 409)
            now = self.clock()
            if job.cancel_requested_at is not None:
                if row["lease_expires_us"] <= time_us(now):
                    return self._cancelled(connection, job, message="Processing cancelled after the interrupted worker lease expired; completed earlier work retained.")
                return job
            job.cancel_requested_at, job.updated_at, job.waiting_for = now, now, None
            active = next((stage for stage in job.stages if stage.state == "running"), None)
            self._event(connection, job.id, "cancel_requested",
                "Cancellation requested. Local processing will stop; an in-flight provider outcome or price may remain unknown.",
                stage=active.name if active else None, attempt_id=active.attempts[-1].id if active and active.attempts else None)
            self._unknown_calls(connection, job.id)
            if job.state == "queued" or row["lease_expires_us"] <= time_us(now):
                return self._cancelled(connection, job)
            # Retain the running stage, admission and resource leases until the
            # worker has joined transports/scene threads and reaped subprocesses.
            return self._save(connection, job)

    def finish_cancelled(self, claim):
        with self.transaction() as connection:
            job, _, _ = self._active(connection, claim, allow_cancel=True)
            if job.cancel_requested_at is None:
                raise StoreError("cancellation_missing", "The job has no accepted cancellation request.", 409)
            return self._cancelled(connection, job)

    def _unknown_calls(self, connection, job_id, attempt_id=None):
        query = sa.select(t.provider_calls).where(t.provider_calls.c.job_id == job_id)
        if attempt_id:
            query = query.where(t.provider_calls.c.attempt_id == attempt_id)
        for row in connection.execute(query).mappings().all():
            call = ProviderCall.model_validate(row["record"])
            if call.outcome == "pending":
                call.outcome, call.error_code = "unknown", "provider_outcome_unknown"
                connection.execute(t.provider_calls.update().where(t.provider_calls.c.id == call.id).values(record=call.model_dump(mode="json")))
                original = next((a for s in self._job(connection, job_id).stages for a in s.attempts if a.id == call.attempt_id), None)
                log_event("provider_outcome_reconciled", job_id=job_id, attempt_id=call.attempt_id,
                    trace_id=(original.trace_id or original.id) if original else call.attempt_id, call_id=call.id, provider=call.provider,
                    model=call.model, outcome="unknown", code=call.error_code, price_state="unknown")
        # Reconciliation happens before a replacement is claimed, while the
        # global stage slot excludes other stages of this job. Its execution
        # journal must describe the same uncertain requests as job usage.
        for value in connection.execute(sa.select(t.execution_calls.c.record).where(t.execution_calls.c.execution_id == job_id)).scalars().all():
            call = ExecutionCall.model_validate(value)
            if call.outcome == "pending":
                call.outcome, call.error_code = "unknown", "provider_outcome_unknown"
                connection.execute(t.execution_calls.update().where(t.execution_calls.c.id == call.id).values(record=call.model_dump(mode="json")))
                log_event("execution_provider_outcome_reconciled", job_id=job_id, execution_id=call.execution_id,
                    call_id=call.id, provider=call.provider, model=call.model, outcome="unknown",
                    code=call.error_code, price_state="unknown")

    def provider_started(self, claim, provider, model, requested_input_units=0, input_unit="requests"):
        with self.transaction() as connection:
            self._active(connection, claim)
            call = ProviderCall(id=new_id(), job_id=claim.job.id, attempt_id=claim.attempt_id, stage=claim.stage,
                provider=provider, model=model, requested_input_units=requested_input_units, input_unit=input_unit, started_at=self.clock())
            connection.execute(t.provider_calls.insert().values(id=call.id, job_id=call.job_id,
                attempt_id=call.attempt_id, record=call.model_dump(mode="json")))
            log_event("provider_started", job_id=call.job_id, attempt_id=call.attempt_id, stage=call.stage,
                call_id=call.id, provider=call.provider, model=call.model, estimated_input_units=call.requested_input_units,
                estimated_input_unit=call.input_unit, outcome="pending", price_state="unknown")
            return call

    def provider_finished(self, claim, call_id, outcome, usage=None, error_code=None, *, selection_part=None):
        # Late usage is an observation about a remote request, not publication
        # permission. Retain it even when its execution lease has expired.
        with self.transaction() as connection:
            row = connection.execute(sa.select(t.provider_calls.c.record).where(t.provider_calls.c.id == call_id,
                t.provider_calls.c.job_id == claim.job.id, t.provider_calls.c.attempt_id == claim.attempt_id)).scalar_one_or_none()
            if row is None:
                raise StoreError("provider_call_missing", "The provider request has no durable start record.")
            call = ProviderCall.model_validate(row)
            if usage is not None:
                usage = usage.model_copy(update={"call_id": call.id})
            if call.outcome not in {"pending", "unknown"}:
                if (call.outcome, call.usage, call.error_code) != (outcome, usage, error_code):
                    raise StoreError("provider_usage_conflict", "An immutable provider observation already exists.", 409)
                return call
            if outcome not in {"completed", "failed", "unknown"}:
                raise ValueError("A provider observation needs a terminal or unknown outcome")
            if usage is not None and (usage.provider, usage.model) != (call.provider, call.model):
                raise ValueError("Reported usage must identify the started provider request")
            if selection_part is not None and outcome == "completed":
                # Commit the private response with its receipt. A replacement
                # worker can validate it even if the first worker never did.
                try:
                    _, _, active = self._active(connection, claim)
                    self.resources.check_job(connection, claim.job.id, storage=False)
                except (LeaseLost, JobCancelled):
                    pass
                except StoreError as error:
                    if error.code != "job_time_limit":
                        raise
                else:
                    self._save_selection_part(connection, claim, active, *selection_part)
            call.outcome, call.usage, call.error_code, call.finished_at = outcome, usage, error_code, self.clock()
            call = ProviderCall.model_validate(call.model_dump(mode="json"))
            connection.execute(t.provider_calls.update().where(t.provider_calls.c.id == call.id).values(record=call.model_dump(mode="json")))
            if usage is not None:
                job = self._job(connection, claim.job.id)
                attempt = next(a for s in job.stages for a in s.attempts if a.id == claim.attempt_id)
                attempt.usage = [entry for entry in attempt.usage if entry.call_id != call.id]
                attempt.usage.append(usage)
                self._save(connection, job)
            log_event("provider_observed", job_id=call.job_id, attempt_id=call.attempt_id, stage=call.stage,
                call_id=call.id, provider=call.provider, model=call.model, outcome=call.outcome, code=call.error_code,
                duration_us=max(0, time_us(call.finished_at) - time_us(call.started_at)),
                reported_input_units=usage.input_units if usage else None, reported_output_units=usage.output_units if usage else None,
                reported_unit=usage.unit if usage else None, reported_cost_microunits=usage.cost_microunits if usage else None,
                currency=usage.currency if usage else None, price_state="reported" if usage and usage.cost_microunits is not None else "unknown")
            return call

    def _reconcile(self, connection, now):
        rows = connection.execute(sa.select(t.job_queue).where(t.job_queue.c.state == "running",
            t.job_queue.c.lease_expires_us <= time_us(now))).mappings().all()
        for row in rows:
            job = self._job(connection, row["job_id"])
            if job.cancel_requested_at is not None:
                self._cancelled(connection, job, message="Processing cancelled after the interrupted worker lease expired; completed earlier work retained.")
                continue
            stage = next((s for s in job.stages if s.state == "running" and
                s.attempts and s.attempts[-1].id == row["attempt_id"]), None)
            if stage is None:
                raise StoreError("invalid_job_state", "Stored processing state is inconsistent. Restore a verified backup.", 503)
            attempt = stage.attempts[-1]
            self._unknown_calls(connection, job.id, attempt.id)
            interrupted = MediaError("worker_interrupted", "The worker stopped before this stage was saved. Its completed earlier stages are preserved; an unfinished provider request may have an unknown remote outcome.",
                                     stage=stage.name, retryable=True)
            attempt.state, attempt.finished_at, attempt.error = "stale", now, ErrorDetail(**interrupted.public())
            crashed_out = sum(a.state == "stale" and a.error.code != WORKER_STOPPED for a in stage.attempts) >= self.settings.worker_recovery_limit
            policy = job.retry_policy or RetryPolicy.configured(self.settings)
            exhausted = crashed_out or counted_attempts(stage) >= policy.max_attempts
            stage.state, stage.progress = ("failed" if exhausted else "pending"), 0
            terminal = "partial" if job.kind == "clip_extraction" and job.artifact_ids else "failed"
            job.state, job.updated_at = (terminal if exhausted else "queued"), now
            if exhausted:
                detail = MediaError("worker_recovery_limit" if crashed_out else "provider_retry_limit",
                    "This stage reached its recovery or retry attempt limit. Review diagnostics before a new submission.", stage=stage.name, retryable=crashed_out)
                job.errors = [ErrorDetail(**detail.public())]
            self._save(connection, job)
            self._clear_lease(connection, job.id, job.state)
            self._event(connection, job.id, "failed" if exhausted else "recovered",
                        "Interrupted stage reached its recovery limit." if exhausted else "Interrupted stage requeued; completed stages retained.",
                        stage=stage.name, attempt_id=attempt.id, error=job.errors[0] if exhausted else attempt.error)
        connection.execute(t.worker_slots.delete().where(t.worker_slots.c.lease_expires_us <= time_us(now)))
        connection.execute(t.worker_heartbeats.delete().where(t.worker_heartbeats.c.lease_expires_us <= time_us(now)))
        # Retry delays keep the original execution clock even without a worker.
        for value in connection.execute(sa.select(t.jobs.c.record).join(t.job_queue, t.jobs.c.id == t.job_queue.c.job_id)
                .where(t.job_queue.c.state == "queued")).scalars().all():
            job = Job.model_validate(value)
            if not any(stage.state == "waiting_retry" for stage in job.stages):
                continue
            try:
                self.resources.check_job(connection, job.id, storage=False)
            except StoreError as error:
                self._budget_failed(connection, job, error, now)
        return len(rows)

    def reconcile(self):
        with self.transaction() as connection:
            return self._reconcile(connection, self.clock())

    def claim(self, worker_id):
        with self.transaction() as connection:
            now = self.clock()  # After any wait for the database, so that the claim lasts its full time.
            self._reconcile(connection, now)
            if connection.execute(sa.select(t.worker_slots.c.name).where(t.worker_slots.c.name == SLOT)).first():
                return None
            rows = connection.execute(sa.select(t.job_queue).where(t.job_queue.c.state == "queued")
                .order_by(t.job_queue.c.enqueued_us, t.job_queue.c.job_id)).mappings().all()
            for row in rows:
                job = self._job(connection, row["job_id"])
                plan = WorkPlan.model_validate(row["payload"])
                if not self._has_space(connection, job, plan, now):
                    continue
                self.resources.ensure_job(connection, job, now, plan=plan)
                try:
                    self.resources.check_job(connection, job.id)
                except StoreError as error:
                    self._budget_failed(connection, job, error, now)
                    continue
                stage = next((s for s in job.stages if s.state in {"pending", "waiting_retry"}), None)
                if stage is not None and stage.retry_at is not None and stage.retry_at > now:
                    continue
                break
            else:
                return None
            stage = next((s for s in job.stages if s.state in {"pending", "waiting_retry"}), None)
            if stage is None:
                raise StoreError("invalid_job_state", "Queued job has no pending stage.", 503)
            expires = now + timedelta(seconds=self.settings.worker_lease_seconds)
            attempt = Attempt(id=new_id(), trace_id=new_id(), number=len(stage.attempts) + 1, state="running", worker_id=worker_id,
                started_at=now, heartbeat_at=now, lease_expires_at=expires)
            stage.attempts.append(attempt)
            stage.state, stage.progress, stage.retry_at = "running", 0, None
            job.retry_policy = job.retry_policy or RetryPolicy.configured(self.settings)
            job.state, job.updated_at = "running", now
            self._save(connection, job)
            connection.execute(t.job_queue.update().where(t.job_queue.c.job_id == job.id).values(
                state="running", worker_id=worker_id, attempt_id=attempt.id, lease_expires_us=time_us(expires)))
            connection.execute(t.worker_slots.insert().values(name=SLOT, worker_id=worker_id, job_id=job.id,
                attempt_id=attempt.id, lease_expires_us=time_us(expires)))
            self._event(connection, job.id, "claimed", "Processing stage started.", stage=stage.name, attempt_id=attempt.id)
            return Claim(job=job, plan=plan, stage=stage.name,
                attempt_id=attempt.id, worker_id=worker_id,
                results=stage_results(row["results"]))

    def _has_space(self, connection, job, plan, now):
        """Whether a download may start. It waits in line otherwise, and its own time does not run."""
        step = next((s for s in job.stages if s.state in {"pending", "waiting_retry"}), None)
        if not (self.settings.reserve_by_work and downloads(plan) and step and step.name == "import"):
            return True
        last = step.attempts[-1] if step.attempts else None
        known = bool(last and last.error and last.error.code == STORAGE_WAIT)
        if (checked := self._space_checked.get(job.id)) and 0 <= time_us(now) - checked < SPACE_CHECK_US:
            return False
        if self.admission.starts(connection, job.id, now, known=known):
            self._space_checked.pop(job.id, None)
            if known:
                self.resources.extend_deadline(connection, job.id, max(0, time_us(now) - time_us(last.finished_at)))
            return True
        self._space_checked[job.id] = time_us(now)
        since = self.waiting_for_space(job.id, connection=connection)
        if since is None:
            self._event(connection, job.id, "waiting", "Waiting for free space.", stage="import")
        elif time_us(now) - time_us(since) >= SPACE_WAIT_US:
            self._space_checked.pop(job.id, None)
            self._no_space(connection, job, step, now)
        return False

    def waiting_for_space(self, job_id, *, connection=None):
        """Since when a job in line has been waiting for free space, or None."""
        with (self.engine.connect() if connection is None else nullcontext(connection)) as connection:
            last = connection.execute(sa.select(t.job_events.c.record).where(t.job_events.c.job_id == job_id)
                                      .order_by(t.job_events.c.id.desc()).limit(1)).scalar_one_or_none()
        # A running step waits for its turn with the same kind of event, but such a job is not in line.
        return datetime.fromisoformat(last["created_at"]) if last and last["kind"] == "waiting" else None

    def _no_space(self, connection, job, step, now):
        detail = ErrorDetail(**MediaError("job_storage_limit", "There was not enough free space for this video for a whole day. "
            "Delete videos or projects you no longer need, then press Retry.", stage="import", retryable=True).public())
        if not step.attempts:  # Retry needs an attempt that it can repeat.
            self.resources.ensure_job(connection, job, now)
            step.attempts.append(Attempt(id=new_id(), trace_id=new_id(), number=1, state="failed", worker_id=new_id(),
                started_at=now, heartbeat_at=now, lease_expires_at=now))
        attempt = step.attempts[-1]
        if attempt.finished_at:
            self.resources.extend_deadline(connection, job.id, max(0, time_us(now) - time_us(attempt.finished_at)))
        attempt.state, attempt.finished_at, attempt.error = "failed", now, detail
        step.state, job.state, job.errors, job.updated_at = "failed", "failed", [detail], now
        self._save(connection, job)
        self._clear_lease(connection, job.id, "failed")
        self._event(connection, job.id, "failed", "Not enough free space.", stage=step.name, attempt_id=attempt.id, error=detail)

    def reserve_download(self, claim, size_bytes):
        """Reserve what this video really needs, or say that the job has to wait for it."""
        with self.transaction() as connection:
            self._active(connection, claim, results=False)
            error = self.admission.reserve_download(connection, claim.job.id, size_bytes, self.clock())
        if error is not None:  # After the size was saved, so that YouTube is not asked again.
            raise error

    def jobs_ahead(self, job_id):
        with self.engine.connect() as connection:
            own = connection.execute(sa.select(t.job_queue.c.enqueued_us).where(t.job_queue.c.job_id == job_id)).scalar_one_or_none()
            return 0 if own is None else connection.execute(sa.select(sa.func.count()).select_from(t.job_queue).where(
                t.job_queue.c.state.in_(["queued", "running"]), t.job_queue.c.job_id != job_id,
                sa.or_(t.job_queue.c.enqueued_us < own, t.job_queue.c.state == "running",
                       sa.and_(t.job_queue.c.enqueued_us == own, t.job_queue.c.job_id < job_id)))).scalar_one()

    def _active(self, connection, claim, *, allow_cancel=False, results=True):
        """Set results=False for the frequent checks: a long video's saved results are megabytes to read."""
        now = time_us(self.clock())
        row = connection.execute(sa.select(t.job_queue if results else t.job_queue.c.job_id).where(t.job_queue.c.job_id == claim.job.id,
            t.job_queue.c.state == "running", t.job_queue.c.worker_id == claim.worker_id,
            t.job_queue.c.attempt_id == claim.attempt_id, t.job_queue.c.lease_expires_us > now)).mappings().one_or_none()
        slot = connection.execute(sa.select(t.worker_slots.c.name).where(t.worker_slots.c.name == SLOT,
            t.worker_slots.c.worker_id == claim.worker_id, t.worker_slots.c.attempt_id == claim.attempt_id,
            t.worker_slots.c.lease_expires_us > now)).first()
        if row is None or slot is None:
            raise LeaseLost()
        job = self._job(connection, claim.job.id)
        stage = next((s for s in job.stages if s.name == claim.stage), None)
        if job.state != "running" or stage is None or stage.state != "running" or stage.attempts[-1].id != claim.attempt_id:
            raise LeaseLost()
        if job.cancel_requested_at is not None and not allow_cancel:
            raise JobCancelled()
        return job, stage, row

    def assert_active(self, claim, *, connection=None):
        with (self.engine.connect() if connection is None else nullcontext(connection)) as connection:
            self._active(connection, claim, results=False)

    def waiting(self, claim, resource):
        with self.transaction() as connection:
            job, _, _ = self._active(connection, claim, results=False)
            if job.waiting_for != resource:
                job.waiting_for, job.updated_at = resource, self.clock()
                self._save(connection, job)
                self._event(connection, job.id, "waiting" if resource else "resumed",
                    f"Waiting for {resource} capacity." if resource else "Execution capacity available; processing resumed.",
                    stage=claim.stage, attempt_id=claim.attempt_id)

    def report_progress(self, claim, fraction):
        with self.transaction() as connection:
            job, stage, _ = self._active(connection, claim, results=False)
            if stage.progress < fraction < 1:
                stage.progress, job.updated_at = fraction, self.clock()
                self._save(connection, job)

    def _check_execution(self, connection, claim):
        self.resources.check_job(connection, claim.job.id)
        context = current_execution()
        if context is not None:
            context.check(force=True, persist=False, check_owner=False)
            # Save owned paths/bytes before another process can claim the next
            # attempt. The existing writer avoids a nested SQLite transaction.
            self.resources.save_statistics(context)

    def heartbeat(self, claim):
        with self.transaction() as connection:
            job, stage, _ = self._active(connection, claim, allow_cancel=True, results=False)
            now = self.clock()
            expires = now + timedelta(seconds=self.settings.worker_lease_seconds)
            stage.attempts[-1].heartbeat_at, stage.attempts[-1].lease_expires_at = now, expires
            job.updated_at = now
            self._save(connection, job)
            connection.execute(t.job_queue.update().where(t.job_queue.c.job_id == job.id).values(lease_expires_us=time_us(expires)))
            connection.execute(t.worker_slots.update().where(t.worker_slots.c.name == SLOT).values(lease_expires_us=time_us(expires)))
            self._touch_worker(connection, claim.worker_id, now)

    def _touch_worker(self, connection, worker_id, now):
        values = {"heartbeat_us": time_us(now), "lease_expires_us": time_us(now + timedelta(seconds=self.settings.worker_lease_seconds))}
        prior = connection.execute(sa.select(t.worker_heartbeats.c.worker_id).where(t.worker_heartbeats.c.worker_id == worker_id)).first()
        if prior:
            connection.execute(t.worker_heartbeats.update().where(t.worker_heartbeats.c.worker_id == worker_id).values(**values))
        else:
            connection.execute(t.worker_heartbeats.insert().values(worker_id=worker_id, **values))

    def touch_worker(self, worker_id):
        with self.transaction() as connection:
            self._touch_worker(connection, worker_id, self.clock())

    def forget_worker(self, worker_id):
        with self.transaction() as connection:
            connection.execute(t.worker_heartbeats.delete().where(t.worker_heartbeats.c.worker_id == worker_id))

    def status(self):
        now = time_us(self.clock())
        with self.engine.connect() as connection:
            count = connection.execute(sa.select(sa.func.count()).select_from(t.worker_heartbeats).where(
                t.worker_heartbeats.c.lease_expires_us > now)).scalar_one()
            active = connection.execute(sa.select(t.worker_slots.c.job_id).where(t.worker_slots.c.lease_expires_us > now)).scalar_one_or_none()
            queued = connection.execute(sa.select(sa.func.count()).select_from(t.job_queue).where(t.job_queue.c.state == "queued")).scalar_one()
        return {"running": count > 0, "worker_count": count, "max_active_stages": 1, "active_job_id": active, "queued_jobs": queued}

    def results(self, job_id):
        self.repository.get_job(job_id)
        with self.engine.connect() as connection:
            return self.results_from(connection, job_id)

    def plan_for(self, job_id):
        self.repository.get_job(job_id)
        with self.engine.connect() as connection:
            row = connection.execute(sa.select(t.job_queue.c.payload).where(t.job_queue.c.job_id == job_id)).scalar_one_or_none()
        return WorkPlan.model_validate(row) if row else None

    def events(self, job_id, *, after=0, limit=100):
        self.repository.get_job(job_id)
        with self.engine.connect() as connection:
            rows = connection.execute(sa.select(t.job_events).where(t.job_events.c.job_id == job_id,
                t.job_events.c.id > after).order_by(t.job_events.c.id).limit(limit)).mappings().all()
        return [JobEvent(id=row["id"], **row["record"]) for row in rows]

    def validate_results(self, claim):
        revision = self.repository.get_revision(claim.job.project_id, claim.job.revision)
        with self.engine.connect() as connection:
            assert_output_current(connection, claim.job.id, self.settings, self.clock())
            historical = self.repository.expired_identities(connection, revision.snapshot)
        assets = AssetService(self.repository, reuse_checkpoint_hashes=True)
        for asset_id in revision.snapshot.asset_ids:
            if asset_id not in historical:
                assets.resolve(asset_id)
        self._validate_checkpoints(claim.job, claim.results, assets=assets)

    def _checkpoint_hash(self, stage, result, *, connection=None, assets=None):
        from app.storage.cache_service import CacheService
        records, dependencies = {}, {}
        if assets is None:
            assets = AssetService(self.repository, reuse_checkpoint_hashes=True)
        cache = CacheService(self.repository, assets=assets)
        artifacts = {aid: digest(assets.resolve(aid, connection=connection)[0]) for aid in result.artifact_ids}
        for kind, field in (("export", "export_ids"), ("speech", "transcription_ids"), ("narration", "narration_ids")):
            for record_id in getattr(result, field):
                record = cache._load(kind, record_id, connection)
                records[f"{kind}:{record_id}"] = digest(record)
                namespace = record.kind if kind == "export" else kind
                scope = record.project_id if kind == "export" else "local"
                evidence = cache._evidence(namespace, record.input_hash, record, scope=scope, connection=connection,
                    clip_checkpoint=stage.name == "transcription" and result.data.get("outcome") == "partial")
                artifacts.update({asset.id: asset.record_hash for asset in evidence.assets})
                dependencies.update({f"{entry.kind}:{entry.id}": entry.record_hash for entry in evidence.dependencies})
        return digest({"version": CHECKPOINT_VERSION, "stage_input": stage.input_hash, "result": result.model_dump(mode="json"),
                       "assets": artifacts, "records": records, "dependencies": dependencies})

    def _validate_checkpoints(self, job, results, *, connection=None, assets=None):
        # Share byte verification within this walk. Later claims and writers
        # build their own evidence, even when they reference the same assets.
        if assets is None:
            assets = AssetService(self.repository, reuse_checkpoint_hashes=True)
        for stage in job.stages:
            if stage.state != "completed":
                continue
            result = results.get(stage.name)
            if result is None or result.errors or stage.artifact_ids != result.artifact_ids:
                raise StoreError("checkpoint_mismatch", "A saved stage no longer matches its completed checkpoint.", 409)
            actual = self._checkpoint_hash(stage, result, connection=connection, assets=assets)
            if stage.checkpoint_hash is not None and stage.checkpoint_version != CHECKPOINT_VERSION:
                raise StoreError("checkpoint_version_mismatch", "A saved checkpoint uses a different validation implementation. Review it before a new submission.", 409)
            if stage.checkpoint_hash is not None and actual != stage.checkpoint_hash:
                raise StoreError("checkpoint_mismatch", "A saved stage no longer matches its validated inputs and results.", 409)

    def hand_back(self, claim):
        """The worker is stopping. Its step starts again at once in the next worker, instead of after the claim runs out."""
        with self.transaction() as connection:
            job, stage, _ = self._active(connection, claim, allow_cancel=True, results=False)
            if job.cancel_requested_at is not None:
                return self._cancelled(connection, job)
            now, attempt = self.clock(), stage.attempts[-1]
            self._unknown_calls(connection, job.id, attempt.id)
            stopped = MediaError(WORKER_STOPPED, "The worker was restarted during this step. Finished steps and clips are kept.",
                                 stage=stage.name, retryable=True)
            attempt.state, attempt.finished_at, attempt.error = "stale", now, ErrorDetail(**stopped.public())
            stage.state, stage.progress = "pending", 0
            job.state, job.updated_at = "queued", now
            saved = self._save(connection, job)
            self._clear_lease(connection, job.id, "queued")
            self._event(connection, job.id, "recovered", "Worker restarted; the step starts again and finished work is kept.",
                        stage=stage.name, attempt_id=attempt.id, error=attempt.error)
            return saved

    def _budget_failed(self, connection, job, error, now):
        detail, first = ErrorDetail(**error.public()), True
        terminal = "partial" if job.kind == "clip_extraction" and job.artifact_ids else "failed"
        job.state, job.errors, job.updated_at = terminal, [detail], now
        for pending in job.stages:
            if pending.state in {"pending", "waiting_retry"}:
                pending.state, pending.retry_at = ("failed" if first else "skipped"), None
                first = False
        self._save(connection, job)
        self._clear_lease(connection, job.id, terminal)
        self._event(connection, job.id, "failed", "Execution budget exhausted; completed stages retained.", error=detail)

    def limit_wait_us(self, stage, detail):
        """How long to wait for a used-up ChatGPT or Groq limit, or None when the job should stop instead."""
        if detail.code not in LIMITS:
            return None
        delay = max(60_000_000, detail.retry_after_us or LIMIT_CHECK_US)
        return delay if limit_waited_us(stage) + delay <= self.settings.chatgpt_wait_hours * 3_600_000_000 else None

    def runs_again(self, job, stage, error):
        """Whether this running step will be repeated by itself after the failure."""
        if error.code == STORAGE_WAIT:
            return True
        if error.code in LIMITS:
            return self.limit_wait_us(stage, error) is not None
        policy = job.retry_policy or RetryPolicy.configured(self.settings)
        return bool(error.retryable and error.code not in OWNER_PAUSES and counted_attempts(stage) < policy.max_attempts)

    def _wait_for_limit(self, connection, job, stage, details, now, lease_expires_us):
        delay = self.limit_wait_us(stage, details[0])
        if delay is None:
            return False
        self.resources.ensure_job(connection, job, now)
        try:
            self.resources.check_job(connection, job.id)
        except StoreError:
            return False
        self.resources.extend_deadline(connection, job.id, delay)
        self._requeue(connection, job, stage, details[0], now, delay, lease_expires_us,
                      f"Waiting for the {LIMITS[details[0].code]} limit to reset. Completed stages are preserved.")
        return True

    def _requeue(self, connection, job, stage, detail, now, delay, lease_expires_us, message):
        stage.state, stage.progress = "waiting_retry", 0
        stage.retry_at = now + timedelta(microseconds=delay)
        attempt = stage.attempts[-1]
        attempt.retry_scheduled_at, attempt.retry_reason = now, "automatic"
        job.state, job.updated_at, job.errors = "queued", now, []
        self._save(connection, job)
        self._clear_lease(connection, job.id, "queued")
        self._event(connection, job.id, "retry_scheduled", message, stage=stage.name, attempt_id=attempt.id, error=detail)
        if time_us(self.clock()) >= lease_expires_us:
            raise LeaseLost()

    def _schedule_retry(self, connection, job, stage, details, now, lease_expires_us):
        if details and details[0].code in LIMITS:
            return self._wait_for_limit(connection, job, stage, details, now, lease_expires_us)
        if details and details[0].code == STORAGE_WAIT:
            # Back in line. The next claim looks at the free space, and YouTube is not asked again before that.
            stage.state, stage.progress = "pending", 0
            job.state, job.updated_at, job.errors = "queued", now, []
            self._save(connection, job)
            self._clear_lease(connection, job.id, "queued")
            self._event(connection, job.id, "waiting", "Waiting for free space.", stage=stage.name,
                        attempt_id=stage.attempts[-1].id, error=details[0])
            if time_us(self.clock()) >= lease_expires_us:
                raise LeaseLost()
            return True
        policy = job.retry_policy or RetryPolicy.configured(self.settings)
        busy = (job.kind == "clip_extraction" and stage.name == "render" and len(details) == 1
                and details[0].code == "render_database_busy" and details[0].retryable)
        if not details or counted_attempts(stage) >= policy.max_attempts or not (busy or all(map(automatic, details))):
            return False
        execution = self.resources.ensure_job(connection, job, now)
        guidance = max((detail.retry_after_us or 0 for detail in details), default=0)
        failure = details[0].model_copy(update={"retry_after_us": guidance})
        delay = delay_us(policy, max(1, counted_attempts(stage)), failure)
        if delay >= max(0, time_us(execution.deadline_at) - time_us(now)):
            return False
        try:
            self.resources.check_job(connection, job.id)
        except StoreError:
            return False
        reason = "Database busy" if busy else "Transient provider failure"
        self._requeue(connection, job, stage, details[0], now, delay, lease_expires_us,
                      f"{reason}; retry scheduled. Completed stages and the execution deadline are preserved.")
        return True

    @staticmethod
    def _terminal_errors(job, stage, details):
        if details and all(automatic(detail) for detail in details) and job.retry_policy and counted_attempts(stage) >= job.retry_policy.max_attempts:
            cause = details[0]
            name = stage.name.partition(":")[0]
            label = "Clip selection" if name == "selection" else name.replace("_", " ").capitalize()
            return [cause.model_copy(update={"code": "provider_retry_limit", "stage": stage.name,
                "message": f"{label} reached its attempt limit. {cause.message} Completed earlier work is preserved.",
                "retryable": False, "retry_after_us": None})]
        return details

    def reserve_model_repair(self, claim, *, selection_key=None, spare=0):
        """`spare` keeps a repair for the one answer that decides the order, after other answers used up theirs."""
        with self.transaction() as connection:
            job, stage, row = self._active(connection, claim)
            self._check_execution(connection, claim)
            if selection_key is not None and selection_key in row["results"].get(SELECTION_PARTS, {}):
                self._save_selection_part(connection, claim, row, selection_key, True)
                return True
            policy = job.retry_policy or RetryPolicy.configured(self.settings)
            if stage.model_repair_count >= min(2, policy.max_model_repairs + spare):
                return False
            # Reserve before sending; a crash or lost response consumes this
            # repair allowance and cannot reset it on the next stage attempt.
            stage.model_repair_count += 1
            self._save(connection, job)
            if selection_key is not None:
                self._save_selection_part(connection, claim, row, selection_key, True)
            self._event(connection, job.id, "model_repair", "Invalid model output; one strictly validated repair request reserved.",
                stage=stage.name, attempt_id=claim.attempt_id)
            return True

    def _read_files_before_retry(self, job_id):
        """Read large files before the database is locked. The checks under the lock then find them known.

        Those checks still decide: a missing or changed file is reported there.
        """
        try:
            job = self.repository.get_job(job_id)
            if job.state not in {"failed", "partial"}:
                return
            self._validate_checkpoints(job, self.results(job_id))
            for asset_id in self.repository.get_revision(job.project_id, job.revision).snapshot.asset_ids:
                AssetService(self.repository).resolve(asset_id)
        except (MediaError, OSError):
            pass

    def retry(self, job_id, request):
        request = JobRetryRequest.model_validate(request.model_dump(mode="json"))
        self._read_files_before_retry(job_id)
        with self.transaction() as connection:
            job = self._job(connection, job_id)
            stage = next((s for s in job.stages if any(a.id == request.expected_attempt_id for a in s.attempts)), None)
            attempt = next((a for a in stage.attempts if a.id == request.expected_attempt_id), None) if stage else None
            if attempt is None:
                raise StoreError("retry_attempt_mismatch", "This retry does not identify an attempt of this job. Reload its status.", 409)
            if attempt.retry_scheduled_at is not None:
                return job  # A response lost across another failure cannot retry that later attempt.
            if job.cancel_requested_at is not None or job.state == "cancelled":
                raise StoreError("job_cancelled", "Cancelled work cannot be retried. Start a new submission when ready.", 409)
            if job.state not in {"failed", "partial"} or stage.state != "failed" or stage.attempts[-1].id != attempt.id or attempt.state != "failed":
                raise StoreError("job_not_retryable", "Only the current failed attempt can be retried. Reload the job status.", 409)
            policy = job.retry_policy or RetryPolicy.configured(self.settings)
            if counted_attempts(stage) >= policy.max_attempts:
                raise StoreError("retry_limit", "This stage reached its attempt limit. Review the failure before starting a new submission.", 409)
            detail = retry_error(job, stage)
            if detail is None:
                raise StoreError("job_not_retryable", "This failure requires corrected input or configuration before a new submission.", 409)
            now = self.clock()
            assert_output_current(connection, job.id, self.settings, now)
            if paused := paused_us(detail, attempt, now):
                self.resources.extend_deadline(connection, job.id, paused)
            self.resources.check_job(connection, job.id)
            execution, _ = self.resources._record(connection, job.id)
            # The owner may have raised the ChatGPT limit, and a refused request costs nothing.
            guidance = 0 if detail.code in LIMITS else detail.retry_after_us or 0
            # Guidance was received when the failed attempt finished, not when
            # this request arrived. Never move its minimum retry time earlier.
            due = max(now, (attempt.finished_at or now) + timedelta(microseconds=guidance))
            if due >= execution.deadline_at:
                raise StoreError("retry_deadline", "The provider waiting period exceeds this job's original deadline.", 409)
            self._validate_checkpoints(job, self.results_from(connection, job_id), connection=connection)
            revision = self.repository._revision(connection, job.project_id, job.revision)
            historical = self.repository.expired_identities(connection, revision.snapshot)
            for asset_id in revision.snapshot.asset_ids:
                if asset_id not in historical:
                    AssetService(self.repository).resolve(asset_id)
            self.admission.reactivate(connection, job, now)
            self.resources.reactivate_job(connection, job.id)
            attempt.retry_scheduled_at, attempt.retry_reason = now, "manual"
            stage.state, stage.progress, stage.retry_at = "waiting_retry", 0, due
            for dependent in job.stages[job.stages.index(stage) + 1:]:
                if dependent.state == "skipped":
                    dependent.state, dependent.progress = "pending", 0
            if job.state == "failed":
                job.artifact_ids = []
                # Nothing was delivered yet, so the time to download starts again with the results of this retry.
                connection.execute(t.clip_output_windows.update().where(t.clip_output_windows.c.job_id == job.id).values(
                    completed_us=None, expires_us=None, window_seconds=OUTPUT_WINDOW_SECONDS))
            job.state, job.errors, job.updated_at = "queued", [], now
            job.retry_policy = policy
            self._save(connection, job)
            self._clear_lease(connection, job.id, "queued")
            self._event(connection, job.id, "retry_requested", "Failed stage retry accepted; completed stages, usage and the original deadline are preserved.",
                stage=stage.name, attempt_id=attempt.id)
            return job

    def retry_expired(self, job, stage):
        """Whether the job's own time ends before a retry of this failed stage could start."""
        detail, attempt = retry_error(job, stage), stage.attempts[-1]
        with self.engine.connect() as connection:
            deadline = connection.execute(sa.select(t.executions.c.deadline_us).where(
                t.executions.c.job_id == job.id)).scalar_one_or_none()
        now = self.clock()
        if detail.code in OWNER_PAUSES:
            return deadline is not None and time_us(attempt.finished_at or now) >= deadline
        due = max(now, (attempt.finished_at or now) + timedelta(microseconds=detail.retry_after_us or 0))
        return deadline is not None and time_us(due) >= deadline

    def results_from(self, connection, job_id):
        row = connection.execute(sa.select(t.job_queue.c.results).where(t.job_queue.c.job_id == job_id)).scalar_one_or_none()
        return stage_results(row or {})

    def selection_parts(self, claim):
        with self.engine.connect() as connection:
            _, _, row = self._active(connection, claim)
            return row["results"].get(SELECTION_PARTS, {})

    def save_selection_part(self, claim, key, data):
        with self.transaction() as connection:
            _, _, row = self._active(connection, claim)
            self._check_execution(connection, claim)
            self._save_selection_part(connection, claim, row, key, data)
            self._active(connection, claim)
            self._check_execution(connection, claim)

    @staticmethod
    def _save_selection_part(connection, claim, row, key, data):
        if claim.stage != "selection":
            raise ValueError("Only selection can save discovery or review results")
        parts = row["results"].get(SELECTION_PARTS, {})
        entry = {"data": data, "hash": digest({"input": key, "data": data})}
        if key in parts:
            if parts[key] != entry:
                raise StoreError("checkpoint_mismatch", "A saved selection result already exists for these inputs.", 409)
            return
        results = {**row["results"], SELECTION_PARTS: {**parts, key: entry}}
        connection.execute(t.job_queue.update().where(t.job_queue.c.job_id == claim.job.id).values(results=results))

    def complete(self, claim, output):
        output = StageOutput.model_validate(output.model_dump(mode="json"))
        json.dumps(output.model_dump(mode="json"), allow_nan=False)
        assets = AssetService(self.repository, reuse_checkpoint_hashes=True)
        for asset_id in output.artifact_ids:
            asset, _ = assets.resolve(asset_id)
            if claim.stage == claim.plan.stages[-1] and claim.job.kind != "analysis":
                if asset.metadata.kind != "video" or (claim.job.kind in {"template_video", "script_video"} and not asset.metadata.has_audio):
                    raise MediaError("invalid_job_output", "The requested video output is missing its required media streams.", stage=claim.stage)
        for export_id in output.export_ids:
            export = self.repository.get_export(export_id)
            if (export.project_id, export.revision, export.sequence_id, export.kind) != (
                    claim.job.project_id, claim.job.revision, claim.job.sequence_id, claim.job.kind) or export.asset_id not in output.artifact_ids:
                raise StoreError("invalid_job_export", "Export does not belong to this job's captured revision.")
        checkpoint_hash = None
        if not output.errors:
            # Verifying large immutable inputs can take longer than SQLite's
            # busy timeout. Keep the writer free for heartbeats and cancellation.
            # Recheck claim ownership and budget in the publication transaction.
            with self.engine.connect() as reader:
                reader.exec_driver_sql("BEGIN")
                _, stage, _ = self._active(reader, claim)
                checkpoint_hash = self._checkpoint_hash(stage, output, connection=reader, assets=assets)
        with self.transaction() as connection:
            job, stage, row = self._active(connection, claim)
            self._check_execution(connection, claim)
            now = self.clock()
            terminal_stage = stage is job.stages[-1]
            outcome = output.outcome or ("no_candidates" if output.no_candidates else None)
            final = terminal_stage or outcome is not None or bool(output.errors)
            usable = output.artifact_ids if terminal_stage else []
            if job.kind == "analysis" and output.errors:
                # Preserved input/raw-response assets are checkpoints, not
                # usable analysis results when the requested speech step fails.
                usable = []
            if terminal_stage and job.kind in {"preview", "export"} and usable and not output.export_ids:
                raise StoreError("invalid_job_export", "A finished render requires its immutable export record.")
            if terminal_stage and job.kind != "analysis" and not usable and outcome is None:
                error = MediaError("no_valid_outputs", "Processing produced no validated video output.", stage=stage.name)
                output.errors = [ErrorDetail(**error.public()), *output.errors]
            attempt = stage.attempts[-1]
            attempt.state, attempt.finished_at = ("failed" if output.errors else "completed"), now
            attempt.error = output.errors[0] if output.errors else None
            stage.state, stage.progress, stage.artifact_ids = ("failed" if output.errors else "completed"), 1, output.artifact_ids
            stage.checkpoint_hash = checkpoint_hash
            stage.checkpoint_version = None if output.errors else CHECKPOINT_VERSION
            for field in ("export_ids", "transcription_ids", "narration_ids"):
                setattr(job, field, list(dict.fromkeys([*getattr(job, field), *getattr(output, field)])))
            results = {**row["results"], stage.name: output.model_dump(mode="json")}
            connection.execute(t.job_queue.update().where(t.job_queue.c.job_id == job.id).values(results=results))
            if output.errors and (not usable or job.kind == "analysis") and self._schedule_retry(connection, job, stage, output.errors, now, row["lease_expires_us"]):
                return job
            if final:
                job.artifact_ids, job.errors = usable, self._terminal_errors(job, stage, output.errors) if not usable else output.errors
                job.errors = [*job.errors, *output.upstream_errors]
                job.state = "partial" if job.errors and usable else "failed" if job.errors else "completed"
                if outcome and not job.errors:
                    job.outcome = outcome
                for pending in job.stages:
                    if pending.state == "pending":
                        pending.state = "skipped"
            else:
                job.state = "queued"
                # Bind downstream stage identity to the actual validated
                # checkpoint, including generated/downloaded asset checksums.
                previous = digest({"stage_input": stage.input_hash, "result": output.model_dump(mode="json"),
                    "assets": {aid: self.repository._asset(connection, aid)[0].sha256 for aid in output.artifact_ids}})
                for pending in job.stages[job.stages.index(stage) + 1:]:
                    previous = digest({"stage": pending.name, "inputs": previous, "worker": WORKFLOW_VERSION})
                    pending.input_hash = previous
            job.updated_at = now
            saved = self._save(connection, job)
            self._clear_lease(connection, job.id, job.state)
            self._event(connection, job.id, "failed" if output.errors else "completed", "Stage finished with item failures." if output.errors else "Processing stage saved.",
                        stage=stage.name, attempt_id=attempt.id, error=attempt.error)
            if time_us(self.clock()) >= row["lease_expires_us"]:
                raise LeaseLost()
            self._check_execution(connection, claim)
            return saved

    def fail(self, claim, error):
        from app.media.errors import public_error
        original = getattr(error, "orig", error)
        if (claim.job.kind == "clip_extraction" and claim.stage == "render"
                and isinstance(original, sqlite3.OperationalError)
                and getattr(original, "sqlite_errorcode", None) == sqlite3.SQLITE_BUSY):
            limit = (claim.job.retry_policy or RetryPolicy.configured(self.settings)).max_attempts
            stage = next(s for s in claim.job.stages if s.name == claim.stage)
            busy = MediaError("render_database_busy", "The database was busy while saving render progress.",
                              stage="render", retryable=counted_attempts(stage) < limit)
            busy.__cause__ = error
            error = busy
        detail = ErrorDetail(**public_error(error, claim.stage))
        with self.transaction() as connection:
            job, stage, row = self._active(connection, claim)
            now = self.clock()
            try:
                self.resources.check_job(connection, job.id, storage=False)
            except StoreError as budget:
                # A process deadline can race the execution monitor. Report the
                # stored job deadline once elapsed; accepted cancellation already
                # won at _active and cannot be changed into this failure.
                detail = ErrorDetail(**budget.public())
            stage.state = "failed"
            attempt = stage.attempts[-1]
            attempt.state, attempt.finished_at, attempt.error = "failed", now, detail
            if self._schedule_retry(connection, job, stage, [detail], now, row["lease_expires_us"]):
                return job
            terminal = "partial" if job.kind == "clip_extraction" and job.artifact_ids else "failed"
            job.state, job.updated_at, job.errors = terminal, now, self._terminal_errors(job, stage, [detail])
            self._save(connection, job)
            self._clear_lease(connection, job.id, terminal)
            self._event(connection, job.id, "failed", "Processing stage failed.", stage=stage.name, attempt_id=attempt.id, error=detail)
            if time_us(self.clock()) >= row["lease_expires_us"]:
                raise LeaseLost()
            return job

    def record_export(self, claim, export, *, artifact=None, sidecar_artifacts=()):
        # Registration and the ownership check share one writer transaction.
        # A stale process cannot make its result downloadable through an Export.
        with self.transaction() as connection:
            self._active(connection, claim)
            self._check_execution(connection, claim)
            result = self.repository.record_export(export, artifact=artifact, sidecar_artifacts=sidecar_artifacts, connection=connection)
            # Bind a just-published export before a crash can leave it in the
            # project cache without an owner. Only _save starts the clock.
            if connection.scalar(sa.select(t.clip_output_windows.c.mode).where(
                    t.clip_output_windows.c.job_id == claim.job.id)):
                self._link_outputs(connection, claim.job, published=result)
            self._check_execution(connection, claim)
            self._active(connection, claim)
            return result

    def register_asset(self, claim, asset, path, *, alias=None, cache_hash=None, playback_recipe=None,
                       clip_card=None, shot_analysis=None, shot_people=None):
        if cache_hash:
            from app.storage.cache_service import CacheService
            cache = CacheService.for_publication(self.repository, asset.provenance.parent_asset_ids)
        with self.transaction() as connection:
            job, stage, row = self._active(connection, claim)
            self._check_execution(connection, claim)
            result = self.repository.register_asset(asset, path, alias=alias, connection=connection)
            if playback_recipe:
                recipe_asset, recipe_path = playback_recipe
                self.repository.register_asset(recipe_asset, recipe_path,
                    alias=("playback_recipe", result.id, 0), connection=connection)
            if cache_hash:
                cache.register("creation", cache_hash, result, scope=claim.job.id, connection=connection)
            if clip_card is not None:
                if job.kind != "clip_extraction" or stage.name != "render" or alias != ("clip", job.id, clip_card["clip_number"]):
                    raise ValueError("A clip card requires its own render alias")
                progress = StageOutput.model_validate(row["results"].get(stage.name, {}))
                cards = {card["clip_number"]: card for card in progress.data.get("clips", [])}
                cards[clip_card["clip_number"]] = {**clip_card, "asset_id": result.id}
                clips = [cards[number] for number in sorted(cards)]
                progress = StageOutput(artifact_ids=[card["asset_id"] for card in clips], data={"clips": clips, "failures": []})
                if shot_analysis is not None:
                    progress.data["shot_analysis"] = shot_analysis
                if shot_people:
                    progress.data["shot_people"] = shot_people
                connection.execute(t.job_queue.update().where(t.job_queue.c.job_id == job.id).values(
                    results={**row["results"], stage.name: progress.model_dump(mode="json")}))
                job.artifact_ids = stage.artifact_ids = progress.artifact_ids
                job.updated_at = self.clock()
                self._save(connection, job)
            self._check_execution(connection, claim)
            self._active(connection, claim)
            return result
