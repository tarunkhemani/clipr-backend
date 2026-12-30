"""One synchronous stage at a time, with an independently renewed execution lease."""
import sqlite3
import threading
import time

from sqlalchemy.exc import OperationalError

from app.storage.speech_replies import WEB_NOTES_FOLDER, prune_replies
from app.core.failures import failure_scope, prune
from app.domain.base import new_id
from app.core.observability import log_event, trace_scope
from app.media.errors import JobCancelled
from app.media.process import process_scope
from app.providers.usage import usage_scope
from app.publisher.simulation import MARKER, SIMULATION_BYTES
from app.storage.database import is_busy, patient_writes
from app.storage.publishing_service import PublishingQueue
from app.storage.publishing_intake import PublishingIntake
from app.storage.publishing_staging import DEFAULT_STAGING_BYTES
from app.storage.resource_service import current_execution, operation
from app.storage.retention_service import RetentionService
from app.worker.queue import JobQueue, LeaseLost


def failure_cause(error):
    # SQLite's result name distinguishes contention from storage failures
    # without logging SQL, parameters or the exception message.
    original = getattr(error, "orig", error)
    if isinstance(original, sqlite3.Error) and getattr(original, "sqlite_errorname", None):
        return original.sqlite_errorname
    return type(error).__name__


class StageContext:
    def __init__(self, queue, claim, lost):
        self.queue, self.claim, self.lost = queue, claim, lost
        self.repository = queue.repository

    def assert_lease(self, *, connection=None):
        if self.lost.is_set():
            raise LeaseLost()
        self.queue.assert_active(self.claim, connection=connection)

    def check(self):
        self.assert_lease()
        execution = current_execution()
        if execution is not None:
            execution.check(check_owner=False)

    def result(self, name):
        return self.claim.results[name]

    def report_progress(self, fraction):
        try:
            with patient_writes(0):
                self.queue.report_progress(self.claim, fraction)
        except OperationalError as error:
            # Progress is only for the page. A busy database must not cost a download or a clip.
            if not is_busy(error):
                raise
            log_event("progress_not_saved", cause=failure_cause(error))

    def reserve_download(self, size_bytes):
        self.queue.reserve_download(self.claim, size_bytes)

    def record_export(self, export, *, artifact=None, sidecar_artifacts=()):
        self.check()
        return self.queue.record_export(self.claim, export, artifact=artifact, sidecar_artifacts=sidecar_artifacts)

    def provider_started(self, provider, model, requested_input_units=0, input_unit="requests"):
        self.check()
        return self.queue.provider_started(self.claim, provider, model, requested_input_units, input_unit)

    def provider_finished(self, call_id, outcome, usage=None, error_code=None, *, selection_part=None):
        return self.queue.provider_finished(self.claim, call_id, outcome, usage, error_code, selection_part=selection_part)

    def reserve_model_repair(self):
        self.check()
        return self.queue.reserve_model_repair(self.claim)


class Worker:
    def __init__(self, repository, *, settings=None, handler=None, worker_id=None):
        self.queue = JobQueue(repository, settings=settings)
        self.worker_id = worker_id or new_id()
        self.retention = RetentionService(repository, self.queue.settings, lambda: self.queue.clock())
        publishing_bytes = SIMULATION_BYTES if (repository.store.root / MARKER).is_file() else DEFAULT_STAGING_BYTES
        self.publishing = PublishingQueue(repository, max_bytes=publishing_bytes, clock=lambda: self.queue.clock())
        self.intake = PublishingIntake(self.queue)
        self.last_retention = None
        self._cleaner = None
        self.last_prune = None
        self.stopping, self._stop, self._interrupt = False, threading.Event(), None
        if handler is None:
            from app.worker.workflows import execute
            handler = execute
        self.handler = handler

    def _prune_failures(self):
        now = time.monotonic()
        if self.last_prune is None or now - self.last_prune >= 3600:
            self.last_prune = now
            if self.queue.settings.failure_details_days:
                prune(self.queue.repository.store.root, self.queue.settings.failure_details_days)
            prune_replies(self.queue.repository.store.root, self.queue.settings.keep_transcripts_days)
            prune_replies(self.queue.repository.store.root, self.queue.settings.keep_web_notes_days, WEB_NOTES_FOLDER)

    def run_once(self):
        self.queue.touch_worker(self.worker_id)
        try:
            self.publishing.expand_next()
        except Exception as error:
            log_event("publishing_expansion_failed", worker_id=self.worker_id, outcome="failed", cause=failure_cause(error))
        try:
            self.intake.promote_next()
        except Exception as error:
            log_event("publishing_intake_failed", worker_id=self.worker_id, outcome="failed", cause=failure_cause(error))
        claim = self.queue.claim(self.worker_id)
        if claim is None:
            self._prune_failures()
            now = time.monotonic()
            if self._cleaner is None and (self.last_retention is None or
                    now - self.last_retention >= self.queue.settings.retention_interval_seconds):
                self.last_retention = now
                self.retention.sweep(self.worker_id)
            return False
        stage = next(s for s in claim.job.stages if s.name == claim.stage)
        with trace_scope(stage.attempts[-1].trace_id or claim.attempt_id, job_id=claim.job.id,
                project_id=claim.job.project_id, revision=claim.job.revision, stage=claim.stage,
                attempt_id=claim.attempt_id, worker_id=claim.worker_id), \
                failure_scope(self.queue.repository.store.root, self.queue.settings.failure_details_days,
                    job_id=claim.job.id, attempt_id=claim.attempt_id):
            return self._run_claim(claim)

    def request_stop(self):
        """Take no more work, and give the running step back so that the next worker can start it at once."""
        self.stopping = True
        self._stop.set()
        if interrupt := self._interrupt:
            interrupt.set()

    def _hand_back(self, claim):
        try:
            self.queue.hand_back(claim)
            log_event("worker_stage_handed_back", job_id=claim.job.id, attempt_id=claim.attempt_id, outcome="queued")
        except LeaseLost:
            pass  # The step was saved, or another worker already has it.
        except OperationalError as error:
            log_event("worker_hand_back_failed", job_id=claim.job.id, cause=failure_cause(error), outcome="stale")

    def _run_claim(self, claim):
        with patient_writes(self.queue.settings.worker_lease_seconds):
            return self._run_owned(claim)

    def _run_owned(self, claim):
        finished, lost = threading.Event(), threading.Event()
        self._interrupt = lost
        if self.stopping:
            lost.set()

        def renew():
            renewed, busy = time.monotonic(), False
            while not finished.wait(.5 if busy else self.queue.settings.worker_heartbeat_seconds):
                asked = time.monotonic()
                try:
                    self.queue.heartbeat(claim)
                    renewed, busy = asked, False
                except Exception as error:
                    if is_busy(error) and time.monotonic() - renewed < self.queue.settings.worker_lease_seconds:
                        # The claim is still good. Another program only holds the database for a moment.
                        busy = True
                        continue
                    # Fail closed: the main stage cannot publish after losing
                    # proof of ownership, including an unavailable database.
                    lost.set()
                    stage = next(s for s in claim.job.stages if s.name == claim.stage)
                    log_event("worker_heartbeat_lost", job_id=claim.job.id, attempt_id=claim.attempt_id,
                              trace_id=stage.attempts[-1].trace_id or claim.attempt_id, cause=failure_cause(error), outcome="stale")
                    return

        heartbeat = threading.Thread(target=renew, name="clipr-stage-heartbeat", daemon=True)
        heartbeat.start()
        context = StageContext(self.queue, claim, lost)
        cancelled = False
        try:
            with process_scope(lost), usage_scope(context), operation(self.queue.repository, claim.plan.workflow,
                    settings=self.queue.settings, job_id=claim.job.id, owner_id=claim.attempt_id,
                    owner_check=context.assert_lease, on_wait=lambda resource: self.queue.waiting(claim, resource),
                    clock=self.queue.clock, check_on_exit=False):
                self.queue.validate_results(claim)
                context.check()
                output = self.handler(context)
                context.check()
                self.queue.complete(claim, output)
        except JobCancelled:
            cancelled = True
        except LeaseLost:
            log_event("worker_result_discarded", outcome="stale", code="worker_lease_lost")
        except Exception as error:
            if lost.is_set():
                log_event("worker_result_discarded", outcome="stale", code="worker_lease_lost")
                return True
            try:
                failed = self.queue.fail(claim, error)
                detail = next(s for s in failed.stages if s.name == claim.stage).attempts[-1].error
                log_event("worker_stage_failed", outcome=failed.state, trace_id=detail.trace_id,
                          code=detail.code, cause=failure_cause(error))
            except JobCancelled:
                cancelled = True
            except LeaseLost:
                log_event("worker_failure_discarded", outcome="stale", code="worker_lease_lost")
        finally:
            finished.set()
            heartbeat.join(timeout=self.queue.settings.worker_heartbeat_seconds + 1)
            self._interrupt = None
            if self.stopping and not cancelled:
                self._hand_back(claim)
            if cancelled:
                try:
                    self.queue.finish_cancelled(claim)
                    log_event("worker_cancelled", outcome="cancelled")
                except LeaseLost:
                    log_event("worker_cancellation_discarded", outcome="stale", code="worker_lease_lost")
        return True

    def _sweep_until_stopped(self, finished):
        interval = min(60, self.queue.settings.retention_interval_seconds)
        while not finished.is_set():
            started = time.monotonic()
            try:
                self.retention.sweep(self.worker_id)
            except Exception as error:
                log_event("retention_sweep_failed", worker_id=self.worker_id, outcome="failed", cause=failure_cause(error))
            finished.wait(max(1, interval - (time.monotonic() - started)))

    def run(self, stop=None):
        stop = self._stop = stop or self._stop
        finished = threading.Event()
        settings = self.queue.settings
        if settings.retention_enabled and settings.clip_output_retention_mode == "enforce":
            self._cleaner = threading.Thread(target=self._sweep_until_stopped, args=(finished,),
                                             name="clipr-retention", daemon=True)
            self._cleaner.start()
        try:
            while not stop.is_set():
                try:
                    worked = self.run_once()
                except OperationalError as error:
                    if not is_busy(error):
                        raise
                    # A stopped worker helps nobody, and on a PC nothing starts it again.
                    log_event("worker_database_busy", worker_id=self.worker_id, cause=failure_cause(error), outcome="waiting")
                    worked = False
                if not worked:
                    stop.wait(self.queue.settings.worker_poll_ms / 1000)
        finally:
            finished.set()
            if self._cleaner is not None:
                self._cleaner.join()
                self._cleaner = None
            try:
                self.queue.forget_worker(self.worker_id)
            except OperationalError as error:
                if not is_busy(error):  # Its place in the list runs out by itself.
                    raise
