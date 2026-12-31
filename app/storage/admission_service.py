"""Check local capacity in the same SQLite writer transaction as job insertion."""
from datetime import timezone
import shutil

import sqlalchemy as sa

from app.domain.records import Job
from app.domain.submissions import JobAdmission, JobUsage, LocalLimits, ProviderCall, ResourceEstimate
from app.domain.execution import ExecutionCall, ExecutionUsage
from app.storage import tables as t
from app.storage.repository import StoreError


STORAGE_WAIT = "storage_wait"
SPACE_ERRORS = {"job_storage_limit", "job_disk_capacity"}
# Files of a finished job count as going away for this long after their time, until the clean-up has deleted them.
CLEAN_UP_US = 10 * 60 * 1_000_000


def downloads(plan):
    """Whether this job fetches a video, which needs far more room than anything else it does."""
    return bool(plan.workflow == "clip_extraction" and plan.parameters.get("url")
                and not plan.parameters.get("source_asset_id") and "import" in plan.stages)


def gigabytes(count):
    return f"{count / 1_000_000_000:.1f} GB"


class AdmissionService:
    def __init__(self, repository, settings):
        self.repository, self.settings = repository, settings

    def limits(self):
        from app.domain.retry import RetryPolicy
        s = self.settings
        return LocalLimits(max_pending_jobs=s.local_max_pending_jobs, max_storage_bytes=s.local_max_storage_bytes,
            max_reserved_seconds=s.local_max_reserved_seconds, job_reserve_seconds=s.local_job_reserve_seconds,
            job_reserve_bytes=s.local_job_reserve_bytes, daily_job_limit=s.local_daily_job_limit,
            spend_limit_microunits=s.local_spend_limit_microunits, job_cost_reserve_microunits=s.local_job_cost_reserve_microunits,
            currency=s.local_currency, max_source_duration_us=s.import_max_duration_seconds * 1_000_000,
            max_concurrent_renders=s.render_concurrency, max_concurrent_provider_calls=s.provider_concurrency,
            max_concurrent_imports=s.import_concurrency, max_scene_threads=s.scene_concurrency,
            execution_timeout_seconds=s.job_timeout_seconds, youtube_job_timeout_seconds=s.youtube_job_timeout_seconds,
            execution_max_generated_bytes=s.job_max_bytes,
            execution_max_provider_calls=s.job_max_provider_calls, retry_policy=RetryPolicy.configured(s))

    def estimate(self, workflow, *, source_duration_us=None, local_only=False, download=None):
        s = self.settings
        remote = not local_only and workflow not in {"preview", "export"}
        if download is None or not s.reserve_by_work:
            download = workflow == "clip_extraction" and not local_only
        download_bytes = s.youtube_max_bytes if download else 0
        return ResourceEstimate(storage_bytes=s.local_job_reserve_bytes + download_bytes,
            runtime_seconds=s.local_job_reserve_seconds, source_duration_us=source_duration_us,
            source_duration_limit_us=s.import_max_duration_seconds * 1_000_000,
            provider_cost_microunits=(s.local_job_cost_reserve_microunits or None) if remote else 0,
            currency=s.local_currency)

    def for_clip_output(self, estimate, *, download=True):
        # Merged media can coexist with both tracks. The execution ceiling
        # covers that peak as well as later renders in the same job.
        if self.settings.clip_output_retention_mode != "enforce" or (self.settings.reserve_by_work and not download):
            return estimate
        return estimate.model_copy(update={
            "storage_bytes": max(estimate.storage_bytes, self.settings.job_max_bytes)})

    @staticmethod
    def _costs(admission, calls, currency):
        known = sum(c.usage.cost_microunits for c in calls if c.usage is not None
                    and c.usage.cost_microunits is not None and c.usage.currency == currency)
        complete = all(c.outcome not in {"pending", "unknown"} and c.usage is not None
                       and c.usage.cost_microunits is not None and c.usage.currency == currency for c in calls)
        expected = admission.estimate.provider_cost_microunits if admission else None
        hold = max(0, (expected or 0) - known) if admission and (admission.state == "reserved" or not complete) else 0
        unpriced = expected is None and ((admission is not None and admission.state == "reserved") or not complete)
        return known, hold, complete, unpriced

    def usage(self, connection, job_id):
        from app.storage.resource_service import ResourceService
        record = connection.execute(sa.select(t.job_admissions.c.record).where(t.job_admissions.c.job_id == job_id)).scalar_one_or_none()
        admission = JobAdmission.model_validate(record) if record else None
        calls = [ProviderCall.model_validate(row) for row in connection.execute(sa.select(t.provider_calls.c.record)
                 .where(t.provider_calls.c.job_id == job_id)
                 .order_by(t.provider_calls.c.record["started_at"].as_string(), t.provider_calls.c.id)).scalars()]
        known, held, complete, _ = self._costs(admission, calls, self.settings.local_currency)
        execution = ResourceService(self.repository, self.settings).usage(job_id, connection=connection) if connection.execute(
            sa.select(t.executions.c.id).where(t.executions.c.job_id == job_id)).first() else None
        return JobUsage(job_id=job_id, admission=admission, calls=calls, known_cost_microunits=known,
            held_cost_microunits=held, currency=self.settings.local_currency,
            cost_complete=bool(admission and admission.state == "released" and complete), execution=execution)

    def check(self, connection, estimate, now, *, additional_input_bytes=0, retry_job_id=None, whole=False):
        """A download asks for its room when it starts. With `whole`, it must have it already now."""
        estimate = ResourceEstimate.model_validate(estimate.model_dump(mode="json"))
        s = self.settings
        if (estimate.source_duration_limit_us and estimate.source_duration_us is not None
                and estimate.source_duration_us > estimate.source_duration_limit_us):
            raise StoreError("job_duration_limit", "This job's source duration exceeds the configured local limit.", 413)
        pending = connection.execute(sa.select(sa.func.count()).select_from(t.job_queue)
            .where(t.job_queue.c.state.in_(["queued", "running"]))).scalar_one()
        if pending >= s.local_max_pending_jobs:
            raise StoreError("jobs_busy", "The local job queue is full. Wait for a job to finish and retry.", 429, retryable=True)
        reserved = self._estimates(connection)
        if sum(r.runtime_seconds for r in reserved) + estimate.runtime_seconds > s.local_max_reserved_seconds:
            raise StoreError("job_time_capacity", "The queued processing time reaches the configured local limit. Wait and retry.", 429, retryable=True)
        requested = estimate.storage_bytes if whole or not s.reserve_by_work else self._working(estimate)
        self._check_storage(connection, now, requested, additional_input_bytes=additional_input_bytes)
        if s.local_daily_job_limit and retry_job_id is None:
            day = now.astimezone(timezone.utc).date().isoformat()
            accepted = connection.execute(sa.select(sa.func.count()).select_from(t.jobs)
                .where(t.jobs.c.record["created_at"].as_string() >= day)).scalar_one()
            if accepted >= s.local_daily_job_limit:
                raise StoreError("daily_job_limit", "The configured local daily job limit has been reached. Retry tomorrow.", 429)
        expected = estimate.provider_cost_microunits
        if retry_job_id is not None and expected is not None:
            previous = self.usage(connection, retry_job_id)
            expected = max(0, expected - previous.known_cost_microunits - previous.held_cost_microunits)
        self.check_spending(connection, expected)

    @staticmethod
    def _estimates(connection):
        records = connection.execute(sa.select(t.job_admissions.c.record).where(
            t.job_admissions.c.state == "reserved")).scalars()
        return [JobAdmission.model_validate(row).estimate for row in records]

    def _working(self, estimate):
        return min(estimate.storage_bytes, self.settings.local_job_reserve_bytes)

    def _reserved(self, connection, *, without=None):
        """What accepted jobs may still add to the disk. What they already wrote is counted with the stored files."""
        if not self.settings.reserve_by_work:
            return sum(estimate.storage_bytes for estimate in self._estimates(connection))
        from app.worker.contracts import WorkPlan
        rows = connection.execute(sa.select(t.job_admissions.c.job_id, t.job_admissions.c.record, t.jobs.c.record.label("job"),
                t.job_queue.c.payload)
            .join(t.jobs, t.jobs.c.id == t.job_admissions.c.job_id)
            .outerjoin(t.job_queue, t.job_queue.c.job_id == t.job_admissions.c.job_id)
            .where(t.job_admissions.c.state == "reserved")).all()
        total = 0
        for row in rows:
            if row.job_id == without:
                continue
            estimate = JobAdmission.model_validate(row.record).estimate
            needed = self._working(estimate)
            if row.payload and downloads(WorkPlan.model_validate(row.payload)):
                # Only a running download can fill the disk. One in line asks for its room when it starts.
                step = next((s for s in Job.model_validate(row.job).stages if s.name == "import"), None)
                if step and step.state == "running":
                    written = connection.execute(sa.select(t.executions.c.record["generated_bytes"].as_integer()).where(
                        t.executions.c.job_id == row.job_id)).scalar_one_or_none() or 0
                    needed = max(needed, estimate.storage_bytes - written)
            total += needed
        return total

    def _direct_need(self, operation, ceiling):
        """Work without a job: an upload is limited in size, and a preview or a proxy is small."""
        s = self.settings
        if not s.reserve_by_work or operation == "youtube_import":
            return ceiling
        if operation == "import":
            return min(ceiling, s.import_max_bytes + s.local_job_reserve_bytes) if s.import_max_bytes else ceiling
        return min(ceiling, s.local_job_reserve_bytes)

    def _temporary(self, connection, now, *, without=None):
        """Bytes that are deleted by themselves: files of unfinished jobs, and of finished ones that expire."""
        from app.storage.resource_service import time_us
        if self.settings.clip_output_retention_mode != "enforce":
            return 0
        windows, executions = t.clip_output_windows.c, t.executions.c
        return connection.execute(sa.select(sa.func.coalesce(sa.func.sum(executions.record["generated_bytes"].as_integer()), 0))
            .select_from(t.executions.join(t.clip_output_windows, windows.job_id == executions.job_id)).where(
                windows.mode == "enforce", executions.job_id != without,
                sa.or_(windows.expires_us.is_(None), windows.expires_us > time_us(now) - CLEAN_UP_US))).scalar_one()

    def starts(self, connection, job_id, now, *, known):
        """Whether a waiting download has room to start. An unknown size only needs room to ask YouTube for it."""
        estimate = JobAdmission.model_validate(connection.execute(sa.select(t.job_admissions.c.record).where(
            t.job_admissions.c.job_id == job_id)).scalar_one()).estimate
        try:
            self._check_storage(connection, now, estimate.storage_bytes if known else self._working(estimate), without=job_id)
        except StoreError as error:
            if error.code not in SPACE_ERRORS:
                raise
            return False
        return True

    def reserve_download(self, connection, job_id, size_bytes, now):
        """YouTube has named the size. Both tracks and the joined file exist together for a moment."""
        s = self.settings
        if not s.reserve_by_work:
            return
        admission = JobAdmission.model_validate(connection.execute(sa.select(t.job_admissions.c.record).where(
            t.job_admissions.c.job_id == job_id)).scalar_one())
        needed = admission.estimate.storage_bytes
        if size_bytes:
            needed = size_bytes * 2 * 110 // 100 + s.local_job_reserve_bytes
            needed = min(needed, s.job_max_bytes) if s.job_max_bytes else needed
        admission.estimate.storage_bytes = needed
        connection.execute(t.job_admissions.update().where(t.job_admissions.c.job_id == job_id).values(
            record=admission.model_dump(mode="json")))
        try:
            self._check_storage(connection, now, needed, without=job_id)
        except StoreError as error:
            if error.code not in SPACE_ERRORS:
                raise
            freed = self._temporary(connection, now, without=job_id)
            try:
                self._check_storage(connection, now, needed, freed=freed, alone=True)
            except StoreError as lasting:
                return StoreError(lasting.code, f"This video needs about {gigabytes(needed)} of free space while it downloads, "
                    "and there is not enough. Delete videos or projects you no longer need, then press Retry.", 429, retryable=True)
            return StoreError(STORAGE_WAIT, f"This video needs about {gigabytes(needed)} of free space while it downloads.",
                              429, retryable=True)

    def needed_bytes(self, job_id):
        with self.repository.engine.connect() as connection:
            record = connection.execute(sa.select(t.job_admissions.c.record).where(t.job_admissions.c.job_id == job_id)).scalar_one()
        return JobAdmission.model_validate(record).estimate.storage_bytes

    def check_direct_storage(self, connection, now, record):
        # Under the lease writer lock. A nested render can already have media
        # on disk against its import reservation. It needs no second budget.
        from app.storage.resource_service import time_us
        leases = t.resource_leases.c
        if connection.execute(sa.select(leases.id).where(
                leases.execution_id == record.id, leases.resource.in_(("import", "render")),
                leases.lease_expires_us > time_us(now))).first():
            return
        self._check_storage(connection, now, self._direct_need(record.operation, record.max_generated_bytes))

    def _check_storage(self, connection, now, requested, *, additional_input_bytes=0, without=None, freed=0, alone=False):
        from app.storage.resource_service import ResourceService, time_us
        s = self.settings
        storage = requested if alone else requested + self._reserved(connection, without=without)
        if not alone and s.clip_output_retention_mode == "enforce":
            # Synchronous imports and renders have no job admission. Count
            # each live execution once, even when it owns both kinds of slot.
            leases = t.resource_leases.c
            executions = t.executions.c
            direct = sa.select(executions.record["operation"].as_string(), executions.record["max_generated_bytes"].as_integer()).where(
                executions.job_id.is_(None), executions.state == "active",
                sa.exists().where(leases.execution_id == executions.id,
                                  leases.owner_id == executions.owner_id,
                                  leases.resource.in_(("import", "render")),
                                  leases.lease_expires_us > time_us(now)))
            storage += sum(self._direct_need(*row) for row in connection.execute(direct))
        if s.local_max_storage_bytes:
            registered_bytes = sa.select(sa.func.coalesce(sa.func.sum(t.assets.c.record["size_bytes"].as_integer()), 0))
            if self.repository.database.retention_ready:
                journal = t.retention_objects
                registered_bytes = registered_bytes.where(~sa.exists().where(
                    journal.c.asset_id == t.assets.c.id, journal.c.state == "expired",
                    journal.c.expired_us.is_not(None)))
            registered = connection.execute(registered_bytes).scalar_one()
            stored = max(registered + additional_input_bytes, ResourceService(self.repository, s).stored_media_bytes())
            if max(0, stored - freed) + storage > s.local_max_storage_bytes:
                raise StoreError("job_storage_limit", "Stored media and job reservations exceed the configured storage limit.", 429, retryable=True)
        if shutil.disk_usage(self.repository.store.root).free + freed < storage + s.import_disk_reserve_bytes:
            raise StoreError("job_disk_capacity", "Not enough free disk space remains for this job's reservation.", 429, retryable=True)

    def check_spending(self, connection, expected_cost, *, exclude_execution_id=None):
        s = self.settings
        if s.local_spend_limit_microunits:
            if expected_cost is None:
                raise StoreError("spending_estimate_required", "Set a local job cost reservation before using the configured spending limit.", 422)
            admissions = [JobAdmission.model_validate(row) for row in connection.execute(sa.select(t.job_admissions.c.record)).scalars()]
            by_job = {}
            for record in connection.execute(sa.select(t.provider_calls.c.record)).scalars():
                call = ProviderCall.model_validate(record)
                by_job.setdefault(call.job_id, []).append(call)
            amounts = [self._costs(a, by_job.pop(a.job_id, []), s.local_currency) for a in admissions]
            amounts += [self._costs(None, calls, s.local_currency) for calls in by_job.values()]
            from app.storage.resource_service import ResourceService
            query = sa.select(t.executions.c.record).where(t.executions.c.job_id.is_(None))
            if exclude_execution_id:
                query = query.where(t.executions.c.id != exclude_execution_id)
            for value in connection.execute(query).scalars():
                execution = ExecutionUsage.model_validate(value)
                calls = [ExecutionCall.model_validate(record) for record in connection.execute(sa.select(t.execution_calls.c.record)
                    .where(t.execution_calls.c.execution_id == execution.id)).scalars()]
                amounts.append(self._costs(ResourceService.cost_admission(execution), calls, s.local_currency))
            if any(a[3] for a in amounts):
                raise StoreError("spending_history_unpriced", "Earlier provider use has no cost reservation or reported price. Review that use before admitting more spending.", 429)
            if sum(a[0] + a[1] for a in amounts) + expected_cost > s.local_spend_limit_microunits:
                raise StoreError("spending_limit", "Provider use and cost reservations reach the configured local spending limit.", 429)

    def reserve(self, connection, job, estimate, created_us):
        admission = JobAdmission(job_id=job.id, client_id=job.client_id, estimate=estimate, created_at=job.created_at)
        connection.execute(t.job_admissions.insert().values(job_id=job.id, client_id=job.client_id, state="reserved",
            created_us=created_us, record=admission.model_dump(mode="json")))

    def release(self, connection, job_id, now):
        record = connection.execute(sa.select(t.job_admissions.c.record).where(t.job_admissions.c.job_id == job_id)).scalar_one_or_none()
        if record:
            admission = JobAdmission.model_validate(record)
            if admission.state == "reserved":
                admission.state, admission.released_at = "released", now
                connection.execute(t.job_admissions.update().where(t.job_admissions.c.job_id == job_id)
                    .values(state="released", record=admission.model_dump(mode="json")))

    def reactivate(self, connection, job, now):
        row = connection.execute(sa.select(t.job_admissions.c.record).where(t.job_admissions.c.job_id == job.id)).scalar_one_or_none()
        if row is None:
            raise StoreError("job_not_managed", "This job has no managed admission to retry.", 409)
        admission = JobAdmission.model_validate(row)
        self.check(connection, admission.estimate, now, retry_job_id=job.id)
        admission.state, admission.released_at = "reserved", None
        connection.execute(t.job_admissions.update().where(t.job_admissions.c.job_id == job.id)
            .values(state="reserved", record=admission.model_dump(mode="json")))
