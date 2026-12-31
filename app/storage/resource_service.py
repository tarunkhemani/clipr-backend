"""Cross-process capacity leases and measured, revision-independent job budgets.

Only explicit operations start a monitor. Threads performing a remote request
remain joined and keep their capacity lease until the adapter returns; a local
deadline never implies that a remote request or charge was undone.
"""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from functools import wraps
import os
from pathlib import Path
import shutil
import stat
import threading
import time
from types import SimpleNamespace

import sqlalchemy as sa

from app.core.settings import get_settings
from app.core.observability import committed_logs, current_trace_id, log_event, trace_scope
from app.domain.base import new_id, utc_now
from app.domain.execution import ExecutionCall, ExecutionUsage, ResourceStatus
from app.domain.records import Asset
from app.domain.youtube import SOURCE_PROVIDERS
from app.storage import tables as t
from app.storage.database import begin_writing, is_busy, patient_writes
from app.storage.repository import StoreError

_execution = ContextVar("clipr_execution", default=None)
_held_capacity = ContextVar("clipr_held_capacity", default=())
_writer_connection = ContextVar("clipr_writer_connection", default=None)
MEDIA_DIRECTORIES = ("uploads", "downloads", "clips", "shorts", "tmp")
# Files are counted again this often while a step runs, and always before a file is added or published.
COUNT_SECONDS = 1.0
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def time_us(value):
    delta = value - EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def current_execution():
    return _execution.get()


def measured(function, *args, patience=2.0):
    """Windows refuses access to a file for a moment while it is being deleted or scanned.

    That says nothing about the job, so ask again. A lasting refusal is still an error.
    """
    deadline = time.monotonic() + patience
    while True:
        try:
            return function(*args)
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(.02)


@contextmanager
def storage_transaction(connection):
    token = _writer_connection.set(connection)
    try:
        yield
    finally:
        _writer_connection.reset(token)


def check_execution(*, persist=True):
    context = current_execution()
    if context is not None:
        context.check(persist=persist)


def execution_timeout(default):
    context = current_execution()
    return min(default, context.remaining()) if context is not None else default


def before_write(path, size):
    context = current_execution()
    if context is not None:
        context.track(path)
        context.check(additional_bytes=size, force=True)


@contextmanager
def capacity(resource, *, key="", busy_code=None):
    context = current_execution()
    if context is None:
        yield
    else:
        with context.capacity(resource, key=key, busy_code=busy_code):
            yield


class ResourceService:
    def __init__(self, repository, settings=None, clock=utc_now):
        self.repository, self.engine, self.store = repository, repository.engine, repository.store
        self.settings, self.clock = settings or get_settings(), clock

    @contextmanager
    def transaction(self):
        with committed_logs(), self.engine.connect() as connection:
            begin_writing(connection)
            try:
                yield connection
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def _record(self, connection, execution_id):
        row = connection.execute(sa.select(t.executions).where(t.executions.c.id == execution_id)).mappings().one_or_none()
        if row is None:
            raise StoreError("execution_missing", "Execution record not found.", 404)
        return ExecutionUsage.model_validate(row["record"]), row

    def _new(self, connection, execution_id, operation, now, *, job_id=None, timeout=None):
        s = self.settings
        if timeout is None:
            timeout = s.youtube_job_timeout_seconds if operation == "youtube_import" else s.job_timeout_seconds
        if job_id is None and operation == "youtube_import":
            timeout = min(timeout, s.youtube_download_timeout_seconds + s.youtube_validation_timeout_seconds)
        elif job_id is None and operation == "import":
            timeout = min(timeout, s.import_timeout_seconds)
        record = ExecutionUsage(id=execution_id, job_id=job_id, operation=operation, started_at=now,
            deadline_at=now + timedelta(seconds=timeout), timeout_seconds=timeout,
            max_generated_bytes=s.job_max_bytes, max_provider_calls=s.job_max_provider_calls, currency=s.local_currency)
        connection.execute(t.executions.insert().values(id=record.id, job_id=job_id, state="active",
            deadline_us=time_us(record.deadline_at), record=record.model_dump(mode="json")))
        return record

    def ensure_job(self, connection, job, now, *, plan=None):
        existing = connection.execute(sa.select(t.executions.c.record).where(t.executions.c.id == job.id)).scalar_one_or_none()
        if existing:
            return ExecutionUsage.model_validate(existing)
        timeout = self.settings.job_timeout_seconds
        if plan and plan.workflow == "clip_extraction":
            ceiling = self.settings.youtube_job_timeout_seconds
            url = plan.parameters.get("url")
            device_file = plan.parameters.get("file_mode") == "automatic" and not url
            source_id = plan.parameters.get("source_asset_id")
            if url and source_id is None:
                timeout = ceiling
            elif source_id and (url or device_file):
                record = connection.execute(sa.select(t.assets.c.record).where(t.assets.c.id == source_id)).scalar_one_or_none()
                if record:
                    asset = Asset.model_validate(record)
                    if device_file:
                        same_source = asset.provenance.origin == "upload"
                    else:
                        same_source = asset.provenance.source_identity == url and (
                            asset.provenance.origin == "upload" or asset.provenance.provider in SOURCE_PROVIDERS)
                    if asset.metadata.kind == "video" and same_source:
                        duration = ((asset.metadata.duration_us or 0) + 999_999) // 1_000_000
                        timeout = min(ceiling, max(timeout, duration, self.settings.saved_youtube_job_min_seconds))
        return self._new(connection, job.id, job.kind, now, job_id=job.id, timeout=timeout)

    def bind(self, context):
        now = self.clock()
        with self.transaction() as connection:
            if context.job_id:
                record, _ = self._record(connection, context.id)
            else:
                record = self._new(connection, context.id, context.operation, now)
            connection.execute(t.executions.update().where(t.executions.c.id == context.id).values(
                owner_id=context.owner_id, lease_expires_us=time_us(now + timedelta(seconds=self.settings.worker_lease_seconds))))
            paths = connection.execute(sa.select(t.execution_paths).where(t.execution_paths.c.execution_id == context.id)).mappings().all()
        return record, {row["path"]: row["directory"] for row in paths}

    def _owns(self, connection, context):
        record, row = self._record(connection, context.id)
        if row["owner_id"] != context.owner_id or (row["lease_expires_us"] or 0) <= time_us(self.clock()):
            raise StoreError("resource_lease_lost", "This execution no longer owns its resource lease.", 503, retryable=True)
        return record

    def _save_paths(self, connection, context):
        saved = set(connection.execute(sa.select(t.execution_paths.c.path).where(t.execution_paths.c.execution_id == context.id)).scalars())
        for path, directory in context.paths.copy().items():
            if path not in saved:
                connection.execute(t.execution_paths.insert().values(execution_id=context.id, path=path, directory=directory))

    def _statistics(self, record, context, now):
        record.generated_bytes = context.generated_bytes
        record.peak_generated_bytes = max(record.peak_generated_bytes, context.peak_bytes)
        record.elapsed_us = max(record.elapsed_us, max(0, time_us(now) - time_us(record.started_at)))
        return record

    def save_statistics(self, context):
        writer = _writer_connection.get()
        with (self.transaction() if writer is None else nullcontext(writer)) as connection:
            record = self._owns(connection, context)
            self._statistics(record, context, self.clock())
            self._save_paths(connection, context)
            connection.execute(t.executions.update().where(t.executions.c.id == context.id).values(record=record.model_dump(mode="json")))

    def heartbeat(self, context):
        with self.transaction() as connection:
            self._owns(connection, context)
            expires = time_us(self.clock() + timedelta(seconds=self.settings.worker_lease_seconds))
            # Expired resource ownership cannot be resurrected, even if this
            # process wakes up after another process has reclaimed capacity.
            leases = connection.execute(sa.select(t.resource_leases.c.lease_expires_us).where(
                t.resource_leases.c.execution_id == context.id, t.resource_leases.c.owner_id == context.owner_id)).scalars().all()
            if any(value <= time_us(self.clock()) for value in leases):
                raise StoreError("resource_lease_lost", "An execution resource lease expired.", 503, retryable=True)
            connection.execute(t.executions.update().where(t.executions.c.id == context.id).values(lease_expires_us=expires))
            connection.execute(t.resource_leases.update().where(t.resource_leases.c.execution_id == context.id,
                t.resource_leases.c.owner_id == context.owner_id).values(lease_expires_us=expires))

    def _reconcile(self, connection):
        now = self.clock()
        stale = connection.execute(sa.select(t.executions).where(t.executions.c.job_id.is_(None),
            t.executions.c.state == "active", t.executions.c.lease_expires_us <= time_us(now))).mappings().all()
        for row in stale:
            record = ExecutionUsage.model_validate(row["record"])
            record.state, record.finished_at = "interrupted", now
            connection.execute(t.executions.update().where(t.executions.c.id == record.id).values(
                state=record.state, owner_id=None, lease_expires_us=None, record=record.model_dump(mode="json")))
            for value in connection.execute(sa.select(t.execution_calls.c.record).where(t.execution_calls.c.execution_id == record.id)).scalars().all():
                call = ExecutionCall.model_validate(value)
                if call.outcome == "pending":
                    call.outcome, call.error_code = "unknown", "provider_outcome_unknown"
                    connection.execute(t.execution_calls.update().where(t.execution_calls.c.id == call.id).values(record=call.model_dump(mode="json")))
        connection.execute(t.resource_leases.delete().where(t.resource_leases.c.lease_expires_us <= time_us(now)))

    def acquire(self, context, resource, key):
        limit = {"render": self.settings.render_concurrency, "provider": self.settings.provider_concurrency,
                 "import": self.settings.import_concurrency, "cache": 1}[resource]
        with self.transaction() as connection:
            self._reconcile(connection)
            record = self._owns(connection, context)
            active = connection.execute(sa.select(t.resource_leases.c.capacity).where(
                t.resource_leases.c.resource == resource, t.resource_leases.c.key == key)).scalars().all()
            effective = min([limit, *active])
            if len(active) >= effective:
                return None
            if (not context.job_id and resource in {"import", "render"}
                    and self.settings.clip_output_retention_mode == "enforce"):
                from app.storage.admission_service import AdmissionService
                AdmissionService(self.repository, self.settings).check_direct_storage(connection, self.clock(), record)
            lease_id = new_id()
            connection.execute(t.resource_leases.insert().values(id=lease_id, execution_id=context.id,
                owner_id=context.owner_id, resource=resource, key=key, capacity=limit,
                lease_expires_us=time_us(self.clock() + timedelta(seconds=self.settings.worker_lease_seconds))))
            return lease_id

    def release(self, context, lease_id):
        with self.transaction() as connection:
            connection.execute(t.resource_leases.delete().where(t.resource_leases.c.id == lease_id,
                t.resource_leases.c.owner_id == context.owner_id))

    def waiting(self, context, resource):
        with self.transaction() as connection:
            record = self._owns(connection, context)
            record.waiting_for = resource
            connection.execute(t.executions.update().where(t.executions.c.id == context.id).values(record=record.model_dump(mode="json")))

    def path_size(self, path, directory=False):
        path = self.store.check(path)
        try:
            info = path.stat()
        except FileNotFoundError:
            return 0
        if not directory:
            return info.st_size if path.is_file() else 0
        total, pending = 0, [path]
        while pending:
            parent = pending.pop()
            try:
                entries = list(os.scandir(parent))
            except FileNotFoundError:
                continue
            for entry in entries:
                try:
                    info = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                    raise StoreError("unsafe_storage_path", "Linked media storage paths are not supported.", 503)
                if stat.S_ISDIR(info.st_mode):
                    pending.append(Path(entry.path))
                elif stat.S_ISREG(info.st_mode):
                    # Windows DirEntry caches FindFirstFile metadata, including
                    # a size that can stay unchanged while a writer is open.
                    # os.stat opens the file for fresh handle-based metadata.
                    try:
                        total += Path(entry.path).stat(follow_symlinks=False).st_size
                    except FileNotFoundError:
                        pass  # Atomic publication/owned cleanup moved this file.
        return total

    def stored_media_bytes(self):
        return sum(self.path_size(self.store.root / name, directory=True) for name in MEDIA_DIRECTORIES)

    def owned_bytes(self, paths):
        entries = {Path(key): directory for key, directory in paths.items()}
        directories = {path for path, directory in entries.items() if directory}
        checked_parents = set()
        total = 0
        for key, directory in entries.items():
            if not directories.isdisjoint(key.parents):
                continue  # The enclosing directory accounts for these bytes.
            path = self.store.root / key
            # Completed frame samples leave their attempt paths in the journal.
            # Validate their shared parent once per scan. lstat also finds dangling
            # links, so every present entry still goes through the full path check.
            if path.parent not in checked_parents:
                checked_parents.add(self.store.check(path.parent))
            try:
                path.lstat()
            except FileNotFoundError:
                continue
            total += self.path_size(path, directory)
        return total

    def check_job(self, connection, job_id, *, storage=True):
        row = connection.execute(sa.select(t.executions.c.record).where(t.executions.c.job_id == job_id)).scalar_one_or_none()
        if not row:
            return  # Pre-migration records have no invented execution history.
        record = ExecutionUsage.model_validate(row)
        if self.clock() >= record.deadline_at:
            raise StoreError("job_time_limit", "This job exceeded its execution deadline. Completed earlier work is preserved.", 408)
        if storage and record.max_generated_bytes:
            paths = {r["path"]: r["directory"] for r in connection.execute(sa.select(t.execution_paths).where(
                t.execution_paths.c.execution_id == record.id)).mappings()}
            if measured(self.owned_bytes, paths) > record.max_generated_bytes:
                raise StoreError("job_storage_budget", "This job exceeded its generated-media budget. Original assets are preserved.", 413)

    def extend_deadline(self, connection, job_id, duration_us):
        """Time spent waiting for something outside Clipr does not use up the job's own time."""
        record, _ = self._record(connection, job_id)
        record.deadline_at += timedelta(microseconds=max(0, duration_us))
        connection.execute(t.executions.update().where(t.executions.c.id == record.id).values(
            deadline_us=time_us(record.deadline_at), record=record.model_dump(mode="json")))
        return record

    def finish_job(self, connection, job_id, state):
        row = connection.execute(sa.select(t.executions.c.record).where(t.executions.c.job_id == job_id)).scalar_one_or_none()
        if row:
            record = ExecutionUsage.model_validate(row)
            record.state = "cancelled" if state == "cancelled" else "completed" if state in {"completed", "partial"} else "failed"
            record.finished_at = self.clock()
            record.elapsed_us = max(record.elapsed_us, max(0, time_us(record.finished_at) - time_us(record.started_at)))
            connection.execute(t.executions.update().where(t.executions.c.id == record.id).values(
                state=record.state, record=record.model_dump(mode="json")))

    def reactivate_job(self, connection, job_id):
        self.check_job(connection, job_id)
        record, _ = self._record(connection, job_id)
        record.state, record.finished_at, record.waiting_for = "active", None, None
        connection.execute(t.executions.update().where(t.executions.c.id == job_id).values(
            state="active", record=record.model_dump(mode="json")))

    def close(self, context, failed):
        with self.transaction() as connection:
            record, row = self._record(connection, context.id)
            if row["owner_id"] != context.owner_id:
                return
            self._statistics(record, context, self.clock())
            self._save_paths(connection, context)
            if not context.job_id:
                record.state, record.finished_at = ("failed" if failed else "completed"), self.clock()
            record.waiting_for = None
            connection.execute(t.executions.update().where(t.executions.c.id == context.id).values(
                state=record.state, owner_id=None, lease_expires_us=None, record=record.model_dump(mode="json")))
            connection.execute(t.resource_leases.delete().where(t.resource_leases.c.execution_id == context.id,
                t.resource_leases.c.owner_id == context.owner_id))
            log_event("execution_closed", execution_id=record.id, operation=record.operation,
                outcome="failed" if failed else record.state, generated_bytes=record.generated_bytes,
                provider_calls=record.provider_call_count, duration_us=record.elapsed_us,
                estimated_cost_microunits=record.reserved_cost_microunits, currency=record.currency)

    @staticmethod
    def cost_admission(record):
        return SimpleNamespace(state="reserved" if record.state == "active" else "released",
            estimate=SimpleNamespace(provider_cost_microunits=record.reserved_cost_microunits))

    def provider_started(self, context, provider, model, units, unit):
        from app.storage.admission_service import AdmissionService
        with self.transaction() as connection:
            record = self._owns(connection, context)
            if record.provider_call_count >= record.max_provider_calls:
                context.abort(StoreError("provider_request_budget", "This execution reached its configured provider-request limit.", 429))
            if record.provider_call_count == 0 and not record.job_id:
                estimate = self.settings.local_job_cost_reserve_microunits or None
                try:
                    AdmissionService(self.repository, self.settings).check_spending(connection, estimate,
                        exclude_execution_id=context.id)
                except StoreError as error:
                    context.abort(error)
                record.reserved_cost_microunits = estimate
            else:
                try:
                    # Existing reservations already cover this execution.
                    # Newly reported overspending stops subsequent requests.
                    AdmissionService(self.repository, self.settings).check_spending(connection, 0)
                except StoreError as error:
                    context.abort(error)
            call = ExecutionCall(id=new_id(), execution_id=context.id, provider=provider, model=model,
                requested_input_units=units, input_unit=unit, started_at=self.clock())
            record.provider_call_count += 1
            connection.execute(t.execution_calls.insert().values(id=call.id, execution_id=context.id, record=call.model_dump(mode="json")))
            connection.execute(t.executions.update().where(t.executions.c.id == context.id).values(record=record.model_dump(mode="json")))
            log_event("execution_provider_started", execution_id=context.id, call_id=call.id,
                provider=call.provider, model=call.model, estimated_input_units=units, estimated_input_unit=unit,
                outcome="pending", price_state="unknown")
            return call

    def provider_finished(self, call_id, outcome, usage, error_code):
        # Late observations belong to the original request and grant no lease
        # ownership, job success, or artifact publication permission.
        with self.transaction() as connection:
            value = connection.execute(sa.select(t.execution_calls.c.record).where(t.execution_calls.c.id == call_id)).scalar_one()
            call = ExecutionCall.model_validate(value)
            if outcome not in {"completed", "failed", "unknown"}:
                raise ValueError("A provider observation needs a terminal or unknown outcome")
            if usage is not None and (usage.provider, usage.model) != (call.provider, call.model):
                raise ValueError("Usage must identify its original provider request")
            if usage is not None:
                usage = usage.model_copy(update={"call_id": call.id})
            if call.outcome not in {"pending", "unknown"}:
                if (call.outcome, call.usage, call.error_code) != (outcome, usage, error_code):
                    raise StoreError("provider_usage_conflict", "An immutable provider observation already exists.", 409)
                return call
            call.outcome, call.usage, call.error_code, call.finished_at = outcome, usage, error_code, self.clock()
            call = ExecutionCall.model_validate(call.model_dump(mode="json"))
            connection.execute(t.execution_calls.update().where(t.execution_calls.c.id == call_id).values(record=call.model_dump(mode="json")))
            log_event("execution_provider_observed", execution_id=call.execution_id, call_id=call.id,
                provider=call.provider, model=call.model, outcome=call.outcome, code=call.error_code,
                duration_us=max(0, time_us(call.finished_at) - time_us(call.started_at)),
                reported_input_units=usage.input_units if usage else None, reported_output_units=usage.output_units if usage else None,
                reported_unit=usage.unit if usage else None, reported_cost_microunits=usage.cost_microunits if usage else None,
                currency=usage.currency if usage else None, price_state="reported" if usage and usage.cost_microunits is not None else "unknown")
            return call

    def usage(self, execution_id, *, connection=None):
        from app.storage.admission_service import AdmissionService
        with (self.engine.connect() if connection is None else nullcontext(connection)) as connection:
            record, _ = self._record(connection, execution_id)
            record.calls = [ExecutionCall.model_validate(value) for value in connection.execute(sa.select(t.execution_calls.c.record)
                .where(t.execution_calls.c.execution_id == execution_id)
                .order_by(t.execution_calls.c.record["started_at"].as_string(), t.execution_calls.c.id)).scalars()]
            known, held, complete, _ = AdmissionService._costs(self.cost_admission(record), record.calls, record.currency)
            record.known_cost_microunits, record.held_cost_microunits = known, held
            record.cost_complete = record.state != "active" and complete
            if record.state == "active":
                record.elapsed_us = max(record.elapsed_us, max(0, time_us(self.clock()) - time_us(record.started_at)))
            return record

    def remaining_provider_requests(self, execution_id):
        with self.engine.connect() as connection:
            record, _ = self._record(connection, execution_id)
        return max(0, record.max_provider_calls - record.provider_call_count)

    def status(self):
        now = time_us(self.clock())
        with self.engine.connect() as connection:
            groups = dict(connection.execute(sa.select(t.resource_leases.c.resource, sa.func.count()).where(
                t.resource_leases.c.lease_expires_us > now).group_by(t.resource_leases.c.resource)).all())
            waiting = connection.execute(sa.select(sa.func.count()).select_from(t.jobs).where(
                t.jobs.c.record["waiting_for"].as_string().is_not(None), t.jobs.c.record["state"].as_string() == "running")).scalar_one()
            ids = connection.execute(sa.select(t.executions.c.id).where(t.executions.c.state == "active",
                t.executions.c.lease_expires_us > now).order_by(t.executions.c.id).limit(100)).scalars().all()
            active = [self.usage(execution_id, connection=connection) for execution_id in ids]
        return ResourceStatus(active_renders=groups.get("render", 0), active_provider_calls=groups.get("provider", 0),
            active_imports=groups.get("import", 0), waiting_jobs=waiting,
            stored_media_bytes=self.stored_media_bytes(), active_executions=active)


class ExecutionContext:
    def __init__(self, service, operation, *, job_id=None, owner_id=None, owner_check=None, on_wait=None):
        self.service, self.operation, self.job_id = service, operation, job_id
        self.id, self.owner_id = job_id or new_id(), owner_id or new_id()
        self.owner_check, self.on_wait = owner_check, on_wait
        self.paths, self.generated_bytes, self.peak_bytes = {}, 0, 0
        self.stored_bytes = 0
        self.failure, self.record, self.monitor = None, None, None
        self.async_import_lease = False
        self.lock, self.stopped = threading.RLock(), threading.Event()
        self.files_lock = threading.RLock()
        self.wait_lock = threading.Lock()
        self.last_saved = self.last_count = self.last_owner = float("-inf")
        self.waiters = {}

    def open(self):
        self.record, self.paths = self.service.bind(self)
        self.peak_bytes = self.record.peak_generated_bytes
        remaining = max(0, (self.record.deadline_at - self.service.clock()).total_seconds())
        self.monotonic_deadline = time.monotonic() + min(self.record.timeout_seconds, remaining)
        self.monitor = threading.Thread(target=self._monitor, name="clipr-execution-monitor", daemon=True)
        self.monitor.start()

    def _monitor(self):
        last_heartbeat = time.monotonic()
        while not self.stopped.wait(.1):
            asked = time.monotonic()
            try:
                # Keep an in-flight adapter's slot occupied even after its
                # deadline. It is released only once the adapter has unwound.
                if time.monotonic() - last_heartbeat >= self.service.settings.worker_heartbeat_seconds:
                    self.service.heartbeat(self)
                    last_heartbeat = asked
                if self.failure is None:
                    self.check()
            except Exception as error:
                if is_busy(error) and time.monotonic() - last_heartbeat < self.service.settings.worker_lease_seconds:
                    continue  # The claim is still good. Ask again.
                with self.lock:
                    self.failure = self.failure or error

    def remaining(self):
        if self.failure is not None:
            raise self.failure
        remaining = min(self.monotonic_deadline - time.monotonic(),
                        (self.record.deadline_at - self.service.clock()).total_seconds())
        if remaining <= 0:
            self.abort(StoreError("job_time_limit", "This execution exceeded its deadline. Completed earlier work is preserved.", 408))
        return remaining

    def abort(self, error):
        with self.lock:
            self.failure = self.failure or error
            failure = self.failure
        raise failure

    def track(self, path, *, directory=False):
        path = self.service.store.check(path)
        key = path.relative_to(self.service.store.root).as_posix()
        if not key or Path(key).parts[0] not in MEDIA_DIRECTORIES:
            raise StoreError("unsafe_storage_path", "Execution output must be inside media storage.", 503)
        with self.lock:
            self.paths[key] = self.paths.get(key, False) or directory

    def check(self, *, additional_bytes=0, force=False, persist=True, check_owner=True):
        with self.lock:
            self.remaining()
            paths = self.paths.copy()
        # Never hold the context mutex while acquiring SQLite's writer. Queue
        # publication already owns that writer and must be able to inspect a
        # budget while the monitor is waiting to save its own statistics.
        now = time.monotonic()
        if check_owner and self.owner_check and (force or now - self.last_owner >= .25):
            self.owner_check()
            self.last_owner = now
        storage_limit = self.service.settings.local_max_storage_bytes
        with self.files_lock:
            count = force or additional_bytes or now - self.last_count >= COUNT_SECONDS
            if count:
                self.generated_bytes = measured(self.service.owned_bytes, paths)
                if storage_limit:
                    self.stored_bytes = measured(self.service.stored_media_bytes)
                self.last_count = time.monotonic()
            generated, stored = self.generated_bytes, self.stored_bytes
        with self.lock:
            self.peak_bytes = max(self.peak_bytes, generated)
            save = persist and (force or now - self.last_saved >= .25)
            if save:
                self.last_saved = now
        if self.record.max_generated_bytes and generated + additional_bytes > self.record.max_generated_bytes:
            self.abort(StoreError("job_storage_budget", "This execution exceeded its generated-media budget. Original assets are preserved.", 413))
        if storage_limit and (generated or additional_bytes) and stored + additional_bytes > storage_limit:
            self.abort(StoreError("execution_storage_limit", "Media storage reached the configured local byte limit.", 413))
        if (generated or additional_bytes) and shutil.disk_usage(self.service.store.root).free < additional_bytes + self.service.settings.import_disk_reserve_bytes:
            self.abort(StoreError("execution_disk_capacity", "Free disk space reached the configured media reserve.", 429, retryable=True))
        if save:
            try:
                with patient_writes(0):
                    self.service.save_statistics(self)
            except sa.exc.OperationalError as error:
                # These counts are saved again shortly. The heartbeat decides whether the claim is lost.
                if not is_busy(error):
                    raise

    @contextmanager
    def capacity(self, resource, *, key="", busy_code=None):
        thread_id = threading.get_ident()
        held = _held_capacity.get()
        reentrant = resource != "provider" and any(execution_id == self.id and category == resource and item_key == key and
            (owner_thread == thread_id or resource == "import") for execution_id, category, item_key, owner_thread in held)
        if (resource == "import" and self.async_import_lease) or reentrant:
            self.check()
            yield
            return
        waiting = False
        try:
            while True:
                self.check(force=not waiting)
                lease_id = self.service.acquire(self, resource, key)
                if lease_id is not None:
                    break
                if not self.job_id and not (resource == "render" and self.operation in {"import", "youtube_import", "scene_assets"}):
                    raise StoreError(busy_code or f"{resource}_busy", f"Waiting for {resource} capacity. Retry after the active operation finishes.", 429, retryable=True)
                if not waiting:
                    self._waiting(resource, 1)
                    waiting = True
                self.stopped.wait(min(.1, self.remaining()))
        finally:
            if waiting:
                try:
                    self._waiting(resource, -1)
                except StoreError:
                    pass  # Failure/recovery clears a lost attempt's wait state.
        token = _held_capacity.set((*held, (self.id, resource, key, thread_id)))
        try:
            yield
        finally:
            _held_capacity.reset(token)
            self.service.release(self, lease_id)

    def _waiting(self, resource, change):
        with self.wait_lock:
            with self.lock:
                self.waiters[resource] = max(0, self.waiters.get(resource, 0) + change)
                value = next((name for name, count in self.waiters.items() if count), None)
            self.service.waiting(self, value)
            if self.on_wait:
                self.on_wait(value)

    def close(self, failed=False):
        self.stopped.set()
        if self.monitor:
            self.monitor.join(timeout=self.service.settings.worker_heartbeat_seconds + 1)
        with self.files_lock:
            self.generated_bytes = measured(self.service.owned_bytes, self.paths.copy())
        self.service.close(self, failed or self.failure is not None)


@contextmanager
def install_execution(context):
    token = _execution.set(context)
    try:
        yield context
    finally:
        _execution.reset(token)


@contextmanager
def operation(repository, name, *, settings=None, job_id=None, owner_id=None, owner_check=None,
              on_wait=None, clock=utc_now, check_on_exit=True):
    previous = current_execution()
    if previous is not None:
        if previous.service.store.root != repository.store.root:
            raise StoreError("execution_storage_mismatch", "Nested operations must use the same data root.", 503)
        previous.check()
        yield previous
        return
    context = ExecutionContext(ResourceService(repository, settings, clock), name, job_id=job_id,
        owner_id=owner_id, owner_check=owner_check, on_wait=on_wait)
    context.open()
    token = _execution.set(context)
    failed = False
    with trace_scope(current_trace_id() or context.owner_id, execution_id=context.id, operation=name):
        try:
            yield context
            if check_on_exit:
                context.check(force=True)
        except BaseException:
            failed = True
            raise
        finally:
            _execution.reset(token)
            try:
                context.close(failed)
            except Exception:
                if not failed:
                    raise


def bounded_operation(name, *, resource=None, busy_code=None):
    def decorate(function):
        @wraps(function)
        def run(self, *args, **kwargs):
            with operation(self.repository, name):
                with capacity(resource, busy_code=busy_code) if resource else nullcontext():
                    return function(self, *args, **kwargs)
        return run
    return decorate
