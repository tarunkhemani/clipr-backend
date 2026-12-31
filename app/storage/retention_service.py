"""Worker-only expiry based on immutable references and persisted file ownership.

The irreversible decision and a checked file manifest commit before any unlink.
Recovery rechecks ownership, references, leases and remaining file identities.
Only scoped provider downloads can expire with a Clips job. Uploads stay protected.
"""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
import os
import re
import stat
import time

import sqlalchemy as sa

from app.core.observability import log_event
from app.core.settings import get_settings
from app.domain.base import new_id, utc_now
from app.domain.records import Asset
from app.domain.retention import AssetLifecycle, RetentionStatus
from app.domain.youtube import SOURCE_PROVIDERS
from app.media.errors import MediaError
from app.storage import tables as t
from app.storage.database import begin_writing
from app.storage.repository import StoreError
from app.storage.resource_service import ResourceService, time_us

TERMINAL = {"completed", "partial", "failed", "cancelled", "interrupted"}
MEDIA = {"uploads", "downloads", "clips", "shorts", "tmp"}
MAX_MANIFEST_FILES = 10_000
UNLINK_BATCH = 128
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def from_us(value):
    return EPOCH + timedelta(microseconds=value) if value is not None else None


def lifecycle(repository, connection, asset_id):
    # Deliberate pre-migration fixtures keep their original read/import contract.
    if not getattr(repository.database, "retention_ready", False):
        return None
    return connection.execute(sa.select(t.retention_objects).where(
        t.retention_objects.c.asset_id == asset_id)).mappings().one_or_none()


def output_expired(connection, job_id, settings, now):
    if settings.clip_output_retention_mode != "enforce":
        return False
    windows = t.clip_output_windows
    deadline = connection.scalar(sa.select(windows.c.expires_us).where(
        windows.c.job_id == job_id, windows.c.mode == "enforce"))
    return deadline is not None and time_us(now) >= deadline


def assert_output_current(connection, job_id, settings, now):
    if output_expired(connection, job_id, settings, now):
        raise StoreError("asset_expired", "These results have expired. Start a new job from the saved video.", 410)


def assert_available(repository, connection, asset_id):
    entry = lifecycle(repository, connection, asset_id)
    if entry is not None and entry["state"] in {"deleting", "expired"}:
        raise StoreError("asset_expired", "This file has expired under the local retention policy. Reimport the media to use it again.", 410)
    return entry


class RetentionService:
    def __init__(self, repository, settings=None, clock=utc_now):
        self.repository, self.engine, self.store = repository, repository.engine, repository.store
        self.settings, self.clock = settings or get_settings(), clock

    @contextmanager
    def transaction(self):
        with self.engine.connect() as connection:
            begin_writing(connection)
            try:
                yield connection
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def _relative_path(self, key, directory=False):
        parsed = PurePosixPath(key)
        if (not key or "\\" in key or ":" in key or parsed.is_absolute()
                or any(part in {"", ".", ".."} for part in key.split("/"))
                or len(parsed.parts) < 2 or parsed.parts[0] not in MEDIA):
            raise StoreError("unsafe_retention_path", "Cleanup refused an invalid owned-media path.", 503)
        if directory and (len(parsed.parts) != 2 or parsed.parts[0] != "tmp"
                or not re.fullmatch(r"[0-9a-f]{32}", parsed.parts[1])):
            raise StoreError("unsafe_retention_path", "Cleanup can only remove a generated temporary directory.", 503)
        return parsed

    def _path(self, key, directory=False):
        return self.store.check(self.store.root / self._relative_path(key, directory))

    def _expired_outputs(self, connection, jobs, assets, now):
        """Only the exact publications of terminal, opted-in jobs lose protection."""
        from app.storage.asset_service import CAPTION_SIDECAR_VALIDATOR_VERSION, PLAYBACK_VALIDATOR_VERSION

        by_job, by_export, due, held = {}, {}, {}, set()
        links, windows = t.clip_output_links, t.clip_output_windows
        rows = connection.execute(sa.select(links, windows.c.mode, windows.c.expires_us,
            windows.c.policy_version).select_from(links.join(windows)))
        for row in rows:
            aid = row.asset_id
            job = jobs.get(row.job_id)
            if (self.settings.clip_output_retention_mode != "enforce" or row.mode != "enforce"
                    or row.policy_version not in (1, 2) or row.expires_us is None or row.expires_us > now
                    or not job or job["state"] not in {"completed", "partial"}
                    or job["kind"] not in {"clip_extraction", "preview", "export"}
                    or (row.export_id and row.export_id not in job["export_ids"]) or aid not in assets):
                held.add(aid)
                continue
            asset, key = assets[aid]
            # Extraction publishes under the render attempt. Timeline renders
            # and playback derivatives publish directly under clips/.
            direct = key.startswith("clips/") and key.count("/") == 1
            attempt_file = job["kind"] == "clip_extraction" and any(
                re.fullmatch(rf"clips/{re.escape(attempt['id'])}/{re.escape(row.job_id)}_clip[0-9]+\.mp4", key)
                for stage in job["stages"] if stage["name"] == "render" for attempt in stage["attempts"])
            if (asset.retain_original or asset.provenance.origin != "derived"
                    or not (direct or attempt_file)
                    or (asset.metadata.kind == "data" and asset.validator_version not in {
                        CAPTION_SIDECAR_VALIDATOR_VERSION, PLAYBACK_VALIDATOR_VERSION})):
                held.add(aid)
                continue
            by_job.setdefault(row.job_id, set()).add(aid)
            if row.export_id:
                by_export.setdefault(row.export_id, set()).add(aid)
            due[aid] = max(due.get(aid, 0), row.expires_us)
        return by_job, by_export, due, held

    def _expired_imports(self, connection, jobs, assets, now, expired, due):
        """Group a new URL download with its source-specific analysis files."""
        groups = {}
        if self.settings.clip_output_retention_mode != "enforce":
            return groups
        windows, queue = t.clip_output_windows, t.job_queue
        rows = connection.execute(sa.select(windows.c.job_id, windows.c.expires_us,
            queue.c.payload, queue.c.results).select_from(windows.join(queue, windows.c.job_id == queue.c.job_id))
            .where(windows.c.mode == "enforce", windows.c.policy_version == 2, windows.c.expires_us <= now))
        consumers = {}
        for row in rows:
            job = jobs[row.job_id]
            params = row.payload["parameters"]
            imported = row.results.get("import", {})
            source = imported.get("data", {}).get("source_asset_id")
            if (job["kind"] != "clip_extraction" or job["state"] not in {"completed", "partial", "failed"}
                    or source not in assets or imported.get("artifact_ids") != [source]):
                continue
            asset, key = assets[source]
            provenance = asset.provenance
            if (provenance.origin != "provider" or provenance.provider not in SOURCE_PROVIDERS
                    or asset.metadata.kind != "video" or not params.get("url")
                    or provenance.source_identity != params["url"]
                    or not re.fullmatch(rf"uploads/{source}\.[a-zA-Z0-9]+", key)):
                continue
            consumers.setdefault(source, {})[row.job_id] = row.expires_us
            # A saved-source retry must never opt an older library file into deletion.
            if not params.get("source_asset_id") and asset.created_at >= datetime.fromisoformat(job["created_at"]):
                groups[source] = {source}
        if not groups:
            return groups
        for table, columns in ((t.speech_analyses, ("raw_response_asset_id",)),
                               (t.analysis_proxies, ("proxy_asset_id", "frame_map_asset_id"))):
            for row in connection.execute(sa.select(table).where(table.c.source_asset_id.in_(groups))).mappings():
                source = row["source_asset_id"]
                for column in columns:
                    aid = row[column]
                    if aid not in assets:
                        continue
                    asset, key = assets[aid]
                    if (asset.provenance.origin in {"provider", "derived"}
                            and asset.provenance.parent_asset_ids == [source]
                            and key in {f"uploads/{aid}.bin", f"uploads/{aid}.mp4", f"uploads/{aid}.json"}):
                        groups[source].add(aid)
        from app.storage.asset_service import SHOT_MAP_VALIDATOR_VERSION
        for aid, (asset, key) in assets.items():
            parents = asset.provenance.parent_asset_ids
            if (asset.validator_version == SHOT_MAP_VALIDATOR_VERSION and asset.provenance.origin == "derived"
                    and key == f"uploads/{aid}.json" and parents and parents[0] in groups
                    and set(parents) <= groups[parents[0]]):
                groups[parents[0]].add(aid)
        for source, members in groups.items():
            for job_id, deadline in consumers[source].items():
                expired.setdefault(job_id, set()).update(members)
            for aid in members:
                due[aid] = max(consumers[source].values())
        return groups

    def _graph(self, connection):
        now = time_us(self.clock())
        assets = {row["id"]: (Asset.model_validate(row["record"]), row["storage_key"])
            for row in connection.execute(sa.select(t.assets)).mappings()}
        keys = {key: aid for aid, (_, key) in assets.items()}
        jobs = {row["id"]: row["record"] for row in connection.execute(sa.select(t.jobs)).mappings()}
        expired, exports, due, protected = self._expired_outputs(connection, jobs, assets, now)
        groups = self._expired_imports(connection, jobs, assets, now, expired, due)
        imports = set().union(*groups.values())
        from app.storage.asset_service import PLAYBACK_VALIDATOR_VERSION
        disposable_recipes = {}
        for alias in connection.execute(sa.select(t.aliases).where(t.aliases.c.kind == "playback_recipe")):
            if alias.legacy_id not in due:
                continue
            recipe, key = assets[alias.asset_id]
            if (recipe.validator_version == PLAYBACK_VALIDATOR_VERSION and not recipe.retain_original
                    and recipe.provenance.origin == "derived" and key == f"clips/{alias.asset_id}.json"
                    and groups.keys() & set(recipe.provenance.parent_asset_ids)):
                disposable_recipes[alias.asset_id] = alias.legacy_id
                due[alias.asset_id] = due[alias.legacy_id]
        for aid, (asset, _) in assets.items():
            if aid in imports:
                continue
            if (asset.retain_original or asset.provenance.origin != "derived"
                    or (asset.metadata.kind == "data" and aid not in due)):
                protected.add(aid)

        def references(value, historical=()):
            if isinstance(value, str):
                if value in assets and value not in historical:
                    protected.add(value)
            elif isinstance(value, dict):
                for child in value.values():
                    references(child, historical)
            elif isinstance(value, list):
                for child in value:
                    references(child, historical)

        # A review keeps the output's identity. An actual timeline input or
        # ordinary library attachment still needs its bytes in every revision.
        identities = {}
        historical_inputs = {}
        for job_id, members in expired.items():
            inputs = historical_inputs.setdefault(jobs[job_id]["project_id"], set())
            inputs.update(members & imports)
            inputs.update(recipe for recipe, output in disposable_recipes.items() if output in members)
        active_projects = {job["project_id"] for job in jobs.values() if job["state"] not in TERMINAL}
        for row in connection.execute(sa.select(t.revision_assets)):
            if row.project_id not in active_projects and row.asset_id in historical_inputs.get(row.project_id, ()):
                continue
            if row.asset_id in due and row.asset_id not in protected:
                key = (row.project_id, row.revision)
                if key not in identities:
                    revision = self.repository._revision(connection, *key)
                    identities[key] = self.repository.output_identities(revision.snapshot)
                owner = identities[key].get(row.asset_id)
                if row.asset_id in expired.get(owner, ()):
                    continue
            protected.add(row.asset_id)
        recipes = {}
        for alias in connection.execute(sa.select(t.aliases)):
            if alias.kind == "clip" and alias.asset_id in expired.get(alias.legacy_id, ()):
                continue
            if alias.kind in {"playback", "playback_clip_rate_v1"} and alias.asset_id in due and alias.legacy_id in due:
                continue
            if alias.kind == "playback_recipe" and alias.legacy_id in due:
                if alias.asset_id in disposable_recipes:
                    continue
                recipes[alias.asset_id] = alias.legacy_id
            protected.add(alias.asset_id)
        for job_id, value in jobs.items():
            references(value, expired.get(job_id, ()))
        for row in connection.execute(sa.select(t.exports.c.id, t.exports.c.record)):
            references(row.record, exports.get(row.id, ()))
        for table in (t.analysis_proxies, t.speech_analyses):
            for row in connection.execute(sa.select(table.c.source_asset_id, table.c.record)):
                references(row.record, groups.get(row.source_asset_id, ()))
        for table in (t.narrations, t.scene_assets):
            for value in connection.execute(sa.select(table.c.record)).scalars():
                references(value)
        for row in connection.execute(sa.select(t.job_queue.c.job_id, t.job_queue.c.payload, t.job_queue.c.results)):
            historical = imports.intersection(expired.get(row.job_id, ()))
            references(row.payload, historical)
            for stage, result in row.results.items():
                references(result, expired.get(row.job_id, ()) if stage == "render" else historical)
        cache = t.artifact_cache
        for row in connection.execute(sa.select(t.artifact_cache_assets.c.asset_id, cache.c.namespace,
                cache.c.scope, cache.c.record_id).join(cache).where(
            ~sa.exists(sa.select(t.artifact_cache_rejections.c.cache_id).where(
                t.artifact_cache_rejections.c.cache_id == t.artifact_cache_assets.c.cache_id)))):
            if row.asset_id in imports and row.namespace in {"speech", "proxy", "shot_map", "creation", "preview", "export"}:
                continue
            if row.namespace == "creation" and row.asset_id == row.record_id and row.asset_id in expired.get(row.scope, ()):
                continue
            if row.namespace in {"preview", "export"} and row.asset_id in exports.get(row.record_id, ()):
                continue
            protected.add(row.asset_id)
        pending = list(protected)
        while pending:
            aid = pending.pop()
            if aid not in assets:
                continue
            asset = assets[aid][0]
            parents = [*asset.provenance.parent_asset_ids,
                asset.metadata.normalized_asset_id, asset.metadata.frame_timestamps_asset_id]
            for parent in parents:
                # Recipes recreate from sources. Their output ID is provenance.
                if parent and parent == recipes.get(aid):
                    continue
                if parent and parent not in protected:
                    protected.add(parent)
                    pending.append(parent)
        for members in groups.values():
            if members & protected:
                protected.update(members)
        executions = {row["id"]: row for row in connection.execute(sa.select(t.executions)).mappings()}
        paths = list(connection.execute(sa.select(t.execution_paths)).mappings())
        busy = self._busy(connection, now)
        downloads = set(connection.execute(sa.select(t.download_leases.c.asset_id).where(
            t.download_leases.c.lease_expires_us > now)).scalars())
        publishing = set()
        if self.repository.database.publishing_ready:
            publishing = set(connection.scalars(sa.select(t.publishing_files.c.asset_id).where(
                t.publishing_files.c.protected_until_us > now)))
        if self.repository.database.clip_posts_ready:
            # The clip a waiting post will copy.
            publishing |= set(connection.scalars(sa.select(t.clip_posts.c.media_asset_id).join(
                t.job_queue, t.job_queue.c.job_id == t.clip_posts.c.job_id).where(
                    t.job_queue.c.state.in_(("queued", "running")))))
        # These holds affect physical deletion only. They do not protect an
        # output's parents or extend any download deadline.
        return dict(assets=assets, keys=keys, protected=protected, jobs=jobs, due=due,
            executions=executions, paths=paths, busy=bool(busy), downloads=downloads, publishing=publishing)

    @staticmethod
    def _busy(connection, now):
        return any(connection.scalar(sa.select(sa.exists().where(table.c.lease_expires_us > now)))
                   for table in (t.executions, t.resource_leases, t.worker_slots))

    def _terminal_at(self, graph, execution_id):
        execution = graph["executions"].get(execution_id)
        if execution is None:
            return None
        if execution["job_id"]:
            job = graph["jobs"].get(execution["job_id"])
            if job is None or job["state"] not in TERMINAL:
                return None
            timestamp = job["updated_at"]
        else:
            if execution["state"] not in TERMINAL:
                return None
            timestamp = execution["record"].get("finished_at")
        # Never invent completion time for a damaged/old execution journal.
        if not isinstance(timestamp, str):
            return None
        try:
            finished = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError:
            return None
        return time_us(finished) if finished.tzinfo is not None else None

    def _event(self, connection, object_id, kind, code=None):
        connection.execute(t.retention_events.insert().values(object_id=object_id,
            kind=kind, created_us=time_us(self.clock()), code=code))

    def _schedule(self, connection, key, *, asset_id=None, execution_id=None, directory=False, eligible_us=None, deadline=None):
        row = connection.execute(sa.select(t.retention_objects).where(
            t.retention_objects.c.storage_key == key)).mappings().one_or_none()
        if row is not None and row["state"] != "retained":
            return
        eligible_us = eligible_us if eligible_us is not None else time_us(self.clock())
        values = dict(asset_id=asset_id, execution_id=execution_id, directory=directory,
            state="scheduled", eligible_us=eligible_us,
            expires_us=deadline if deadline is not None else eligible_us + self.settings.retention_grace_seconds * 1_000_000,
            error_code=None, owner_id=None, lease_expires_us=None)
        if row is None:
            object_id = new_id()
            connection.execute(t.retention_objects.insert().values(id=object_id, storage_key=key, **values))
        else:
            object_id = row["id"]
            connection.execute(t.retention_objects.update().where(t.retention_objects.c.id == object_id).values(**values))
        self._event(connection, object_id, "scheduled")

    def _eligible(self, entry, graph):
        aid = entry["asset_id"]
        if aid is not None:
            if aid in graph["downloads"]:
                return "active_download"
            if aid in graph["publishing"]:
                return "publishing_staging"
            if aid not in graph["assets"] or graph["assets"][aid][1] != entry["storage_key"]:
                return "ownership_changed"
            if aid in graph["protected"]:
                return "referenced_asset"
            if graph["busy"]:
                return "active_work"
            return None
        key = entry["storage_key"]
        if any(known == key or (entry["directory"] and known.startswith(key + "/")) for known in graph["keys"]):
            return "registered_asset"
        if self._terminal_at(graph, entry["execution_id"]) is None:
            return "unfinished_execution"
        if not any(row["execution_id"] == entry["execution_id"] and row["directory"] == entry["directory"]
                and row["path"] == key for row in graph["paths"]):
            return "ownership_changed"
        if graph["busy"]:
            return "active_work"
        return None

    def _existing_journal_paths(self):
        with self.engine.connect() as connection:
            paths = connection.execute(sa.select(t.execution_paths).where(
                ~sa.exists().where(t.assets.c.storage_key == t.execution_paths.c.path),
                ~sa.exists().where(t.retention_objects.c.storage_key == t.execution_paths.c.path,
                    t.retention_objects.c.state != "retained"))).all()

        # Most old attempt directories have already been removed. A single
        # listing per media directory avoids resolving every missing descendant.
        children = {}
        present = set()
        for row in paths:
            try:
                relative = self._relative_path(row.path, row.directory)
                area, name = relative.parts[:2]
                if area not in children:
                    try:
                        directory = self.store.check(self.store.root / area)
                        children[area] = {os.path.normcase(child) for child in os.listdir(directory)}
                    except OSError:
                        children[area] = None  # Direct lookup can still succeed.
                if children[area] is not None and os.path.normcase(name) not in children[area]:
                    continue
                if self.store.check(self.store.root / relative).exists():
                    present.add((row.execution_id, row.path, row.directory))
            except (MediaError, OSError) as error:
                log_event("retention_path_refused", code=getattr(error, "code", "retention_io_error"),
                    execution_id=row.execution_id, cause=type(error).__name__)
        return present

    def _discover(self):
        # Presence is only a hint. Check current ownership and references under
        # the writer, after all filesystem I/O for discovery has finished.
        present = self._existing_journal_paths()
        with self.transaction() as connection:
            # Expired synchronous executions retain uncertain request facts, just
            # as resource acquisition does. Job recovery remains the queue's job.
            ResourceService(self.repository, self.settings, self.clock)._reconcile(connection)
            connection.execute(t.download_leases.delete().where(t.download_leases.c.lease_expires_us <= time_us(self.clock())))
            graph = self._graph(connection)
            for aid, (asset, key) in graph["assets"].items():
                if aid not in graph["protected"]:
                    deadline = graph["due"].get(aid)
                    self._schedule(connection, key, asset_id=aid, eligible_us=deadline, deadline=deadline)
            deadlines = {}
            if present and self.settings.clip_output_retention_mode == "enforce":
                windows = t.clip_output_windows
                deadlines = dict(connection.execute(sa.select(windows.c.job_id, windows.c.expires_us).where(
                    windows.c.mode == "enforce", windows.c.policy_version == 2,
                    windows.c.expires_us.is_not(None))).all())
            for row in graph["paths"]:
                if (row["execution_id"], row["path"], row["directory"]) not in present or row["path"] in graph["keys"]:
                    continue
                terminal_at = self._terminal_at(graph, row["execution_id"])
                if terminal_at is not None:
                    job_id = graph["executions"][row["execution_id"]]["job_id"]
                    self._schedule(connection, row["path"], execution_id=row["execution_id"],
                        directory=row["directory"], eligible_us=terminal_at, deadline=deadlines.get(job_id))
            for entry in connection.execute(sa.select(t.retention_objects).where(
                    t.retention_objects.c.state == "scheduled")).mappings().all():
                reason = self._eligible(entry, graph)
                if reason and reason not in {"active_work", "active_download"}:
                    connection.execute(t.retention_objects.update().where(t.retention_objects.c.id == entry["id"]).values(
                        state="retained", expires_us=None, error_code=None))
                    self._event(connection, entry["id"], "protected", reason)

    def _identity(self, path, directory=False):
        path = self.store.check(path)
        info = path.lstat()
        if directory:
            if not stat.S_ISDIR(info.st_mode):
                raise StoreError("retention_path_changed", "An owned cleanup directory changed type.", 503)
        elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise StoreError("unsafe_retention_path", "Cleanup refuses linked or nonregular media.", 503)
        identity = {"device": str(info.st_dev), "inode": str(info.st_ino)}
        if not directory:
            identity.update(size=info.st_size, modified_ns=info.st_mtime_ns)
        return identity

    def _manifest(self, entry):
        path = self._path(entry["storage_key"], entry["directory"])
        if not path.exists():
            return {"files": {}, "directories": {}}
        if not entry["directory"]:
            return {"files": {entry["storage_key"]: self._identity(path)}, "directories": {}}
        files, directories, pending = {}, {}, [path]
        while pending:
            parent = pending.pop()
            key = parent.relative_to(self.store.root).as_posix()
            directories[key] = self._identity(parent, True)
            with os.scandir(parent) as children:
                for child in children:
                    checked = self.store.check(child.path)
                    child_key = checked.relative_to(self.store.root).as_posix()
                    if child.is_dir(follow_symlinks=False):
                        pending.append(checked)
                    else:
                        files[child_key] = self._identity(checked)
                    if len(files) + len(directories) + len(pending) > MAX_MANIFEST_FILES:
                        raise StoreError("retention_manifest_limit", "Owned cleanup exceeds the bounded manifest size.", 503)
        return {"files": files, "directories": directories}

    def _failure(self, object_id, error):
        code = getattr(error, "code", "retention_io_error")
        with self.transaction() as connection:
            row = connection.execute(sa.select(t.retention_objects.c.state, t.retention_objects.c.error_code).where(
                t.retention_objects.c.id == object_id)).one()
            if row.state != "expired" and row.error_code != code:
                connection.execute(t.retention_objects.update().where(t.retention_objects.c.id == object_id).values(error_code=code))
                self._event(connection, object_id, "failed", code)
        log_event("retention_blocked", code=code, cause=type(error).__name__, outcome="retained")

    def _read_before_lock(self, object_id):
        """The identity and checksum of a file that is due, read while others can still use the database.

        A large file takes seconds. Under the lock only its identity is compared again.
        """
        with self.engine.connect() as connection:
            entry = connection.execute(sa.select(t.retention_objects).where(
                t.retention_objects.c.id == object_id)).mappings().one()
            now = time_us(self.clock())
            if (not entry["asset_id"] or entry["state"] not in {"scheduled", "deleting"}
                    or (entry["state"] == "scheduled" and entry["expires_us"] > now)
                    or self._eligible(entry, self._graph(connection))):
                return None
        path = self._path(entry["storage_key"])
        if not path.exists():
            return None
        from app.storage.asset_service import sha256_file
        identity = self._identity(path)
        return identity, sha256_file(path)

    def prepare(self, object_id, owner_id):
        """Commit an irreversible plan, or adopt its expired cleaner lease."""
        try:
            read = self._read_before_lock(object_id)
            with self.transaction() as connection:
                entry = connection.execute(sa.select(t.retention_objects).where(
                    t.retention_objects.c.id == object_id)).mappings().one()
                now = time_us(self.clock())
                if entry["state"] not in {"scheduled", "deleting"}:
                    return False
                if entry["state"] == "scheduled" and entry["expires_us"] > now:
                    return False
                if entry["state"] == "deleting" and entry["owner_id"] != owner_id and (entry["lease_expires_us"] or 0) > now:
                    return False
                if self._eligible(entry, self._graph(connection)):
                    return False
                values = dict(owner_id=owner_id,
                    lease_expires_us=now + self.settings.worker_lease_seconds * 1_000_000, error_code=None)
                if entry["state"] == "scheduled":
                    manifest = self._manifest(entry)
                    if entry["asset_id"] and manifest["files"]:
                        asset, _ = self.repository._asset(connection, entry["asset_id"])
                        if read is None:
                            return False  # It became due a moment ago. The next sweep reads it first.
                        identity, checksum = read
                        if (identity != manifest["files"][entry["storage_key"]] or identity["size"] != asset.size_bytes
                                or checksum != asset.sha256):
                            raise StoreError("retention_asset_changed", "Cleanup refuses an asset whose validated bytes changed.", 503)
                    values.update(state="deleting", manifest=manifest, prepared_us=now)
                    self._event(connection, object_id, "deleting")
                elif entry["owner_id"] != owner_id:
                    self._event(connection, object_id, "recovered")
                connection.execute(t.retention_objects.update().where(t.retention_objects.c.id == object_id).values(**values))
            return True
        except (MediaError, OSError) as error:
            self._failure(object_id, error)
            return False

    def remove(self, object_id, owner_id):
        """Unlink a bounded part of the committed manifest, then finish expiry."""
        try:
            read = self._read_before_lock(object_id)
            with self.transaction() as connection:
                entry = connection.execute(sa.select(t.retention_objects).where(
                    t.retention_objects.c.id == object_id)).mappings().one()
                if (entry["state"] != "deleting" or entry["owner_id"] != owner_id
                        or (entry["lease_expires_us"] or 0) <= time_us(self.clock())):
                    return False
                if self._eligible(entry, self._graph(connection)):
                    return False
                expected, current = entry["manifest"], self._manifest(entry)
                if (not isinstance(expected, dict) or set(expected) != {"files", "directories"}
                        or any(not isinstance(expected[kind], dict) for kind in ("files", "directories"))):
                    raise StoreError("unsafe_retention_manifest", "Cleanup refused a damaged deletion manifest.", 503)
                for kind in ("files", "directories"):
                    for key, identity in current[kind].items():
                        if expected[kind].get(key) != identity:
                            raise StoreError("retention_path_changed", "An owned file changed after cleanup was prepared; it was preserved.", 503)
                if entry["asset_id"] and current["files"]:
                    asset, _ = self.repository._asset(connection, entry["asset_id"])
                    if read is None:
                        return False
                    if read != (current["files"][entry["storage_key"]], asset.sha256):
                        raise StoreError("retention_path_changed", "Validated bytes changed after cleanup was prepared; the file was preserved.", 503)
                for key in list(current["files"])[:UNLINK_BATCH]:
                    path = self._path(key)
                    if self._identity(path) != expected["files"][key]:
                        raise StoreError("retention_path_changed", "A cleanup file identity changed; it was preserved.", 503)
                    path.unlink()
                if len(current["files"]) > UNLINK_BATCH:
                    return False  # Missing manifest files are safe on the next visit.
                for key in sorted(current["directories"], key=lambda k: len(PurePosixPath(k).parts), reverse=True):
                    path = self.store.check(self.store.root.joinpath(*PurePosixPath(key).parts))
                    if self._identity(path, True) != expected["directories"][key]:
                        raise StoreError("retention_path_changed", "A cleanup directory identity changed; it was preserved.", 503)
                    path.rmdir()  # Only empty, checked directories; no recursive delete.
                connection.execute(t.retention_objects.update().where(t.retention_objects.c.id == object_id).values(
                    state="expired", expired_us=time_us(self.clock()), owner_id=None, lease_expires_us=None, error_code=None))
                self._event(connection, object_id, "expired")
            log_event("retention_expired", outcome="expired")
            return True
        except (MediaError, OSError) as error:
            self._failure(object_id, error)
            return False

    def sweep(self, owner_id=None):
        if not self.settings.retention_enabled:
            return self.status()
        owner_id = owner_id or new_id()
        self._discover()
        with self.engine.connect() as connection:
            ready = connection.execute(sa.select(t.retention_objects.c.id).where(sa.or_(
                t.retention_objects.c.state == "deleting",
                sa.and_(t.retention_objects.c.state == "scheduled", t.retention_objects.c.expires_us <= time_us(self.clock()))))
                .order_by(t.retention_objects.c.state, t.retention_objects.c.expires_us, t.retention_objects.c.id)
                .limit(self.settings.retention_batch_size)).scalars().all()
        for index, object_id in enumerate(ready):
            # Discovery still records deadlines during a render. Avoid repeatedly
            # taking the SQLite writer to rebuild a graph that forbids all unlinks.
            # This read can only defer work. prepare/remove still verify under lock.
            if index:
                time.sleep(.05)  # Give waiting writers a turn between files.
            with self.engine.connect() as connection:
                if self._busy(connection, time_us(self.clock())):
                    break
            if self.prepare(object_id, owner_id):
                self.remove(object_id, owner_id)
        return self.status()

    def _check_output_access(self, connection, asset, job_id, export_id, now):
        if self.settings.clip_output_retention_mode != "enforce":
            return
        if asset.provenance.origin == "provider" or (asset.provenance.origin == "derived" and
                asset.metadata.kind == "data"):
            graph = self._graph(connection)
            if asset.id in graph["due"] and asset.id not in graph["protected"]:
                raise StoreError("asset_expired", "This file has expired. Submit the video link again.", 410)
        if asset.provenance.origin != "derived":
            return
        links, windows = t.clip_output_links, t.clip_output_windows
        query = sa.select(windows.c.expires_us).select_from(links.join(windows)).where(
            links.c.asset_id == asset.id, windows.c.mode == "enforce")
        if export_id is not None:
            query = query.where(links.c.export_id == export_id)
        if job_id is not None:
            query = query.where(links.c.job_id == job_id)
            if export_id is None:
                query = query.where(links.c.export_id == "")
        # Unscoped URLs (including legacy aliases) cannot borrow a later deadline.
        deadline = connection.scalar(query.order_by(windows.c.expires_us).limit(1))
        if deadline is None and job_id is not None:
            # Unmanaged jobs (including pre-deployment history) retain access
            # only to their own published results.
            record = connection.scalar(sa.select(t.jobs.c.record).where(t.jobs.c.id == job_id))
            if record and asset.id in record["artifact_ids"] and export_id is None:
                return
            raise StoreError("output_missing", "This job has no such output.", 404)
        if deadline is not None and now >= deadline:
            raise StoreError("asset_expired", "This clip has expired. Recreate it from the project.", 410)

    def acquire_download(self, asset_id, *, job_id=None, export_id=None):
        with self.transaction() as connection:
            asset, _ = self.repository._asset(connection, asset_id)
            assert_available(self.repository, connection, asset_id)
            lease_id, now = new_id(), time_us(self.clock())
            self._check_output_access(connection, asset, job_id, export_id, now)
            connection.execute(t.download_leases.insert().values(id=lease_id, asset_id=asset_id,
                created_us=now, lease_expires_us=now + self.settings.worker_lease_seconds * 1_000_000))
        return lease_id

    def renew_download(self, lease_id):
        with self.transaction() as connection:
            now = time_us(self.clock())
            row = connection.execute(sa.select(t.download_leases).where(t.download_leases.c.id == lease_id)).mappings().one_or_none()
            if row is None or row["lease_expires_us"] <= now:
                raise StoreError("download_lease_lost", "The file transfer lost its storage lease. Retry the download.", 503, retryable=True)
            assert_available(self.repository, connection, row["asset_id"])
            connection.execute(t.download_leases.update().where(t.download_leases.c.id == lease_id).values(
                lease_expires_us=now + self.settings.worker_lease_seconds * 1_000_000))

    def release_download(self, lease_id):
        with self.engine.begin() as connection:
            connection.execute(t.download_leases.delete().where(t.download_leases.c.id == lease_id))

    def asset_lifecycle(self, asset_id):
        asset = self.repository.get_asset(asset_id)
        with self.engine.connect() as connection:
            entry = lifecycle(self.repository, connection, asset_id)
        availability = asset.availability
        if entry and entry["state"] in {"deleting", "expired"}:
            availability = "expiring" if entry["state"] == "deleting" else "expired"
        return AssetLifecycle(asset_id=asset_id, availability=availability,
            state=entry["state"] if entry else "retained",
            expires_at=from_us(entry["expires_us"]) if entry else None,
            expired_at=from_us(entry["expired_us"]) if entry else None)

    def status(self):
        with self.engine.connect() as connection:
            counts = dict(connection.execute(sa.select(t.retention_objects.c.state, sa.func.count()).group_by(t.retention_objects.c.state)).all())
            blocked = connection.execute(sa.select(sa.func.count()).select_from(t.retention_objects).where(t.retention_objects.c.error_code.is_not(None))).scalar_one()
            downloads = connection.execute(sa.select(sa.func.count()).select_from(t.download_leases).where(
                t.download_leases.c.lease_expires_us > time_us(self.clock()))).scalar_one()
            last = connection.execute(sa.select(sa.func.max(t.retention_events.c.created_us))).scalar_one()
        interval = self.settings.retention_interval_seconds
        policy = {}
        if self.settings.clip_output_retention_mode == "enforce":
            interval = min(interval, 60)
            scope = ("Clips outputs and new video downloads" if self.settings.expire_youtube_sources
                     else "Time-limited Clips outputs")
            policy["policy"] = (f"{scope} expire 20 minutes after completion. "
                                "Cleanup waits for other consumers and active work.")
        return RetentionStatus(enabled=self.settings.retention_enabled, **policy,
            grace_seconds=self.settings.retention_grace_seconds, interval_seconds=interval,
            batch_size=self.settings.retention_batch_size, scheduled_objects=counts.get("scheduled", 0),
            deleting_objects=counts.get("deleting", 0), expired_objects=counts.get("expired", 0),
            blocked_objects=blocked, active_downloads=downloads, last_activity_at=from_us(last))
