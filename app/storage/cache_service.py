"""Reuse requires immutable records, current validators and unchanged bytes.

Rejected evidence is retained separately. A missing derived result is a cache
miss, while unsafe paths, unavailable storage and changed original inputs fail
at their normal service boundary. Nothing here deletes or edits an artifact.
"""
from contextlib import nullcontext

from pydantic import ValidationError
import sqlalchemy as sa
from sqlalchemy.dialects.sqlite import insert

from app.core.settings import get_settings
from app.domain.base import utc_now
from app.domain.cache import CacheEntry, CachedAsset, CachedRecord, SceneAsset
from app.domain.hashing import digest
from app.domain.narration import Narration
from app.domain.proxy import AnalysisProxy
from app.domain.records import Asset, Export
from app.domain.speech import SpeechAnalysis
from app.storage import tables as t
from app.storage.asset_service import ASSET_VALIDATORS, SHOT_MAP_VALIDATOR_VERSION, AssetService
from app.storage.repository import StoreError
from app.storage.resource_service import current_execution
from app.storage.retention_service import output_expired

MODELS = {"proxy": AnalysisProxy, "speech": SpeechAnalysis, "narration": Narration,
          "export": Export, "asset": Asset, "scene": SceneAsset}
TABLES = {"proxy": t.analysis_proxies, "speech": t.speech_analyses,
          "narration": t.narrations, "export": t.exports, "asset": t.assets, "scene": t.scene_assets}
KINDS = {"proxy": "proxy", "speech": "speech", "narration": "narration",
         "narration_audio": "narration", "preview": "export", "export": "export", "creation": "asset", "scene": "scene",
         "shot_map": "asset"}
REJECTABLE = {"asset_missing", "asset_expired", "asset_changed", "cache_record_changed", "cache_dependency_changed",
              "cache_result_invalid", "cache_result_unvalidated", "proxy_missing", "transcription_missing", "narration_missing", "export_missing"}


class CacheService:
    @classmethod
    def for_publication(cls, repository, input_ids):
        """Verify existing inputs before reserving the SQLite writer.

        Keep this verifier local to one publication. Inside the transaction
        resolve checks availability, checksum identity and file signature again.
        """
        assets = AssetService(repository, reuse_checkpoint_hashes=True)
        for asset_id in set(input_ids):
            if repository.get_asset(asset_id).validator_version in ASSET_VALIDATORS:
                assets.resolve(asset_id)
        return cls(repository, assets=assets)

    def __init__(self, repository, *, assets=None):
        self.repository, self.engine = repository, repository.engine
        self.assets = assets if assets is not None else AssetService(repository)

    def _load(self, kind, record_id, connection=None):
        table = TABLES[kind]
        with (self.engine.connect() if connection is None else nullcontext(connection)) as connection:
            value = connection.execute(sa.select(table.c.record).where(table.c.id == record_id)).scalar_one_or_none()
        if value is None:
            raise StoreError("cache_record_changed", "A reusable processing record is missing.", 409)
        return MODELS[kind].model_validate(value)

    def _evidence(self, namespace, input_hash, record, *, scope="local", connection=None, clip_checkpoint=False):
        kind = KINDS[namespace]
        record = MODELS[kind].model_validate(record.model_dump(mode="json"))
        if namespace not in {"creation", "narration_audio", "shot_map"} and record.input_hash != input_hash:
            raise StoreError("cache_dependency_changed", "The reusable result has a different input identity.", 409)
        if namespace == "shot_map" and (record.validator_version != SHOT_MAP_VALIDATOR_VERSION or
                record.provenance.source_identity != input_hash):
            raise StoreError("cache_dependency_changed", "The shot map has a different input or validator.", 409)
        if namespace == "narration_audio" and record.synthesis_hash is not None and record.synthesis_hash != input_hash:
            raise StoreError("cache_dependency_changed", "The retained narration has a different synthesis identity.", 409)
        if kind == "export" and (record.project_id != scope or record.kind != namespace):
            raise StoreError("cache_dependency_changed", "The reusable render belongs to a different request scope.", 409)
        if ((namespace == "speech" and record.outcome not in {"speech", "no_speech", "no_audio"}
             and not (clip_checkpoint and record.has_only_boundary_conflicts))
                or (namespace == "narration" and record.outcome not in {"aligned", "coarse"})
                or (namespace == "narration_audio" and not (record.audio_asset_id and record.raw_timing_asset_id))):
            raise StoreError("cache_result_invalid", "This processing result is not independently reusable.", 409)
        dependencies, ids, visited = [], set(), set()

        def include(dependency_kind, dependency):
            identity = (dependency_kind, dependency.id)
            if identity in visited:
                return
            visited.add(identity)
            if identity != (kind, record.id):
                dependencies.append(CachedRecord(kind=dependency_kind, id=dependency.id, record_hash=digest(dependency)))
            if dependency_kind == "asset":
                ids.add(dependency.id)
                ids.update(dependency.provenance.parent_asset_ids)
            elif dependency_kind == "proxy":
                ids.update((dependency.source_asset_id, dependency.proxy_asset_id, dependency.frame_map_asset_id))
            elif dependency_kind == "speech":
                ids.add(dependency.source_asset_id)
                if dependency.raw_response_asset_id:
                    ids.add(dependency.raw_response_asset_id)
                if dependency.proxy_id:
                    include("proxy", self._load("proxy", dependency.proxy_id, connection))
                children = []
                for child_id in dependency.chunk_analysis_ids:
                    child = self._load("speech", child_id, connection)
                    if (child.chunk_analysis_ids or child.source_asset_id != dependency.source_asset_id
                            or child.proxy_id != dependency.proxy_id
                            or not (child.request == dependency.request and child.model == dependency.model
                                    or child.is_second_reading_for(dependency))
                            or child.provider != dependency.provider
                            or (child.outcome not in {"speech", "no_speech", "no_audio"}
                                and not ((clip_checkpoint or dependency.outcome == "speech") and child.has_only_boundary_conflicts))):
                        raise StoreError("cache_result_invalid", "The reusable speech chunks no longer match their analysis.", 409)
                    children.append(child)
                    include("speech", child)
                if dependency.outcome == "speech" and any(c.has_only_boundary_conflicts for c in children):
                    from app.media.speech_chunks import coverage_for, merge_chunks
                    children = [c for c in children if c.request == dependency.request]
                    _, conflicts, _ = merge_chunks(children, analysis_id=dependency.id, source_asset_id=dependency.source_asset_id)
                    if coverage_for(dependency.source_interval, children, conflicts).gaps:
                        raise StoreError("cache_result_invalid", "The speech measurements leave a gap in this recording.", 409)
            elif dependency_kind == "narration":
                ids.update(aid for aid in (dependency.audio_asset_id, dependency.raw_timing_asset_id) if aid)
            elif dependency_kind == "scene":
                ids.add(dependency.asset_id)
            elif dependency_kind == "export":
                ids.add(dependency.asset_id)
                if dependency.caption_sidecars:
                    ids.update((dependency.caption_sidecars.ass, dependency.caption_sidecars.srt))
                revision = self.repository.get_revision(dependency.project_id, dependency.revision)
                sequence = next((s for s in revision.snapshot.sequences if s.id == dependency.sequence_id), None)
                if sequence is None:
                    raise StoreError("cache_result_invalid", "The reusable render has no saved sequence.", 409)
                ids.update(i.asset_id for i in sequence.items if i.asset_id)
                ids.update(a.asset_id for a in sequence.audio)

        include(kind, record)
        artifacts = []
        for asset_id in sorted(ids):
            with (self.engine.connect() if connection is None else nullcontext(connection)) as reader:
                asset, _ = self.repository._asset(reader, asset_id)
            if asset.validator_version not in ASSET_VALIDATORS:
                raise StoreError("cache_result_unvalidated", "Reusable assets require a production validation record.", 409)
            asset, _ = self.assets.resolve(asset_id, connection=connection)
            artifacts.append(CachedAsset(id=asset.id, record_hash=digest(asset), sha256=asset.sha256,
                size_bytes=asset.size_bytes, validator_version=asset.validator_version))
        return CacheEntry(namespace=namespace, scope=scope, input_hash=input_hash,
            record=CachedRecord(kind=kind, id=record.id, record_hash=digest(record)),
            dependencies=sorted(dependencies, key=lambda r: (r.kind, r.id)), assets=artifacts, validated_at=utc_now())

    def register(self, namespace, input_hash, record, *, scope="local", connection=None):
        # Registration joins the artifact's publication/cancellation writer. Old
        # domain-only records without a production validator remain readable but
        # cannot seed a cache by asserting that they are videos.
        try:
            evidence = self._evidence(namespace, input_hash, record, scope=scope, connection=connection)
        except StoreError as error:
            if error.code in {"cache_result_invalid", "cache_result_unvalidated"}:
                return None
            raise
        with self.repository.publication(connection) as connection:
            row = connection.execute(insert(t.artifact_cache).values(namespace=namespace, scope=scope,
                input_hash=input_hash, record_id=record.id, record=evidence.model_dump(mode="json"))
                .on_conflict_do_nothing(index_elements=["namespace", "scope", "input_hash", "record_id"]))
            if row.rowcount:
                cache_id = row.inserted_primary_key[0]
                if evidence.assets:
                    connection.execute(t.artifact_cache_assets.insert(),
                        [{"cache_id": cache_id, "asset_id": a.id} for a in evidence.assets])
            else:
                rejected = connection.execute(sa.select(t.artifact_cache_rejections.c.cache_id).join(t.artifact_cache,
                    t.artifact_cache.c.id == t.artifact_cache_rejections.c.cache_id).where(
                    t.artifact_cache.c.namespace == namespace, t.artifact_cache.c.scope == scope,
                    t.artifact_cache.c.input_hash == input_hash, t.artifact_cache.c.record_id == record.id)).first()
                if rejected:
                    return None
        return evidence

    def _reject(self, cache_id, reason):
        # Rejection is diagnostic evidence, not publication of processing success.
        # It may be recorded after a cancelled lookup without reviving that job.
        with self.engine.begin() as connection:
            connection.execute(insert(t.artifact_cache_rejections).values(cache_id=cache_id, reason=reason,
                rejected_at=utc_now().isoformat()).on_conflict_do_nothing(index_elements=["cache_id"]))
        from app.core.observability import log_event
        log_event("cache_rejected", namespace="cache", code=reason, cache_id=cache_id)

    @staticmethod
    def _render_filter(connection, job_id):
        # Enforced jobs own their export IDs and direct asset URLs. Only the
        # same job can recover a publication after an interrupted stage. Keep
        # legacy and synchronous renders in their existing project cache.
        windows, links = t.clip_output_windows, t.clip_output_links
        owned = job_id is not None and connection.scalar(sa.select(windows.c.mode).where(
            windows.c.job_id == job_id)) == "enforce"
        query = sa.select(links.c.export_id).select_from(links.join(windows)).where(
            windows.c.mode == "enforce", links.c.export_id != "")
        if owned:
            query = query.where(links.c.job_id == job_id)
            return lambda column: column.in_(query)
        return lambda column: column.not_in(query)

    def find(self, namespace, input_hash, *, scope="local"):
        with self.engine.connect() as connection:
            render_filter = None
            if namespace in {"creation", "preview", "export"}:
                execution = current_execution()
                job_id = execution.job_id if execution else None
                owner = scope if namespace == "creation" else job_id
                settings = execution.service.settings if execution else get_settings()
                now = execution.service.clock() if execution else utc_now()
                if owner and output_expired(connection, owner, settings, now):
                    return None
                if namespace != "creation":
                    render_filter = self._render_filter(connection, job_id)
            rows = connection.execute(sa.select(t.artifact_cache).where(t.artifact_cache.c.namespace == namespace,
                render_filter(t.artifact_cache.c.record_id) if render_filter else sa.true(),
                t.artifact_cache.c.scope == scope, t.artifact_cache.c.input_hash == input_hash,
                ~sa.exists(sa.select(t.artifact_cache_rejections.c.cache_id).where(
                    t.artifact_cache_rejections.c.cache_id == t.artifact_cache.c.id)))
                .order_by(t.artifact_cache.c.id.desc())).mappings().all()
            known = set(connection.execute(sa.select(t.artifact_cache.c.record_id).where(
                t.artifact_cache.c.namespace == namespace, t.artifact_cache.c.scope == scope,
                t.artifact_cache.c.input_hash == input_hash)).scalars())
        for row in rows:
            try:
                entry = CacheEntry.model_validate(row["record"])
                record = self._load(entry.record.kind, entry.record.id)
                current = self._evidence(namespace, input_hash, record, scope=scope)
                if entry.model_dump(exclude={"validated_at"}) != current.model_dump(exclude={"validated_at"}):
                    raise StoreError("cache_dependency_changed", "The reusable result no longer matches its validation evidence.", 409)
                from app.core.observability import log_event
                log_event("cache_hit", namespace=namespace, input_hash=input_hash, record_id=record.id)
                return record
            except StoreError as error:
                if error.code not in REJECTABLE:
                    raise
                self._reject(row["id"], error.code)
            except ValidationError:
                self._reject(row["id"], "cache_result_invalid")
        # Upgrade pre-P05.6 caches lazily using real byte/record validation. Never
        # resurrect rejected evidence or treat a failed result as cache success.
        kind = KINDS[namespace]
        table = TABLES[kind]
        if namespace in {"creation", "shot_map"}:
            return None
        column = table.c.record["synthesis_hash"].as_string() if namespace == "narration_audio" else table.c.input_hash if kind != "export" else table.c.record["input_hash"].as_string()
        query = sa.select(table.c.record).where(column == input_hash)
        if kind == "export":
            query = query.where(table.c.project_id == scope, table.c.record["kind"].as_string() == namespace,
                                render_filter(table.c.id))
        query = query.order_by(table.c.record["created_at"].as_string().desc(), table.c.id.desc())
        with self.engine.connect() as connection:
            candidates = connection.execute(query).scalars().all()
        for value in candidates:
            if value.get("id") in known:
                continue
            try:
                record = MODELS[kind].model_validate(value)
                if self.register(namespace, input_hash, record, scope=scope) is not None:
                    return record
            except StoreError as error:
                if error.code not in REJECTABLE:
                    raise
            except ValidationError:
                continue
        from app.core.observability import log_event
        log_event("cache_miss", namespace=namespace, input_hash=input_hash)
        return None
