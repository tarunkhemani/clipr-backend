from pathlib import PurePosixPath
from contextlib import contextmanager, nullcontext
from dataclasses import replace

import sqlalchemy as sa

from app.domain.base import new_id, utc_now
from app.domain.hashing import dependency_hashes, digest
from app.domain.output_transform import NORMAL_RATE, OutputRates
from app.domain.records import Asset, Export, Job, Project, ProjectCreate, ProjectRevision
from app.domain.proxy import AnalysisProxy
from app.domain.speech import SpeechAnalysis
from app.domain.narration import Narration
from app.domain.timeline import EditSnapshot
from app.domain.youtube import SOURCE_PROVIDERS
from app.media.errors import MediaError
from app.storage import tables as t
from app.storage.database import begin_writing

RATE_COLUMNS = (t.clip_rates.c.clip_rate, t.render_transforms.c.gameplay_rate)


class StoreError(MediaError):
    def __init__(self, code, message, status=422, *, current_revision=None, retryable=False, stage="storage"):
        super().__init__(code, message, stage=stage, retryable=retryable)
        self.status, self.current_revision = status, current_revision


class Repository:
    def __init__(self, database):
        self.database, self.engine, self.store = database, database.engine, database.store

    @contextmanager
    def publication(self, connection=None):
        """Register worker artifacts under the same writer as the stop check."""
        from app.storage.resource_service import current_execution, storage_transaction
        context = current_execution()
        if context is None or context.owner_check is None:
            with (self.engine.begin() if connection is None else nullcontext(connection)) as connection:
                yield connection
            return
        owned = connection is None
        with (self.engine.connect() if owned else nullcontext(connection)) as connection:
            if owned:
                begin_writing(connection)
            try:
                with storage_transaction(connection):
                    context.owner_check(connection=connection)
                    context.check(force=True, persist=False, check_owner=False)
                    yield connection
                    context.owner_check(connection=connection)
                    context.check(force=True, persist=False, check_owner=False)
                if owned:
                    connection.commit()
            except BaseException:
                if owned:
                    connection.rollback()
                raise

    def _project(self, connection, project_id):
        row = connection.execute(sa.select(t.projects.c.record).where(t.projects.c.id == project_id)).scalar_one_or_none()
        if row is None:
            raise StoreError("project_missing", "Project not found.", 404)
        return Project.model_validate(row)

    def create_project(self, request: ProjectCreate, *, connection=None) -> Project:
        now = utc_now()
        project = Project(**request.model_dump(), id=new_id(), current_revision=1, created_at=now, updated_at=now)
        with (self.engine.begin() if connection is None else nullcontext(connection)) as connection:
            connection.execute(t.projects.insert().values(id=project.id, current_revision=1, record=project.model_dump(mode="json")))
            self._insert_revision(connection, project.id, 1, EditSnapshot())
        return project

    def get_project(self, project_id) -> Project:
        with self.engine.connect() as connection:
            return self._project(connection, project_id)

    def list_projects(self, *, include_archived=False, limit=100, offset=0):
        with self.engine.connect() as connection:
            query = sa.select(t.projects.c.record).order_by(t.projects.c.record["updated_at"].as_string().desc(), t.projects.c.id.desc())
            if not include_archived:
                query = query.where(t.projects.c.record["archived"].as_boolean() == False)  # noqa: E712
            return [Project.model_validate(r) for r in connection.execute(query.limit(limit).offset(offset)).scalars()]

    def _revision(self, connection, project_id, revision=None):
        project = self._project(connection, project_id)
        number = revision if revision is not None else project.current_revision
        row = connection.execute(sa.select(t.revisions.c.record).where(t.revisions.c.project_id == project_id, t.revisions.c.revision == number)).scalar_one_or_none()
        if row is None:
            raise StoreError("revision_missing", "Project revision not found.", 404)
        return ProjectRevision.model_validate(row)

    def get_revision(self, project_id, revision=None):
        with self.engine.connect() as connection:
            return self._revision(connection, project_id, revision)

    def list_revisions(self, project_id, *, limit=100, offset=0):
        with self.engine.connect() as connection:
            self._project(connection, project_id)
            return [ProjectRevision.model_validate(row) for row in connection.execute(sa.select(t.revisions.c.record).where(
                t.revisions.c.project_id == project_id).order_by(t.revisions.c.revision.desc()).limit(limit).offset(offset)).scalars()]

    def _asset(self, connection, asset_id):
        row = connection.execute(sa.select(t.assets).where(t.assets.c.id == asset_id)).mappings().one_or_none()
        if row is None:
            raise StoreError("asset_missing", "Asset not found. Import it before using it.", 404)
        return Asset.model_validate(row["record"]), row["storage_key"]

    def _path(self, key):
        # Storage keys are internal, but a damaged DB still cannot authorize traversal.
        parsed = PurePosixPath(key)
        if not key or "\\" in key or ":" in key or parsed.is_absolute() or any(p in {"..", "."} for p in key.split("/")) or parsed.parts[0] not in {"uploads", "downloads", "clips", "shorts"}:
            raise StoreError("unsafe_asset_path", "The asset storage record is invalid.", 404)
        return self.store.check(self.store.root.joinpath(*parsed.parts))

    def asset_path(self, asset_id):
        with self.engine.connect() as connection:
            asset, key = self._asset(connection, asset_id)
            from app.storage.retention_service import assert_available
            assert_available(self, connection, asset_id)
        path = self._path(key)
        if not path.is_file():
            raise StoreError("asset_missing", "The stored asset is missing. Reimport the original.", 404)
        return asset, path

    def get_asset(self, asset_id):
        with self.engine.connect() as connection:
            asset, key = self._asset(connection, asset_id)
            from app.storage.retention_service import lifecycle
            entry = lifecycle(self, connection, asset_id)
        availability = "available" if self._path(key).is_file() else "missing"
        if entry is not None and entry["state"] in {"deleting", "expired"}:
            availability = "expiring" if entry["state"] == "deleting" else "expired"
        return asset.model_copy(update={"availability": availability})

    def find_source_asset(self, checksum):
        with self.engine.connect() as connection:
            query = sa.select(t.assets.c.record).where(t.assets.c.record["sha256"].as_string() == checksum,
                t.assets.c.record["metadata"]["kind"].as_string().in_(["audio", "video"]),
                sa.or_(t.assets.c.record["provenance"]["origin"].as_string() == "upload",
                       t.assets.c.record["provenance"]["provider"].as_string().in_(SOURCE_PROVIDERS)))
            if self.database.retention_ready:
                journal = t.retention_objects
                query = query.where(~sa.exists().where(journal.c.asset_id == t.assets.c.id,
                                                       journal.c.state.in_(["deleting", "expired"])))
            row = connection.scalar(query.order_by(t.assets.c.id).limit(1))
        return Asset.model_validate(row) if row else None

    def saved_youtube_source_ids(self, url):
        # Only completed imports bind a URL to a source. Selecting a file in
        # the upload control alone does not confirm it for use by later jobs.
        imported_id = t.job_queue.c.results["import"]["data"]["source_asset_id"].as_string()
        query = (sa.select(t.assets.c.id).join(t.job_queue, t.assets.c.id == imported_id)
                 .where(t.job_queue.c.workflow == "clip_extraction",
                        t.job_queue.c.payload["parameters"]["url"].as_string() == url,
                        t.assets.c.record["provenance"]["source_identity"].as_string() == url,
                        t.assets.c.record["provenance"]["origin"].as_string().in_(["provider", "upload"]),
                        t.assets.c.record["metadata"]["kind"].as_string() == "video")
                 .group_by(t.assets.c.id).order_by(sa.func.max(t.job_queue.c.enqueued_us).desc()))
        with self.engine.connect() as connection:
            return connection.execute(query).scalars().all()

    def video_background(self, asset_id):
        """What the site said about a source, as saved by the job that downloaded it."""
        return self._import_detail(asset_id, "video")

    def source_part(self, asset_id):
        """Where a source that is only a part of a video begins and ends in it, as saved by the job that downloaded it."""
        return self._import_detail(asset_id, "part")

    def _import_detail(self, asset_id, name):
        imported = t.job_queue.c.results["import"]["data"]
        query = (sa.select(imported[name]).where(t.job_queue.c.workflow == "clip_extraction",
                    imported["source_asset_id"].as_string() == asset_id, imported[name].is_not(None),
                    imported[name].as_string().is_not(None))
                 .order_by(t.job_queue.c.enqueued_us.desc()).limit(1))
        with self.engine.connect() as connection:
            return connection.scalar(query)

    def register_asset(self, asset: Asset, path, *, alias=None, connection=None):
        path = self.store.check(path)
        key = path.relative_to(self.store.root).as_posix()
        self._path(key)
        with self.publication(connection) as connection:
            if self.database.retention_ready:
                expired = connection.execute(sa.select(t.retention_objects.c.id).where(
                    t.retention_objects.c.storage_key == key, t.retention_objects.c.state.in_(["deleting", "expired"]))).first()
                if expired:
                    raise StoreError("asset_expired", "This file path has expired. Import the media as a new asset.", 410)
            prior = connection.execute(sa.select(t.assets.c.record).where(t.assets.c.storage_key == key)).scalar_one_or_none()
            if prior:
                asset_prior = Asset.model_validate(prior)
                if asset_prior.sha256 != asset.sha256:
                    raise StoreError("asset_changed", "An immutable asset was changed on disk.", 409)
                asset = asset_prior
            else:
                connection.execute(t.assets.insert().values(id=asset.id, storage_key=key, record=asset.model_dump(mode="json")))
            if alias:
                kind, legacy_id, item = alias
                existing = connection.execute(sa.select(t.aliases.c.asset_id).where(t.aliases.c.kind == kind, t.aliases.c.legacy_id == legacy_id, t.aliases.c.item == item)).scalar_one_or_none()
                if existing and existing != asset.id:
                    raise StoreError("alias_conflict", "This legacy artifact already identifies another asset.", 409)
                if not existing:
                    connection.execute(t.aliases.insert().values(kind=kind, legacy_id=legacy_id, item=item, asset_id=asset.id))
        return asset

    def resolve_alias(self, kind, legacy_id, item=0):
        with self.engine.connect() as connection:
            result = connection.execute(sa.select(t.aliases.c.asset_id).where(t.aliases.c.kind == kind, t.aliases.c.legacy_id == legacy_id, t.aliases.c.item == item)).scalar_one_or_none()
        if result is None:
            raise StoreError("asset_missing", "Artifact not registered. Import historical media explicitly.", 404)
        return result

    def find_proxy(self, input_hash):
        from app.storage.cache_service import CacheService
        return CacheService(self).find("proxy", input_hash)

    def get_proxy(self, proxy_id):
        with self.engine.connect() as connection:
            row = connection.execute(sa.select(t.analysis_proxies.c.record).where(t.analysis_proxies.c.id == proxy_id)).scalar_one_or_none()
        if row is None:
            raise StoreError("proxy_missing", "Analysis proxy not found.", 404)
        return AnalysisProxy.model_validate(row)

    def list_proxies(self, source_asset_id, *, limit=100, offset=0):
        self.get_asset(source_asset_id)
        with self.engine.connect() as connection:
            rows = connection.execute(sa.select(t.analysis_proxies.c.record).where(t.analysis_proxies.c.source_asset_id == source_asset_id)
                                      .order_by(t.analysis_proxies.c.id).limit(limit).offset(offset)).scalars()
            return [AnalysisProxy.model_validate(row) for row in rows]

    def register_proxy(self, proxy, artifacts):
        proxy = AnalysisProxy.model_validate(proxy.model_dump(mode="json"))
        if {asset.id for asset, _ in artifacts} != {proxy.proxy_asset_id, proxy.frame_map_asset_id}:
            raise StoreError("invalid_proxy", "Proxy requires exactly its validated video and frame map.")
        from app.storage.cache_service import CacheService
        cache = CacheService.for_publication(self, [proxy.source_asset_id])
        with self.publication() as connection:
            source, _ = self._asset(connection, proxy.source_asset_id)
            if source.metadata.kind != "video":
                raise StoreError("invalid_proxy", "Analysis proxies require a video source.")
            for asset, path in artifacts:
                if asset.provenance.parent_asset_ids != [source.id]:
                    raise StoreError("invalid_proxy", "Derived artifacts must identify their source.")
                key = self.store.check(path).relative_to(self.store.root).as_posix()
                if not self._path(key).is_file():
                    raise StoreError("asset_missing", "A proxy artifact is missing.", 404)
                connection.execute(t.assets.insert().values(id=asset.id, storage_key=key, record=asset.model_dump(mode="json")))
            connection.execute(t.analysis_proxies.insert().values(id=proxy.id, source_asset_id=source.id,
                proxy_asset_id=proxy.proxy_asset_id, frame_map_asset_id=proxy.frame_map_asset_id,
                input_hash=proxy.input_hash, record=proxy.model_dump(mode="json")))
            cache.register("proxy", proxy.input_hash, proxy, connection=connection)
        return proxy

    def get_speech_analysis(self, analysis_id):
        with self.engine.connect() as connection:
            row = connection.execute(sa.select(t.speech_analyses.c.record).where(t.speech_analyses.c.id == analysis_id)).scalar_one_or_none()
        if row is None:
            raise StoreError("transcription_missing", "Speech analysis not found.", 404)
        return SpeechAnalysis.model_validate(row)

    def find_speech_analysis(self, input_hash):
        from app.storage.cache_service import CacheService
        return CacheService(self).find("speech", input_hash)

    def prior_speech_responses(self, source_id, interval, provider, model, adapter_version):
        table = t.speech_analyses
        record = table.c.record
        version = record["adapter_version"].as_string()
        with self.engine.connect() as connection:
            return connection.execute(sa.select(version, table.c.input_hash, table.c.raw_response_asset_id).where(
                table.c.source_asset_id == source_id, table.c.raw_response_asset_id.is_not(None),
                record["provider"].as_string() == provider, record["model"].as_string() == model,
                record["source_interval"]["start_us"].as_integer() == interval.start_us,
                record["source_interval"]["end_us"].as_integer() == interval.end_us,
                sa.or_(version != adapter_version, record["outcome"].as_string() == "partial"))
                .order_by(record["created_at"].as_string().desc())).all()

    def list_speech_analyses(self, source_asset_id, *, limit=100, offset=0):
        self.get_asset(source_asset_id)
        with self.engine.connect() as connection:
            rows = connection.execute(sa.select(t.speech_analyses.c.record).where(t.speech_analyses.c.source_asset_id == source_asset_id)
                                      .order_by(t.speech_analyses.c.id).limit(limit).offset(offset)).scalars()
            return [SpeechAnalysis.model_validate(row) for row in rows]

    def register_speech_analysis(self, record, artifacts):
        record = SpeechAnalysis.model_validate(record.model_dump(mode="json"))
        expected = {record.raw_response_asset_id} if record.raw_response_asset_id else set()
        if artifacts and ({asset.id for asset, _ in artifacts} != expected or len(artifacts) != len(expected)):
            raise StoreError("invalid_transcription", "Speech analysis requires exactly its raw response artifact.")
        from app.storage.cache_service import CacheService
        inputs = [record.source_asset_id]
        if record.proxy_id:
            proxy = self.get_proxy(record.proxy_id)
            inputs.extend([proxy.proxy_asset_id, proxy.frame_map_asset_id])
        cache = CacheService.for_publication(self, inputs)
        with self.publication() as connection:
            source, _ = self._asset(connection, record.source_asset_id)
            if source.metadata.duration_us is None or record.source_interval.end_us > source.metadata.duration_us:
                raise StoreError("transcription_bounds", "Speech analysis exceeds its source bounds.")
            if (record.outcome == "no_audio") == source.metadata.has_audio:
                raise StoreError("invalid_transcription", "Speech analysis disagrees with the source audio state.")
            if record.proxy_id:
                proxy = connection.execute(sa.select(t.analysis_proxies.c.record).where(t.analysis_proxies.c.id == record.proxy_id)).scalar_one_or_none()
                if proxy is None or proxy["source_asset_id"] != source.id:
                    raise StoreError("transcription_source_mismatch", "Analysis proxy does not belong to this source.")
            reused = not artifacts
            if reused and record.raw_response_asset_id:
                from app.storage.asset_service import AssetService
                artifacts = [AssetService(self).resolve(record.raw_response_asset_id, connection=connection)]
            for asset, path in artifacts:
                from app.storage.asset_service import RAW_SPEECH_VALIDATOR_VERSION, sha256_file
                path = self.store.check(path)
                if (asset.provenance.parent_asset_ids != [source.id] or asset.metadata.kind != "data"
                        or asset.provenance.origin != "provider" or asset.provenance.provider != record.provider
                        or asset.validator_version != RAW_SPEECH_VALIDATOR_VERSION or path.stat().st_size != asset.size_bytes
                        or sha256_file(path) != asset.sha256):
                    raise StoreError("invalid_transcription", "Invalid raw response artifact.")
                key = path.relative_to(self.store.root).as_posix()
                self._path(key)
                if not reused:
                    connection.execute(t.assets.insert().values(id=asset.id, storage_key=key, record=asset.model_dump(mode="json")))
            connection.execute(t.speech_analyses.insert().values(id=record.id, source_asset_id=source.id, proxy_id=record.proxy_id,
                raw_response_asset_id=record.raw_response_asset_id, input_hash=record.input_hash, record=record.model_dump(mode="json")))
            previous = None
            for position, child_id in enumerate(record.chunk_analysis_ids):
                row = connection.execute(sa.select(t.speech_analyses.c.record).where(t.speech_analyses.c.id == child_id)).scalar_one_or_none()
                child = SpeechAnalysis.model_validate(row) if row else None
                # A second reading may cover the same time as the first, and comes after it.
                again = child is not None and child.is_second_reading_for(record)
                if (child is None or child.chunk_analysis_ids or child.source_asset_id != source.id
                        or not (again or child.request == record.request)
                        or child.provider != record.provider or not (again or child.model == record.model)
                        or child.source_interval.start_us < record.source_interval.start_us or child.source_interval.end_us > record.source_interval.end_us
                        or (previous and (child.source_interval.start_us, child.source_interval.end_us, again)
                            <= (previous[0].start_us, previous[0].end_us, previous[1]))):
                    raise StoreError("invalid_transcription", "Combined analysis requires ordered chunks from the same source and request.")
                previous = child.source_interval, again
                connection.execute(t.speech_analysis_chunks.insert().values(analysis_id=record.id, chunk_id=child_id, position=position))
            cache.register("speech", record.input_hash, record, connection=connection)
        return record

    def get_narration(self, narration_id):
        with self.engine.connect() as connection:
            row = connection.execute(sa.select(t.narrations.c.record).where(t.narrations.c.id == narration_id)).scalar_one_or_none()
        if row is None:
            raise StoreError("narration_missing", "Narration not found.", 404)
        return Narration.model_validate(row)

    def find_narration(self, input_hash):
        from app.storage.cache_service import CacheService
        return CacheService(self).find("narration", input_hash)

    def register_narration(self, record, artifacts):
        from app.storage.asset_service import RAW_SPEECH_VALIDATOR_VERSION, VALIDATOR_VERSION, sha256_file
        record = Narration.model_validate(record.model_dump(mode="json"))
        expected = {i for i in (record.audio_asset_id, record.raw_timing_asset_id) if i}
        if artifacts and ({asset.id for asset, _ in artifacts} != expected or len(artifacts) != len(expected)):
            raise StoreError("invalid_narration", "Narration must register exactly its validated artifacts.")
        with self.publication() as connection:
            reused = not artifacts
            if not artifacts:
                from app.storage.asset_service import AssetService
                artifacts = [AssetService(self).resolve(asset_id, connection=connection) for asset_id in expected]
            for asset, path in artifacts:
                path = self.store.check(path)
                is_audio = asset.id == record.audio_asset_id
                if (sha256_file(path) != asset.sha256 or path.stat().st_size != asset.size_bytes
                        or asset.validator_version != (VALIDATOR_VERSION if is_audio else RAW_SPEECH_VALIDATOR_VERSION)
                        or asset.metadata.kind != ("audio" if is_audio else "data")
                        or asset.provenance.provider != record.provider
                        or (is_audio and asset.metadata.duration_us != record.duration_us)
                        or (not is_audio and asset.provenance.parent_asset_ids != [record.audio_asset_id])):
                    raise StoreError("invalid_narration", "Narration artifact validation failed.")
                key = path.relative_to(self.store.root).as_posix()
                self._path(key)
                if not reused:
                    connection.execute(t.assets.insert().values(id=asset.id, storage_key=key, record=asset.model_dump(mode="json")))
            connection.execute(t.narrations.insert().values(id=record.id, audio_asset_id=record.audio_asset_id,
                raw_timing_asset_id=record.raw_timing_asset_id, input_hash=record.input_hash, record=record.model_dump(mode="json")))
            from app.storage.cache_service import CacheService
            cache = CacheService(self)
            cache.register("narration", record.input_hash, record, connection=connection)
            if record.synthesis_hash and record.audio_asset_id and record.raw_timing_asset_id:
                cache.register("narration_audio", record.synthesis_hash, record, connection=connection)
        return record

    @staticmethod
    def output_identities(snapshot):
        """Old output IDs identify reviews even when their media is gone."""
        refs = {r.output_asset_id: r.job_id for r in snapshot.clip_reviews if r.output_asset_id}
        inputs = {r.source_asset_id for r in snapshot.clip_reviews}
        for sequence in snapshot.sequences:
            capture = sequence.captured_clip
            if capture:
                refs[capture.output_asset_id] = capture.job_id
                inputs.update((capture.source_asset_id, capture.recipe_asset_id))
            if sequence.reviewed_cut:
                inputs.add(sequence.reviewed_cut.source_asset_id)
            inputs.update(item.asset_id for item in sequence.items)
            inputs.update(item.asset_id for item in sequence.audio)
        inputs.update(aid for scene in snapshot.scenes for aid in scene.asset_choices)
        inputs.update(aid for transcript in snapshot.transcripts for aid in (transcript.asset_id, transcript.raw_asr_asset_id))
        return {aid: job_id for aid, job_id in refs.items() if aid not in inputs}

    def expired_identities(self, connection, snapshot):
        refs = self.output_identities(snapshot)
        if not refs or not self.database.retention_ready:
            return set()
        links, journal = t.clip_output_links, t.retention_objects
        rows = connection.execute(sa.select(links.c.asset_id, links.c.job_id).join(
            journal, journal.c.asset_id == links.c.asset_id).where(
                links.c.asset_id.in_(refs), links.c.export_id == "", journal.c.state.in_(["deleting", "expired"])))
        historical = {row.asset_id for row in rows if refs[row.asset_id] == row.job_id}
        # Saved decisions can identify expired downloads after a later URL submission.
        sources = {r.source_asset_id for r in snapshot.clip_reviews if r.output_asset_id in historical}
        inputs = set(sources)
        for sequence in snapshot.sequences:
            capture = sequence.captured_clip
            if capture and capture.output_asset_id in historical:
                sources.add(capture.source_asset_id)
                inputs.update((capture.source_asset_id, capture.recipe_asset_id))
        inputs.update(transcript.raw_asr_asset_id for transcript in snapshot.transcripts if transcript.asset_id in sources)
        if inputs:
            historical.update(connection.scalars(sa.select(journal.c.asset_id).where(
                journal.c.asset_id.in_(inputs), journal.c.state.in_(["deleting", "expired"]))))
        return historical

    def _validate_snapshot(self, connection, snapshot):
        # Revalidate even when callers constructed a model via unchecked model_copy.
        snapshot = EditSnapshot.model_validate(snapshot.model_dump(mode="json"))
        assets = {}
        historical = self.expired_identities(connection, snapshot)
        for asset_id in snapshot.asset_ids:
            asset, key = self._asset(connection, asset_id)
            assets[asset_id] = asset
            if asset_id in historical:
                continue
            from app.storage.retention_service import assert_available
            assert_available(self, connection, asset_id)
            if not self._path(key).is_file():
                raise StoreError("asset_missing", "A referenced asset is missing. Reimport it before saving.", 422)
        for transcript in snapshot.transcripts:
            metadata = assets[transcript.asset_id].metadata
            intervals = [w.source for w in transcript.words if w.source] + transcript.segments
            if metadata.duration_us is None or any(i.end_us > metadata.duration_us for i in intervals):
                raise StoreError("transcript_bounds", "Transcript timing exceeds its source duration.")
        for sequence in snapshot.sequences:
            if sequence.reviewed_cut and assets[sequence.reviewed_cut.source_asset_id].metadata.has_audio != bool(sequence.audio):
                raise StoreError("audio_bounds", "A reviewed cut must retain the original audio when the source has sound.")
            mapped_words = {}
            for item in sequence.items:
                if item.intentional_black:
                    continue
                media = assets[item.asset_id].metadata
                if media.kind not in {"video", "image"}:
                    raise StoreError("invalid_visual", "Sequence visuals must reference video or images.")
                if media.kind == "video" and (not item.source or item.source.end_us > media.duration_us):
                    raise StoreError("source_bounds", "Video cut must lie within its source duration.")
                if media.kind == "image" and item.source:
                    raise StoreError("image_time", "Still images have sequence time, not source time.")
                if item.source:
                    for transcript in snapshot.transcripts:
                        if transcript.asset_id != item.asset_id:
                            continue
                        for word in transcript.words:
                            if word.source and word.source.start_us < item.source.end_us and word.source.end_us > item.source.start_us:
                                start = item.source_to_sequence_us(max(word.source.start_us, item.source.start_us))
                                end = item.source_to_sequence_us(min(word.source.end_us, item.source.end_us))
                                mapped_words.setdefault(word.id, []).append((start, end))
            for cue in sequence.captions:
                for word_id in cue.word_ids:
                    if word_id not in mapped_words and not sequence.narration_required:
                        raise StoreError("caption_source", "Caption occurrence is not present in this sequence.")
                    if word_id in mapped_words and not any(cue.timeline.start_us < end and cue.timeline.end_us > start for start, end in mapped_words[word_id]):
                        raise StoreError("caption_timing", "Caption timing does not overlap its mapped spoken occurrence.")
            if sequence.captions_required:
                for intervals in mapped_words.values():
                    for start, end in intervals:
                        covered = start
                        for cue in sequence.captions:
                            if cue.timeline.start_us <= covered < cue.timeline.end_us:
                                covered = cue.timeline.end_us
                        if covered < end:
                            raise StoreError("caption_coverage", "Required captions do not cover the mapped speech.")
            for audio in sequence.audio:
                media = assets[audio.asset_id].metadata
                if not media.has_audio or media.duration_us is None or audio.source.end_us > media.duration_us:
                    raise StoreError("audio_bounds", "Audio interval requires an audio stream within source duration.")
        return snapshot

    def _insert_revision(self, connection, project_id, number, snapshot):
        revision = ProjectRevision(project_id=project_id, revision=number, snapshot=snapshot, content_hash=digest(snapshot), created_at=utc_now())
        connection.execute(t.revisions.insert().values(project_id=project_id, revision=number, record=revision.model_dump(mode="json")))
        # Keep provenance in the immutable snapshot without adding a live
        # media reference to a file already claimed by the cleaner.
        historical = self.expired_identities(connection, snapshot)
        live = [a for a in snapshot.asset_ids if a not in historical]
        if live:
            connection.execute(t.revision_assets.insert(), [{"project_id": project_id, "revision": number, "asset_id": a} for a in live])
        return revision

    def _output_rates(self, connection, project_id, revision, sequence_id=None):
        rates = {}
        for column in RATE_COLUMNS:
            table = column.table
            query = sa.select(table.c.sequence_id, column).where(
                table.c.project_id == project_id, table.c.revision == revision)
            if sequence_id is not None:
                query = query.where(table.c.sequence_id == sequence_id)
            for target, rate in connection.execute(query):
                rates[target] = replace(rates.get(target, OutputRates()), **{column.name: rate})
        return rates

    def output_rates(self, project_id, revision, sequence_id):
        with self.engine.connect() as connection:
            return self._output_rates(connection, project_id, revision, sequence_id).get(sequence_id, OutputRates())

    def exported_rates(self, export):
        rates = self.output_rates(export.project_id, export.revision, export.sequence_id)
        if rates == OutputRates():
            return rates
        versions = {**export.dependency_versions, "renderer": export.renderer_version, "preset": export.preset_version}
        key = f"render:{export.sequence_id}"
        if export.input_hash == self.hashes(export.project_id, export.revision, versions)[key]:
            return rates
        # Session 5 workers honored gameplay speed and left the main clip at 1×.
        if rates.clip_rate != NORMAL_RATE and rates.gameplay_rate != NORMAL_RATE and export.input_hash == self.hashes(
                export.project_id, export.revision, versions, ignore_clip_rate=True)[key]:
            return OutputRates(gameplay_rate=rates.gameplay_rate)
        return OutputRates()

    def save(self, project_id, expected_revision, snapshot=None, *, name=None, archived=None, add_asset=None,
             restore_from_revision=None, output_rates_change=None, connection=None):
        with (self.engine.begin() if connection is None else nullcontext(connection)) as connection:
            project = self._project(connection, project_id)
            if project.current_revision != expected_revision:
                raise StoreError("revision_conflict", "Newer edits exist. Reload the current revision before saving.", 409, current_revision=project.current_revision)
            same_media = snapshot is None and not add_asset
            if snapshot is None:
                snapshot = self._revision(connection, project_id).snapshot
            if restore_from_revision is not None and snapshot != self._revision(connection, project_id, restore_from_revision).snapshot:
                raise StoreError("restore_snapshot_mismatch", "The snapshot does not match the revision being restored.", 409)
            if add_asset and add_asset not in snapshot.asset_ids:
                snapshot = snapshot.model_copy(update={"asset_ids": [*snapshot.asset_ids, add_asset]})
            if not same_media:  # A file that is gone meanwhile must not stop a new name or the archive.
                snapshot = self._validate_snapshot(connection, snapshot)
            updated = project.model_copy(update={"current_revision": expected_revision + 1, "updated_at": utc_now(),
                **({"name": name} if name is not None else {}), **({"archived": archived} if archived is not None else {})})
            claimed = connection.execute(t.projects.update().where(t.projects.c.id == project_id, t.projects.c.current_revision == expected_revision).values(
                current_revision=updated.current_revision, record=updated.model_dump(mode="json")))
            if claimed.rowcount != 1:
                raise StoreError("revision_conflict", "Newer edits exist. Reload the current revision before saving.", 409,
                                 current_revision=self._project(connection, project_id).current_revision)
            revision = self._insert_revision(connection, project_id, updated.current_revision, snapshot)
            rates = self._output_rates(connection, project_id, restore_from_revision or expected_revision)
            if output_rates_change:
                sequence_id, choice = output_rates_change
                rates[sequence_id] = choice
            for column in RATE_COLUMNS:
                rows = []
                for sequence in snapshot.sequences:
                    rate = getattr(rates.get(sequence.id, OutputRates()), column.name)
                    if rate != NORMAL_RATE and (column.name == "clip_rate" or sequence.arcade_loop):
                        rows.append({"project_id": project_id, "revision": revision.revision,
                                     "sequence_id": sequence.id, column.name: rate})
                if rows:
                    connection.execute(column.table.insert(), rows)
        return revision

    def hashes(self, project_id, revision, versions=None, *, connection=None, ignore_clip_rate=False):
        with (self.engine.connect() if connection is None else nullcontext(connection)) as connection:
            project = self._project(connection, project_id)
            snapshot = self._revision(connection, project_id, revision).snapshot
            hashes = {a: self._asset(connection, a)[0].sha256 for a in snapshot.asset_ids}
            rates = self._output_rates(connection, project_id, revision)
        if ignore_clip_rate:
            rates = {key: replace(value, clip_rate=NORMAL_RATE) for key, value in rates.items()}
        return dependency_hashes(snapshot, hashes, language=project.language, profile=project.content_profile,
                                 versions=versions, output_rates=rates)

    def record_export(self, export: Export, *, artifact=None, sidecar_artifacts=(), connection=None):
        export = Export.model_validate(export.model_dump(mode="json"))
        revision = self.get_revision(export.project_id, export.revision)
        if export.sequence_id not in {s.id for s in revision.snapshot.sequences}:
            raise StoreError("sequence_missing", "Export sequence does not exist in this revision.")
        if artifact is None:
            asset, _ = self.asset_path(export.asset_id)
        else:
            asset, path = artifact
            path = self.store.check(path)
            key = path.relative_to(self.store.root).as_posix()
            self._path(key)
            if asset.id != export.asset_id or not path.is_file() or path.stat().st_size != asset.size_bytes:
                raise StoreError("invalid_export", "Export artifact does not match its validated asset.")
        if asset.metadata.kind != "video":
            raise StoreError("invalid_export", "An export must reference a validated video.")
        expected = self.hashes(export.project_id, export.revision, {**export.dependency_versions,
            "renderer": export.renderer_version, "preset": export.preset_version})[f"render:{export.sequence_id}"]
        if expected != export.input_hash:
            raise StoreError("export_hash_mismatch", "Export input hash does not match its revision.")
        sidecars = export.caption_sidecars.model_dump() if export.caption_sidecars else {}
        if any(subtitle.id not in sidecars.values() for subtitle, _ in sidecar_artifacts):
            raise StoreError("invalid_export", "A caption file does not belong to this export.")
        with self.publication(connection) as connection:
            if artifact is not None:
                connection.execute(t.assets.insert().values(id=asset.id, storage_key=key, record=asset.model_dump(mode="json")))
            for subtitle, path in sidecar_artifacts:
                self.register_asset(subtitle, path, connection=connection)
            for kind, asset_id in sidecars.items():
                subtitle, _ = self._asset(connection, asset_id)
                if (subtitle.metadata.kind, subtitle.metadata.format_name, subtitle.provenance.parent_asset_ids) != (
                        "data", kind, [export.asset_id]):
                    raise StoreError("invalid_export", "A caption file does not match this export's video and format.")
            connection.execute(t.exports.insert().values(id=export.id, project_id=export.project_id, revision=export.revision,
                asset_id=export.asset_id, record=export.model_dump(mode="json")))
            from app.storage.cache_service import CacheService
            CacheService(self).register(export.kind, export.input_hash, export, scope=export.project_id, connection=connection)
        return export

    def find_cached_export(self, project_id, input_hash, *, kind="export"):
        from app.storage.cache_service import CacheService
        return CacheService(self).find(kind, input_hash, scope=project_id)

    def find_export(self, project_id, revision, sequence_id, input_hash, *, kind="export"):
        with self.engine.connect() as connection:
            row = connection.execute(sa.select(t.exports.c.record).where(
                t.exports.c.project_id == project_id, t.exports.c.revision == revision,
                t.exports.c.record["sequence_id"].as_string() == sequence_id,
                t.exports.c.record["input_hash"].as_string() == input_hash,
                t.exports.c.record["kind"].as_string() == kind)
                .order_by(t.exports.c.record["created_at"].as_string().desc()).limit(1)).scalar_one_or_none()
        return Export.model_validate(row) if row else None

    def list_exports(self, project_id, *, limit=100, offset=0):
        self.get_project(project_id)
        with self.engine.connect() as connection:
            return [Export.model_validate(r) for r in connection.execute(sa.select(t.exports.c.record).where(t.exports.c.project_id == project_id).order_by(t.exports.c.id).limit(limit).offset(offset)).scalars()]

    def get_export(self, export_id):
        with self.engine.connect() as connection:
            row = connection.execute(sa.select(t.exports.c.record).where(t.exports.c.id == export_id)).scalar_one_or_none()
        if row is None:
            raise StoreError("export_missing", "Export not found.", 404)
        return Export.model_validate(row)

    def get_job(self, job_id):
        with self.engine.connect() as connection:
            row = connection.execute(sa.select(t.jobs.c.record).where(t.jobs.c.id == job_id)).scalar_one_or_none()
        if row is None:
            raise StoreError("job_missing", "Job not found.", 404)
        return Job.model_validate(row)

    def list_jobs(self, project_id, *, limit=100, offset=0, kind=None, sequence_id=None):
        self.get_project(project_id)
        query = sa.select(t.jobs.c.record).where(t.jobs.c.project_id == project_id)
        if self.database.clip_posts_ready:
            # Copies made for Instagram are listed in the Instagram queue. They are not results of the project.
            query = query.where(t.jobs.c.id.not_in(sa.select(t.clip_posts.c.job_id)))
        if kind is not None:
            query = query.where(t.jobs.c.record["kind"].as_string() == kind)
        if sequence_id is not None:
            query = query.where(t.jobs.c.record["sequence_id"].as_string() == sequence_id)
        with self.engine.connect() as connection:
            return [Job.model_validate(r) for r in connection.execute(query
                .order_by(t.jobs.c.record["created_at"].as_string().desc(), t.jobs.c.id.desc()).limit(limit).offset(offset)).scalars()]
