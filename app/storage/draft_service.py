"""Revision-aware, replayable draft saves; originals and edit history stay intact."""
from contextlib import contextmanager

import sqlalchemy as sa

from app.domain.drafts import ClipDraft, ClipPreferences, DraftSave, ProjectWorkspace, StoryDraft, TemplateDraft
from app.domain.hashing import digest
from app.domain.youtube import linked_part
from app.storage import tables as t
from app.storage.repository import StoreError


class DraftService:
    def __init__(self, repository):
        self.repository = repository

    @contextmanager
    def transaction(self):
        with self.repository.engine.connect() as connection:
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            try:
                yield connection
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def create(self, request, client_id, key):
        from app.storage.job_service import submission_identity
        client_id, key = submission_identity(client_id, key)
        request_hash = digest(request)
        with self.transaction() as connection:
            prior = connection.execute(sa.select(t.project_creation_keys).where(
                t.project_creation_keys.c.client_id == client_id,
                t.project_creation_keys.c.key == key)).mappings().one_or_none()
            if prior:
                if prior["request_hash"] != request_hash:
                    raise StoreError("idempotency_conflict", "This project key already identifies different input. Use a new key for a new project.", 409)
                return self.repository._project(connection, prior["project_id"])
            project = self.repository.create_project(request, connection=connection)
            connection.execute(t.project_creation_keys.insert().values(client_id=client_id, key=key,
                request_hash=request_hash, project_id=project.id))
            return project

    def _legacy_draft(self, connection, project):
        # Old creation projects remain reopenable; no provider or media request.
        row = connection.execute(sa.select(t.job_queue.c.payload).join(t.jobs,
            t.job_queue.c.job_id == t.jobs.c.id).where(t.jobs.c.project_id == project.id,
            t.job_queue.c.workflow.in_(["clip_extraction", "template_video", "script_video"]),
            sa.func.json_type(t.job_queue.c.payload, "$.parameters.post_clip").is_(None))
            .order_by(t.jobs.c.record["created_at"].as_string().desc(), t.jobs.c.id.desc()).limit(1)).scalar_one_or_none()
        parameters = row.get("parameters", {}) if row else {}
        if project.kind == "clips":
            file_source = parameters.get("manual_source") or parameters.get("file_mode") == "automatic"
            url, part = parameters.get("url", ""), linked_part(parameters.get("url"))
            return ClipDraft(url=url.partition("#")[0] if part else url,
                **(dict(zip(("part_start_seconds", "part_end_seconds"), part)) if part else {}),
                source_asset_id=parameters.get("source_asset_id") if file_source else None,
                file_mode=parameters.get("file_mode"),
                **{key: parameters[key] for key in ClipPreferences.model_fields if key in parameters})
        voice = parameters.get("voice", "christopher")
        if project.kind == "template":
            return TemplateDraft(topic=parameters.get("topic", ""), template=parameters.get("template", "random_facts"),
                voice=voice, background_asset_id=parameters.get("source_asset_id"))
        snapshot = self.repository._revision(connection, project.id).snapshot
        return StoryDraft(script=" ".join(w.text for w in snapshot.script) if snapshot.script else parameters.get("script", ""),
            voice=snapshot.settings.voice)

    def _get(self, connection, project_id):
        project = self.repository._project(connection, project_id)
        record = connection.execute(sa.select(t.project_drafts.c.record).where(
            t.project_drafts.c.project_id == project_id).order_by(t.project_drafts.c.revision.desc()).limit(1)).scalar_one_or_none()
        if record:
            return ProjectWorkspace.model_validate(record).model_copy(update={"project": project})
        return ProjectWorkspace(project=project, draft=self._legacy_draft(connection, project))

    def get(self, project_id):
        # A read transaction sees one consistent project/draft pair.
        with self.repository.engine.connect() as connection:
            connection.exec_driver_sql("BEGIN")
            return self._get(connection, project_id)

    def save(self, project_id, request):
        request = DraftSave.model_validate(request.model_dump(mode="json"))
        request_hash = digest(request)
        with self.transaction() as connection:
            prior = connection.execute(sa.select(t.project_drafts).where(
                t.project_drafts.c.project_id == project_id,
                t.project_drafts.c.save_id == request.save_id)).mappings().one_or_none()
            if prior:
                if prior["request_hash"] != request_hash:
                    raise StoreError("idempotency_conflict", "This save key already identifies different edits. Check the saved draft before retrying.", 409)
                return ProjectWorkspace.model_validate(prior["record"])
            project = self.repository._project(connection, project_id)
            if project.current_revision != request.expected_revision:
                raise StoreError("revision_conflict", "Newer edits exist. Review the saved draft before saving your changes.", 409,
                    current_revision=project.current_revision)
            if request.draft.kind != project.kind:
                raise StoreError("draft_kind_mismatch", "This draft belongs to another project type.")
            source_id = None
            if isinstance(request.draft, ClipDraft):
                source_id = request.draft.source_asset_id
            elif isinstance(request.draft, TemplateDraft):
                source_id = request.draft.background_asset_id
            if source_id:
                asset, _ = self.repository._asset(connection, source_id)
                if asset.metadata.kind != "video":
                    message = "Choose a video background." if isinstance(request.draft, TemplateDraft) else "Choose a file containing a video stream."
                    raise StoreError("no_video", message)
            saved = self.repository.save(project_id, request.expected_revision, name=request.name,
                add_asset=source_id, connection=connection)
            result = ProjectWorkspace(project=self.repository._project(connection, project_id), draft=request.draft,
                draft_revision=saved.revision, save_id=request.save_id, saved_at=saved.created_at)
            connection.execute(t.project_drafts.insert().values(project_id=project_id, revision=saved.revision,
                save_id=request.save_id, request_hash=request_hash, record=result.model_dump(mode="json")))
            return result
