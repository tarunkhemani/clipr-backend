"""Run inside the owner API container to submit an uploaded source for a failed import."""
import json
import sys

from app.core.settings import get_settings
from app.domain.youtube import linked_part
from app.media.video_parts import check_part_upload
from app.media.youtube import clip_link
from app.storage.database import Database
from app.storage.draft_service import DraftService
from app.storage.job_service import JobService
from app.storage.repository import Repository


def resume(failed_id, asset_id, checksum, expected_revision):
    settings = get_settings()
    db = Database(settings.data_dir)
    try:
        repo = Repository(db)
        service = JobService(repo, settings=settings)
        failed = repo.get_job(failed_id)
        if failed.kind != "clip_extraction" or failed.state != "failed" or not any(
            s.name == "import" and s.state == "failed" for s in failed.stages
        ):
            raise ValueError("Choose a clip job whose source import failed.")
        key = failed_id + ":" + checksum
        client = "owner-file-recovery"
        prior = service.queue.find_submission(client, failed.project_id, key)
        if prior:
            return prior
        workspace = DraftService(repo).get(failed.project_id)
        if workspace.project.current_revision != int(expected_revision):
            raise ValueError("The project changed during upload. Reopen the project before retrying.")
        draft = workspace.draft
        source_url = service.queue.plan_for(failed.id).parameters["url"]
        if draft.kind != "clips" or draft.source_asset_id or clip_link(draft.model_dump()) != source_url:
            raise ValueError("The current project draft has a different source.")
        source = repo.get_asset(asset_id)
        if source.sha256 != checksum or source.metadata.kind != "video":
            raise ValueError("The registered file does not match the supplied video.")
        if part := linked_part(source_url):
            check_part_upload(source.metadata.duration_us, part)
        return service.submit_creation("clip_extraction", draft.model_dump(exclude={"kind"}),
            client_id=client, idempotency_key=key, project_id=failed.project_id,
            expected_revision=workspace.project.current_revision, retained_source=source)
    finally:
        db.close()


if __name__ == "__main__":
    job = resume(*sys.argv[1:])
    print(json.dumps({"id": job.id, "project_id": job.project_id}))
