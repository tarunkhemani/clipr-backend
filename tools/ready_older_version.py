"""Before going back to the version of 29 December 2026 or older:  python -B -m tools.ready_older_version

That version cannot open a draft that names the spoken language. This saves such a draft once more without the choice,
as an ordinary edit, so the history keeps what was chosen. Finished jobs and clips are not touched.
A clip posted by hand that still waits would stop the whole Instagram queue there, so this ends with code 3 while there is one.
"""
import sys
import uuid

import sqlalchemy as sa

from app.core.settings import get_settings
from app.domain.drafts import DraftSave
from app.storage import tables as t
from app.storage.database import Database
from app.storage.draft_service import DraftService
from app.storage.repository import Repository


def waiting_posts(connection):
    if not sa.inspect(connection).has_table(t.clip_posts.name):
        return 0
    return connection.execute(sa.select(sa.func.count()).select_from(t.clip_posts
        .join(t.publishing_batches, t.publishing_batches.c.job_id == t.clip_posts.c.job_id)
        .join(t.publishing_deliveries, t.publishing_deliveries.c.batch_id == t.publishing_batches.c.id))
        .where(t.publishing_deliveries.c.state.not_in(("published", "cancelled", "failed")))).scalar_one()


def main():
    database, changed = Database(get_settings().data_dir), 0
    try:
        with database.engine.connect() as connection:
            if waiting := waiting_posts(connection):
                print(f"{waiting} clips posted by hand still wait. Let them go out, or cancel them on the queue page, then go back.", file=sys.stderr)
                raise SystemExit(3)
        service = DraftService(Repository(database))
        with database.engine.connect() as connection:
            projects = connection.execute(sa.select(t.project_drafts.c.project_id).distinct()).scalars().all()
        for project_id in projects:
            saved = service.get(project_id)
            if getattr(saved.draft, "spoken_language", None) is None:
                continue
            service.save(project_id, DraftSave(expected_revision=saved.project.current_revision, save_id=uuid.uuid4().hex,
                name=saved.project.name, draft=saved.draft.model_copy(update={"spoken_language": None})))
            changed += 1
    finally:
        database.close()
    print(f"{changed} drafts were saved again without a spoken language")
    return changed


if __name__ == "__main__":
    main()
