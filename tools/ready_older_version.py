"""Before going back to the version of 29 December 2026 or older:  python -B -m tools.ready_older_version

That version cannot open a draft that names the spoken language. This saves such a draft once more without the choice,
as an ordinary edit, so the history keeps what was chosen. Finished jobs and clips are not touched.
"""
import uuid

import sqlalchemy as sa

from app.core.settings import get_settings
from app.domain.drafts import DraftSave
from app.storage import tables as t
from app.storage.database import Database
from app.storage.draft_service import DraftService
from app.storage.repository import Repository


def main():
    database, changed = Database(get_settings().data_dir), 0
    try:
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
