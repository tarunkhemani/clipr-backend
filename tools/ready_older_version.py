"""Before going back to an older version:  python -B -m tools.ready_older_version [languages] [parts]

Without a word it prepares for the version of 29 December 2026 or older. A word names what the older version already knows.

languages  Otherwise a draft that names the spoken language could not be opened there, so it is saved once more without
           the choice. A clip posted by hand that still waits would stop the whole Instagram queue there, so this ends
           with code 3 while there is one.
parts      Otherwise a draft with a chosen part of its video could not be opened there, so the part moves into its link
           (#t=7200-14400). The older version ignores that ending and would use the whole video. A newer one reads it.
           Downloads from Twitch and Kick are counted, because the older version never deletes them.

Drafts are saved as ordinary edits, so the history keeps what was chosen. Finished jobs and clips are not touched.
"""
import sys
import uuid

import sqlalchemy as sa

from app.core.settings import get_settings
from app.domain.drafts import DraftSave
from app.domain.youtube import part_link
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


def for_older(draft, known):
    """What to change in a draft so that the older version can open it."""
    change = {}
    if "languages" not in known and getattr(draft, "spoken_language", None) is not None:
        change["spoken_language"] = None
    if "parts" not in known:
        start, end = getattr(draft, "part_start_seconds", None), getattr(draft, "part_end_seconds", None)
        if (start, end) != (None, None):
            change.update(part_start_seconds=None, part_end_seconds=None)
            address = draft.url.strip().partition("#")[0]
            link = part_link(address, (start or 0, end))
            if address and end is not None and len(link) <= 2048:  # A start alone has no place in a link.
                change["url"] = link
    return change


def stream_downloads(connection):
    """How many saved videos from Twitch and Kick are on the disk, and their bytes."""
    record, gone = t.assets.c.record, sa.exists().where(t.retention_objects.c.asset_id == t.assets.c.id, t.retention_objects.c.state == "expired")
    return connection.execute(sa.select(sa.func.count(), sa.func.coalesce(sa.func.sum(record["size_bytes"].as_integer()), 0))
        .where(record["provenance"]["origin"].as_string() == "provider",
               record["provenance"]["provider"].as_string().in_(("twitch", "kick")), ~gone)).one()


def main(known=()):
    database, changed = Database(get_settings().data_dir), 0
    try:
        with database.engine.connect() as connection:
            if "languages" not in known and (waiting := waiting_posts(connection)):
                print(f"{waiting} clips posted by hand still wait. Let them go out, or cancel them on the queue page, then go back.", file=sys.stderr)
                raise SystemExit(3)
        service = DraftService(Repository(database))
        with database.engine.connect() as connection:
            projects = connection.execute(sa.select(t.project_drafts.c.project_id).distinct()).scalars().all()
        for project_id in projects:
            saved = service.get(project_id)
            change = for_older(saved.draft, known)
            if not change:
                continue
            service.save(project_id, DraftSave(expected_revision=saved.project.current_revision, save_id=uuid.uuid4().hex,
                name=saved.project.name, draft=saved.draft.model_copy(update=change)))
            changed += 1
        if "parts" not in known:
            with database.engine.connect() as connection:
                count, size = stream_downloads(connection)
            if count:
                print(f"WARNING: {count} videos from Twitch or Kick ({size / 1e9:.1f} GB) are still here. The older version never deletes them. "
                      "The newer one does, once it runs again.", file=sys.stderr)
    finally:
        database.close()
    print(f"{changed} drafts were saved again so that the older version can open them")
    return changed


if __name__ == "__main__":
    main(sys.argv[1:])
