"""Whether Clipr is idle, a copy of its database, and whether a release left the Instagram queue as it was.

    python3 release_state.py check
    python3 release_state.py backup FILE     check, then copy the database
    python3 release_state.py compare FILE    after the new version has started
"""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import time

DATABASE = Path("/var/lib/freeclip/media/clipr.sqlite3")
# A release takes a minute or two. Nothing may be due before it is over.
QUIET_US = 15 * 60 * 1_000_000
UNCHANGED = ("intake", "intents", "deliveries", "reservations", "metadata", "edits", "attempts", "reels")


def busy(db, now):
    conditions = {
        "job_queue": "state IN ('queued','running')", "executions": "state='active'",
        "download_leases": f"lease_expires_us>{now}", "publishing_dispatch": "claim_id IS NOT NULL",
        "publishing_transfers": f"expires_us>{now}", "publishing_media": "state IN ('copying','deleting')",
        "publishing_intake": "state NOT IN ('promoted','cancelled','failed')",
        "publishing_batches": "expanded_us IS NULL", "retention_objects": "state='deleting'",
        "publishing_attempts": "finished_us IS NULL",
    }
    found = {}
    for table, condition in conditions.items():
        if count := db.execute(f"SELECT count(*) FROM {table} WHERE {condition}").fetchone()[0]:
            found[table] = count
    # A Reel that waits for the owner has no clock running. Every other open one must be due later,
    # also a refused one that waits for its next try, for example until YouTube's limit ends.
    if soon := db.execute("""SELECT count(*) FROM publishing_deliveries d JOIN publishing_reservations r ON r.delivery_id=d.id
            LEFT JOIN publishing_dispatch x ON x.delivery_id=d.id
            WHERE d.state NOT IN ('published','cancelled','failed','needs_review','paused')
            AND (d.state NOT IN ('queued','retrying') OR x.operation_id IS NOT NULL
                OR (d.state='queued' AND r.scheduled_us<=:soon)
                OR (d.state='retrying' AND coalesce(x.next_attempt_us,0)<=:soon))""", {"soon": now + QUIET_US}).fetchone()[0]:
        found["Reels due within 15 minutes"] = soon
    return found


def shown(value):
    """A link that was hidden from an older version, as the newer one brings it back."""
    for name in ("newer", "newer_hashtags"):
        if isinstance(value, str) and value.startswith(f'{{"{name}": '):
            return json.dumps(json.loads(value)[name])
    return value


def queue(db):
    return {name: [tuple(map(shown, row)) for row in db.execute(f"SELECT * FROM publishing_{name} ORDER BY rowid")] for name in UNCHANGED}


def read_only(path):
    return closing(sqlite3.connect(f"{Path(path).as_uri()}?mode=ro", uri=True, timeout=20))


def main(mode, path=None, *, database=DATABASE):
    with read_only(database) as db:
        if mode == "compare":
            with read_only(path) as before:
                changed = [name for name, rows in queue(before).items() if queue(db)[name] != rows]
            if changed:
                raise SystemExit(f"The Instagram queue changed during the release: {', '.join(changed)}")
            print("The Instagram queue is unchanged")
            return
        if found := busy(db, time.time_ns() // 1000):
            raise SystemExit("Clipr is busy: " + ", ".join(f"{name} {count}" for name, count in found.items()))
        print("Clipr is idle")
        if mode == "backup":
            with closing(sqlite3.connect(path)) as copy:
                db.backup(copy)
                if copy.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    raise SystemExit("The copy of the database is damaged")
            print(f"Database copied to {path}")
        elif mode != "check":
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
