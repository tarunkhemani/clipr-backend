from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import sqlite3
import time

from alembic import command
from alembic.config import Config
import sqlalchemy as sa
import threading

from app.media.assets import AssetStore
from app.storage.tables import clip_output_links, clip_output_windows, clip_posts, clip_rates, publishing_intake, render_transforms

SET_ASIDE = "newer"  # Holds a queued link that an older version could not read.
# The same for a link with hashtags. The version of 1 January 2027 (4a4bb70) brings back what is under "newer", and could not read it.
SET_ASIDE_HASHTAGS = "newer_hashtags"

# Alembic's EnvironmentContext is process-global. Serialize local startup migrations.
_migration_lock = threading.Lock()
_patience = ContextVar("clipr_database_patience", default=0)


def is_busy(error):
    """Whether another process held the database. Nothing was saved and nothing is wrong with the work itself."""
    original = getattr(error, "orig", error)
    return isinstance(original, sqlite3.OperationalError) and (getattr(original, "sqlite_errorcode", None) or 0) & 0xFF in {
        sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}


@contextmanager
def patient_writes(seconds):
    """A running step may wait this long for the database. Everyone else gives up after SQLite's own ten seconds."""
    token = _patience.set(seconds)
    try:
        yield
    finally:
        _patience.reset(token)


def begin_writing(connection):
    deadline = time.monotonic() + _patience.get()
    while True:
        try:
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            return
        except sa.exc.OperationalError as error:
            if not is_busy(error) or time.monotonic() >= deadline:
                raise
        time.sleep(.05)


class Database:
    def __init__(self, root: Path):
        self.retention_ready = False
        self.publishing_ready = False
        self.publishing_media_ready = False
        self.publishing_dispatch_ready = False
        self.publishing_intake_ready = False
        self.instagram_queue_controls_ready = False
        self.clip_posts_ready = False
        self.store = AssetStore(root)
        self.path = self.store.check(root / "clipr.sqlite3")
        # Also protect SQLite's adjacent write-ahead-log/shared-memory files.
        for suffix in ("-wal", "-shm", "-journal"):
            self.store.check(Path(str(self.path) + suffix))
        self.engine = sa.create_engine(sa.URL.create("sqlite", database=str(self.path)),
                                      connect_args={"check_same_thread": False, "timeout": 10})

        @sa.event.listens_for(self.engine, "connect")
        def configure(connection, _):
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=10000")

    def upgrade(self, revision: str = "head"):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _migration_lock, self.engine.connect() as connection:
            connection.exec_driver_sql("PRAGMA journal_mode=WAL")
            connection.commit()
            # API and the separately started worker may initialize together.
            # Reserve the database writer before Alembic reads its revision.
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            config = Config()
            config.set_main_option("script_location", str(Path(__file__).with_name("migrations")))
            config.attributes["connection"] = connection
            command.upgrade(config, revision)
            # An additive extension lets the previous reader keep opening this
            # database at its existing Alembic revision during a rollback.
            render_transforms.create(connection, checkfirst=True)
            clip_rates.create(connection, checkfirst=True)
            clip_output_windows.create(connection, checkfirst=True)
            clip_output_links.create(connection, checkfirst=True)
            if sa.inspect(connection).has_table("publishing_intake"):
                clip_posts.create(connection, checkfirst=True)
            if sa.inspect(connection).has_table("publishing_intake"):
                # Queued links that tools/ready_older_version.py hid from an older version.
                for name in (SET_ASIDE, SET_ASIDE_HASHTAGS):
                    for sequence, request in connection.execute(sa.select(publishing_intake.c.sequence, publishing_intake.c.request)
                            .where(sa.func.json_type(publishing_intake.c.request, "$." + name) == "object")).all():
                        connection.execute(publishing_intake.update().where(publishing_intake.c.sequence == sequence).values(request=request[name]))
            connection.commit()
            inspector = sa.inspect(connection)
            self.retention_ready = inspector.has_table("retention_objects")
            self.publishing_ready = inspector.has_table("publishing_intents")
            self.publishing_media_ready = inspector.has_table("publishing_transfers")
            self.publishing_dispatch_ready = inspector.has_table("publishing_dispatch")
            self.publishing_intake_ready = inspector.has_table("publishing_intake")
            self.clip_posts_ready = inspector.has_table("clip_posts_v1")
            self.instagram_queue_controls_ready = inspector.has_table("instagram_queue_controls")

    def close(self):
        self.engine.dispose()
