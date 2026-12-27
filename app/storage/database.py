from pathlib import Path

from alembic import command
from alembic.config import Config
import sqlalchemy as sa
import threading

from app.media.assets import AssetStore
from app.storage.tables import clip_output_links, clip_output_windows, clip_rates, render_transforms

# Alembic's EnvironmentContext is process-global. Serialize local startup migrations.
_migration_lock = threading.Lock()


class Database:
    def __init__(self, root: Path):
        self.retention_ready = False
        self.publishing_ready = False
        self.publishing_media_ready = False
        self.publishing_dispatch_ready = False
        self.publishing_intake_ready = False
        self.instagram_queue_controls_ready = False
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
            connection.commit()
            inspector = sa.inspect(connection)
            self.retention_ready = inspector.has_table("retention_objects")
            self.publishing_ready = inspector.has_table("publishing_intents")
            self.publishing_media_ready = inspector.has_table("publishing_transfers")
            self.publishing_dispatch_ready = inspector.has_table("publishing_dispatch")
            self.publishing_intake_ready = inspector.has_table("publishing_intake")
            self.instagram_queue_controls_ready = inspector.has_table("instagram_queue_controls")

    def close(self):
        self.engine.dispose()
