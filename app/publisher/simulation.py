"""Durable local stand-ins for private storage and two publishing services.

The ledger is separate from Clipr's database so an accepted send can outlive
a publisher crash. Every successful send creates a post, including duplicates.
"""
from contextlib import closing, contextmanager
from hashlib import sha256 as hash_bytes
import sqlite3

from app.domain.base import new_id, utc_now
from app.domain.publishing_delivery import ProviderReply
from app.media.assets import AssetStore
from app.storage.publishing_staging import ObjectReceipt
from app.storage.resource_service import time_us
from app.storage.retention_service import from_us

SIMULATION_BYTES = 64 * 1024 * 1024
MARKER = ".clipr-publishing-simulation"


class SimulatedServices:
    def __init__(self, root, *, clock=utc_now):
        self.clock = clock
        self.path = AssetStore(root).check(root / "fake-services.sqlite3")
        with self._database() as db:
            db.execute("CREATE TABLE IF NOT EXISTS objects (id TEXT PRIMARY KEY, payload BLOB, created_us INTEGER)")
            db.execute("""CREATE TABLE IF NOT EXISTS posts (
                post_id TEXT PRIMARY KEY, operation_id TEXT, delivery_id TEXT, platform TEXT,
                account_id TEXT, sha256 TEXT, published_us INTEGER)""")

    @contextmanager
    def _database(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            yield db

    def read(self, object_id):
        with self._database() as db:
            row = db.execute("SELECT payload FROM objects WHERE id=?", (object_id,)).fetchone()
        if not row:
            raise FileNotFoundError()
        return row[0]

    def head(self, object_id):
        try:
            payload = self.read(object_id)
        except FileNotFoundError:
            return None
        return ObjectReceipt(len(payload), hash_bytes(payload).hexdigest())

    def put_if_absent(self, object_id, source_path, *, size_bytes, sha256):
        if not 0 < size_bytes <= SIMULATION_BYTES:
            raise OSError("Unsupported simulation size")
        with source_path.open("rb") as stream:
            payload = stream.read(size_bytes + 1)
        if len(payload) != size_bytes or hash_bytes(payload).hexdigest() != sha256:
            raise OSError("Simulation source changed")
        with self._database() as db:
            db.execute("INSERT OR IGNORE INTO objects VALUES (?, ?, ?)", (object_id, payload, time_us(self.clock())))

    def delete(self, object_id):
        with self._database() as db:
            db.execute("DELETE FROM objects WHERE id=?", (object_id,))

    def old_objects(self, before):
        with self._database() as db:
            return [row[0] for row in db.execute("SELECT id FROM objects WHERE created_us < ?", (time_us(before),))]

    def send(self, operation, object_id):
        if self.head(object_id) != ObjectReceipt(operation.size_bytes, operation.sha256):
            return ProviderReply(outcome="rejected")
        now, post_id = self.clock(), new_id()
        with self._database() as db:
            db.execute("INSERT INTO posts VALUES (?, ?, ?, ?, ?, ?, ?)",
                       (post_id, operation.id, operation.delivery_id, operation.account.platform,
                        operation.account.account_id, operation.sha256, time_us(now)))
        return ProviderReply(outcome="published", post_id=post_id, published_at=now)

    def check(self, operation):
        with self._database() as db:
            rows = db.execute("""SELECT post_id, published_us FROM posts
                WHERE operation_id=? AND delivery_id=? AND platform=? AND account_id=? AND sha256=?""",
                (operation.id, operation.delivery_id, operation.account.platform, operation.account.account_id,
                 operation.sha256)).fetchall()
        if len(rows) != 1:
            return ProviderReply(outcome="unknown")
        return ProviderReply(outcome="published", post_id=rows[0][0], published_at=from_us(rows[0][1]))
