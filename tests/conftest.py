"""Shared test set-up: a ready-made database, a pretend disk and the list of slow tests.

    pytest -m "not slow"     the quick tests, for every change
    pytest                   everything

Set CLIPR_TEST_REAL_SETUP=1 to run all migrations for every test and to use this PC's real free space.
"""
from collections import namedtuple
import os
from pathlib import Path
import shutil
import sqlite3
from contextlib import closing

import pytest
import sqlalchemy as sa

GIB = 1024 ** 3
SLOW = Path(__file__).with_name("slow_tests.txt")
DiskUsage = namedtuple("DiskUsage", "total used free")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: took over three seconds, listed in tests/slow_tests.txt")


def pytest_collection_modifyitems(items):
    names = {line.strip() for line in SLOW.read_text("utf8").splitlines() if line.strip() and not line.startswith("#")}
    for item in items:
        if f"{item.path.name}::{getattr(item, 'originalname', None) or item.name}" in names:
            item.add_marker(pytest.mark.slow)


@pytest.fixture(scope="session", autouse=True)
def quick_setup(tmp_path_factory):
    if os.environ.get("CLIPR_TEST_REAL_SETUP"):
        yield
        return
    from app.storage.database import Database
    from app.worker import clip_evidence
    migrate, connect = Database.upgrade, Database.__init__
    template = tmp_path_factory.mktemp("database-template") / "clipr.sqlite3"

    def ready_made():
        # Built once for each run by the real migrations, so it can never be out of date.
        if not template.exists():
            folder = tmp_path_factory.mktemp("database-build")
            database = Database(folder)
            try:
                migrate(database)
            finally:
                database.close()
            with closing(sqlite3.connect(folder / "clipr.sqlite3")) as source, closing(sqlite3.connect(template)) as target:
                source.backup(target)
        return template

    def upgrade(self, revision="head"):
        # A test that starts at an older revision still runs the real steps from there.
        if revision == "head" and not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ready_made(), self.path)
        return migrate(self, revision)

    def without_syncing(self, root):
        connect(self, root)
        # A test database only has to survive a stopped process, not a power cut.
        sa.event.listen(self.engine, "connect", lambda connection, _: connection.execute("PRAGMA synchronous=OFF"))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Database, "upgrade", upgrade)
        patch.setattr(Database, "__init__", without_syncing)
        # Tests about a full disk set their own value on top of this one.
        patch.setattr(shutil, "disk_usage", lambda path: DiskUsage(256 * GIB, 192 * GIB, 64 * GIB))
        # The helper gets two seconds in the app. A busy PC can need longer just to start Python.
        patch.setattr(clip_evidence, "FIXTURE_TIMEOUT_SECONDS", 20)
        yield


@pytest.fixture
def earlier_selection(monkeypatch):
    """Jobs as they were planned before every moment was compared. Saved jobs and the two switches still use this way."""
    from app.core.settings import get_settings
    monkeypatch.setenv("CLIPR_CLIP_COMPARE_ALL", "false")
    monkeypatch.setenv("CLIPR_CLIP_LINE_TIMES", "false")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
