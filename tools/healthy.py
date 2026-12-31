"""Answer Docker's question whether a part of Clipr still responds:  python -B -m tools.healthy api|worker"""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from urllib.request import urlopen


def api():
    with urlopen("http://127.0.0.1:8000/health", timeout=8) as answer:
        return json.load(answer)["status"] == "ok"


def worker():
    # Every worker renews its own line, also in the middle of a long step.
    path = Path(os.environ["CLIPR_DATA_DIR"]) / "clipr.sqlite3"
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=8)) as db:
        return bool(db.execute("SELECT count(*) FROM worker_heartbeats WHERE lease_expires_us>?",
                               (time.time_ns() // 1000,)).fetchone()[0])


if __name__ == "__main__":
    raise SystemExit(0 if {"api": api, "worker": worker}[sys.argv[1]]() else 1)
