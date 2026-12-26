"""Run the real launcher against two independent, disposable SQLite databases."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import timedelta
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Event

from app.domain.base import new_id
from app.publisher.simulation import MARKER
from app.storage import tables as t
from app.storage.retention_service import from_us
from app.worker.contracts import StageOutput
from app.worker.runtime import Worker
from test_publisher import slots
from test_publishing_queue import Clock, NOON_IST, approved_jobs, claim_render, complete_render, register_clip, repo, rows, saved_request
from test_publishing_staging import portrait_mp4s

BACKEND = Path(__file__).resolve().parents[1]

# Inject a fixed clock and a process exit only in the test child. The ordinary
# CLI has neither a time override nor a crash switch.
CHILD = """
from datetime import datetime
import os
import sys
from publisher import main
from app.publisher.simulation import SimulatedServices
now = datetime.fromisoformat(sys.argv.pop(1))
if sys.argv.pop(1) == "crash":
    normal_send = SimulatedServices.send
    def lose_response(service, operation, object_id):
        reply = normal_send(service, operation, object_id)
        if operation.account.platform == "instagram" and reply.outcome == "published":
            os._exit(86)
        return reply
    SimulatedServices.send = lose_response
main(clock=lambda: now)
"""


def launch(root, now, *, crash=False):
    result = subprocess.run([sys.executable, "-B", "-c", CHILD, now.isoformat(), "crash" if crash else "normal",
                             "--simulation-dir", str(root), "--once"], cwd=BACKEND, capture_output=True, timeout=30)
    assert result.returncode == (86 if crash else 0), result.stderr
    assert b"simulated_publisher_ready" in result.stderr


def command(root, action, expected=0):
    result = subprocess.run([sys.executable, "-B", "publisher.py", "--simulation-dir", str(root), action],
                            cwd=BACKEND, capture_output=True, timeout=30)
    assert result.returncode == expected, result.stderr


def posts(root):
    with closing(sqlite3.connect(root / "fake-services.sqlite3")) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(
            "SELECT platform, operation_id, post_id, sha256, published_us FROM posts ORDER BY published_us, platform")]


def test_launcher_refuses_existing_workspace_and_initializes_empty_simulation(repo, tmp_path):
    command(repo.store.root, "--once", expected=2)
    assert not (repo.store.root / MARKER).exists()
    assert not (repo.store.root / "fake-services.sqlite3").exists()
    empty = tmp_path / "simulation"
    command(empty, "--once")
    assert (empty / MARKER).is_file() and posts(empty) == []


def test_exit_after_instagram_accepts_then_restart_while_render_busy(repo, tmp_path):
    root = repo.store.root
    (root / MARKER).touch()
    clock = Clock()
    jobs = approved_jobs(repo, clock)
    job = jobs.submit_saved_creation(*saved_request(repo))
    claim = claim_render(jobs.queue, job.id)
    payloads = portrait_mp4s(tmp_path)
    media = [register_clip(jobs.queue, claim, i, payload)[0] for i, payload in enumerate(payloads[:2], 1)]
    complete_render(jobs.queue, claim)

    busy = jobs.submit_saved_creation(*saved_request(repo, "busy", publishing=False))
    for _ in range(3):
        jobs.queue.complete(jobs.queue.claim(new_id()), StageOutput())
    entered, release = Event(), Event()

    def render(context):
        assert context.claim.stage == "render"
        entered.set()
        assert release.wait(90)
        context.check()
        register_clip(context.queue, context.claim, 1, payloads[2])
        return context.queue.results(busy.id)["render"]

    worker = Worker(repo, handler=render)
    worker.queue.clock = clock
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(worker.run_once)
        try:
            assert entered.wait(10)
            launch(root, NOON_IST, crash=True)
            accepted = posts(root)
            assert [post["platform"] for post in accepted] == ["instagram", "youtube"]
            assert {post["sha256"] for post in accepted} == {media[0].sha256}
            lost = slots(repo, "instagram")[0]
            assert lost.state == "sending" and lost.operation_id == accepted[0]["operation_id"]
            assert slots(repo, "youtube")[0].state == "published"
            launch(root, NOON_IST + timedelta(seconds=5))
            assert slots(repo, "instagram")[0].claim_id == lost.claim_id
            command(root, "--pause")
            launch(root, NOON_IST + timedelta(seconds=31))
            confirmed = slots(repo, "instagram")[0]
            assert confirmed.state == "published" and confirmed.post_id == accepted[0]["post_id"]
            assert from_us(confirmed.published_us) == NOON_IST and posts(root) == accepted
            assert rows(repo, t.worker_slots)[0]["job_id"] == busy.id and not running.done()
        finally:
            release.set()
        assert running.result(timeout=10)
    assert repo.get_job(busy.id).state == "completed"
    later = NOON_IST + timedelta(hours=1)
    launch(root, later)
    assert posts(root) == accepted
    command(root, "--resume")
    launch(root, later)
    launch(root, later + timedelta(seconds=1))
    final = posts(root)
    assert len(final) == len({(post["sha256"], post["platform"]) for post in final}) == 4
    assert {post["sha256"] for post in final[2:]} == {media[1].sha256}
    assert not rows(repo, t.publishing_transfers)
    assert all(row["state"] == "deleted" for row in rows(repo, t.publishing_media))
    attempts = rows(repo, t.publishing_attempts, t.publishing_attempts.c.started_us)
    recovery = [row["record"] for row in attempts if row["delivery_id"] == lost.delivery_id]
    assert [(row["action"], row["outcome"]) for row in recovery] == [("send", "lease_expired"), ("check", "published")]
    assert recovery[0]["worker_id"] != recovery[1]["worker_id"]
    assert len(attempts) == 5
    receipt = dict(simulation=True, render_during_restart=True, render_final_state=repo.get_job(busy.id).state,
                   lost_reply=recovery, paused_post_count=len(accepted), posts=final)
    (tmp_path / "process.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
