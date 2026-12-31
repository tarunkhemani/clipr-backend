"""Look at the server every five minutes and send one email when something needs the owner.

    python3 watch.py                 on the server (freeclip-watch.timer)
    python3 watch.py --print         show the problems, send nothing

An email goes out when a problem has lasted for two checks, when the list changes, once a day while it stays, and
when all is well again. Every check also reports to CloudWatch. Its alarm sends an email when these reports stop,
so a dead server is noticed as well. It never restarts anything and never writes to Clipr's database.
"""
from contextlib import closing
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time
from urllib.request import urlopen

DATA = Path("/var/lib/freeclip/media")
STATE = Path("/var/lib/freeclip/watch.json")
BACKUP = Path("/var/lib/freeclip/last-backup.json")
CONTAINERS = ("api", "worker", "publisher-live", "gateway")
GIB = 1024 ** 3
MINUTE = 60 * 1_000_000
DAY = 24 * 60 * MINUTE
# What the owner must do, for the errors only the owner can end.
SIGN_INS = {
    "provider_authentication": "ChatGPT needs a new sign-in. See 'To renew the worker's personal sign-in' in deploy/owner/README.md.",
    "provider_model_unavailable": "ChatGPT refuses the model in CLIPR_CODEX_MODEL. Choose another one in /etc/freeclip/release.env and run the installer again.",
    "provider_verification_required": "YouTube asks for a check of its sign-in. Put a new export at /var/lib/freeclip/youtube/session.txt.",
}


def api_problems(url="http://127.0.0.1:8000/health"):
    try:
        with urlopen(url, timeout=20) as answer:
            report = json.load(answer)
    except (OSError, ValueError):
        return {"api": "Clipr does not answer."}
    problems = {}
    if report.get("status") != "ok":
        problems["media"] = "Clipr cannot make clips: FFmpeg, the caption font or its storage is missing."
    if not report["capabilities"]["worker"]["running"]:
        problems["worker"] = "The worker has stopped. Jobs wait until it runs again."
    return problems


def container_problems(run=subprocess.run):
    problems = {}
    for name in CONTAINERS:
        result = run(["docker", "inspect", "-f", "{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{end}}",
                      f"freeclip-{name}-1"], capture_output=True, text=True, timeout=30)
        state = result.stdout.split()
        if result.returncode or state[:1] != ["running"]:
            problems[f"container-{name}"] = f"The part '{name}' is not running."
        elif state[1:] == ["unhealthy"]:
            problems[f"container-{name}"] = f"The part '{name}' runs but does not respond."
    return problems


def database_problems(path, now_us):
    problems = {}
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=20)) as db:
        def one(query, *values):
            return db.execute(query, values).fetchone()[0]
        # Only the newest job that ended says whether a sign-in is still broken.
        latest = db.execute("""SELECT record FROM jobs WHERE json_extract(record, '$.kind')='clip_extraction'
            AND json_extract(record, '$.state') IN ('completed','partial','failed')
            ORDER BY json_extract(record, '$.updated_at') DESC LIMIT 1""").fetchone()
        for error in json.loads(latest[0])["errors"] if latest else ():
            if error["code"] in SIGN_INS:
                problems[error["code"]] = SIGN_INS[error["code"]]
        waiting = """SELECT count(*) FROM publishing_deliveries d JOIN publishing_reservations r ON r.delivery_id=d.id
            WHERE r.platform='instagram' AND r.scheduled_us<? AND """
        if one("SELECT count(*) FROM publishing_deliveries WHERE state='needs_review'"):
            problems["reel-question"] = "A Reel needs a look from you on the Instagram queue page. Later Reels may wait for it."
        elif not one("SELECT paused FROM publishing_control WHERE id=1") and one(
                waiting + "d.state NOT IN ('published','failed','cancelled','paused')", now_us - 120 * MINUTE):
            problems["reel-late"] = "A Reel is more than two hours late."
        failed = one("SELECT count(*) FROM publishing_attempts a JOIN publishing_deliveries d ON d.id=a.delivery_id "
                     "WHERE d.state='failed' AND a.finished_us>? AND NOT EXISTS (SELECT 1 FROM publishing_dispatch x "
                     "WHERE x.delivery_id=d.id AND x.error_code='owner_not_posted')", now_us - DAY)
        if failed:
            problems["reel-failed"] = "Instagram refused a Reel in the last 24 hours. The queue page says why."
    return problems


def disk_problems(folder, minimum=4 * GIB):
    free = shutil.disk_usage(folder).free
    return {"disk": f"Only {free / GIB:.1f} GB of disk space is free. New links may have to wait."} if free < minimum else {}


def backup_problems(path, now_us):
    try:
        made = json.loads(path.read_text())["made_us"]
    except (OSError, ValueError, KeyError):
        return {"backup": "There is no backup yet."}
    age = (now_us - made) / DAY
    return {"backup": f"The last backup is {age:.0f} days old."} if age > 1.5 else {}


def look(now_us):
    problems = {}
    checks = {"api": api_problems, "containers": container_problems, "disk": lambda: disk_problems(DATA),
              "database": lambda: database_problems(DATA / "clipr.sqlite3", now_us),
              "backup": lambda: backup_problems(BACKUP, now_us)}
    for name, check in checks.items():
        try:
            problems.update(check())
        except Exception as error:  # A check that breaks must not hide the others.
            problems[f"check-{name}"] = f"The check '{name}' itself failed ({type(error).__name__})."
    return problems


def decide(state, problems, now_us):
    """Return the new state and the text to send, or None. A problem counts from its second check in a row."""
    lasting = sorted(key for key in problems if key in state.get("seen", ()))
    told, message = state.get("told", []), None
    if lasting and (lasting != told or now_us - state.get("told_us", 0) >= DAY):
        message = "Clipr needs you:\n\n" + "\n".join(f"- {problems[key]}" for key in lasting)
    elif told and not problems:
        message = "Clipr works again. All checks are fine."
    # While a known problem flickers, nothing is sent until it is gone or something new lasts.
    new = {"seen": sorted(problems), "told": lasting if message and lasting else [] if not problems else told,
           "told_us": now_us if message else state.get("told_us", 0)}
    return new, message


def main(arguments):
    now_us = time.time_ns() // 1000
    problems = look(now_us)
    if "--print" in arguments:
        print("\n".join(problems.values()) or "All checks are fine.")
        return
    try:
        state = json.loads(STATE.read_text())
    except (OSError, ValueError):
        state = {}
    state, message = decide(state, problems, now_us)
    import boto3
    region = "ap-south-1"
    if message:
        subject = "Clipr works again" if not problems else "Clipr needs you"
        boto3.client("sns", region_name=region).publish(TopicArn=os.environ["FREECLIP_ALERT_TOPIC"], Subject=subject,
                                                        Message=f"{message}\n\n{datetime.now().astimezone():%d %B %Y, %H:%M %Z}")
    boto3.client("cloudwatch", region_name=region).put_metric_data(Namespace="Freeclip", MetricData=[
        {"MetricName": "Checks", "Value": 1, "Unit": "Count"}])
    # Saved last: an email that could not be sent is tried again at the next check.
    staged = STATE.with_suffix(".new")
    staged.write_text(json.dumps(state))
    staged.replace(STATE)
    print(json.dumps({"problems": sorted(problems), "sent": bool(message)}))


if __name__ == "__main__":
    main(sys.argv[1:])
