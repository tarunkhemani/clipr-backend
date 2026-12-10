"""Anonymous browser ownership and atomic admission for the public clip queue."""
import hmac
import ipaddress
import os
from pathlib import Path
import re
import secrets
import tempfile
import time

import sqlalchemy as sa

from app.storage import tables
from app.storage.repository import StoreError
from app.worker.queue import time_us

COOKIE = "__Host-clipr"
SESSION_AGE = 30 * 86400
TOKEN = re.compile(r"([0-9a-f]{24})\.([0-9a-f]{40})\.([0-9]{1,12})\.([0-9a-f]{64})")


def signing_key(data_dir):
    path = Path(data_dir) / "beta-session.key"
    if not path.exists():
        # Publish only a complete key, including when two servers start together.
        with tempfile.NamedTemporaryFile(dir=data_dir, delete=False) as pending:
            temporary = Path(pending.name)
        try:
            with temporary.open("wb") as pending:
                pending.write(secrets.token_bytes(32))
                pending.flush()
                os.fsync(pending.fileno())
            os.link(temporary, path)
        except FileExistsError:
            pass
        finally:
            temporary.unlink(missing_ok=True)
    key = path.read_bytes()
    if len(key) != 32:
        raise RuntimeError("Restore the public beta session key from backup.")
    return key


def sign(key, text):
    return hmac.digest(key, text.encode("ascii"), "sha256").hex()


def issue_cookie(request, key):
    peer = request.client.host if request.client else "unknown"
    try:
        address = ipaddress.ip_address(peer)
        peer = str(ipaddress.ip_network((address, 64 if address.version == 6 else 32), strict=False))
    except ValueError:
        peer = "unknown"
    network = sign(key, "network:" + peer)[:24]
    payload = f"{network}.{secrets.token_hex(20)}.{int(time.time())}"
    return f"{payload}.{sign(key, payload)}"


def visitor(request):
    value = request.cookies.get(COOKIE, "")
    parts = TOKEN.fullmatch(value)
    if parts:
        network, browser, issued, signature = parts.groups()
        if (0 <= time.time() - int(issued) < SESSION_AGE
                and hmac.compare_digest(signature, sign(request.app.state.signing_key, value.rsplit(".", 1)[0]))):
            return f"beta.{network}.{browser}"
    raise StoreError("browser_session_missing", "Reload this page with cookies enabled to open your clips.", 401)


def daily_admission(per_visitor, per_network):
    def check(connection, client_id, now):
        rows = tables.job_admissions.c
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        network_prefix = client_id.rsplit(".", 1)[0] + "."
        browser_count, network_count = connection.execute(
            sa.select(sa.func.count().filter(rows.client_id == client_id), sa.func.count())
            .select_from(tables.job_admissions.join(tables.job_queue, rows.job_id == tables.job_queue.c.job_id))
            .where(rows.created_us >= time_us(day_start), rows.client_id.startswith(network_prefix),
                   tables.job_queue.c.workflow == "clip_extraction")
        ).one()
        if browser_count >= per_visitor or network_count >= per_network:
            raise StoreError("beta_daily_limit", "Today's clipping allowance is used. Try again after midnight UTC.", 429)
    return check
