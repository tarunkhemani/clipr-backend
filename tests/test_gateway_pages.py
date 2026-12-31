"""The gateway configuration of the server: compression, missing files, security headers and refused passwords."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import socket
import ssl
import subprocess
from threading import Thread
import time

import httpx
import pytest

OWNER = Path(__file__).resolve().parents[1] / "deploy" / "owner"
SCRIPT = "const words = 'clip clip clip';\n" * 400


class Api(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"path": self.path, "authorization": self.headers.get("Authorization"), "text": "a" * 5000}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "video/mp4" if self.path.endswith(".mp4") else "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def gateway(tmp_path):
    caddy = os.environ.get("CLIPR_TEST_CADDY")
    if not caddy:
        pytest.skip("Set CLIPR_TEST_CADDY to exercise the HTTPS gateway")
    site = tmp_path / "site"
    (site / "assets").mkdir(parents=True)
    (site / "index.html").write_text("<!doctype html><title>Clipr</title>" + "<p>page</p>" * 200)
    (site / "assets" / "index-1.js").write_bytes(SCRIPT.encode())
    api = ThreadingHTTPServer(("127.0.0.1", 0), Api)
    Thread(target=api.serve_forever, daemon=True).start()
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    password = subprocess.check_output([caddy, "hash-password", "--plaintext", "right"], text=True).strip()
    config, refused = tmp_path / "Caddyfile", tmp_path / "refused.log"
    config.write_text((OWNER / "Caddyfile").read_text(encoding="utf-8")
        .replace("admin off", f'admin off\n\tauto_https disable_redirects\n\tskip_install_trust\n\tstorage file_system "{(tmp_path / "pki").as_posix()}"')
        .replace("freeclip.studio {", f"localhost:{port} {{\n\tbind 127.0.0.1\n\ttls internal")
        .replace("/data/refused.log", refused.as_posix()).replace("/srv/site", site.as_posix())
        .replace("127.0.0.1:8000", f"127.0.0.1:{api.server_address[1]}")
        .replace("__OWNER_HASH__", password).replace("__OWNER_GATEWAY_TOKEN__", "A" * 43), encoding="utf-8")
    with (tmp_path / "caddy.log").open("wb") as log:
        process = subprocess.Popen([caddy, "run", "--config", str(config), "--adapter", "caddyfile"], stdout=log, stderr=log)
    authority = tmp_path / "pki/pki/authorities/local/root.crt"
    try:
        for _ in range(150):
            assert process.poll() is None, (tmp_path / "caddy.log").read_text()
            try:
                socket.create_connection(("127.0.0.1", port), timeout=.5).close()
                if authority.exists():
                    break
            except OSError:
                pass
            time.sleep(.1)
        with httpx.Client(base_url=f"https://localhost:{port}", verify=ssl.create_default_context(cafile=str(authority)),
                          trust_env=False) as client:
            yield client, refused
    finally:
        process.terminate()
        process.wait(10)
        api.shutdown()


def test_pages_are_compressed_and_missing_files_are_not_pages(gateway):
    client, _ = gateway
    client.auth = ("owner", "right")
    script = client.get("/assets/index-1.js", headers={"Accept-Encoding": "gzip"})
    assert script.text == SCRIPT and script.headers["content-encoding"] == "gzip"
    assert script.num_bytes_downloaded < len(SCRIPT) / 10
    assert "immutable" in script.headers["cache-control"]
    missing = client.get("/assets/index-0.js")
    assert missing.status_code == 404 and "Clipr" not in missing.text and "cache-control" not in missing.headers
    for path in ("/", "/projects/abc"):
        page = client.get(path)
        assert page.status_code == 200 and "<title>Clipr</title>" in page.text
        assert page.headers["cache-control"] == "no-cache" and "script-src 'self'" in page.headers["content-security-policy"]
    answer = client.get("/api/v1/projects", headers={"Accept-Encoding": "gzip"})
    assert answer.headers["content-encoding"] == "gzip" and answer.json()["authorization"] is None
    assert "content-security-policy" not in answer.headers  # The API sets its own on its pages.
    video = client.get("/api/v1/clip.mp4", headers={"Accept-Encoding": "gzip"})
    assert "content-encoding" not in video.headers
    for reply in (script, page, answer):
        assert reply.headers["strict-transport-security"] == "max-age=31536000"
        assert reply.headers["x-content-type-options"] == "nosniff"


def test_only_wrong_passwords_are_counted_and_nothing_private_is_written(gateway):
    client, refused = gateway
    assert client.get("/").status_code == 401
    assert client.get("/api/v1/publishing/callback?code=private", auth=("owner", "guess-1"),
                      headers={"Cookie": "session=private", "Referer": "https://private.example"}).status_code == 401
    assert client.get("/", auth=("owner", "right")).status_code == 200
    time.sleep(.5)
    text = refused.read_text()
    lines = text.splitlines()
    assert len(lines) == 2 and "private" not in text and "guess" not in text
    rule = re.search(r"^failregex = (.+)$", (OWNER / "fail2ban/freeclip.filter").read_text(), re.M)[1]
    rule = rule.replace("<ADDR>", r"(?P<address>[\d.:a-f]+)")
    assert [bool(re.search(rule, line)) for line in lines] == [False, True]
    assert re.search(rule, lines[1])["address"] == "127.0.0.1"
