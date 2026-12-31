"""Exercise the owner session and a simulated callback through real Caddy HTTPS."""
from contextlib import ExitStack
import os
from pathlib import Path
import runpy
import socket
import ssl
import subprocess
from threading import Thread
from time import monotonic, sleep
from urllib.parse import parse_qs, urlsplit

from cryptography.fernet import Fernet
from fastapi import FastAPI
import httpx
import pytest
import uvicorn

from app.api.owner_session import COOKIE, GATEWAY_HEADER, install_owner_sessions
from app.api.publishing import PREFIX, install_publishing
from app.api.v1 import install_errors
from app.core.settings import get_settings
from app.publisher import instagram_login
from test_publishing_access import IdentityFixture
from test_publishing_instagram_login import MetaFixture
from test_publishing_queue import repo


def listener():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    return sock


def wait_for(check):
    deadline = monotonic() + 15
    while not check():
        if monotonic() >= deadline:
            pytest.fail("Local gateway did not become ready")
        sleep(0.05)


@pytest.mark.parametrize("platform, queue_enabled", [("youtube", False), ("instagram", False), ("instagram", True)])
def test_owner_session_through_caddy(repo, tmp_path, monkeypatch, platform, queue_enabled):
    caddy = os.environ.get("CLIPR_TEST_CADDY")
    if not caddy:
        pytest.skip("Set CLIPR_TEST_CADDY to exercise the HTTPS gateway")
    with listener() as candidate:
        host = f"localhost:{candidate.getsockname()[1]}"
    origin = f"https://{host}"
    token = "A" * 43
    password = "disposable-local-fixture"
    backend = Path(__file__).resolve().parents[1]
    cfg = backend / "deploy" / "owner" / "Caddyfile"
    password_hash = subprocess.check_output([caddy, "hash-password", "--plaintext", password], text=True).strip()
    storage = (tmp_path / "pki").as_posix()
    ca = tmp_path / "pki" / "pki" / "authorities" / "local" / "root.crt"
    log_path = tmp_path / "gateway.log"

    monkeypatch.setenv("CLIPR_OWNER_ORIGIN", origin)
    monkeypatch.setenv("CLIPR_OWNER_GATEWAY_TOKEN", token)
    monkeypatch.setenv("CLIPR_OWNER_SESSION_KEY", Fernet.generate_key().decode("ascii"))
    if platform == "instagram":
        provider = MetaFixture(origin=origin)
        monkeypatch.setenv("CLIPR_META_APP_ID", provider.app_id)
        monkeypatch.setenv("CLIPR_META_CONFIG_ID", provider.config_id)
        monkeypatch.setenv("CLIPR_META_INSTAGRAM_ACCOUNT_ID", provider.account_id)
        monkeypatch.setenv("CLIPR_META_APP_SECRET", provider.secret)
        monkeypatch.setenv("CLIPR_PUBLISHING_CREDENTIAL_KEY", Fernet.generate_key().decode("ascii"))
        monkeypatch.setenv("CLIPR_INSTAGRAM_QUEUE_ENABLED", str(queue_enabled).lower())
        monkeypatch.setattr(instagram_login, "graph_get", provider)
        get_settings.cache_clear()
        app = runpy.run_path(str(backend / "main.py"))["app"]
        account_id = provider.account_id
    else:
        app = FastAPI()
        app.state.repository = repo
        install_errors(app)
        access = install_owner_sessions(app)
        provider = IdentityFixture(origin=origin)
        install_publishing(app, provider.service(repo), access)
        account_id = provider.ids[platform]
    config = uvicorn.Config(app, access_log=False, proxy_headers=False)
    server = uvicorn.Server(config)

    with ExitStack() as cleanup:
        upstream = cleanup.enter_context(listener())
        port = upstream.getsockname()[1]
        started = Thread(target=server.run, kwargs={"sockets": [upstream]}, daemon=True)
        started.start()
        cleanup.callback(started.join, 5)
        cleanup.callback(setattr, server, "should_exit", True)
        wait_for(lambda: server.started)
        caddyfile = tmp_path / "Caddyfile"
        caddyfile.write_text(cfg.read_text(encoding="utf-8")
            .replace("admin off", '\n\t'.join(("admin off", "auto_https disable_redirects", "skip_install_trust",
                     "servers {\n\t\tprotocols h1 h2\n\t}", f'storage file_system "{storage}"')))
            .replace("freeclip.studio", host)
            .replace("/data/refused.log", (tmp_path / "refused.log").as_posix())
            .replace(f"{host} {{", f"{host} {{\n\tbind 127.0.0.1\n\ttls internal\n\tlog")
            .replace("127.0.0.1:8000", f"127.0.0.1:{port}")
            .replace("__OWNER_HASH__", password_hash)
            .replace("__OWNER_GATEWAY_TOKEN__", token), encoding="utf-8")
        log = cleanup.enter_context(log_path.open("wb"))
        gateway = subprocess.Popen([caddy, "run", "--config", str(caddyfile), "--adapter", "caddyfile"],
                                   stdout=log, stderr=subprocess.STDOUT)
        cleanup.callback(gateway.wait, 5)
        cleanup.callback(gateway.terminate)

        def reachable():
            assert gateway.poll() is None, log_path.read_text(encoding="utf-8")
            if not ca.exists():
                return False
            try:
                with socket.create_connection(("127.0.0.1", int(host.split(":")[1])), timeout=0.5):
                    return True
            except OSError:
                return False

        wait_for(reachable)
        trust = ssl.create_default_context(cafile=str(ca))
        client = cleanup.enter_context(httpx.Client(base_url=origin, verify=trust, trust_env=False))
        route = PREFIX + "/session"
        queue = PREFIX + "/queue"
        setup = PREFIX + "/instagram/setup"
        authorization = PREFIX + "/instagram/authorization"
        assert client.post(route, headers={"Origin": origin, GATEWAY_HEADER: token}).status_code == 401
        assert client.get(setup, headers={GATEWAY_HEADER: token}).status_code == 401
        assert client.post(authorization, headers={"Origin": origin}).status_code == 401
        assert client.get(queue, headers={GATEWAY_HEADER: token}).status_code == 401
        client.auth = ("owner", password)
        page = client.get(setup)
        if platform == "instagram":
            assert page.status_code == 200 and page.headers["cache-control"] == "no-store"
            assert page.headers.get_list("referrer-policy")[-1] == "same-origin"
            assert "form-action 'none'" in page.headers["content-security-policy"]
            assert authorization in page.text
            assert "Continue to Meta" in page.text and provider.secret not in page.text
            assert client.post(authorization, headers={"Origin": origin}).status_code == 403
            if os.environ.get("CLIPR_PLAYWRIGHT_MODULE"):
                subprocess.run(["node", str(Path(__file__).with_name("instagram_setup_browser.cjs")),
                                origin, password, setup], check=True, timeout=30)
        else:
            assert page.status_code == 404
        if queue_enabled:
            assert client.get(queue).status_code == 403
        assert client.post(route, headers={"Origin": "https://elsewhere.invalid"}).status_code == 403
        assert client.post(route, headers={"Origin": origin, GATEWAY_HEADER: "forged"}).status_code == 204
        assert client.cookies.get(COOKIE)
        assert client.post("/api" + route, headers={"Origin": origin, GATEWAY_HEADER: token}).status_code == 403
        if platform == "instagram":
            assert client.post(authorization, headers={"Origin": "https://elsewhere.invalid"}).status_code == 403
            response = client.post(authorization, headers={"Origin": origin})
            assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
            provider_url = response.json()["url"]
            return_url = urlsplit(provider_url)
            query = parse_qs(return_url.query)
            assert return_url.netloc == "www.facebook.com"
            assert query["config_id"] == [provider.config_id] and query["response_type"] == ["code"]
            assert "scope" not in query and provider.secret not in provider_url
        else:
            assert client.post(authorization, headers={"Origin": origin}).status_code == 404
            response = client.post(f"{PREFIX}/{platform}/connect", headers={"Origin": origin})
            assert response.status_code == 303
            query = parse_qs(urlsplit(response.headers["location"]).query)
        assert query["redirect_uri"] == [f"{origin}{PREFIX}/{platform}/callback"]
        params = {"state": query["state"][0], "code": "private-callback-fixture"}
        callback = client.get(query["redirect_uri"][0], params=params)
        assert callback.status_code == 303 and provider.exchanges == 1
        assert callback.headers["cache-control"] == "no-store"
        assert callback.headers.get_list("referrer-policy")[-1] == "no-referrer"
        assert client.get(PREFIX + "/accounts").json()[0]["account_id"] == account_id
        assert client.get(query["redirect_uri"][0], params=params).status_code == 403
        if platform == "instagram":
            assert client.post(PREFIX + "/youtube/connect", headers={"Origin": origin}).status_code == 403
            if queue_enabled:
                project = client.post("/api/v1/projects", json={"kind": "clips", "name": "Gateway clip"}).json()
                project_path = f"/api/v1/projects/{project['id']}"
                source = "https://youtu.be/AbCdEfGhI_1"
                draft = client.put(project_path + "/draft", headers={"Origin": origin}, json=dict(
                    expected_revision=1, save_id="b" * 32, name=project["name"], draft=dict(kind="clips", url=source)))
                endpoint = PREFIX + f"/projects/{project['id']}/queue"
                body = dict(expected_revision=draft.json()["draft_revision"], source_url=source, idempotency_key="gateway",
                    consent=dict(account=dict(platform="instagram", account_id=account_id), rights_confirmed=True,
                        confirmed=True, interval_minutes=60,
                        metadata=dict(visibility="public", reel_caption="HTTPS fixture", without_caption=False)))
                assert client.post(endpoint, headers={"Origin": "https://elsewhere.invalid"}, json=body).status_code == 403
                saved = client.post(endpoint, headers={"Origin": origin}, json=body)
                assert saved.status_code == 202 and saved.headers["cache-control"] == "no-store"
                assert saved.json()["state"] == "needs_original"
                assert client.get(queue).json() == [saved.json()]
                assert client.get(queue + f"/{saved.json()['sequence']}").json() == saved.json()
                recovery = endpoint + "/recover"
                key = {"client_id": "local", "idempotency_key": "gateway"}
                assert client.post(recovery, headers={"Origin": "https://elsewhere.invalid"}, json=key).status_code == 403
                assert client.post(recovery, headers={"Origin": origin}, json=key).json() == saved.json()
                overview = PREFIX + "/overview"
                assert client.get(overview).json()[0]["receipt"] == saved.json()
                reels = queue + f"/{saved.json()['sequence']}/reels"
                assert client.post(reels, headers={"Origin": origin}, json={"action": "pause"}).status_code == 204
                assert client.get(overview).json()[0]["reel_state"] == "paused"
            else:
                assert client.post(PREFIX + "/originals", headers={"Origin": origin}).status_code == 404
                assert client.get(queue).status_code == 404
            assert client.get(PREFIX + "/jobs/anything").status_code == 404
            assert not hasattr(app.state, "publishing_access")
            disconnected = client.delete(PREFIX + "/instagram/connection", headers={"Origin": origin})
            assert disconnected.json() == {"manual_revocation_required": ["instagram"]}
            assert client.get(PREFIX + "/accounts").json() == []

    assert "private-callback-fixture" not in log_path.read_text(encoding="utf-8")
