from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import requests

from app.core.capabilities import inspect_capabilities
from app.core.observability import sanitize
from app.core.settings import load_settings
from app.domain.dialogue_discovery import wire
from app.domain.strict_json import strict_json
from app.media.errors import MediaError
from app.providers.model_output import validated_generate
from app.providers.text_generation import AGENTROUTER_URL, generate_text
from app.providers.usage import usage_scope
from tools.check_providers import probe


KEY = "offline-agentrouter-key-credential"
MODEL = "account/deepseek-fixture"


@pytest.fixture
def settings(monkeypatch):
    config = load_settings({"CLIPR_ENV_FILE": "", "CLIPR_TEXT_PROVIDER": "agentrouter",
                            "CLIPR_AGENTROUTER_MODEL": MODEL, "AGENTROUTER_API_KEY": KEY})
    monkeypatch.setattr("app.core.settings.get_settings", lambda: config)
    monkeypatch.setattr("tools.check_providers.get_settings", lambda: config)
    return config


def completion(text, usage=None):
    return {"choices": [{"message": {"content": text}}], **({"usage": usage} if usage is not None else {})}


def reply(body, *, status=200, headers=None):
    response = requests.Response()
    response.status_code = status
    response.url = AGENTROUTER_URL
    response.headers.update(headers or {})
    response._content = (body if isinstance(body, str) else json.dumps(body)).encode("utf-8")
    return response


def request(settings):
    return generate_text("Synthetic fixture", temperature=0, max_tokens=64, json_output=True,
                         settings=settings, timeout_seconds=.3)


@pytest.mark.parametrize("missing", ["agentrouter_api_key", "agentrouter_model"])
def test_agentrouter_requires_its_own_key_and_id(monkeypatch, settings, missing):
    config = replace(settings, **{missing: ""}, openrouter_api_key="other-account")
    monkeypatch.setattr("app.providers.text_generation.requests.post", lambda *a, **kw: pytest.fail("Missing configuration made a request"))
    monkeypatch.setattr("tools.check_providers.get_settings", lambda: config)
    with pytest.raises(MediaError) as error:
        request(config)
    assert error.value.code == "provider_configuration"
    assert probe("agentrouter") == {"status": "unconfigured", "missing": [
        "AGENTROUTER_API_KEY" if missing.endswith("key") else "CLIPR_AGENTROUTER_MODEL"]}


@pytest.mark.parametrize(("status", "provider_code", "error_code"), [
    (401, None, "provider_authentication"), (404, None, "provider_model_unavailable"),
    (400, "model_not_found", "provider_model_unavailable"), (400, None, "provider_invalid_request"),
    (402, None, "provider_quota_exhausted"), (200, 429, "provider_rate_limited"),
    (429, None, "provider_rate_limited"), (302, None, "provider_request_failed"),
    (None, None, "provider_timeout"), (403, "content-blocked", "provider_content_blocked"),
])
def test_agentrouter_classifies_errors_without_credential_or_body(monkeypatch, settings, status, provider_code, error_code):
    calls = []

    def post(url, *, headers, json, timeout, allow_redirects):
        calls.append((url, json))
        assert headers["Authorization"] == f"Bearer {KEY}" and not allow_redirects
        assert 0 < timeout <= .3
        if status is None:
            raise requests.ReadTimeout(KEY)
        return reply({"error": {"code": provider_code, "message": KEY}}, status=status, headers={"Retry-After": "2"})

    monkeypatch.setattr("app.providers.text_generation.requests.post", post)
    with pytest.raises(MediaError) as error:
        request(settings)
    assert len(calls) == 1 and calls[0][0] == AGENTROUTER_URL
    assert error.value.code == error_code and KEY not in str(error.value.public())
    if error_code == "provider_model_unavailable":
        assert "CLIPR_AGENTROUTER_MODEL" in str(error.value)
    if error_code == "provider_rate_limited":
        assert error.value.retryable and error.value.retry_after_us == 2_000_000


@pytest.mark.parametrize("usage", [None, {"prompt_tokens": 17, "completion_tokens": 5,
                                         "completion_tokens_details": {"reasoning_tokens": 3}}])
def test_agentrouter_synthetic_probe_and_receipt(monkeypatch, settings, usage):
    calls = []

    def post(url, *, headers, json, timeout, allow_redirects):
        assert url == AGENTROUTER_URL and headers == {"Authorization": f"Bearer {KEY}"}
        assert json["model"] == MODEL and [item["role"] for item in json["messages"]] == ["system", "user"]
        assert not allow_redirects and 0 < timeout <= 30
        calls.append(json)
        return reply(completion('{"ok":true}', usage))

    monkeypatch.setattr("app.providers.text_generation.requests.post", post)
    result = probe("agentrouter")
    assert result["status"] == "passed" and result["model"] == MODEL and KEY not in json.dumps(result)
    assert result["usage"] == ({"input_tokens": 17, "output_tokens": 5} if usage else None)
    assert len(calls) == 1 and calls[0]["max_tokens"] == 512
    assert KEY not in repr(settings) and sanitize({"model": KEY, "token": KEY}) == {"model": "[redacted]"}

    reports = []
    recorder = SimpleNamespace(queue=SimpleNamespace(settings=settings), claim=SimpleNamespace(job=SimpleNamespace(retry_policy=None)),
        provider_started=lambda *args: SimpleNamespace(id="call"), provider_finished=lambda *args, **kwargs: reports.append(args))
    with usage_scope(recorder):
        assert request(settings).text == '{"ok":true}'
    observed = reports[0][2]
    if usage:
        assert (observed.provider, observed.model, observed.input_units, observed.output_units) == ("agentrouter", MODEL, 17, 5)
    else:
        assert observed is None


@pytest.mark.parametrize("invalid", ["upstream gave malformed JSON", completion('[oops'), completion(KEY)])
def test_agentrouter_reuses_strict_json_repair(monkeypatch, settings, invalid):
    replies = iter([invalid, completion('{"ok":true}')])
    prompts = []

    def post(url, *, headers, json, timeout, allow_redirects):
        prompts.append(json["messages"][-1]["content"])
        return reply(next(replies))

    monkeypatch.setattr("app.providers.text_generation.requests.post", post)
    assert validated_generate(lambda text: generate_text(text, temperature=0, max_tokens=64, json_output=True,
        settings=settings), prompt="Synthetic fixture", stage="selection", validate=strict_json) == {"ok": True}
    assert len(prompts) == 2 and prompts[1].startswith("Return a corrected response")
    assert KEY not in prompts[1]


def test_agentrouter_is_used_by_script_and_scene_planning(monkeypatch, settings):
    from scene_analyzer import analyze_script_into_scenes
    from script_generator import generate_script

    monkeypatch.setattr("app.providers.text_generation.get_settings", lambda: settings)
    calls = []
    script = "The first spring rain fills the garden pond."

    def post(url, *, headers, json, timeout, allow_redirects):
        calls.append(json)
        if json["max_tokens"] == 500:
            return reply(completion(script))
        scene = {"scene_id": 1, "text": script, "visual_description": "Rain on a garden pond",
                 "search_queries": ["garden pond rain"], "duration": 8, "mood": "calm"}
        return reply(completion(wire([scene])))

    monkeypatch.setattr("app.providers.text_generation.requests.post", post)
    assert generate_script("custom", "Spring rain") == script
    assert analyze_script_into_scenes(script, 6)[0]["duration"] == 6
    assert [call["model"] for call in calls] == [MODEL, MODEL]
    assert [len(call["messages"]) for call in calls] == [1, 2]


def test_agentrouter_model_can_be_changed_independently_of_codex(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"CLIPR_TEXT_PROVIDER=agentrouter\nCLIPR_AGENTROUTER_MODEL={MODEL}\nAGENTROUTER_API_KEY={KEY}\n"
        "CLIPR_CODEX_MODEL=local-codex-fixture\n", encoding="utf-8")
    env = {"CLIPR_ENV_FILE": str(env_file), "CLIPR_DATA_DIR": str(tmp_path)}
    original = load_settings(env)
    changed = load_settings({**env, "CLIPR_AGENTROUTER_MODEL": "another/model-id"})
    codex = load_settings({**env, "CLIPR_TEXT_PROVIDER": "codex"})
    assert (original.text_model, changed.text_model, codex.text_model) == (MODEL, "another/model-id", "local-codex-fixture")
    result = inspect_capabilities(changed)
    assert result["providers"]["agentrouter"] == {"configured": True, "model": changed.text_model, "live_verified": False}
    assert KEY not in json.dumps(result)


@pytest.fixture
def cli(monkeypatch, settings):
    config = replace(settings, agentrouter_transport="codex")
    monkeypatch.setattr("tools.check_providers.get_settings", lambda: config)
    monkeypatch.setattr("app.providers.codex_text.shutil.which", lambda _: "codex.exe")
    monkeypatch.setattr("app.providers.text_generation.requests.post", lambda *a, **kw: pytest.fail("Unexpected direct API call"))
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    monkeypatch.setenv("CODEX_GATEWAY_API_KEY", "unrelated")
    return config


@pytest.mark.parametrize("seconds", [8, 180, 600])
def test_agentrouter_cli_honors_style_window_and_names_route(cli, monkeypatch, seconds):
    def run(args, *, timeout, **kwargs):
        assert seconds - 1 < timeout <= seconds
        raise MediaError("process_timeout", "Timed out.", stage="model")

    monkeypatch.setattr("app.providers.codex_text.run_supervised", run)
    monkeypatch.setattr("app.providers.retry.automatic", lambda failure: False)
    with pytest.raises(MediaError, match=f"AgentRouter via the Codex CLI timed out after {seconds} seconds") as error:
        generate_text("Synthetic", temperature=0, max_tokens=64, settings=cli, timeout_seconds=seconds)
    assert error.value.code == "provider_timeout" and error.value.retryable


def test_agentrouter_cli_uses_configured_timeout_without_style_override(cli, monkeypatch):
    config = replace(cli, provider_retry_timeout_seconds=600)
    monkeypatch.setattr("app.providers.retry.get_settings", lambda: config)

    def run(args, *, timeout, **kwargs):
        assert 599 < timeout <= 600
        assert any("stream_idle_timeout_ms=600000" in arg for arg in args)
        raise MediaError("process_timeout", "Timed out.", stage="model")

    monkeypatch.setattr("app.providers.codex_text.run_supervised", run)
    monkeypatch.setattr("app.providers.retry.automatic", lambda failure: False)
    with pytest.raises(MediaError, match="timed out after 600 seconds"):
        generate_text("Synthetic", temperature=0, max_tokens=64, settings=config)


@pytest.mark.parametrize("model,effort", [
    ("deepseek-v4.1-flash", "max"), ("gemini-4-neon", "max"), (MODEL, "low"),
])
def test_agentrouter_proxy_and_model_effort(monkeypatch, cli, model, effort):
    config = replace(cli, agentrouter_model=model, agentrouter_proxy="http://clipr:fixture@100.64.0.50:8765")
    monkeypatch.setenv("https_proxy", "http://other-client:8080")
    monkeypatch.setenv("NO_PROXY", "agentrouter.org")

    def run(args, *, env, **kwargs):
        assert f"model_reasoning_effort={effort}" in args
        assert env["HTTPS_PROXY"] == config.agentrouter_proxy
        assert "https_proxy" not in env and "NO_PROXY" not in env
        assert config.agentrouter_proxy not in repr(args)
        events = [{"type": "item.completed", "item": {"type": "agent_message", "text": '{"ok":true}'}},
                  {"type": "turn.completed"}]
        return SimpleNamespace(returncode=0, stdout="\n".join(map(json.dumps, events)), stderr="")

    monkeypatch.setattr("app.providers.codex_text.run_supervised", run)
    assert generate_text("test", temperature=0, max_tokens=8, settings=config).text == '{"ok":true}'
    import os
    assert os.environ["NO_PROXY"] == "agentrouter.org"


@pytest.mark.parametrize("usage", [None, {"input_tokens": 5847, "output_tokens": 31},
                                  {"input_tokens": -1, "output_tokens": True}])
def test_agentrouter_responses_uses_isolated_gateway_and_completed_turn(monkeypatch, cli, usage):
    def run(args, *, env, stdin, **kwargs):
        assert env["CODEX_GATEWAY_API_KEY"] == KEY
        assert not {"OPENAI_API_KEY", "AGENTROUTER_API_KEY"} & env.keys()
        assert args[args.index("--model") + 1] == MODEL
        assert 'model_provider="AgentRouter"' in args and "forced_login_method=chatgpt" not in args
        assert {"--ephemeral", "--ignore-user-config", "--ignore-rules", "--no-daemon"} <= set(args)
        provider = next(arg for arg in args if arg.startswith("model_providers.AgentRouter="))
        assert 'base_url="https://agentrouter.org/v1"' in provider and 'wire_api="responses"' in provider
        assert 'env_key="CODEX_GATEWAY_API_KEY"' in provider and "request_max_retries=0" in provider
        prompt = stdin.read().decode()
        assert "512 tokens" in prompt and KEY not in prompt and KEY not in repr(args)
        events = [{"type": "error", "message": "Reconnecting... waiting for network"},
                  {"type": "item.completed", "item": {"type": "agent_message", "text": '{"ok":true}'}},
                  {"type": "turn.completed", "usage": usage}]
        return SimpleNamespace(returncode=0, stdout="\n".join(map(json.dumps, events)), stderr="")

    monkeypatch.setattr("app.providers.codex_text.run_supervised", run)
    result = probe("agentrouter")
    assert result["status"] == "passed" and result["model"] == MODEL and result["transport"] == "codex"
    assert result["requested_output_tokens"] == 512 and "output_token_cap" not in result
    assert result["usage"] == ({"input_tokens": None, "output_tokens": None} if usage and usage["input_tokens"] < 0 else usage)
    assert KEY not in json.dumps(result)


@pytest.mark.parametrize(("diagnostic", "code"), [
    ("401 Unauthorized", "provider_authentication"), ("insufficient_user_quota", "provider_quota_exhausted"),
    ("model_not_found", "provider_model_unavailable"), ("429 Too Many Requests", "provider_rate_limited"),
    ("error sending request", "provider_connection"),
    ("stream disconnected before completion: error decoding response body", "provider_connection"),
    ("stream closed before response.completed", "provider_connection"), ("Budget pool quota has been exhausted", "provider_quota_exhausted"),
    ("Connection failed: error sending request, content-blocked", "provider_content_blocked"),
    ("other failure", "provider_request_failed"), ("timeout", "provider_timeout"),
])
def test_agentrouter_cli_diagnostics_stay_private(monkeypatch, cli, diagnostic, code):
    def run(*args, **kwargs):
        if diagnostic == "timeout":
            raise MediaError("process_timeout", KEY, stage="model")
        return SimpleNamespace(returncode=1, stdout="", stderr=diagnostic + " " + KEY)

    monkeypatch.setattr("app.providers.codex_text.run_supervised", run)
    result = probe("agentrouter")
    assert result["status"] == "failed" and result["error"] == code and KEY not in json.dumps(result)


@pytest.mark.parametrize("invalid", ["incomplete", "malformed", "echo", "failed"])
def test_agentrouter_cli_requires_complete_private_reply(monkeypatch, cli, invalid):
    answer = KEY if invalid == "echo" else '{"ok":true}'
    lines = [json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": answer}})]
    if invalid != "incomplete":
        lines.append({"malformed": KEY, "echo": '{"type":"turn.completed"}',
                      "failed": '{"type":"turn.failed"}'}[invalid])
    monkeypatch.setattr("app.providers.codex_text.run_supervised", lambda *a, **kw:
                        SimpleNamespace(returncode=0, stdout="\n".join(lines), stderr=""))
    result = probe("agentrouter")
    assert result["status"] == "failed" and result["error"] == "provider_request_failed"
    assert KEY not in json.dumps(result)


def test_agentrouter_cli_requires_native_binary(monkeypatch, cli):
    monkeypatch.setattr("app.providers.codex_text.shutil.which", lambda _: None)
    assert not inspect_capabilities(cli)["providers"]["agentrouter"]["configured"]
    assert probe("agentrouter")["error"] == "provider_configuration"
    with pytest.raises(ValueError, match="TRANSPORT"):
        load_settings({"CLIPR_ENV_FILE": "", "CLIPR_AGENTROUTER_TRANSPORT": "unknown"})


def test_selection_cache_keeps_legacy_chat_but_separates_responses():
    from app.worker.workflows import selection_identity

    data = SimpleNamespace(id="transcript", model_dump=lambda **kwargs: {})
    source = SimpleNamespace(id="source", sha256="content")
    analysis = SimpleNamespace(id="speech", input_hash="audio", transcript=data)
    dialogue = SimpleNamespace(coverage=data, timing="words", untimed_text=None)

    def identity(**parameters):
        plan = SimpleNamespace(versions={"dialogue_boundaries": "fixture"},
            parameters={"text_provider": "agentrouter", "text_model": MODEL, "model_output_version": "test", **parameters})
        return selection_identity(plan, source, analysis, dialogue, data, None)

    legacy = identity()
    assert identity(agentrouter_transport="chat") == legacy
    binding, scan, selection = identity(agentrouter_transport="codex")
    assert binding == legacy[0] and scan != legacy[1] and selection != legacy[2]
