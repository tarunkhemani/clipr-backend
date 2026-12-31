import asyncio
import json
from types import SimpleNamespace

import pytest

from tools.check_providers import error_summary, main, probe


def test_live_checks_require_explicit_opt_in(monkeypatch):
    monkeypatch.setattr("sys.argv", ["check_providers"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_provider_errors_redact_keys_urls_and_body():
    secret = "private-key-and-provider-body"
    inner = ConnectionError(secret)
    outer = RuntimeError(secret)
    outer.__cause__ = inner
    report = error_summary(outer)
    assert report["network_error"] and report["error"] == "network_unavailable"
    assert secret not in json.dumps(report)
    inner = RuntimeError(secret)
    inner.status = 403
    outer.__cause__ = inner
    report = error_summary(outer)
    assert report["error"] == "authentication_failed" and report["http_status"] == 403
    assert secret not in json.dumps(report)


def test_live_voice_probe_checks_only_the_six_supported_ids(monkeypatch):
    import edge_tts
    from app.domain.narration import VOICES
    async def voices():
        return [{"ShortName": value[0]} for value in VOICES.values()]
    monkeypatch.setattr(edge_tts, "list_voices", voices)
    result = probe("voices")
    assert result["status"] == "passed" and len(result["advertised_voices"]) == 6


def test_unconfigured_providers_are_not_called(monkeypatch):
    monkeypatch.setattr("tools.check_providers.get_settings", lambda: SimpleNamespace(groq_api_key="", gemini_api_key="", openrouter_api_key=""))
    assert probe("groq_model") == {"status": "unconfigured"}
    assert probe("gemini") == {"status": "unconfigured"}
    assert probe("openrouter") == {"status": "unconfigured"}


@pytest.mark.parametrize("status,code", [(401, "provider_authentication"), (429, "provider_rate_limited"), (503, "provider_unavailable")])
def test_openrouter_embedded_error_preserves_status_and_retry_after(monkeypatch, status, code):
    from app.core.settings import load_settings
    from app.providers.retry import provider_error
    from app.providers.text_generation import openrouter_completion
    from requests import HTTPError
    settings = load_settings({"CLIPR_ENV_FILE": "", "CLIPR_TEXT_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "offline"})
    response = SimpleNamespace(status_code=200, headers={"Retry-After": "2"}, raise_for_status=lambda: None,
                               json=lambda: {"error": {"code": status, "message": "private upstream error"}})
    monkeypatch.setattr("app.providers.text_generation.requests.post", lambda *args, **kwargs: response)
    with pytest.raises(HTTPError) as failure:
        openrouter_completion(settings, "test", temperature=0, max_tokens=8, json_output=False, timeout=1)
    error = provider_error(failure.value)
    assert error.code == code and error.status_code == status
    assert error.retry_after_us == (None if status == 401 else 2_000_000)
    assert "private" not in str(error)


def test_gemini_probe_uses_one_bounded_json_request(monkeypatch):
    from google import genai
    calls = []
    class Client:
        def __init__(self, **kwargs):
            assert kwargs["http_options"].retry_options.attempts == 1
            assert kwargs["http_options"].timeout == 15000
            self.models = self
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def get(self, **kwargs):
            calls.append("model")
            return SimpleNamespace(name=kwargs["model"])
        def generate_content(self, **kwargs):
            calls.append("generate")
            assert kwargs["config"].max_output_tokens == 128
            assert kwargs["config"].response_mime_type == "application/json"
            return SimpleNamespace(text='{"ok":true}', usage_metadata=None)
    monkeypatch.setattr(genai, "Client", Client)
    monkeypatch.setattr("tools.check_providers.get_settings", lambda: SimpleNamespace(gemini_api_key="offline", gemini_model="fixture"))
    assert probe("gemini")["status"] == "passed" and calls == ["model", "generate"]


@pytest.mark.parametrize("override, expected", [(None, 600), (600, 600), (8, 8)])
def test_codex_respects_provider_window_and_render_reserve(monkeypatch, override, expected):
    from app.core.settings import load_settings
    from app.providers.text_generation import generate_text

    settings = load_settings({"CLIPR_ENV_FILE": "", "CLIPR_TEXT_PROVIDER": "codex",
                              "CLIPR_PROVIDER_RETRY_TIMEOUT_SECONDS": "600"})
    monkeypatch.setattr("app.providers.retry.get_settings", lambda: settings)

    def complete(settings, contents, *, timeout, **kwargs):
        assert expected - 1 < timeout <= expected
        return "ok"

    monkeypatch.setattr("app.providers.codex_text.codex_completion", complete)
    assert generate_text("test", temperature=0, max_tokens=8, settings=settings, timeout_seconds=override).text == "ok"


@pytest.mark.parametrize("outcome,model,effort", [
    ("success", None, "low"), ("success", "gpt-6.2-sol", "medium"),
    ("quota", None, "low"), ("incomplete", None, "low"),
])
def test_codex_uses_local_login_and_reports_completed_turns(monkeypatch, outcome, model, effort):
    from pathlib import Path
    from app.core.settings import load_settings
    from app.providers.codex_text import codex_completion
    from app.providers.retry import ProviderError
    from app.providers.usage import Receipt

    config = {"CLIPR_ENV_FILE": "", "CLIPR_TEXT_PROVIDER": "codex"}
    if model:
        config["CLIPR_CODEX_MODEL"] = model
    settings = load_settings(config)
    receipt = Receipt("codex", settings.text_model)
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.setattr("app.providers.codex_text.shutil.which", lambda _: "codex.exe")

    def run(args, *, cwd, env, stdin, **kwargs):
        assert "forced_login_method=chatgpt" in args and args[args.index("--model") + 1] == (model or "gpt-6-luna")
        assert f"model_reasoning_effort={effort}" in args
        assert "OPENAI_API_KEY" not in env and "--ephemeral" in args
        assert Path(cwd).is_dir() and not list(Path(cwd).iterdir())
        assert "quoted words" in stdin.read().decode() and "quoted words" not in args
        if outcome == "quota":
            return SimpleNamespace(returncode=1, stdout='{"type":"error","message":"usage limit reached"}', stderr="")
        events = [{"type": "item.completed", "item": {"type": "agent_message", "text": "[]"}}]
        if outcome == "success":
            events.append({"type": "turn.completed", "usage": {"input_tokens": 13, "cached_input_tokens": 11,
                                                                 "output_tokens": 2, "reasoning_output_tokens": 1}})
        return SimpleNamespace(returncode=0, stdout="\n".join(map(json.dumps, events)), stderr="")

    logged = []
    monkeypatch.setattr("app.core.observability._emit", logged.append)
    monkeypatch.setattr("app.providers.codex_text.run_supervised", run)
    if outcome == "success":
        assert codex_completion(settings, "quoted words", max_tokens=100, json_output=True, timeout=10, receipt=receipt) == "[]"
        tokens, = [event for event in logged if event["event"] == "model_tokens"]
        assert (tokens["cached_input_units"], tokens["reasoning_output_units"]) == (11, 1)
        assert (receipt.usage.input_units, receipt.usage.output_units) == (13, 2)
    else:
        with pytest.raises(ProviderError) as error:
            codex_completion(settings, "quoted words", max_tokens=100, json_output=True, timeout=10, receipt=receipt)
        assert error.value.code == ("provider_usage_limit" if outcome == "quota" else "provider_request_failed")
