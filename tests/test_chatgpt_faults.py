"""ChatGPT through the Codex program: short faults, a used-up limit and a lost login."""
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import pytest

from app.core.settings import load_settings
from app.providers.codex_text import codex_completion
from app.providers.retry import ProviderError, automatic

THREAD = {"type": "thread.started", "thread_id": "0401a401-0000-7401-8401-login0000401"}


def ask(monkeypatch, *messages, returncode=1, stderr=""):
    """The real adapter with a made-up reply of the program. Nothing is sent."""
    settings = load_settings({"CLIPR_ENV_FILE": "", "CLIPR_TEXT_PROVIDER": "codex"})
    events = [THREAD, *messages]
    monkeypatch.setattr("app.providers.codex_text.shutil.which", lambda _: "codex.exe")
    monkeypatch.setattr("app.providers.codex_text.run_supervised", lambda *a, **k: SimpleNamespace(
        returncode=returncode, stdout="\n".join(json.dumps(event) for event in events), stderr=stderr))
    with pytest.raises(ProviderError) as caught:
        codex_completion(settings, "x", max_tokens=8, json_output=True, timeout=5, receipt=None)
    return caught.value


def failed(message):
    return {"type": "error", "message": message}, {"type": "turn.failed", "error": {"message": message}}


@pytest.mark.parametrize("message,code", [
    ("stream disconnected before completion: error sending request for url (https://chatgpt.com/backend-api/codex/responses)", "provider_connection"),
    ("stream disconnected before completion: stream closed before response.completed", "provider_connection"),
    ("unexpected status 503 Service Unavailable: upstream, url: https://chatgpt.com/x, cf-ray: 9401login", "provider_unavailable"),
    ("exceeded retry limit, last status: 500 Internal Server Error, request id: 401", "provider_unavailable"),
    ("exceeded retry limit, last status: 429 Too Many Requests", "provider_rate_limited"),
    ("Selected model is at capacity. Please try a different model.", "provider_unavailable"),
    ("We’re currently experiencing high demand, which may cause temporary errors.", "provider_unavailable"),
])
@pytest.mark.parametrize("returncode", [0, 1])
def test_a_short_fault_may_be_tried_again(monkeypatch, message, code, returncode):
    error = ask(monkeypatch, *failed(message), returncode=returncode)
    assert (error.code, automatic(error)) == (code, True)
    assert "chatgpt.com" not in str(error) and "login" not in str(error).lower()


@pytest.mark.parametrize("message,code", [
    ("unexpected status 401 Unauthorized: Missing bearer", "provider_authentication"),
    ("Your access token could not be refreshed. Please log out and sign in again.", "provider_authentication"),
    ("unexpected status 400 Bad Request: the model is not supported when using Codex with a ChatGPT account", "provider_model_unavailable"),
    ("stream disconnected before completion: Incomplete response returned, reason: content_filter", "provider_content_blocked"),
    ("something new", "provider_request_failed"),
])
def test_a_lasting_fault_is_not_repeated_by_itself(monkeypatch, message, code):
    error = ask(monkeypatch, *failed(message))
    assert (error.code, automatic(error)) == (code, False)


def test_only_error_messages_are_read(monkeypatch):
    # The thread name holds "401" and "login", and an earlier hiccup was repaired by the program itself.
    talk = {"type": "item.completed", "item": {"type": "agent_message", "text": "He said: usage limit, please sign in, quota"}}
    error = ask(monkeypatch, talk, {"type": "error", "message": "Reconnecting... 1/5 (unexpected status 401 Unauthorized)"},
                *failed("stream disconnected before completion: connection reset"), stderr="usage limit")
    assert error.code == "provider_connection"
    # Without any event, the program's own last words count.
    assert ask(monkeypatch, stderr="Error: Not logged in").code == "provider_authentication"


NOW = datetime(2026, 12, 30, 15, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))


@pytest.mark.parametrize("text,seconds", [
    ("You’ve hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro), or try again at 3:45 PM.", 45 * 60),
    ("You’ve hit your usage limit. Try again at Jan 2nd, 2027 9:05 AM.", 2 * 86400 + 18 * 3600 + 5 * 60),
    ("You've hit your usage limit. Try again at 12:10 AM.", 9 * 3600 + 10 * 60),
    ("You've hit your usage limit for gpt-6.2-sol. Switch to another model now, or try again at 3:00 PM.", 0),
    ("You've hit your usage limit. Try again in 1 day 2 hours 5 minutes.", 86400 + 7200 + 300),
    ("You've hit your usage limit. Try again later.", None),
    ("You've hit your usage limit. Try again at 45:99 PM.", None),
    ("Your workspace is out of credits. Add credits to continue.", None),
])
def test_the_time_a_limit_resets_is_kept(monkeypatch, text, seconds):
    from app.providers.codex_text import reset_after_us
    found = reset_after_us(text, now=NOW)
    # One minute is added, so that Clipr does not ask a moment too early.
    assert found == (None if seconds is None else (seconds + 60) * 1_000_000)
    error = ask(monkeypatch, *failed(text))
    assert error.code == "provider_usage_limit" and error.retryable and not automatic(error)
    assert (error.retry_after_us is None) == (seconds is None)


def test_the_login_check_only_refuses_a_clear_answer(monkeypatch):
    from app.providers import codex_text
    from app.media.errors import MediaError
    settings = load_settings({"CLIPR_ENV_FILE": "", "CLIPR_TEXT_PROVIDER": "codex"})
    monkeypatch.setattr("app.providers.codex_text.shutil.which", lambda _: "codex.exe")
    answers = {"in": (0, "Logged in using ChatGPT"), "out": (1, "Not logged in"), "odd": (1, "unknown command")}
    for name, (code, text) in answers.items():
        def run(args, **options):
            assert args[1:] == ["login", "status"] and "OPENAI_API_KEY" not in options["env"]
            return SimpleNamespace(returncode=code, stdout="", stderr=text)
        monkeypatch.setattr(codex_text, "run_supervised", run)
        assert codex_text.signed_out(settings) is (name == "out")

    def stuck(*a, **k):
        raise MediaError("process_timeout", "Slow.", retryable=True)
    monkeypatch.setattr(codex_text, "run_supervised", stuck)
    assert codex_text.signed_out(settings) is False
