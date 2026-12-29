"""Text generation for clip selection, scene planning and scripts."""
from dataclasses import dataclass

import requests

from app.core.providers import get_genai_client
from app.core.settings import DEFAULT_OPENROUTER_MODEL, get_settings
from app.providers.retry import ProviderError, retry_timeout
from app.providers.usage import request_with_retry, token_count, tracked_generate_content

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
AGENTROUTER_URL = "https://co.agentrouter.org/v1/chat/completions"


@dataclass(frozen=True)
class TextResponse:
    text: str | None


def chat_messages(contents, json_output):
    messages = []
    if json_output:
        # The callers require both arrays and objects. They validate the requested shape locally.
        messages.append({"role": "system", "content": "Return only the requested JSON value. Omit Markdown fences and commentary."})
    messages.append({"role": "user", "content": contents})
    return messages


def openrouter_completion(settings, contents, *, temperature, max_tokens, json_output, timeout, receipt=None):
    messages = chat_messages(contents, json_output)
    payload = {"model": settings.openrouter_model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if settings.openrouter_model == DEFAULT_OPENROUTER_MODEL:
        # Nemotron can otherwise spend the entire completion budget before emitting any answer.
        payload["reasoning"] = {"enabled": False}
    response = requests.post(OPENROUTER_URL, headers={"Authorization": f"Bearer {settings.openrouter_api_key}"},
        json=payload, timeout=timeout, allow_redirects=False)
    response.raise_for_status()
    data = response.json()
    if isinstance(data, dict) and "error" in data:
        # OpenRouter can return a provider error inside an HTTP 200 completion.
        details = data["error"]
        code = details.get("code") if isinstance(details, dict) else None
        if type(code) is int and 400 <= code <= 599:
            failure = requests.HTTPError("OpenRouter completion failed", response=response)
            failure.status_code = code
            raise failure
        raise ProviderError("provider_request_failed", "OpenRouter could not complete the request.", stage="model")
    usage = data.get("usage") if isinstance(data, dict) else None
    if receipt and isinstance(usage, dict):
        receipt.report(input_units=token_count(usage, "prompt_tokens"),
                       output_units=token_count(usage, "completion_tokens"), unit="tokens")
    choices = data.get("choices") if isinstance(data, dict) else None
    first = choices[0] if isinstance(choices, list) and choices else None
    message = first.get("message") if isinstance(first, dict) else None
    return TextResponse(message.get("content") if isinstance(message, dict) else None)


def agentrouter_completion(settings, contents, *, temperature, max_tokens, json_output, timeout, receipt=None, web_search=False,
                           images=(), effort=None):
    if settings.agentrouter_transport == "codex":
        from app.providers.codex_text import codex_completion

        return TextResponse(codex_completion(settings, contents, max_tokens=max_tokens, json_output=json_output,
                                             timeout=timeout, receipt=receipt, agentrouter=True,
                                             **({"web_search": True} if web_search else {}),
                                             **({"images": images} if images else {}),
                                             **({"effort": effort} if effort else {})))
    response = requests.post(AGENTROUTER_URL, headers={"Authorization": f"Bearer {settings.agentrouter_api_key}"},
        json={"model": settings.agentrouter_model, "messages": chat_messages(contents, json_output),
              "temperature": temperature, "max_tokens": max_tokens}, timeout=timeout, allow_redirects=False)
    try:
        data = response.json()
    except ValueError:
        data = None
    data = data if isinstance(data, dict) else {}
    usage = data.get("usage")
    if receipt and isinstance(usage, dict):
        # Chat Completions includes reasoning in completion_tokens when
        # completion_tokens_details also breaks it out.
        receipt.report(input_units=token_count(usage, "prompt_tokens"),
                       output_units=token_count(usage, "completion_tokens"), unit="tokens")

    error = data.get("error")
    code = error.get("code") if isinstance(error, dict) else None
    status = response.status_code
    if 200 <= status < 300 and type(code) is int and 400 <= code <= 599:
        status = code
    if code in ("content-blocked", "content_blocked"):
        raise ProviderError("provider_content_blocked", "AgentRouter declined this content. Choose a different source.",
                            stage="model", status=status if status >= 400 else None)
    if status == 404 or code in ("model_not_found", "model_not_available", "unsupported_model"):
        raise ProviderError("provider_model_unavailable",
            "AgentRouter could not serve this model. Check the account's model list, update CLIPR_AGENTROUTER_MODEL and restart the API and worker.",
            stage="model", status=status if status >= 400 else 404)
    if status == 402 or code in ("insufficient_quota", "insufficient_user_quota", "insufficient_token_quota"):
        raise ProviderError("provider_quota_exhausted", "AgentRouter has insufficient quota for this request. Check the account's API quota.",
            stage="model", status=status if status >= 400 else 402)
    if status in (400, 405, 415, 422):
        raise ProviderError("provider_invalid_request",
            "AgentRouter rejected this request. Check the configured model's Chat Completions support and token limits, or change CLIPR_AGENTROUTER_MODEL.",
            stage="model", status=status)
    if 400 <= status <= 599:
        failure = requests.HTTPError("AgentRouter completion failed", response=response)
        failure.status_code = status
        raise failure
    if not 200 <= status < 300 or "error" in data:
        raise ProviderError("provider_request_failed", "AgentRouter could not complete the request.",
            stage="model", status=status if not 200 <= status < 300 else None)

    choices = data.get("choices")
    first = choices[0] if isinstance(choices, list) and choices else None
    message = first.get("message") if isinstance(first, dict) else None
    text = message.get("content") if isinstance(message, dict) else None
    if not isinstance(text, str) or settings.agentrouter_api_key in text:
        return TextResponse(None)
    return TextResponse(text)


def generate_text(contents, *, temperature, max_tokens, json_output=False, settings=None, timeout_seconds=None,
                  web_search=False, images=(), effort=None):
    settings = settings or get_settings()
    if (web_search or images or effort) and not settings.uses_codex_cli:
        raise ProviderError("provider_configuration",
                            "Web search, pictures and a chosen effort are available only through the Codex CLI.", stage="model")
    if settings.text_provider == "codex":
        from app.providers.codex_text import codex_completion

        def generate_codex(receipt):
            limit = settings.provider_retry_timeout_seconds if timeout_seconds is None else timeout_seconds
            return TextResponse(codex_completion(settings, contents, max_tokens=max_tokens, json_output=json_output,
                                                 timeout=retry_timeout(limit), receipt=receipt,
                                                 **({"web_search": True} if web_search else {}),
                                                 **({"images": images} if images else {}),
                                                 **({"effort": effort} if effort else {})))

        return request_with_retry(generate_codex, "codex", settings.codex_model, stage="model",
                                  requested_input_units=len(contents), input_unit="characters", timeout_seconds=timeout_seconds)
    if settings.text_provider in {"agentrouter", "openrouter"}:
        if settings.text_provider == "agentrouter":
            if not settings.agentrouter_api_key or not settings.agentrouter_model:
                raise ProviderError("provider_configuration",
                    "Set AGENTROUTER_API_KEY and the account's CLIPR_AGENTROUTER_MODEL in backend/.env and restart the API and worker.",
                    stage="model")
            completion = agentrouter_completion
        else:
            if not settings.openrouter_api_key:
                raise ProviderError("provider_configuration", "Set OPENROUTER_API_KEY in the backend .env file and restart the API and worker.", stage="model")
            completion = openrouter_completion

        def generate(receipt):
            # CLI turns can use the full retry window. Styled jobs may shorten
            # it to reserve rendering time. retry_timeout also checks the job deadline.
            cli = settings.text_provider == "agentrouter" and settings.agentrouter_transport == "codex"
            limit = settings.provider_retry_timeout_seconds if cli else 120
            if timeout_seconds is not None:
                limit = timeout_seconds if cli else min(limit, timeout_seconds)
            return completion(settings, contents, temperature=temperature, max_tokens=max_tokens,
                json_output=json_output, timeout=retry_timeout(limit), receipt=receipt,
                **({"web_search": True} if web_search else {}), **({"images": images} if images else {}),
                **({"effort": effort} if effort else {}))

        return request_with_retry(generate, settings.text_provider, settings.text_model, stage="model",
                                  requested_input_units=len(contents), input_unit="characters", timeout_seconds=timeout_seconds)

    from google.genai import types
    config = types.GenerateContentConfig(temperature=temperature, max_output_tokens=max_tokens,
        response_mime_type="application/json" if json_output else None)
    return tracked_generate_content(get_genai_client, model=settings.gemini_model, contents=contents, config=config,
                                    timeout_seconds=timeout_seconds)
