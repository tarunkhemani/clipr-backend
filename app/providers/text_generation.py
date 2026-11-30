"""Text generation for clip selection, scene planning and scripts."""
from dataclasses import dataclass

import requests

from app.core.providers import get_genai_client
from app.core.settings import DEFAULT_OPENROUTER_MODEL, get_settings
from app.providers.retry import ProviderError, retry_timeout
from app.providers.usage import request_with_retry, tracked_generate_content

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


@dataclass(frozen=True)
class TextResponse:
    text: str | None


def openrouter_completion(settings, contents, *, temperature, max_tokens, json_output, timeout, receipt=None):
    messages = []
    if json_output:
        # The free Nemotron endpoint accepts text but does not enforce response_format.
        messages.append({"role": "system", "content": "Return only the requested JSON value. Omit Markdown fences and commentary."})
    messages.append({"role": "user", "content": contents})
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
        def count(name):
            value = usage.get(name)
            return value if type(value) is int and 0 <= value <= 9_007_199_254_740_991 else None
        receipt.report(input_units=count("prompt_tokens"), output_units=count("completion_tokens"), unit="tokens")
    choices = data.get("choices") if isinstance(data, dict) else None
    first = choices[0] if isinstance(choices, list) and choices else None
    message = first.get("message") if isinstance(first, dict) else None
    return TextResponse(message.get("content") if isinstance(message, dict) else None)


def generate_text(contents, *, temperature, max_tokens, json_output=False, settings=None):
    settings = settings or get_settings()
    if settings.text_provider == "codex":
        from app.providers.codex_text import codex_completion

        def generate_codex(receipt):
            return TextResponse(codex_completion(settings, contents, max_tokens=max_tokens, json_output=json_output,
                                                 timeout=retry_timeout(120), receipt=receipt))

        return request_with_retry(generate_codex, "codex", settings.codex_model, stage="model",
                                  requested_input_units=len(contents), input_unit="characters")
    if settings.text_provider == "openrouter":
        if not settings.openrouter_api_key:
            raise ProviderError("provider_configuration", "Set OPENROUTER_API_KEY in the backend .env file and restart the API and worker.", stage="model")

        def generate(receipt):
            return openrouter_completion(settings, contents, temperature=temperature, max_tokens=max_tokens,
                json_output=json_output, timeout=retry_timeout(120), receipt=receipt)

        return request_with_retry(generate, "openrouter", settings.openrouter_model, stage="model",
                                  requested_input_units=len(contents), input_unit="characters")

    from google.genai import types
    config = types.GenerateContentConfig(temperature=temperature, max_output_tokens=max_tokens,
        response_mime_type="application/json" if json_output else None)
    return tracked_generate_content(get_genai_client, model=settings.gemini_model, contents=contents, config=config)
