"""Lazy factories. Importing a pipeline never initializes a provider client."""
from functools import lru_cache

from app.core.settings import get_settings


@lru_cache(maxsize=1)
def get_genai_client():
    key = get_settings().gemini_api_key
    if not key:
        from app.providers.retry import ProviderError
        raise ProviderError("provider_configuration", "Gemini is not configured. Set its API key before a new submission.", stage="model")
    from google import genai
    return genai.Client(api_key=key)


@lru_cache(maxsize=1)
def get_groq_client():
    key = get_settings().groq_api_key
    if not key:
        from app.providers.retry import ProviderError
        raise ProviderError("provider_configuration", "Transcription is not configured. Set its API key before a new submission.", stage="transcription")
    from groq import Groq
    return Groq(api_key=key)
