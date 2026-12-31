"""Ask the model that chooses clips one tiny question:  python -B -m tools.ask_model

A release runs this at its end, because ChatGPT can stop offering a model from one day to the next.
"""
from app.core.settings import get_settings
from app.media.errors import MediaError


def main():
    settings = get_settings()
    from app.providers.text_generation import generate_text
    try:
        if settings.text_provider == "codex":
            from app.providers.codex_text import require_login
            require_login(settings)
        generate_text("Answer with the single word: ready", temperature=0, max_tokens=20, timeout_seconds=60)
    except MediaError as error:
        raise SystemExit(f"{settings.text_provider} {settings.text_model}: {error}") from None
    print(f"{settings.text_provider} {settings.text_model} answers")


if __name__ == "__main__":
    main()
