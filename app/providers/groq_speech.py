"""Bounded Groq verbose-JSON adapter; availability remains unverified until P03.7."""
from app.core.providers import get_groq_client
from app.core.settings import get_settings
from app.media.errors import MediaError
from app.providers.speech import AudioInput, ProviderResponse, SpeechLimits
from app.storage.resource_service import check_execution
from app.providers.retry import check_retry_deadline, retry_timeout


HINTED_MODEL = "whisper-large-v3"


class GroqTranscriptionProvider:
    provider = "groq"
    version = "groq-verbose-json-v1"
    limits = SpeechLimits()

    def __init__(self, *, client_factory=None, model=None, hint=None):
        self.hint = hint
        self.client_factory = client_factory or get_groq_client
        self.model = model or get_settings().transcription_model

    def transcribe(self, audio: AudioInput) -> ProviderResponse:
        if audio.duration_us > self.limits.max_duration_us or audio.path.stat().st_size > self.limits.max_audio_bytes:
            raise MediaError("transcription_chunk_required", "This recording requires chunked transcription.", stage="transcription")
        try:
            client = self.client_factory().with_options(timeout=retry_timeout(self.limits.timeout_seconds), max_retries=0)
            with audio.path.open("rb") as stream:
                # Streaming avoids accepting an unlimited response into memory.
                with client.audio.transcriptions.with_streaming_response.create(
                    file=("audio.wav", stream, "audio/wav"), model=self.model,
                    response_format="verbose_json", timestamp_granularities=["word", "segment"],
                    **({"language": audio.language.split("-")[0]} if audio.language else {}),
                    **({"prompt": self.hint} if self.hint else {}),
                ) as response:
                    parts, size = [], 0
                    for part in response.iter_bytes():
                        check_execution()
                        check_retry_deadline()
                        size += len(part)
                        if size > self.limits.max_response_bytes:
                            raise MediaError("provider_response_too_large", "The transcription response exceeded the local limit.", stage="transcription")
                        parts.append(part)
                    return ProviderResponse(b"".join(parts))
        except MediaError:
            raise
        except Exception as error:
            check_execution()
            from app.providers.retry import provider_error
            raise provider_error(error, stage="transcription") from error

    def with_hint(self, hint):
        """The same service told which names to expect. Each Groq model has its own daily request limit."""
        return GroqTranscriptionProvider(client_factory=self.client_factory, model=HINTED_MODEL, hint=hint)

    def check_configuration(self):
        try:
            self.client_factory()
        except MediaError:
            raise
        except Exception as error:
            from app.providers.retry import provider_error
            raise provider_error(error, stage="transcription") from error
