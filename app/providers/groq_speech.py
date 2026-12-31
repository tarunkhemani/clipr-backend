"""Bounded Groq verbose-JSON adapter; availability remains unverified until P03.7."""
import re

from app.core.providers import get_groq_client
from app.core.settings import get_settings
from app.media.errors import MediaError
from app.media.probe import binary
from app.media.process import run_process
from app.providers.pacing import Pacer
from app.providers.speech import AudioInput, ProviderResponse, SpeechLimits
from app.storage.resource_service import check_execution
from app.providers.retry import ProviderError, check_retry_deadline, error_chain, provider_error, retry_timeout


HINTED_MODEL = "whisper-large-v3"
SPEECH_LIMIT = "transcription_limit"
# Groq allows ten requests a minute for each model. The count is shared by all jobs of this process.
_pacers = {}
FLAC_FROM_BYTES = 1024 * 1024
LONG_LIMIT = re.compile(r"\bper (?:day|hour)\b|\b(?:RPD|ASD|ASH)\b")
TRY_AGAIN = re.compile(r"try again in (?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?")


def speech_limit(error):
    """The hourly or daily limit is used up. Asking again within seconds, as after a busy minute, would not help."""
    failure = provider_error(error, stage="transcription")
    if getattr(failure, "status_code", None) != 429:
        return failure
    text = " ".join(str(getattr(item, "message", "") or item) for item in error_chain(error))
    wait = failure.retry_after_us
    if (match := TRY_AGAIN.search(text)) and any(match.groups()):
        hours, minutes, seconds = (float(value or 0) for value in match.groups())
        wait = max(wait or 0, int((hours * 3600 + minutes * 60 + seconds) * 1_000_000))
    if not LONG_LIMIT.search(text) and (wait or 0) <= 120_000_000:
        return failure
    return ProviderError(SPEECH_LIMIT, "Groq's limit for transcription is used up.", stage="transcription", status=429,
                         retryable=True, retry_after_us=wait)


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
            suffix = audio.path.suffix
            with audio.path.open("rb") as stream:
                # Streaming avoids accepting an unlimited response into memory.
                with client.audio.transcriptions.with_streaming_response.create(
                    file=("audio" + suffix, stream, "audio/" + suffix[1:]), model=self.model,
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
            raise speech_limit(error) from error

    @staticmethod
    def pack(path):
        """The same samples in a file about a third smaller, so that the upload is quicker."""
        if path.stat().st_size < FLAC_FROM_BYTES:
            return path
        smaller = path.with_suffix(".flac")
        try:
            run_process([binary("ffmpeg"), "-hide_banner", "-v", "error", "-xerror", "-nostdin", "-y", "-i", str(path),
                         "-c:a", "flac", "-compression_level", "5", "-map_metadata", "-1", str(smaller)], timeout=60)
        except MediaError as error:
            if error.code == "process_cancelled":
                raise
            return path
        return smaller

    def turn(self):
        return _pacers.setdefault(self.model, Pacer()).turn()

    def with_hint(self, hint):
        """The same service told which names to expect. Each Groq model has its own daily request limit."""
        return GroqTranscriptionProvider(client_factory=self.client_factory, model=HINTED_MODEL, hint=hint)

    def for_mixed_speech(self):
        """The larger model. Told that the talk is Hindi, it keeps the English in between far better than the faster one."""
        return GroqTranscriptionProvider(client_factory=self.client_factory, model=HINTED_MODEL)

    def check_configuration(self):
        try:
            self.client_factory()
        except MediaError:
            raise
        except Exception as error:
            raise provider_error(error, stage="transcription") from error
