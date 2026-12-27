"""Provider-neutral audio inputs and separate ASR/approved-script alignment interfaces."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from app.domain.timeline import ScriptWord


@dataclass(frozen=True)
class SpeechLimits:
    # Conservative local admission limits, not claims about current provider plans.
    max_audio_bytes: int = 20 * 1024 * 1024
    max_duration_us: int = 600_000_000
    timeout_seconds: int = 120
    max_response_bytes: int = 8 * 1024 * 1024
    overlap_us: int = 5_000_000
    max_chunks: int = 128
    # Short second requests for speech the first reading missed. This Groq plan allows ten requests a minute.
    max_retries: int = 20
    retry_pause_seconds: float = 6.5


@dataclass(frozen=True)
class AudioInput:
    path: Path
    duration_us: int
    source_start_us: int = 0
    language: str | None = None


@dataclass(frozen=True)
class ProviderResponse:
    # Body only: no request headers, keys, cookies, or SDK exception strings.
    body: bytes


class TranscriptionProvider(Protocol):
    provider: str
    model: str
    version: str
    limits: SpeechLimits

    def transcribe(self, audio: AudioInput) -> ProviderResponse: ...


class AlignmentProvider(Protocol):
    """P03.6 adapters must align these occurrences without changing their IDs/text.

    Separate from ASR: transcription alone is never approved-script alignment.
    """
    provider: str
    model: str
    version: str
    limits: SpeechLimits

    def align(self, audio: AudioInput, script: tuple[ScriptWord, ...]) -> ProviderResponse: ...
