"""Bounded Edge TTS audio plus original SDK boundary events; no ASR substitution."""
import asyncio
from importlib.metadata import version
import json

from app.domain.narration import VOICES
from app.media.errors import MediaError
from app.media.import_limits import ImportLimits
from app.storage.resource_service import check_execution
from app.providers.retry import check_retry_deadline, retry_timeout


class EdgeNarrationProvider:
    provider = "edge-tts"
    version = f"edge-boundaries-v1/{version('edge-tts')}"
    max_audio_bytes = 32 * 1024 * 1024
    max_timing_bytes = 2 * 1024 * 1024
    timeout_seconds = 120

    def __init__(self, communicate_factory=None):
        self.communicate_factory = communicate_factory

    async def _stream(self, request, path):
        if self.communicate_factory is None:
            import edge_tts
            factory = edge_tts.Communicate
        else:
            factory = self.communicate_factory
        stream = factory(request.text, VOICES[request.voice][0], rate=f"{request.rate_percent:+d}%", volume="+0%",
                         boundary="WordBoundary", connect_timeout=retry_timeout(10), receive_timeout=retry_timeout(30))
        events, audio_bytes, timing_bytes = [], 0, 0
        limits = ImportLimits.configured()
        with open(path, "xb") as output:
            async for event in stream.stream():
                check_execution()
                check_retry_deadline()
                if event.get("type") == "audio":
                    data = event.get("data")
                    if not isinstance(data, bytes):
                        raise MediaError("invalid_narration_audio", "The narration provider returned invalid audio.", stage="narration")
                    audio_bytes += len(data)
                    if audio_bytes > self.max_audio_bytes:
                        raise MediaError("narration_audio_limit", "Narration audio exceeds the local limit.", stage="narration")
                    limits.check_disk(path.parent, len(data))
                    output.write(data)
                elif event.get("type") in {"WordBoundary", "SentenceBoundary"}:
                    timing_bytes += len(json.dumps(event).encode()) + 2
                    if timing_bytes > self.max_timing_bytes - 2 or len(events) >= 10_000:
                        raise MediaError("narration_timing_limit", "Narration timing exceeds the local limit.", stage="narration")
                    events.append(event)
                else:
                    raise MediaError("invalid_narration_response", "The narration provider returned an unexpected response.", stage="narration")
        if not audio_bytes:
            raise MediaError("missing_narration_audio", "The narration provider returned no audio.", stage="narration")
        return json.dumps(events).encode()

    def synthesize(self, request, path):
        try:
            return asyncio.run(asyncio.wait_for(self._stream(request, path), timeout=retry_timeout(self.timeout_seconds)))
        except MediaError:
            raise
        except Exception as error:
            check_execution()
            from app.providers.retry import provider_error
            raise provider_error(error, stage="narration") from error
