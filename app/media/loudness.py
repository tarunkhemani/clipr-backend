"""One steady volume for a new clip: measured once, saved as the gain of its sound.

The gain never changes during the clip, so a whispered punchline stays a whisper. Only peaks are held back.
"""
import re

from app.media.errors import MediaError
from app.media.probe import binary
from app.media.process import run_process

LOUDNESS_VERSION = "steady-loudness-v1"
TARGET_LUFS = -14.0     # Common for clips on phones. Not checked with Instagram.
CEILING_DB = -1.5       # Peaks stay below this, with room for what AAC adds.
MOST_GAIN_DB = 12.0     # The most a saved gain can hold (4 times). More would mostly raise noise.
MOST_LIMITING_DB = 6.0  # A clip with few loud peaks stays quieter rather than having them flattened.
SILENCE_LUFS = -50.0
# `level` would raise the sound again after limiting. `latency` keeps the sound in sync.
LIMITER = f"alimiter=limit={10 ** (CEILING_DB / 20):.4f}:attack=5:release=50:level=0:latency=1"


def measure(path, audio, start_us, duration_us, *, timeout=120):
    """Return (loudness in LUFS, highest peak in dB) of one part of a file, or None when there is nothing to measure."""
    command = [binary("ffmpeg"), "-hide_banner", "-nostats", "-loglevel", "info", "-nostdin", "-threads", "2",
               "-ss", f"{start_us / 1_000_000:.6f}", "-t", f"{duration_us / 1_000_000:.6f}", "-i", str(path),
               "-map", f"0:{audio.index}", "-af", "aresample=48000,aformat=channel_layouts=stereo,ebur128=peak=true:framelog=verbose",
               "-f", "null", "-"]
    text = run_process(command, timeout=timeout).stderr
    summary = text[text.rfind("Summary:"):] if "Summary:" in text else ""
    loudness = re.search(r"\bI:\s*(-?[\d.]+) LUFS", summary)
    peak = re.search(r"\bPeak:\s*(-?[\d.]+) dBFS", summary)
    return (float(loudness[1]), float(peak[1])) if loudness and peak else None


def steady_gain(measured):
    """The one gain that brings a clip to the common level, or 1 when it is silent."""
    if measured is None or measured[0] < SILENCE_LUFS:
        return 1.0
    loudness, peak = measured
    change = min(TARGET_LUFS - loudness, MOST_GAIN_DB, max(0.0, CEILING_DB - peak + MOST_LIMITING_DB))
    return min(4.0, round(10 ** (change / 20), 4))


def clip_gain(path, audio, start_us, duration_us):
    """Never costs a clip: without a measurement the sound keeps its own level."""
    from app.core.observability import log_event
    try:
        return steady_gain(measure(path, audio, start_us, duration_us))
    except MediaError as error:
        if error.code not in {"process_failed", "process_timeout"}:
            raise
        log_event("clip_loudness_unknown", code=error.code)
        return 1.0
