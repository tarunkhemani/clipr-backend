"""Prepare bounded mono PCM on the canonical source timeline, including leading silence."""
from pathlib import Path
from decimal import Decimal, InvalidOperation
import json

from app.media.errors import MediaError
from app.media.import_limits import ImportLimits
from app.media.probe import binary, probe_media, validate_media
from app.media.process import run_process

AUDIO_VERSION = "mono-pcm16k-window-v2"
PCM_BYTES_PER_SECOND = 32_000
WAV_HEADER_BUDGET = 1024


def measured_audio_origin(path, source):
    if source.start_us is not None:
        return source.start_us
    starts = [s.start_us for s in source.streams if s.kind in {"audio", "video"} and s.start_us is not None]
    if starts:
        return min(starts)
    # WAV/FLAC may omit container/stream start_time. Read an actual decoded
    # timestamp rather than rejecting them or guessing a start offset.
    result = run_process([binary("ffprobe"), "-v", "error", "-select_streams", "a:0", "-read_intervals", "%+#1",
                          "-show_frames", "-show_entries", "frame=pts_time", "-of", "json", str(path)], timeout=30)
    try:
        value = Decimal(json.loads(result.stdout)["frames"][0]["pts_time"])
        if not value.is_finite():
            raise ValueError("Nonfinite origin")
        return int(value * 1_000_000)
    except (ValueError, KeyError, IndexError, TypeError, InvalidOperation) as error:
        raise MediaError("missing_time_origin", "Source audio has no measured timeline origin.", stage="transcription") from error


def prepare_audio(path, attempt, *, duration_us, origin_us, limits, source_start_us=0):
    if duration_us > limits.max_duration_us or ((duration_us * 16_000 + 999_999) // 1_000_000) * 2 + WAV_HEADER_BUDGET > limits.max_audio_bytes:
        raise MediaError("transcription_chunk_required", "This recording requires chunked transcription.", stage="transcription")
    source = probe_media(path, required=("audio",))
    seconds = f"{duration_us // 1_000_000}.{duration_us % 1_000_000:06d}"
    # Input seek is relative to the demuxer's start; copyts retains source PTS.
    # A one-second preroll lets the decoder/resampler settle; timestamps, not
    # packet position, decide the exact window.
    window_origin = origin_us + source_start_us
    seek_us = max(0, source_start_us - 1_000_000)
    seek = ["-ss", f"{seek_us / 1_000_000:.6f}"] if seek_us else []
    temporary = Path(attempt.path(".wav"))
    disk_limits = ImportLimits.configured()

    def monitor():
        disk_limits.check_disk(attempt.directory)
        if temporary.exists() and temporary.stat().st_size > limits.max_audio_bytes:
            raise MediaError("transcription_chunk_required", "Prepared audio exceeds the transcription limit.", stage="transcription")

    monitor()
    # A finite silent base also handles windows after the audio stream ended,
    # when seeking returns no audio frames. Mixing is unnormalized (no gain change).
    filters = (f"[0:{source.audio.index}]asetpts=PTS-({window_origin})/1000000/TB,"
               "aresample=16000:async=1:first_pts=0,aformat=sample_fmts=flt:channel_layouts=mono[voice];"
               f"[1:a]atrim=duration={seconds}[silence];"
               f"[silence][voice]amix=inputs=2:duration=first:normalize=0,atrim=duration={seconds}[audio]")
    run_process([binary("ffmpeg"), "-hide_banner", "-v", "error", "-xerror", "-nostdin", "-threads", "2",
                 "-copyts", *seek, "-i", str(path), "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                 "-map", "[audio]", "-vn", "-filter_complex_threads", "2", "-filter_complex", filters,
                 "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-map_metadata", "-1", "-threads", "2", str(temporary)],
                timeout=limits.timeout_seconds, monitor=monitor)
    monitor()
    measured = validate_media(temporary, required=("audio",), timeout=limits.timeout_seconds)
    if abs(measured.duration_us - duration_us) > 100 or measured.audio.sample_rate != 16000 or measured.audio.channels != 1:
        raise MediaError("transcription_audio_timing", "Prepared audio does not match the source timeline.", stage="transcription")
    return temporary
