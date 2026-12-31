"""Prepare bounded mono PCM on the canonical source timeline, including leading silence."""
from pathlib import Path
from decimal import Decimal, InvalidOperation
import json
import threading
import wave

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


# A longer sound file would not fit in the working space reserved for a job (512 MiB, 115 MB an hour).
MAX_WHOLE_SOUND_US = 4 * 3600 * 1_000_000


class SourceSound:
    """The sound of one source, decoded at most once and only when a part of it is needed.

    Parts, second readings and loudness are all taken from that one file. When the whole sound cannot be
    decoded, for example because one place in it is damaged, each part is cut from the source by itself.
    """

    def __init__(self, path, attempt, *, duration_us, limits, zero_origin=False, expected_us=None, whole=True):
        self.path, self.attempt, self.duration_us, self.limits = path, attempt, duration_us, limits
        self.zero_origin, self.expected_us, self.whole = zero_origin, expected_us, whole
        self._lock, self._opened, self._failure = threading.Lock(), False, None
        self.origin_us, self.starts_us, self.file, self.channels = 0, 0, None, None

    def _open(self):
        with self._lock:
            if self._failure:
                raise self._failure
            if self._opened:
                return
            try:
                source = probe_media(self.path, required=("audio",))
                if self.expected_us is not None and source.duration_us != self.expected_us:
                    raise MediaError("source_timing_changed", "Source timing metadata has changed. Reimport this source before transcribing.", stage="transcription")
                measured = measured_audio_origin(self.path, source)
            except MediaError as error:
                self._failure = error
                raise
            self.origin_us, self.channels = 0 if self.zero_origin else measured, source.audio.channels
            start = source.audio.start_us if source.audio.start_us is not None else self.origin_us
            self.starts_us = max(0, start - self.origin_us)
            if self.whole and self.duration_us <= MAX_WHOLE_SOUND_US:
                try:
                    self.file = self._decode(source)
                except MediaError as error:
                    from app.core.observability import log_event
                    if not error.code.startswith(("process_", "invalid_", "transcription_audio")) or error.code == "process_cancelled":
                        raise
                    log_event("speech_sound_in_parts", stage="transcription", code=error.code, outcome="skipped")
            self._opened = True

    def _decode(self, source):
        temporary, disk_limits = Path(self.attempt.path(".wav")), ImportLimits.configured()
        disk_limits.check_disk(self.attempt.directory)
        filters = (f"asetpts=PTS-({self.origin_us})/1000000/TB,aresample=16000:async=1:first_pts=0,"
                   f"aformat=sample_fmts=flt:channel_layouts=mono,atrim=end={self.duration_us / 1_000_000:.6f}")
        run_process([binary("ffmpeg"), "-hide_banner", "-v", "error", "-xerror", "-nostdin", "-threads", "2",
                     "-copyts", "-i", str(self.path), "-map", f"0:{source.audio.index}", "-vn", "-filter_threads", "2",
                     "-af", filters, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-map_metadata", "-1", str(temporary)],
                    timeout=max(self.limits.timeout_seconds, self.duration_us // 5_000_000),
                    monitor=lambda: disk_limits.check_disk(self.attempt.directory))
        try:
            with wave.open(str(temporary), "rb") as sound:
                if (sound.getnchannels(), sound.getsampwidth(), sound.getframerate()) != (1, 2, 16_000):
                    raise wave.Error("Unexpected format")
        except (wave.Error, EOFError) as error:
            raise MediaError("transcription_audio_timing", "Prepared audio does not match the source timeline.", stage="transcription") from error
        return temporary

    def measure(self):
        """Take the length from the decoded sound. A sound without its video often states a wrong one, or none."""
        self._open()
        if self.file is None:
            return None
        with wave.open(str(self.file), "rb") as sound:
            length_us = sound.getnframes() * 1_000_000 // 16_000
        if not 0 < length_us < MAX_WHOLE_SOUND_US:
            return None  # Perhaps cut off. The parts of such a long video are cut from the video itself.
        self.duration_us = length_us
        return length_us

    def part(self, attempt, interval):
        """A WAV file with exactly this interval. Time after the sound has ended is silent."""
        self._open()
        duration_us = interval.end_us - interval.start_us
        if self.file is None:
            return prepare_audio(self.path, attempt, duration_us=duration_us, origin_us=self.origin_us,
                                 limits=self.limits, source_start_us=interval.start_us)
        frames = (duration_us * 16_000 + 999_999) // 1_000_000
        if duration_us > self.limits.max_duration_us or frames * 2 + WAV_HEADER_BUDGET > self.limits.max_audio_bytes:
            raise MediaError("transcription_chunk_required", "This recording requires chunked transcription.", stage="transcription")
        ImportLimits.configured().check_disk(attempt.directory)
        temporary = Path(attempt.path(".wav"))
        with wave.open(str(self.file), "rb") as sound, wave.open(str(temporary), "wb") as part:
            part.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
            first = min(sound.getnframes(), (interval.start_us * 16_000 + 500_000) // 1_000_000)
            sound.setpos(first)
            samples = sound.readframes(frames)
            part.writeframes(samples + b"\0" * (frames * 2 - len(samples)))
        return temporary

    def energy(self):
        """Loudness second by second from the same file, or None when it has to be measured from the source."""
        from audio_analyzer import EnergyWindow, SourceEnergy, read_energy_windows
        self._open()
        # FFmpeg mixes stereo to mono twice as strong in this file as in `measure_source_energy`. Other layouts differ in other ways.
        strength = {1: 1, 2: 2}.get(self.channels)
        if self.file is None or strength is None:
            return None
        try:
            windows = read_energy_windows(self.file, self.starts_us, self.duration_us, skip_us=self.starts_us)
        except (wave.Error, EOFError, OSError):
            return None
        windows = tuple(EnergyWindow(w.start_us, w.end_us, w.mean_square / strength) for w in windows)
        return SourceEnergy(windows) if windows else SourceEnergy(unavailable_reason="no_audio_samples")
