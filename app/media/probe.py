"""Typed metadata from ffprobe; unknown values remain unknown, never guessed."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import time

from app.core.settings import media_binary
from app.media.errors import MediaError
from app.media.process import run_process


def binary(name: str) -> str:
    try:
        return media_binary(name)
    except FileNotFoundError as error:
        raise MediaError(f"{name}_unavailable", f"{name} is unavailable. Check CLIPR_{name.upper()}.", stage="probe" if name == "ffprobe" else "media") from error


def _ratio(value) -> Fraction | None:
    if value in (None, "N/A", "0/0", "0:1", "0/1"):
        return None
    ratio = Fraction(str(value).replace(":", "/"))
    if ratio <= 0:
        raise ValueError("Nonpositive ratio")
    return ratio


def _time(value) -> int | None:
    if value in (None, "N/A"):
        return None
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError("Nonfinite time")
    return int((number * 1_000_000).to_integral_value(rounding=ROUND_HALF_UP))


@dataclass(frozen=True)
class MediaStream:
    index: int
    kind: str
    codec: str | None
    duration_us: int | None
    start_us: int | None
    width: int | None = None
    height: int | None = None
    rotation: float | None = None
    sample_aspect_ratio: Fraction | None = None
    frame_rate: Fraction | None = None
    nominal_frame_rate: Fraction | None = None
    time_base: Fraction | None = None
    sample_rate: int | None = None
    channels: int | None = None
    attached_picture: bool = False
    display_matrix: str | None = None
    pixel_format: str | None = None


@dataclass(frozen=True)
class MediaProbe:
    duration_us: int
    format_name: str
    streams: tuple[MediaStream, ...]
    start_us: int | None = None

    @property
    def duration(self) -> float:
        return self.duration_us / 1_000_000

    @property
    def video(self) -> MediaStream | None:
        return next((s for s in self.streams if s.kind == "video" and not s.attached_picture), None)

    @property
    def audio(self) -> MediaStream | None:
        return next((s for s in self.streams if s.kind == "audio"), None)

    def require(self, *kinds: str):
        for kind in kinds:
            if kind not in {"video", "audio"}:
                raise ValueError("Unsupported required stream")
            if getattr(self, kind) is None:
                raise MediaError(f"no_{kind}", f"This file has no {kind} stream.", stage="probe")
        return self


def parse_probe(payload: dict) -> MediaProbe:
    try:
        streams = []
        for raw in payload["streams"]:
            kind = raw["codec_type"]
            rotation = next((float(s["rotation"]) for s in raw.get("side_data_list", []) if "rotation" in s), None)
            if rotation is None and "rotate" in raw.get("tags", {}):
                rotation = float(raw["tags"]["rotate"])
            if rotation is not None and not math.isfinite(rotation):
                raise ValueError("Nonfinite rotation")
            width, height = raw.get("width"), raw.get("height")
            if kind == "video" and (not width or not height or int(width) <= 0 or int(height) <= 0):
                raise ValueError("Invalid video dimensions")
            duration = _time(raw.get("duration"))
            if duration is not None and duration <= 0:
                raise ValueError("Invalid stream duration")
            sample_rate = int(raw["sample_rate"]) if raw.get("sample_rate") else None
            channels = int(raw["channels"]) if raw.get("channels") else None
            if kind == "audio" and (not sample_rate or sample_rate <= 0 or not channels or channels <= 0):
                raise ValueError("Invalid audio metadata")
            streams.append(MediaStream(index=int(raw["index"]), kind=kind, codec=raw.get("codec_name"), duration_us=duration,
                start_us=_time(raw.get("start_time")), width=int(width) if width else None, height=int(height) if height else None,
                rotation=rotation, sample_aspect_ratio=_ratio(raw.get("sample_aspect_ratio")), frame_rate=_ratio(raw.get("avg_frame_rate")),
                nominal_frame_rate=_ratio(raw.get("r_frame_rate")), time_base=_ratio(raw.get("time_base")), sample_rate=sample_rate, channels=channels,
                attached_picture=bool(raw.get("disposition", {}).get("attached_pic")),
                display_matrix=next((s.get("displaymatrix") for s in raw.get("side_data_list", []) if "displaymatrix" in s), None),
                pixel_format=raw.get("pix_fmt")))
        duration = _time(payload.get("format", {}).get("duration"))
        origin = _time(payload.get("format", {}).get("start_time"))
        format_name = payload.get("format", {}).get("format_name", "")
        # Matroska's Duration is its end timestamp even when the first media PTS
        # is positive. Other demuxers (e.g. MOV) report elapsed duration already.
        if duration is not None and origin is not None and origin > 0 and "matroska" in format_name.split(","):
            duration -= origin
        if duration is None:
            duration = max((s.duration_us for s in streams if s.duration_us is not None), default=None)
        if not streams or duration is None or duration <= 0:
            raise ValueError("Duration or streams unavailable")
        return MediaProbe(duration, format_name, tuple(streams), origin)
    except (KeyError, TypeError, ValueError, ZeroDivisionError, InvalidOperation, OverflowError) as error:
        raise MediaError("invalid_media_metadata", "Media metadata is missing or invalid.", stage="probe") from error


def probe_media(path: str | Path, *, required: tuple[str, ...] = (), allowed_formats: tuple[str, ...] = (), timeout: float = 30) -> MediaProbe:
    path = Path(path).resolve()
    if not path.is_file():
        raise MediaError("media_missing", "The media file is missing.", stage="probe")
    executable = binary("ffprobe")
    try:
        restrictions = ["-protocol_whitelist", "file,pipe", "-format_whitelist", ",".join(allowed_formats)] if allowed_formats else []
        result = run_process([executable, "-v", "error", *restrictions, "-show_format", "-show_streams", "-of", "json", str(path)], timeout=timeout)
        metadata = parse_probe(json.loads(result.stdout))
        # Some video-only Matroska files expose no container/stream start even
        # though decoded frames have a positive origin. Their Duration remains
        # an end timestamp. Measure a bounded first frame instead of assuming 0.
        if ("matroska" in metadata.format_name.split(",") and metadata.video and not metadata.audio
                and metadata.start_us is None and metadata.video.start_us is None):
            first = run_process([executable, "-v", "error", *restrictions, "-select_streams", str(metadata.video.index),
                                 "-read_intervals", "%+#64", "-show_entries", "frame=best_effort_timestamp_time",
                                 "-of", "json", str(path)], timeout=timeout)
            frames = json.loads(first.stdout).get("frames", [])
            origin = next((_time(f.get("best_effort_timestamp_time")) for f in frames
                           if f.get("best_effort_timestamp_time") not in (None, "N/A")), None)
            if origin is not None:
                from dataclasses import replace
                duration = metadata.duration_us - max(0, origin)
                if duration <= 0:
                    raise ValueError("Invalid measured Matroska duration")
                metadata = replace(metadata, start_us=origin, duration_us=duration,
                                   streams=tuple(replace(s, start_us=origin, duration_us=duration if s.duration_us == metadata.duration_us else s.duration_us)
                                                 if s.index == metadata.video.index else s
                                                 for s in metadata.streams))
    except MediaError as error:
        if error.code == "process_failed":
            raise MediaError("invalid_media", "The file could not be read as media.", stage="probe") from error
        raise
    except (ValueError, TypeError) as error:
        raise MediaError("invalid_media_metadata", "The media probe returned invalid metadata.", stage="probe") from error
    return metadata.require(*required)


def validate_media(path: str | Path, *, required: tuple[str, ...] = ("video",), timeout: float = 300,
                   allowed_formats: tuple[str, ...] = (), metadata: MediaProbe | None = None, progress=None,
                   pictures: list | None = None) -> MediaProbe:
    """Decode the whole file. Pass a list as `pictures` to receive the number of decoded pictures of the first video track."""
    metadata = (metadata or probe_media(path, required=required, allowed_formats=allowed_formats)).require(*required)
    restrictions = ["-protocol_whitelist", "file,pipe", "-format_whitelist", ",".join(allowed_formats)] if allowed_formats else []
    count = None

    def observe(line):
        nonlocal count
        key, _, value = line.strip().partition("=")
        if key == "frame" and value.strip().isdecimal():
            count = int(value)
        if progress:
            progress(line)

    watched = observe if pictures is not None else progress
    try:
        decode_threads = min(8, os.cpu_count() or 1)
        run_process([binary("ffmpeg"), "-v", "error", "-xerror", "-err_detect", "explode", "-nostdin", "-threads", str(decode_threads), *restrictions, "-i", str(Path(path).resolve()),
                     "-map", "0:v?", "-map", "0:a?", "-threads", "2", *(["-nostats", "-progress", "pipe:1"] if watched else []),
                     *(["-fps_mode", "passthrough"] if pictures is not None else []),
                     "-f", "null", "-"], timeout=timeout, **({"progress": watched} if watched else {}))
    except MediaError as error:
        if error.code == "process_failed":
            raise MediaError("media_decode_failed", "The media file could not be fully decoded.", stage="validation") from error
        raise
    if pictures is not None:
        pictures.append(count)
    return metadata


LIGHT_CHECK_FROM_US = 120_000_000  # Shorter files are decoded completely: it takes seconds.
SAMPLE_US = 3_000_000
SAMPLES = 5


class _Doubt(Exception):
    """The light check cannot vouch for this file, so the full check decides."""


class _PacketWalk:
    """Reads FFmpeg's framecrc lines: where each track ends, and how many pictures each sample should have."""
    def __init__(self, metadata, progress):
        self.duration_us, self.progress = metadata.duration_us, progress
        last = max(0, metadata.duration_us - SAMPLE_US)
        self.samples = [last * index // (SAMPLES - 1) for index in range(SAMPLES)]
        self.expected = [0] * SAMPLES
        self.bases, self.kinds, self.ends, self.reported = {}, {}, {}, 0

    def line(self, text):
        if text.startswith("#"):
            key, _, value = text[1:].partition(":")
            name, _, index = key.partition(" ")
            if name == "tb":
                self.bases[int(index)] = Fraction(value.strip()) * 1_000_000
            elif name == "media_type":
                self.kinds[int(index)] = value.strip()
            return
        fields = text.split(",", 4)
        if len(fields) != 5:
            return
        index, dts, pts, duration = map(int, fields[:4])
        base = self.bases[index]
        # AVI gives some pictures no display time.
        at = int((pts if pts > -(1 << 62) else dts) * base)
        end = at + int(duration * base)
        if end > self.ends.get(index, 0):
            self.ends[index] = end
            if self.progress and end - self.reported >= 1_000_000:
                self.reported = end
                self.progress(f"out_time_us={end}")
        if index == 0:
            for sample, start in enumerate(self.samples):
                if start <= at < start + SAMPLE_US:
                    self.expected[sample] += 1


def check_media(path: str | Path, *, required: tuple[str, ...] = (), timeout: float = 300,
                allowed_formats: tuple[str, ...] = (), metadata: MediaProbe, progress=None) -> bool:
    """Read every packet, decode all sound and a few seconds of picture. False when it is not sure.

    Any message from FFmpeg, a track that ends early or late, and missing pictures all count as not sure.
    """
    metadata.require(*required)
    deadline = time.monotonic() + timeout
    source = str(Path(path).resolve())
    restrictions = ["-protocol_whitelist", "file,pipe", "-format_whitelist", ",".join(allowed_formats)] if allowed_formats else []
    command = [binary("ffmpeg"), "-v", "error", "-nostdin", *restrictions]

    def remaining():
        # A used-up budget must end as the timeout it is, not as a doubt.
        return max(.001, deadline - time.monotonic())

    walk = _PacketWalk(metadata, progress)
    tracks = [metadata.video, *(stream for stream in metadata.streams if stream.kind == "audio")]
    try:
        read = run_process([*command, "-xerror", "-err_detect", "explode", "-i", source,
                            *(part for stream in tracks for part in ("-map", f"0:{stream.index}")),
                            "-c:v", "copy", "-f", "framecrc", "-"], timeout=remaining(), progress=walk.line, capture_limit=8192)
        if read.stderr.strip() or walk.kinds.get(0) != "video":
            raise _Doubt
        slack = max(2_000_000, metadata.duration_us // 100)
        for index, stream in enumerate(tracks):
            if abs(walk.ends.get(index, 0) - (stream.duration_us or metadata.duration_us)) > slack:
                raise _Doubt
        for start, expected in zip(walk.samples, walk.expected):
            # Not strict: a jump into the middle can start with pictures that refer to earlier ones.
            found = run_process([*command, "-threads", str(min(8, os.cpu_count() or 1)), "-ss", f"{start / 1_000_000:.6f}",
                                 "-t", str(SAMPLE_US // 1_000_000), "-i", source, "-map", f"0:{metadata.video.index}",
                                 "-fps_mode", "passthrough", "-f", "framecrc", "-"], timeout=min(60, remaining()))
            pictures = sum(line.startswith("0,") for line in found.stdout.splitlines())
            if not pictures or 2 * pictures < expected:
                raise _Doubt
    except _Doubt:
        return False
    except MediaError as error:
        if error.code == "process_failed" or (error.code == "process_timeout" and time.monotonic() < deadline):
            return False
        raise
    return True


def validate_image(path: str | Path) -> tuple[int, int]:
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            if image.width <= 0 or image.height <= 0:
                raise ValueError("Invalid image size")
            return image.size
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise MediaError("invalid_image", "The downloaded image could not be decoded.", stage="validation") from error
