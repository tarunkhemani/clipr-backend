"""Conservative checks on the exact staged MP4. Never remux an approved file."""
from collections import deque
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from app.media.errors import MediaError
from app.media.probe import binary, parse_probe, validate_media
from app.media.process import run_process

MAX_BYTES = 300_000_000
FORMATS = ("mov", "mp4")


def _boxes(data):
    pos = 0
    while pos < len(data):
        size = int.from_bytes(data[pos:pos + 4], "big")
        kind = data[pos + 4:pos + 8]
        if size < 8 or pos + size > len(data):
            raise ValueError("Unsupported MP4 box")
        yield kind, data[pos + 8:pos + size]
        pos += size


def fast_start(payload):
    """Accept ordinary, non-fragmented MP4s with no track edit lists."""
    found = False
    for kind, body in _boxes(memoryview(payload)):
        if kind == b"mdat":
            return found
        if kind == b"moov":
            found = True
            for name, track in _boxes(body):
                if name == b"trak" and any(box == b"edts" for box, _ in _boxes(track)):
                    return False
    return False


def eligible_reel(probe, video, audio):
    v, a = probe.video, probe.audio
    if (not v or not a or len(probe.streams) != 2 or "mp4" not in probe.format_name.split(",")
            or not 3_000_000 <= probe.duration_us <= 900_000_000
            or not 3_000_000 <= (v.duration_us or 0) <= 900_000_000):
        return False
    aspect = Fraction(v.width, v.height) * (v.sample_aspect_ratio or 1)
    return (v.codec in {"h264", "hevc"} and v.pixel_format in {"yuv420p", "yuv420p10le"}
            and video.get("field_order") == "progressive" and (v.rotation or 0) % 360 == 0
            and v.width <= 1920 and Fraction(1, 100) <= aspect <= 10
            and 23 <= (v.frame_rate or 0) <= 60 and 23 <= (v.nominal_frame_rate or 0) <= 60
            and 0 < int(video["bit_rate"]) <= 25_000_000 and a.codec == "aac"
            and 0 < (a.sample_rate or 0) <= 48_000 and a.channels in (1, 2)
            and 0 < int(audio["bit_rate"]) <= 128_000)


def _idr(packet, codec, length):
    # An open GOP can have a key picture that still needs earlier references.
    while len(packet) > length:
        size = int.from_bytes(packet[:length], "big")
        if not 0 < size <= len(packet) - length:
            return False
        header = packet[length]
        if codec == "h264":
            if 1 <= header & 31 <= 5:
                return header & 31 == 5
        else:
            kind = (header >> 1) & 63
            if kind <= 31:
                return kind in (19, 20)
        packet = packet[length + size:]
    return False


def _packets(path, payload, video):
    """Check random access points and a conservative rolling one-second video peak."""
    length = int(video.get("nal_length_size", 4))
    if length not in (1, 2, 4):
        return False
    result = run_process([binary("ffprobe"), "-v", "error", "-protocol_whitelist", "file,pipe",
        "-format_whitelist", ",".join(FORMATS), "-select_streams", "v:0", "-show_entries",
        "packet=dts_time,size,pos,flags", "-of", "csv=p=0", str(path)], capture_limit=4_000_000)
    window, total = deque(), 0
    for line in result.stdout.splitlines():
        stamp, size, offset, flags = line.split(",")
        stamp, size, offset = Fraction(stamp), int(size), int(offset)
        if offset < 0 or size <= 0 or offset + size > len(payload) or (window and stamp <= window[-1][0]):
            return False
        if not window and "K" not in flags:
            return False
        if "K" in flags and not _idr(memoryview(payload)[offset:offset + size], video["codec_name"], length):
            return False
        while window and stamp - window[0][0] >= 1:
            total -= window.popleft()[1]
        window.append((stamp, size))
        total += size
        if total * 8 > 25_000_000:
            return False
    return bool(window)


def valid_reel(assets, store, object_id, operation):
    if not 0 < operation.size_bytes <= MAX_BYTES:
        return False
    payload = store.read(object_id)
    if len(payload) != operation.size_bytes or sha256(payload).hexdigest() != operation.sha256:
        return False
    try:
        if not fast_start(payload):
            return False
        with assets.attempt() as attempt:
            path = Path(attempt.path(".mp4"))
            path.write_bytes(payload)
            probe = suitable(path, payload)
            if probe is None:
                return False
            validate_media(path, metadata=probe, required=("video", "audio"), allowed_formats=FORMATS)
            return True
    except (MediaError, ValueError, TypeError, KeyError, ZeroDivisionError):
        return False


def suitable(path, payload):
    """Whether Instagram takes this file, without decoding it."""
    result = run_process([binary("ffprobe"), "-v", "error", "-protocol_whitelist", "file,pipe",
        "-format_whitelist", ",".join(FORMATS), "-show_format", "-show_streams", "-of", "json", str(path)])
    raw = json.loads(result.stdout)
    probe = parse_probe(raw)
    streams = {stream["codec_type"]: stream for stream in raw["streams"]}
    if not eligible_reel(probe, streams["video"], streams["audio"]) or not _packets(path, payload, streams["video"]):
        return None
    return probe
