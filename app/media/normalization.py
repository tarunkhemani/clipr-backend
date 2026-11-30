"""Measured frame timing and deterministic geometry for bounded analysis proxies."""
from fractions import Fraction
import math
from pathlib import Path

from app.domain.base import Rational
from app.domain.proxy import MAX_FRAMES, ProxyGeometry
from app.media.errors import MediaError
from app.media.probe import binary
from app.media.process import run_process

NORMALIZER_VERSION = "analysis-proxy-v1"
MAX_FRAME_DATA_BYTES = 64 * 1024 * 1024


def fail(code, message):
    return MediaError(code, message, stage="normalization")


def rational(value):
    return Rational(numerator=value.numerator, denominator=value.denominator)


def read_frame_timing(path, stream_index, attempt, limits, started):
    output = Path(attempt.path(".txt"))
    def monitor():
        limits.check_disk(attempt.directory)
        if output.exists() and output.stat().st_size > MAX_FRAME_DATA_BYTES:
            raise fail("frame_map_too_large", "Source frame metadata exceeds the supported analysis limit.")
    run_process([binary("ffprobe"), "-v", "error", "-threads", "2", "-select_streams", str(stream_index),
                 "-show_entries", "frame=pts,duration:frame_side_data=", "-of", "compact=p=0:nk=0",
                 "-o", str(output), str(path)], timeout=limits.remaining(started), monitor=monitor)
    monitor()
    pts, durations = [], []
    with output.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                fields = dict(piece.split("=", 1) for piece in line.strip().split("|") if "=" in piece)
                point = int(fields["pts"])
                duration = int(fields["duration"]) if fields.get("duration", "N/A") != "N/A" else None
                duration = duration if duration and duration > 0 else None
                if abs(point) > 9_007_199_254_740_991 or (pts and point <= pts[-1]):
                    raise ValueError()
            except (ValueError, KeyError) as error:
                raise fail("invalid_frame_timing", "Source frames have missing or non-increasing presentation timestamps.") from error
            pts.append(point)
            durations.append(duration)
            if len(pts) > MAX_FRAMES:
                raise fail("frame_map_too_large", f"Sources with more than {MAX_FRAMES} frames are unsupported for analysis proxies.")
    if not pts:
        raise fail("no_video_frames", "The source contains no decodable video frames.")
    return pts, durations


def geometry_for(video, spec):
    rotation = (video.rotation or 0) % 360
    if min(abs(rotation - value) for value in (0, 90, 180, 270, 360)) > .001:
        raise fail("unsupported_rotation", "Analysis proxies currently support rotation in 90-degree steps.")
    rotation = int(round(rotation / 90) * 90) % 360
    if video.display_matrix:
        try:
            rows = [[int(value) for value in line.split(":", 1)[1].split()] for line in video.display_matrix.strip().splitlines()]
            if len(rows) != 3 or any(len(row) != 3 for row in rows):
                raise ValueError()
            a, b, c, d = rows[0][0], rows[0][1], rows[1][0], rows[1][1]
            expected = {0: (65536, 0, 0, 65536), 90: (0, -65536, 65536, 0),
                        180: (-65536, 0, 0, -65536), 270: (0, 65536, -65536, 0)}[rotation]
            ordinary_rotation = all(abs(actual - target) <= 1 for actual, target in zip((a, b, c, d), expected))
            if not ordinary_rotation or (rows[0][2], rows[1][2], *rows[2]) != (0, 0, 0, 0, 1073741824):
                raise fail("unsupported_display_transform", "Mirrored, scaled or sheared display matrices require source conversion before analysis.")
        except (ValueError, IndexError) as error:
            raise fail("unsupported_display_transform", "The source display matrix could not be interpreted.") from error
    sar = video.sample_aspect_ratio or Fraction(1)
    aspect = Fraction(video.width, video.height) * sar
    if rotation in (90, 270):
        aspect = 1 / aspect
    target = Fraction(spec.width, spec.height)
    # Round inward for contain and outward for cover; chroma dimensions stay even.
    def even_floor(value): return max(2, 2 * (value.numerator // (2 * value.denominator)))
    def even_ceil(value): return max(2, 2 * (-(-value.numerator // (2 * value.denominator))))
    if spec.fit == "contain":
        width, height = (spec.width, even_floor(Fraction(spec.width) / aspect)) if aspect >= target else (even_floor(spec.height * aspect), spec.height)
    else:
        width, height = (even_ceil(spec.height * aspect), spec.height) if aspect >= target else (spec.width, even_ceil(Fraction(spec.width) / aspect))
    if max(width, height) > 8192 or width * height > 33_554_432:
        raise fail("unsupported_proxy_geometry", "This cover layout exceeds the supported analysis image area. Choose contain.")
    # Use even offsets so YUV420 padding/cropping matches the recorded transform.
    x, y = 2 * ((spec.width - width) // 4), 2 * ((spec.height - height) // 4)
    return ProxyGeometry(source_width=video.width, source_height=video.height, source_sar=rational(sar),
                         rotation_degrees=rotation, scaled_width=width, scaled_height=height, offset_x=x, offset_y=y)


def proxy_arguments(source_path, source, spec, geometry, origin_us, duration_us, frame_count):
    base, rate = source.video.time_base, spec.frame_rate.fraction()
    # Preserve exact source ticks and the microsecond media origin before fps
    # resampling. A common base avoids errors at NTSC frame boundaries.
    denominator = math.lcm(base.denominator, rate.numerator, 1_000_000)
    if denominator > 2_147_483_647:
        raise fail("unsupported_time_base", "This source time base cannot be normalized without rounding frame selection.")
    offset = origin_us * (denominator // 1_000_000)
    filters = [f"settb=expr=1/{denominator}", f"setpts=PTS-({offset})"]
    filters += {0: [], 90: ["transpose=cclock"], 180: ["hflip", "vflip"], 270: ["transpose=clock"]}[geometry.rotation_degrees]
    filters += [f"scale={geometry.scaled_width}:{geometry.scaled_height}:flags=lanczos", "setsar=1"]
    if spec.fit == "contain":
        filters.append(f"pad={spec.width}:{spec.height}:{geometry.offset_x}:{geometry.offset_y}:color=black")
    else:
        filters.append(f"crop={spec.width}:{spec.height}:{-geometry.offset_x}:{-geometry.offset_y}:exact=1")
    seconds = f"{duration_us // 1_000_000}.{duration_us % 1_000_000:06d}"
    filters += [f"fps=fps={rate.numerator}/{rate.denominator}:start_time=0:round=up:eof_action=pass",
                f"tpad=stop_mode=clone:stop_duration={seconds}", f"trim=end_frame={frame_count}"]
    args = ["-copyts", "-noautorotate", f"-display_rotation:{source.video.index}", "0", "-threads", "2", "-i", str(source_path),
            "-map", f"0:{source.video.index}", "-vf", ",".join(filters), "-fps_mode:v", "passthrough",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "25", "-pix_fmt", "yuv420p", "-bf", "0",
            "-enc_time_base:v", f"1/{rate.numerator}", "-video_track_timescale", str(rate.numerator)]
    if source.audio:
        args += ["-map", f"0:{source.audio.index}", "-af",
                 f"asetpts=PTS-({origin_us})/1000000/TB,aresample=48000:async=1:first_pts=0,apad,atrim=duration={seconds}",
                 "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "96k"]
    else:
        args += ["-an"]
    return [*args, "-map_metadata", "-1", "-map_chapters", "-1", "-movflags", "+faststart", "-avoid_negative_ts", "disabled"]
