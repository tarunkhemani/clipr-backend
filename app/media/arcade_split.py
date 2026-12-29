"""Resolve the gameplay captured by each clip and place it on the output clock."""
from functools import lru_cache
from fractions import Fraction
import hashlib
from pathlib import Path

from app.media.errors import MediaError

FOOTAGE = Path(__file__).with_name("arcade")
LOOP = FOOTAGE / "gta-mega-ramp.mp4"  # Only for existing saved renders.
GTA_ID = "youtube-74voi0vlxHE-v1:dd09b18b40c2627bdc51bf25f1e26b38f8f14836bb31c273d282c4ad1f1c9c8e"
SUBWAY_ID = "youtube-i0M4ARe9v0Y-v1:9b5559a827e0ab08a5d8cf64ade78f8c438d00d8fb95d47ecba7e8027d1d166f"
GAMES = {"gta": GTA_ID, "subway": SUBWAY_ID}
STOCK_ID = "youtube-ZUtPoZeoQ1Y-v1:551fd4ab965f9779b8a239d9125508063ab4a37c8d9703246af445ebd1ef2066"
REEL_FPS = 30
STOCK_FRAMES = 13_670  # Starting 0.75 s into the original capture.
LEGACY_ID = "tidal-run-v1:957b5f736bd1a4b401a8d6833b42fa79410b2feb73b0d5711ea2d11f6ccf1162"
STOCK_CREDIT = ("GTA 5 Epic Mega Ramp Gameplay by Dope Gameplays. https://www.youtube.com/watch?v=ZUtPoZeoQ1Y"
                " | Creative Commons Attribution on YouTube. Center-cropped, 30 fps, video only.")


@lru_cache(maxsize=4)
def _checksum(path, file_signature):
    # Recheck a replaced or edited file without reading the full stock reel for every clip.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def default_gameplay_rate(identity):
    return "3/2" if identity == SUBWAY_ID else "1/1"


def gameplay_choice(identity):
    return next((game for game, reel in GAMES.items() if reel == identity), None)


def resolve_loop(identity):
    if identity == GTA_ID:
        path = FOOTAGE / "gta.mp4"
    elif identity == SUBWAY_ID:
        path = FOOTAGE / "subway.mp4"
    elif identity == STOCK_ID:
        path = LOOP
    elif identity.startswith("tidal-run-v1:"):
        path = FOOTAGE / "tidal-run.mp4"
    else:
        raise MediaError("arcade_loop_changed", "This clip's saved gameplay is unavailable.", stage="clip_render")
    try:
        info = path.stat()
        checksum = _checksum(path, (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    except OSError as error:
        raise MediaError("arcade_loop_missing", "The bundled gameplay video is unavailable.", stage="clip_render") from error
    if identity.rsplit(":", 1)[-1] != checksum:
        raise MediaError("arcade_loop_changed", "The gameplay video differs from this clip's saved layout.", stage="clip_render")
    return path


def loop_identity(game=None):
    identity = GAMES[game or "gta"]
    resolve_loop(identity)
    return identity


REEL_FRAMES = {STOCK_ID: STOCK_FRAMES, GTA_ID: 4050, SUBWAY_ID: 9330}


def gameplay_start_seconds(identity, source_start_us, duration_us):
    frames = REEL_FRAMES.get(identity)
    if not frames:
        return 0
    # Pick a repeatable section that fits. Cuts longer than the reel loop from its start.
    latest_start = max(0, (frames * 1_000_000 // REEL_FPS - duration_us) // 1_000_000)
    return (source_start_us // 1_000_000) % (latest_start + 1)


def accelerated_gameplay(path, input_index, start, spec, gameplay_rate, *, frame_count=None, reel_frames=STOCK_FRAMES):
    """Build a continuous frame clock across the end of the captured reel."""
    speed = Fraction(gameplay_rate)
    output_fps = spec.frame_rate.fraction()
    args = ["-ss", str(start), "-i", path] if start else ["-stream_loop", "-1", "-i", path]
    inputs, filters = [path], []
    label = f"[{input_index}:v:0]"
    frame_count = spec.frame_count if frame_count is None else frame_count
    last_frame = start * REEL_FPS + (frame_count - 1) * REEL_FPS * speed // output_fps
    if start and last_frame >= reel_frames:
        # Looping a seeked input would restart at the seek position. Use a
        # second input at the beginning after reading the tail once.
        args += ["-stream_loop", "-1", "-i", path]
        inputs.append(path)
        filters += [f"{label}setpts=PTS-STARTPTS[game_tail]",
                    f"[{input_index + 1}:v:0]setpts=PTS-STARTPTS[game_head]",
                    "[game_tail][game_head]concat=n=2:v=1:a=0[game_reel]"]
        label = "[game_reel]"
    # Frame n represents n / (reel fps * speed) seconds of output. Round
    # source frame boundaries up so each output frame samples the active image.
    clock = (f"settb=expr=1/{REEL_FPS * speed.numerator},setpts=N*{speed.denominator},"
             f"fps={output_fps.numerator}/{output_fps.denominator}:start_time=0:round=up:eof_action=pass")
    return args, inputs, filters, label, clock


def source_panel_height(height):
    return 2 * round(height * 3 / 10)


def picture_spec(spec, arcade_loop):
    return spec.model_copy(update={"height": source_panel_height(spec.height)}) if arcade_loop else spec
