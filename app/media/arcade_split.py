"""Resolve the gameplay captured by each clip and place it on the output clock."""
from functools import lru_cache
import hashlib
from pathlib import Path

from app.media.errors import MediaError

FOOTAGE = Path(__file__).with_name("arcade")
LOOP = FOOTAGE / "gta-mega-ramp.mp4"
STOCK_ID = "youtube-ZUtPoZeoQ1Y-v1:551fd4ab965f9779b8a239d9125508063ab4a37c8d9703246af445ebd1ef2066"
STOCK_FRAMES = 13_670  # 30 fps, starting 0.75 s into the original capture
LEGACY_ID = "tidal-run-v1:957b5f736bd1a4b401a8d6833b42fa79410b2feb73b0d5711ea2d11f6ccf1162"
STOCK_CREDIT = ("GTA 5 Epic Mega Ramp Gameplay by Dope Gameplays. https://www.youtube.com/watch?v=ZUtPoZeoQ1Y"
                " | Creative Commons Attribution on YouTube. Center-cropped, 30 fps, video only.")


@lru_cache(maxsize=4)
def _checksum(path, file_signature):
    # Recheck a replaced or edited file without reading the full stock reel for every clip.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_loop(identity):
    if identity == STOCK_ID:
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


def loop_identity():
    resolve_loop(STOCK_ID)
    return STOCK_ID


def gameplay_start_seconds(identity, source_start_us, duration_us):
    if identity != STOCK_ID:
        return 0
    # Pick a repeatable section that fits. Cuts longer than the reel loop from its start.
    latest_start = max(0, (STOCK_FRAMES * 1_000_000 // 30 - duration_us) // 1_000_000)
    return (source_start_us // 1_000_000) % (latest_start + 1)


def source_panel_height(height):
    return 2 * round(height * 3 / 10)


def picture_spec(spec, arcade_loop):
    return spec.model_copy(update={"height": source_panel_height(spec.height)}) if arcade_loop else spec
