"""Content identities of the actual renderer binary and caption font."""
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

from app.core.settings import BACKEND_ROOT, get_settings, media_binary
from app.storage.asset_service import sha256_file

FALLBACK_FONT = BACKEND_ROOT / "fonts" / "NotoSansDevanagari.ttf"
# Part of the big-yellow look. Changing the file needs a new CAPTION_LOOK_VERSION.
BIG_FONT = BACKEND_ROOT / "fonts" / "Anton-Regular.ttf"
CAPTION_LOOK_VERSION = "big-yellow-v1"
caption_fallback_enabled = ContextVar("caption_fallback_enabled", default=True)
REEL_EXPORT = "reels-mp4-v1"
reel_export_enabled = ContextVar("reel_export_enabled", default=False)
# A line in the file's own data. It gives a clip that is posted again its own identity.
reel_mark = ContextVar("reel_mark", default=None)


@lru_cache(maxsize=8)
def _binary_hash(path, size, modified_ns, changed_ns):
    return sha256_file(path)


def render_fingerprints(settings=None):
    settings = settings or get_settings()
    binary = Path(media_binary("ffmpeg", settings))
    stat = binary.stat()
    return {"font": sha256_file(settings.font_path),
            **({"caption_fallback": sha256_file(FALLBACK_FONT)} if caption_fallback_enabled.get() else {}),
            "ffmpeg": _binary_hash(str(binary), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)}
