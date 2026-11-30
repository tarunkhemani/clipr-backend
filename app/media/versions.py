"""Content identities of the actual renderer binary and caption font."""
from functools import lru_cache
from pathlib import Path

from app.core.settings import get_settings, media_binary
from app.storage.asset_service import sha256_file


@lru_cache(maxsize=8)
def _binary_hash(path, size, modified_ns, changed_ns):
    return sha256_file(path)


def render_fingerprints(settings=None):
    settings = settings or get_settings()
    binary = Path(media_binary("ffmpeg", settings))
    stat = binary.stat()
    return {"font": sha256_file(settings.font_path),
            "ffmpeg": _binary_hash(str(binary), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)}
