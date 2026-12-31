"""Groq's replies, kept for some days under a checksum of the sound that was sent.

When the same video is downloaded again its sound is the same, so the same question need not be asked twice.
The files stay in the data folder and are never served. Zero days switches this off.
"""
import gzip
import hashlib
import os
from pathlib import Path
import re
import time
import zlib
from uuid import uuid4

from app.domain.hashing import digest
from app.media.errors import MediaError

FOLDER = "speech-replies"
WEB_NOTES_FOLDER = "web-notes"  # What a search found about a video, kept in the same way.
MAX_TOTAL_BYTES = 256 * 1024 * 1024  # About a thousand hours of speech.
NAME = re.compile(r"[0-9a-f]{64}\.json\.gz")


def reply_key(sound_sha256, provider, *, language=None):
    return digest({"sound": sound_sha256, "provider": provider.provider, "model": provider.model, "adapter": provider.version,
                   "language": language, "hint": getattr(provider, "hint", None)})


SAMPLE_SECOND = 32_000  # Bytes of 16 kHz mono PCM.
SHORTEST_ENDING = 2


def ending_keys(samples, provider, *, language=None):
    """Further names for the last part of a recording, which can end a moment earlier or later in another file.

    The same sound by itself, inside its video and after a new download differs by some thousandths of a second at
    the end, or by silence. Two such parts share at least one of these names: they are made from the whole seconds.
    """
    seconds = len(samples.rstrip(b"\0")) // SAMPLE_SECOND
    return [reply_key("ending:" + hashlib.sha256(samples[:n * SAMPLE_SECOND]).hexdigest(), provider, language=language)
            for n in (seconds, seconds - 1) if n >= SHORTEST_ENDING]


class SpeechReplies:
    def __init__(self, store, days, folder=FOLDER):
        self.store, self.days, self.folder = store, days, folder

    def _path(self, key):
        return self.store.check(self.store.root / self.folder / f"{key}.json.gz")

    def find(self, key, max_bytes):
        if not self.days:
            return None
        try:
            path = self._path(key)
            if time.time() - path.stat().st_mtime > self.days * 86_400:
                return None
            with gzip.open(path, "rb") as stream:
                body = stream.read(max_bytes + 1)
            return body if 0 < len(body) <= max_bytes else None
        except (OSError, EOFError, zlib.error, MediaError):
            return None

    def save(self, key, body):
        """A reply that cannot be kept only means that Groq is asked again another time."""
        if not self.days:
            return
        temporary = None
        try:
            path = self._path(key)
            path.parent.mkdir(mode=0o700, exist_ok=True)
            temporary = path.parent / f"{uuid4().hex}.tmp"
            with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600), "wb") as stream:
                stream.write(gzip.compress(body, 6))
            os.replace(temporary, path)
        except (OSError, MediaError):
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass


def prune_replies(root, days, folder=FOLDER, *, now=None):
    """Remove replies older than `days`, and the oldest ones when they take too much room. Other files stay."""
    now, total = now or time.time(), 0
    try:
        entries = [(entry.stat(follow_symlinks=False), entry) for entry in os.scandir(Path(root) / folder)
                   if entry.is_file(follow_symlinks=False) and (NAME.fullmatch(entry.name) or re.fullmatch(r"[0-9a-f]{32}\.tmp", entry.name))]
        for info, entry in sorted(entries, key=lambda item: -item[0].st_mtime):
            old = now - info.st_mtime > (3600 if entry.name.endswith(".tmp") else days * 86_400)
            total += 0 if old else info.st_size
            if old or total > MAX_TOTAL_BYTES:
                os.unlink(entry.path)
    except OSError:
        pass  # Missing folder, or a file another process just removed. The next sweep tries again.
