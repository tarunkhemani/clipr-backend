"""Compare a Meta transcode with the exact approved MP4 after a lost receipt."""
from hashlib import sha256
from http.client import HTTPSConnection
from pathlib import Path
import re
from time import monotonic
from urllib.parse import urlsplit

import numpy as np

from app.media.probe import binary
from app.media.process import run_process
from app.publisher.reel_media import MAX_BYTES


def _download(url, target):
    # No redirects, Graph credentials, external media protocols or signed URLs in logs.
    parts = urlsplit(url)
    if (parts.scheme != "https" or not re.fullmatch(r"[a-z0-9.-]+\.(cdninstagram\.com|fbcdn\.net)", parts.netloc)
            or not parts.path.startswith("/") or parts.fragment):
        return False
    connection = HTTPSConnection(parts.hostname, timeout=15)
    try:
        deadline = monotonic() + 90
        connection.request("GET", parts.path + ("?" + parts.query if parts.query else ""))
        with connection.getresponse() as response:
            if response.status != 200 or not 0 < (response.length or 0) <= MAX_BYTES:
                return False
            size = response.length
            with target.open("xb") as output:
                while chunk := response.read(256 * 1024):
                    if monotonic() > deadline or output.tell() + len(chunk) > size:
                        return False
                    output.write(chunk)
                return output.tell() == size
    finally:
        connection.close()


def _samples(attempt, path):
    video, audio = attempt.path(".gray"), attempt.path(".pcm")
    run_process([binary("ffmpeg"), "-nostdin", "-v", "error", "-xerror", "-threads", "2",
                 "-protocol_whitelist", "file", "-format_whitelist", "mov,mp4", "-i", str(path),
                 "-map", "0:v:0", "-t", "902", "-vf", "fps=2,scale=24:40:flags=area,format=gray",
                 "-threads", "1", "-f", "rawvideo", video,
                 "-map", "0:a:0", "-t", "902", "-ac", "1", "-ar", "2000", "-f", "s16le", audio])
    frames = np.fromfile(video, dtype=np.uint8).reshape(-1, 24 * 40).astype(np.float32)
    sound = np.fromfile(audio, dtype="<i2").astype(np.float32)
    return frames, sound


def _same(source, candidate):
    frames, audio = source
    other, track = candidate
    count = min(len(frames), len(other))
    if (not 5 <= count <= 1801 or abs(len(frames) - len(other)) > 1
            or min(len(audio), len(track)) < 5000 or abs(len(audio) - len(track)) > 600):
        return False
    # Allow encoder noise and an occasional frame on opposite sides of a cut.
    errors = np.abs(frames[:count] - other[:count]).mean(axis=1)
    if errors.mean() > 9 or np.quantile(errors, 0.9) > 16:
        return False
    # Find a single AAC delay (up to 250 ms) across the entire soundtrack.
    audio, track = audio - audio.mean(), track - track.mean()
    norm = float(np.linalg.norm(audio)) * float(np.linalg.norm(track))
    if not norm:
        return False
    size = 1 << (len(audio) + len(track) - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(audio, size) * np.fft.rfft(track, size).conj(), size)
    return bool(max(corr[:501].max(), corr[-500:].max()) / norm >= 0.85)


def matches_reel(assets, payload, operation, url):
    if len(payload) != operation.size_bytes or sha256(payload).hexdigest() != operation.sha256:
        return False
    with assets.attempt() as attempt:
        source, remote = Path(attempt.path(".mp4")), Path(attempt.path(".mp4"))
        if not _download(url, remote):
            return False
        source.write_bytes(payload)
        return _same(_samples(attempt, source), _samples(attempt, remote))
