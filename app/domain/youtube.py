"""Resolve the identity of a single YouTube video without accessing it."""
import re
from urllib.parse import parse_qs, urlsplit


VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")


def youtube_video_id(value):
    value = value.strip()
    if len(value) > 2048 or any(ord(char) < 32 for char in value) or "\\" in value:
        raise ValueError()
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password or parsed.port is not None:
        raise ValueError()
    host = parsed.hostname
    query = parse_qs(parsed.query, keep_blank_values=True)
    if host == "youtu.be":
        identifier = parsed.path.removeprefix("/")
    elif host in {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}:
        parts = parsed.path.split("/")
        if parsed.path == "/watch" and len(query.get("v", [])) == 1:
            identifier = query["v"][0]
        elif len(parts) == 3 and parts[1] in {"shorts", "embed", "live"}:
            identifier = parts[2]
        else:
            raise ValueError()
    else:
        raise ValueError()
    if not VIDEO_ID.fullmatch(identifier):
        raise ValueError()
    return identifier
