"""Resolve the site and the identity of a single linked video without accessing it."""
from dataclasses import dataclass
import re
from urllib.parse import parse_qs, urlsplit


VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
TWITCH_PATH = re.compile(r"/videos/([1-9][0-9]{0,19})/?")
KICK_PATH = re.compile(r"/([A-Za-z0-9_-]{1,100})/videos/([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})/?", re.IGNORECASE)
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}
TWITCH_HOSTS = {"twitch.tv", "www.twitch.tv", "m.twitch.tv"}
KICK_HOSTS = {"kick.com", "www.kick.com"}
SITE_NAMES = {"youtube": "YouTube", "twitch": "Twitch", "kick": "Kick"}
# Who can have provided the saved video of a link: the site itself, or Wikimedia's copy of a YouTube video.
SOURCE_PROVIDERS = (*SITE_NAMES, "wikimedia_commons")
PART = re.compile(r"t=(\d{1,8})-(\d{1,8})")


@dataclass(frozen=True)
class LinkedVideo:
    site: str
    id: str
    channel: str = ""  # Only Kick has it in the address.

    @property
    def name(self):
        return SITE_NAMES[self.site]

    @property
    def url(self):
        """The one address that Clipr saves and compares."""
        if self.site == "kick":
            return f"https://kick.com/{self.channel}/videos/{self.id}"
        return f"https://www.twitch.tv/videos/{self.id}" if self.site == "twitch" else f"https://www.youtube.com/watch?v={self.id}"

    @property
    def key(self):
        """What tells this video from every other one: the plain ID for YouTube, `twitch:ID` or `kick:ID` otherwise."""
        return self.id if self.site == "youtube" else f"{self.site}:{self.id}"

    @property
    def reported_id(self):
        """The ID as yt-dlp gives it back."""
        return "v" + self.id if self.site == "twitch" else self.id


def linked_part(value):
    """The chosen start and end, in seconds, that a link such as `...watch?v=ID#t=7200-14400` carries."""
    try:
        found = PART.fullmatch(urlsplit(value.strip()).fragment)
    except (AttributeError, ValueError):
        return None
    return (int(found[1]), int(found[2])) if found else None


def part_link(url, part):
    return f"{url}#t={part[0]}-{part[1]}" if part else url


def whole_youtube(link):
    """The only kind of link that publishing entries knew before 2027. Those entries carry just the ID."""
    return linked_video(link).site == "youtube" and not linked_part(link)


def _address(value):
    value = value.strip()
    if len(value) > 2048 or any(ord(char) < 32 for char in value) or "\\" in value:
        raise ValueError()
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password or parsed.port is not None:
        raise ValueError()
    return parsed


def linked_video(value):
    """The video of a YouTube link, or of a link to a recorded Twitch or Kick stream. Anything else is a ValueError."""
    parsed = _address(value)
    if parsed.hostname in KICK_HOSTS:
        found = KICK_PATH.fullmatch(parsed.path)
        if not found:
            raise ValueError()
        return LinkedVideo("kick", found[2].lower(), found[1].lower())
    if parsed.hostname not in TWITCH_HOSTS:
        return LinkedVideo("youtube", youtube_video_id(value))
    found = TWITCH_PATH.fullmatch(parsed.path)
    if not found:
        raise ValueError()
    return LinkedVideo("twitch", found[1])


def streaming_site(value):
    """"twitch" or "kick" when a link leads there at all, also to a channel, a live stream or a clip."""
    try:
        host = _address(value).hostname or ""
    except (AttributeError, TypeError, ValueError):
        return None
    return next((site for site, name in (("twitch", "twitch.tv"), ("kick", "kick.com")) if host == name or host.endswith("." + name)), None)


def youtube_video_id(value):
    parsed = _address(value)
    host = parsed.hostname
    query = parse_qs(parsed.query, keep_blank_values=True)
    if host == "youtu.be":
        identifier = parsed.path.removeprefix("/")
    elif host in YOUTUBE_HOSTS:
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
