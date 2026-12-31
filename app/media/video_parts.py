"""Take one part of a video whose playlist names its pieces, without fetching the rest."""
from dataclasses import dataclass
from urllib.parse import urljoin

from app.storage.repository import StoreError

ROUNDING_SECONDS = 1  # A page can round the length of its video up.
UPLOAD_SLACK_SECONDS = 10  # A part cut without encoding begins and ends at the nearest whole picture.


def clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes // 60}:{minutes % 60:02d}:{seconds:02d}"


def check_part(start, end, duration):
    """The chosen seconds inside a video of this length, or an error that says what is wrong."""
    if not 0 <= start < end:
        raise StoreError("import_part_invalid", "The end of the chosen part must come after its start.", 422, stage="import")
    if start >= duration or end > duration + ROUNDING_SECONDS:
        raise StoreError("import_part_outside_video",
            f"The chosen part, {clock(start)} to {clock(end)}, is outside this video. The video is {clock(duration)} long.",
            422, stage="import")
    return start, min(end, duration)


def check_part_upload(duration_us, part):
    """A file given for a part must be that part. The whole video would silently give clips from everywhere in it."""
    start, end = part
    if abs(duration_us / 1_000_000 - (end - start)) > UPLOAD_SLACK_SECONDS:
        raise StoreError("upload_not_the_part",
            f"This job uses {clock(start)} to {clock(end)} of the video. Upload a file with only that part, about {clock(end - start)} long. "
            f"This file is {clock(duration_us / 1_000_000)} long.", 422, stage="import")


def scaled_formats(formats, share):
    """The same formats with the sizes that this share of the video should have."""
    return [{**track, **{key: track[key] * share for key in ("filesize", "filesize_approx")
                         if isinstance(track.get(key), (int, float))}} for track in formats]


@dataclass(frozen=True)
class PlaylistPart:
    text: str
    start: float  # Where its first and last piece really begin and end in the video.
    end: float


def shorten(playlist, url, start, end, *, longest=0):
    """Keep the pieces of a media playlist that cover start to end, in seconds, and at most `longest` seconds of them."""
    lines, kept, waiting = ["#EXTM3U"], [], []
    key = first_map = None
    at = length = sequence = offset = 0
    first = last = None
    for line in map(str.strip, playlist.splitlines()):
        if line.startswith("#EXT-X-MEDIA-SEQUENCE:"):
            sequence = int(line.split(":", 1)[1])
        elif line.startswith(("#EXT-X-VERSION:", "#EXT-X-TARGETDURATION:", "#EXT-X-PLAYLIST-TYPE:")):
            lines.append(line)
        elif line.startswith("#EXTINF:"):
            length = float(line[8:].split(",", 1)[0])
            waiting.append(line)
        elif line.startswith("#EXT-X-BYTERANGE:"):
            # A range without a place follows the one before it, which may not be kept.
            size, _, place = line[17:].partition("@")
            begin = int(place) if place else offset
            offset = begin + int(size)
            waiting.append(f"#EXT-X-BYTERANGE:{size}@{begin}")
        elif line.startswith(("#EXT-X-KEY:", "#EXT-X-MAP:")):
            line = absolute(line, url)
            if first is not None:
                waiting.append(line)
            elif line.startswith("#EXT-X-KEY:"):
                key = line
            else:
                first_map = line
        elif line and not line.startswith("#"):
            until = at + length
            if at >= end or (first is not None and longest and until - first > longest):
                break
            if until > start:
                if first is None:
                    first = at
                    kept += [f"#EXT-X-MEDIA-SEQUENCE:{sequence}", *filter(None, (key, first_map))]
                kept += [*waiting, urljoin(url, line)]
                last = until
            waiting, at, length = [], until, 0
            sequence += 1
        elif first is not None and line.startswith("#EXT-X-DISCONTINUITY") and "SEQUENCE" not in line:
            waiting.append(line)
    if first is None:
        raise StoreError("import_part_unavailable", "The site does not offer the chosen part of this video.", 422, stage="import")
    return PlaylistPart("\n".join([*lines, *kept, "#EXT-X-ENDLIST", ""]), first, last)


def absolute(line, url):
    before, found, rest = line.partition('URI="')
    if not found:
        return line
    address, _, after = rest.partition('"')
    return f'{before}URI="{urljoin(url, address)}"{after}'
