"""Resolve a YouTube link to a credit- and license-verified Wikimedia Commons video."""
from dataclasses import dataclass
from html.parser import HTMLParser
import math
import re
import time
from urllib.parse import unquote, urlsplit

import requests

from app.media.errors import MediaError
from app.providers.http import response_json, transport_timeout
from app.storage.resource_service import check_execution


API = "https://commons.wikimedia.org/w/api.php"
OEMBED = "https://www.youtube.com/oembed"
HEADERS = {"User-Agent": "Freeclip/1.0 (https://freeclip.studio)", "Accept": "application/json"}
VIDEO_TYPES = {".webm": "video/webm", ".ogv": "video/ogg", ".mp4": "video/mp4"}
EDIT_MARKER = re.compile(r"\b(?:excerpt|cropped|trimmed|muted|looped|remixed|shortened|audio removed|without audio)\b", re.I)


@dataclass(frozen=True)
class CommonsSource:
    page_id: int
    title: str
    media_url: str
    size_bytes: int
    duration_us: int
    sha1: str
    license: str


class _Credit(HTMLParser):
    """Read only the anchors and text in Commons' structured Credit or Artist field."""

    def __init__(self, html):
        super().__init__()
        self.anchors = []
        self.outside = []
        self._label = None
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._label = []
            self.anchors.append((dict(attrs).get("href", ""), self._label))

    def handle_endtag(self, tag):
        if tag == "a":
            self._label = None

    def handle_data(self, data):
        (self._label if self._label is not None else self.outside).append(data)


def _source_label(html, links):
    credit = _Credit(html)
    labels = []
    template_links = {"//commons.wikimedia.org/wiki/Commons:YouTube_files", "https://commons.wikimedia.org/wiki/Commons:YouTube_files"}
    for href, label in credit.anchors:
        if href in links:
            labels.append("".join(label).strip())
        elif href not in template_links and href.removeprefix("https://web.archive.org/web/*/") not in links:
            return None
    # The From YouTube template adds two navigation links around the actual credit.
    outside = " ".join("".join(credit.outside).split()).strip(": –- ")
    if len(labels) == 1 and outside in {"", "View/save archived versions on"}:
        return labels[0]
    return None


def _license(fields):
    def value(key):
        return fields.get(key, {}).get("value")

    if (fields.get("License", {}).get("source") != "commons-templates" or value("Restrictions") != ""
            or value("AttributionRequired") != "false"):
        return None
    categories = str(value("Categories") or "").split("|")
    if any(re.search(r"^(?:CC[ -]BY|GFDL)|copyright violations|license review needed|unreviewed licenses", item, re.I) for item in categories):
        return None
    if (value("License"), value("LicenseShortName"), value("UsageTerms"), value("Copyrighted")) == ("pd", "Public domain", "Public domain", "False"):
        return "Public domain"
    if (value("License"), value("LicenseShortName"), value("UsageTerms")) == ("cc0", "CC0", "Creative Commons Zero, Public Domain Dedication"):
        if re.fullmatch(r"https?://creativecommons\.org/publicdomain/zero/1\.0/(?:deed\.en)?", value("LicenseUrl") or ""):
            return "CC0"
    return None


def _original_source(page, file, links, video_id):
    revision = page["revisions"][0]
    if not file.get("timestamp") or revision["timestamp"] != file["timestamp"]:
        return False
    content = revision["slots"]["main"]["content"]
    sources = re.findall(r"^\|[ \t]*source[ \t]*=(.*?)(?=^[ \t]*\|[ \t]*\w[\w ]*=|^[ \t]*\}\}|\Z)", content, re.M | re.S | re.I)
    if len(sources) != 1:
        return False
    source = sources[0].strip()
    template = r"\{\{(?i:From YouTube)\|(?:1=)?" + re.escape(video_id) + r"(?:\|(?:2=)?[^{}|\n]+)?\}\}"
    return source in links or bool(re.fullmatch(template, source))


def _candidate(page, links, video_id, youtube, limits):
    title, page_id = page["title"], page["pageid"]
    files = page.get("videoinfo", [])
    if page.get("ns") != 6 or not title.startswith("File:") or len(files) != 1 or type(page_id) is not int or page_id <= 0:
        return None
    if set(EDIT_MARKER.findall(title.casefold())) - set(EDIT_MARKER.findall(youtube["title"].casefold())):
        return None
    file = files[0]
    suffix = "." + title.rsplit(".", 1)[-1].lower()
    if suffix not in VIDEO_TYPES or file.get("mime") != VIDEO_TYPES[suffix] or not all(type(file.get(k)) is int and file[k] > 0 for k in ("size", "width", "height")):
        return None
    duration = file.get("duration")
    if (type(duration) not in {int, float} or duration <= 0 or not math.isfinite(duration)
            or (limits.max_duration_seconds and duration > limits.max_duration_seconds)
            or (limits.max_bytes and file["size"] > limits.max_bytes)
            or not re.fullmatch(r"[0-9a-f]{40}", file.get("sha1", ""))):
        return None
    media = urlsplit(file["url"])
    if (media.scheme != "https" or media.netloc != "upload.wikimedia.org" or media.fragment
            or not re.fullmatch(r"/wikipedia/commons/[0-9a-f]/[0-9a-f]{2}/[^/]+", media.path)
            or unquote(media.path.rsplit("/", 1)[-1]).replace("_", " ") != title[5:].replace("_", " ")
            or any(char in title[5:] for char in "/\\\r\n")):
        return None

    fields = file["extmetadata"]
    license_name = _license(fields)
    if not license_name or not _original_source(page, file, links, video_id):
        return None
    source_label = _source_label(fields["Credit"]["value"], links)
    author_urls = [href for href, _ in _Credit(fields["Artist"]["value"]).anchors]
    if source_label is None or author_urls != [youtube["author_url"]]:
        return None
    comment = file.get("comment", "")
    exact_import = comment.removeprefix("Imported media from ") in links and comment.startswith("Imported media from ")
    if not exact_import:
        # Older video2commons jobs recorded a transfer UUID. In that case the
        # original revision's complete source field and the credited title and
        # channel must independently agree with YouTube's public metadata.
        if not re.fullmatch(r"Imported media from uploads:[0-9a-fA-F-]{36}", comment) or source_label != youtube["title"]:
            return None
    page_url = f"https://commons.wikimedia.org/wiki/Special:Redirect/page/{page_id}"
    return CommonsSource(page_id, title, media._replace(query="").geturl(), file["size"], round(duration * 1_000_000), file["sha1"], f"{license_name} — {page_url}")


def find_commons_source(url, session, limits, started) -> CommonsSource | None:
    """Return the unique qualifying original, or None when the catalog cannot certify one."""
    from app.media.youtube import canonical_youtube_url

    url = canonical_youtube_url(url)
    video_id = url.rsplit("=", 1)[1]
    host_paths = (f"www.youtube.com/watch?v={video_id}", f"youtube.com/watch?v={video_id}", f"youtu.be/{video_id}")
    links = {f"{scheme}://{path}" for path in host_paths for scheme in ("https", "http")}
    deadline = time.monotonic() + min(limits.remaining(started), 20)

    def read(endpoint, params):
        now = time.monotonic()
        seconds = min(deadline - now, limits.remaining(started))
        if seconds <= 0:
            raise MediaError("provider_timeout", "The Commons metadata lookup timed out.", stage="import", retryable=True)
        with session.get(endpoint, params=params, headers=HEADERS, stream=True, allow_redirects=False,
                         timeout=transport_timeout(seconds)) as response:
            if response.status_code in {408, 429} or 500 <= response.status_code < 600:
                response.raise_for_status()  # Keep the real HTTP status and Retry-After for the shared retry policy.
            if response.status_code != 200 or response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                raise ValueError("Metadata endpoint did not return JSON")
            return response_json(response, started=now, seconds=seconds, maximum=512 * 1024)

    try:
        page_ids = set()
        base = {"action": "query", "format": "json", "formatversion": "2"}
        for host_path in host_paths:
            hits = read(API, {**base, "list": "exturlusage", "eunamespace": "6", "euquery": host_path, "eulimit": "8"})
            if "continue" in hits:
                return None  # A truncated reverse lookup cannot establish uniqueness.
            for row in hits["query"]["exturlusage"]:
                if (row["ns"] == 6 and row["url"] in links and type(row["pageid"]) is int and row["pageid"] > 0
                        and row["title"].lower().endswith(tuple(VIDEO_TYPES))):
                    page_ids.add(row["pageid"])
        if not page_ids or len(page_ids) > 8:
            return None
        youtube = read(OEMBED, {"url": url, "format": "json"})
        if (youtube.get("type") != "video" or not youtube.get("title")
                or not re.fullmatch(r"https://www\.youtube\.com/(?:@[^/?#\s]+|(?:channel|user|c)/[^/?#\s]+)", youtube.get("author_url", ""))):
            return None
        candidates = []
        for page_id in sorted(page_ids):
            result = read(API, {**base, "pageids": str(page_id), "prop": "videoinfo|revisions", "vilimit": "2",
                "viprop": "url|size|mime|sha1|timestamp|comment|extmetadata", "viextmetadatalanguage": "en",
                "rvdir": "newer", "rvlimit": "1", "rvprop": "timestamp|content", "rvslots": "main"})
            pages = result["query"]["pages"]
            if len(pages) != 1 or pages[0]["pageid"] != page_id or "vicontinue" in result.get("continue", {}):
                continue
            candidate = _candidate(pages[0], links, video_id, youtube, limits)
            if candidate is not None:
                candidates.append(candidate)
        return candidates[0] if len(candidates) == 1 else None
    except requests.RequestException:
        check_execution()
        limits.remaining(started)
        raise
    except (ValueError, TypeError, AttributeError, KeyError, IndexError, RecursionError):
        check_execution()
        return None
    except MediaError as error:
        if error.code not in {"invalid_provider_response", "provider_response_too_large"}:
            raise
        check_execution()
        limits.remaining(started)
        return None
