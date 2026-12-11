from copy import deepcopy
from dataclasses import replace
import json
import time

import pytest
import requests

from app.media.commons import API, OEMBED, find_commons_source
from app.media.errors import JobCancelled, MediaError
from app.media.import_limits import ImportLimits
from app.providers.retry import provider_error
from app.storage.repository import StoreError


NASA = "-luKN6mad5w"
FLIGHT = "wMnOo2zcjXA"


def catalog(flight=False):
    # Fields from MediaWiki action=query and YouTube oEmbed for two actual NASA files.
    video_id = FLIGHT if flight else NASA
    source = f"https://www.youtube.com/watch?v={video_id}"
    channel = "https://www.youtube.com/@NASAJPL" if flight else "https://www.youtube.com/@ReelNASA"
    label = ("First Video of NASA’s Ingenuity Mars Helicopter in Flight, Includes Takeoff and Landing (High-Res)"
             if flight else "STEMonstrations: Newton's First Law of Motion")
    name = ("First Video of NASA’s Ingenuity Mars Helicopter in Flight, Includes Takeoff and Landing (High-Res) (720p 30fps H264-192kbit AAC).webm"
            if flight else "STEMonstrations- Newton's First Law of Motion.webm")
    path = ("e/ea/First_Video_of_NASA%E2%80%99s_Ingenuity_Mars_Helicopter_in_Flight%2C_Includes_Takeoff_and_Landing_%28High-Res%29_%28720p_30fps_H264-192kbit_AAC%29.webm"
            if flight else "d/d9/STEMonstrations-_Newton%27s_First_Law_of_Motion.webm")
    comment = "Imported media from uploads:9d853cf0-a13f-11eb-b8a3-0a7fb64cb320" if flight else "Imported media from " + source
    original = source if flight else "{{From YouTube|1=" + video_id + "|2=" + label + "}}"
    stamp = "2021-04-19T19:00:30Z" if flight else "2023-12-28T15:25:30Z"
    fields = {k: {"value": v} for k, v in {
        "Artist": f'<a rel="nofollow" class="external text" href="{channel}">NASA</a>',
        "Credit": ('<bdi><a href="//commons.wikimedia.org/wiki/Commons:YouTube_files">YouTube</a>: '
                   f'<a href="{source}"><bdi>{label}</bdi></a> – View/save archived versions on '
                   f'<a href="https://web.archive.org/web/*/{source}">archive.org</a></bdi>'),
        "Categories": "PD NASA|Videos from YouTube|Uploaded with video2commons", "LicenseShortName": "Public domain",
        "UsageTerms": "Public domain", "AttributionRequired": "false", "Copyrighted": "False", "Restrictions": "",
    }.items()}
    fields["License"] = {"value": "pd", "source": "commons-templates"}
    page = {"pageid": 103966166 if flight else 143018745, "ns": 6, "title": "File:" + name,
            "revisions": [{"timestamp": stamp, "slots": {"main": {"content": "{{Information\n|source=" + original + "\n|author=NASA\n}}"}}}],
            "videoinfo": [{"width": 1280, "height": 720, "mime": "video/webm", "timestamp": stamp, "comment": comment,
                "duration": 57 if flight else 259.201, "size": 2486687 if flight else 47050097,
                "sha1": "251312506c1bb70817c63f63a21ddfa346e68466" if flight else "65187635b6e6ef5f46db98e18eb4d9a04d29365c",
                "url": "https://upload.wikimedia.org/wikipedia/commons/" + path + "?utm_source=commons.wikimedia.org",
                "extmetadata": fields}]}
    return source, page, {"type": "video", "title": label, "author_url": channel}


class Response:
    status_code = 200

    def __init__(self, data):
        self.data = data
        self.headers = {"Content-Type": "application/json; charset=utf-8"}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)

    def iter_content(self, chunk_size):
        yield json.dumps(self.data).encode()


class CatalogSession:
    def __init__(self, flight=False):
        self.source, self.page, self.youtube = catalog(flight)
        self.pages = [self.page]
        self.link_host = "www.youtube.com"

    def get(self, url, *, params, headers, stream, allow_redirects, timeout):
        assert stream and not allow_redirects and max(timeout) <= 10 and min(timeout) > 0
        if url == OEMBED:
            assert params == {"url": self.source, "format": "json"}
            return Response(self.youtube)
        assert url == API and params["action"] == "query" and params["formatversion"] == "2"
        if params.get("list") == "exturlusage":
            rows = []
            if params["euquery"].split("/")[0] == self.link_host:
                rows = [{**{key: p[key] for key in ("ns", "title", "pageid")}, "url": "https://" + params["euquery"]} for p in self.pages]
            return Response({"query": {"exturlusage": rows}})
        assert params["rvdir"] == "newer" and params["vilimit"] == "2"
        return Response({"continue": {"rvcontinue": "later|22"},
                         "query": {"pages": [p for p in self.pages if str(p["pageid"]) == params["pageids"]]}})

    def lookup(self, limits=ImportLimits()):
        return find_commons_source(self.source, self, limits, time.monotonic())


@pytest.mark.parametrize("flight", [False, True])
def test_recognizes_a_single_credited_revision_and_returns_download_identity(flight):
    session = CatalogSession(flight)
    if flight:  # A second Commons search hit is a different file with multiple binary revisions.
        changed = deepcopy(session.page)
        changed["pageid"] = 103965398
        changed["videoinfo"].append({**changed["videoinfo"][0], "duration": 40})
        session.pages.append(changed)
    source = session.lookup()
    recording = session.page["videoinfo"][0]
    assert source.page_id == session.page["pageid"] and source.title == session.page["title"]
    assert source.media_url == recording["url"].split("?")[0]
    assert (source.size_bytes, source.duration_us, source.sha1) == (recording["size"], round(recording["duration"] * 1_000_000), recording["sha1"])
    assert source.license == f"Public domain — https://commons.wikimedia.org/wiki/Special:Redirect/page/{source.page_id}"


def test_short_links_cc0_and_identical_search_hits():
    session = CatalogSession()
    session.link_host = "youtu.be"
    file = session.page["videoinfo"][0]
    fields = file["extmetadata"]
    fields["Credit"]["value"] = fields["Credit"]["value"].replace(session.source, "https://youtu.be/" + NASA)
    fields["License"]["value"] = "cc0"
    for key, value in {"LicenseShortName": "CC0", "UsageTerms": "Creative Commons Zero, Public Domain Dedication",
                       "LicenseUrl": "http://creativecommons.org/publicdomain/zero/1.0/deed.en", "Copyrighted": "True"}.items():
        fields[key] = {"value": value}
    assert session.lookup().license.startswith("CC0 — ")
    other = deepcopy(session.page)
    other["pageid"] += 1
    session.pages.append(other)
    assert session.lookup() is None


@pytest.mark.parametrize("field,value", [("width", 0), ("height", True), ("size", -10), ("sha1", "bad"),
                                       ("mime", "audio/webm"), ("duration", float("nan")), ("duration", 0),
                                       ("comment", "Imported media from https://youtu.be/12345678901"),
                                       ("url", "https://upload.wikimedia.org.example.org/source.webm"),
                                       ("url", "https://upload.wikimedia.org/wikipedia/commons/d/d9/mismatch.webm")])
def test_rejects_unsafe_or_contradictory_media_metadata(field, value):
    session = CatalogSession()
    session.page["videoinfo"][0][field] = value
    assert session.lookup() is None


@pytest.mark.parametrize("field,value", [("LicenseShortName", "Public domain and CC BY"), ("License", "pd"),
                                       ("AttributionRequired", "true"), ("Restrictions", "trademark"),
                                       ("Categories", "PD NASA|YouTube files with unreviewed licenses"),
                                       ("Credit", f'<a href="https://example.org/?url=https://youtu.be/{NASA}">NASA</a>'),
                                       ("Credit", f'<a href="https://youtu.be/{NASA}">NASA</a><a href="https://elsewhere.org">other source</a>'),
                                       ("Credit", f'Excerpt from <a href="https://youtu.be/{NASA}">NASA</a>'),
                                       ("Artist", '<a href="https://www.youtube.com/@SomeoneElse">NASA Johnson</a>')])
def test_rejects_ineligible_licenses_and_incidental_links(field, value):
    session = CatalogSession()
    session.page["videoinfo"][0]["extmetadata"][field] = {"value": value}
    assert session.lookup() is None


def test_original_upload_and_catalog_limits():
    session = CatalogSession(True)
    assert session.lookup(replace(ImportLimits(), max_bytes=1024)) is None
    assert session.lookup(replace(ImportLimits(), max_duration_seconds=4)) is None
    revision = session.page["revisions"][0]
    revision["slots"]["main"]["content"] += "\n|source=https://youtu.be/somethingelse"
    assert session.lookup() is None
    session = CatalogSession(True)
    session.youtube["title"] = "Other edit"
    assert session.lookup() is None
    session = CatalogSession()
    session.page["revisions"][0]["timestamp"] = "2026-12-11T00:00:00Z"
    assert session.lookup() is None


def test_filename_declaring_an_excerpt_of_the_requested_video():
    session = CatalogSession()
    file = session.page["videoinfo"][0]
    session.page["title"] = session.page["title"].replace(".webm", " (excerpt).webm")
    file["url"] = file["url"].replace(".webm", "_%28excerpt%29.webm")
    assert session.lookup() is None
    session.youtube["title"] += " (excerpt)"
    assert session.lookup() is not None


def test_incomplete_or_unbounded_response_cannot_mask_a_cancel_or_deadline(monkeypatch):
    session = CatalogSession()
    monkeypatch.setattr(session, "get", lambda *args, **kwargs: Response({"continue": {"eucontinue": "next"}}))
    assert session.lookup() is None
    too_large = Response({})
    too_large.headers["Content-Length"] = str(2 * 1024 * 1024)
    monkeypatch.setattr(session, "get", lambda *args, **kwargs: too_large)
    assert session.lookup() is None
    wrong_type = Response({})
    wrong_type.headers["Content-Type"] = "text/html"
    monkeypatch.setattr(session, "get", lambda *args, **kwargs: wrong_type)
    assert session.lookup() is None
    with pytest.raises(StoreError, match="time limit"):
        session.lookup(replace(ImportLimits(), timeout_seconds=0))

    def cancel(*args, **kwargs):
        raise JobCancelled()

    monkeypatch.setattr(session, "get", cancel)
    with pytest.raises(JobCancelled):
        session.lookup()


@pytest.mark.parametrize("status,code", [(429, "provider_rate_limited"), (503, "provider_unavailable"), (500, "provider_unavailable"), (408, "provider_timeout")])
def test_transient_http_reaches_outer_retry_with_its_retry_after(monkeypatch, status, code):
    session = CatalogSession()
    busy = Response({})
    busy.status_code = status
    busy.headers["Retry-After"] = "45"
    monkeypatch.setattr(session, "get", lambda *args, **kwargs: busy)
    with pytest.raises(requests.HTTPError) as raised:
        session.lookup()
    failure = provider_error(raised.value, stage="import")
    assert failure.code == code and failure.retryable and failure.retry_after_us == 45_000_000


@pytest.mark.parametrize("interruption,code", [(requests.ReadTimeout(), "provider_timeout"),
    (requests.exceptions.ChunkedEncodingError(), "provider_connection"),
    (MediaError("provider_timeout", "Timed out", retryable=True), "provider_timeout")])
def test_interrupted_metadata_stream_reaches_outer_retry(monkeypatch, interruption, code):
    session = CatalogSession()
    def stream(self, chunk_size):
        yield b'{"query":'
        raise interruption

    monkeypatch.setattr(Response, "iter_content", stream)
    with pytest.raises(type(interruption)) as raised:
        session.lookup()
    failure = provider_error(raised.value, stage="import")
    assert failure.code == code and failure.retryable


@pytest.mark.parametrize("status", [401, 403, 404])
def test_removed_or_private_video_and_absent_catalog_entry(monkeypatch, status):
    session = CatalogSession()
    original_get = session.get
    unavailable = Response({})
    unavailable.status_code = status
    def get(url, **kwargs):
        return unavailable if url == OEMBED else original_get(url, **kwargs)

    monkeypatch.setattr(session, "get", get)
    assert session.lookup() is None
    session.pages.clear()
    assert session.lookup() is None
