"""A download that loses the internet for a while, and a web lookup that meets short faults."""
from contextlib import contextmanager
from dataclasses import asdict, replace
from functools import partial
import gc
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from app.core.settings import get_settings
from app.media import youtube
from app.media.assets import AssetStore
from app.media.import_limits import ImportLimits
from app.media.probe import binary, validate_media
from app.media.process import run_process
from app.providers.retry import ProviderError
from app.worker import web_notes
from tools import download_source
from test_imports import INFO, URL, environment, media


@contextmanager
def pieces(folder, media, refuse):
    """A local server with a video in pieces. `refuse(path)` gives None, "drop" or an HTTP status."""
    run_process([binary("ffmpeg"), "-v", "error", "-i", str(media / "landscape_audio.mp4"), "-c:v", "libx264", "-preset", "ultrafast",
                 "-g", "8", "-c:a", "aac", "-f", "hls",
                 "-hls_time", "0.35", "-hls_playlist_type", "vod", str(folder / "video.m3u8")])
    asked = []

    class Server(SimpleHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            answer = refuse(self.path)
            if answer == "drop":
                self.close_connection = True
                self.connection.close()
            elif answer:
                self.send_error(answer)
            else:
                super().do_GET()

        def log_message(self, *args):
            pass

        def finish(self):
            try:
                super().finish()
            except (OSError, ValueError):
                pass

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Server, directory=str(folder))) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/video.m3u8", asked
        finally:
            server.shutdown()


def fetch(address, attempt, details=None, **options):
    import yt_dlp

    class Local(yt_dlp.YoutubeDL):
        def extract_info(self, url, download):
            if details:
                details()
            return {**INFO, "extractor": "youtube", "webpage_url": URL, "formats": [
                {"format_id": "one", "url": address, "protocol": "m3u8_native", "ext": "mp4", "width": 320, "height": 180,
                 "vcodec": "h264", "acodec": "aac"}]}
    return download_source.perform({"url": URL, "output_template": str(attempt.directory / "source.%(ext)s"),
                                    "ffmpeg": binary("ffmpeg"), "limits": asdict(ImportLimits()), **options}, factory=Local)


def test_a_download_goes_on_after_eight_seconds_without_internet(environment, media, tmp_path):
    gone = []

    def refuse(path):
        if path == "/video1.ts":
            gone.append(time.monotonic())
            return "drop" if time.monotonic() - gone[0] < 8 else None

    with pieces(tmp_path, media, refuse) as (address, asked), AssetStore().attempt() as attempt:
        result = fetch(address, attempt)
        assert validate_media(result["filepath"], required=("video", "audio"))
    assert asked.count("/video0.ts") == 1 and asked.count("/video1.ts") > 2


def test_a_refused_piece_stops_the_download_at_once(environment, media, tmp_path):
    with pieces(tmp_path, media, lambda path: 403 if path == "/video1.ts" else None) as (address, asked):
        started = time.monotonic()
        with AssetStore().attempt() as attempt:
            status = None
            try:
                fetch(address, attempt)
            except ProviderError as error:
                status = error.status_code
            gc.collect()  # Without a process of its own, yt-dlp still holds the unfinished file.
    assert status == 403 and asked.count("/video1.ts") == 1 and time.monotonic() - started < 5


def test_a_lost_connection_before_the_download_is_tried_again_but_a_refusal_is_not(environment, media, tmp_path, monkeypatch):
    from yt_dlp.networking.exceptions import TransportError
    from yt_dlp.utils import DownloadError, ExtractorError
    waits, calls = [], []
    monkeypatch.setattr(download_source, "sleep", waits.append)

    def fault(cause):
        calls.append(1)
        raise DownloadError("x", (type(cause), cause, None))

    def twice():
        if len(calls) < 2:
            fault(TransportError("offline"))
    with pieces(tmp_path, media, lambda path: None) as (address, _):
        with AssetStore().attempt() as attempt:
            assert fetch(address, attempt, twice)["filepath"]
        assert waits == [1, 2]
        for cause, count in ((TransportError("offline"), 7), (ExtractorError("Private video", expected=True), 1)):
            calls.clear()
            with AssetStore().attempt() as attempt, pytest.raises(Exception):
                fetch(address, attempt, lambda: fault(cause))
            assert len(calls) == count


@pytest.mark.parametrize("faults,asked,waited", [
    (["provider_connection", "provider_web_search_unused"], 3, 5),  # What happened on 28 December.
    (["provider_unavailable", "provider_connection"], 3, 20), (["provider_connection"] * 3, 3, 15),
    (["provider_usage_limit"], 1, 0), (["provider_authentication"], 1, 0), (["provider_timeout"], 1, 0)])
def test_the_web_lookup_gets_a_third_try_after_short_faults(monkeypatch, faults, asked, waited):
    calls, waits = [], []

    def answer(contents, **options):
        calls.append(contents)
        if len(calls) <= len(faults):
            raise ProviderError(faults[len(calls) - 1], "x", stage="model")
        return SimpleNamespace(text='{"notes":["Maya hosts the show."]}')

    monkeypatch.setattr(web_notes, "generate_text", answer)
    monkeypatch.setattr(web_notes, "pause", lambda _, seconds: waits.append(seconds))
    context = SimpleNamespace(check=lambda: None, claim=SimpleNamespace(job=SimpleNamespace(id="x")),
        repository=SimpleNamespace(store=None), queue=SimpleNamespace(settings=SimpleNamespace(keep_web_notes_days=0),
        resources=SimpleNamespace(remaining_provider_requests=lambda _: 99)))
    notes, receipt = web_notes.look_up(context, {"title": "Office party"})
    assert len(calls) == asked and sum(waits) == waited
    assert (receipt["status"] == "found") == (len(faults) == 2) and bool(notes) == (len(faults) == 2)


def test_a_second_job_on_the_same_video_does_not_search_again(monkeypatch, tmp_path):
    import os
    import time as clock
    from app.media.assets import AssetStore as Store
    from app.storage.speech_replies import WEB_NOTES_FOLDER, prune_replies
    calls = []
    monkeypatch.setattr(web_notes, "generate_text", lambda contents, **_: calls.append(contents) or SimpleNamespace(
        text='{"notes":["Maya hosts the show."]}' if "party" in contents else '{"notes":[]}'))

    def look(title, days=3):
        context = SimpleNamespace(check=lambda: None, claim=SimpleNamespace(job=SimpleNamespace(id="x")),
            repository=SimpleNamespace(store=Store(tmp_path)), queue=SimpleNamespace(
                settings=SimpleNamespace(keep_web_notes_days=days), resources=SimpleNamespace(remaining_provider_requests=lambda _: 99)))
        return web_notes.look_up(context, {"title": title})

    found = ["Maya hosts the show."]
    assert look("Office party") == (found, {"status": "found"})
    assert look("Office party") == (found, {"status": "found", "reused": True}) and len(calls) == 1
    assert look("Office party", days=0)[1] == {"status": "found"} and look("Garden party")[0] == found and len(calls) == 3
    look("Lunch"), look("Lunch")  # Nothing found is not kept.
    assert len(calls) == 5
    folder = tmp_path / WEB_NOTES_FOLDER
    saved = list(folder.iterdir())
    assert len(saved) == 2
    saved[0].write_bytes(b"broken")
    look("Office party"), look("Garden party")
    assert len(calls) == 6
    for path in folder.iterdir():
        os.utime(path, (clock.time() - 4 * 86400,) * 2)
    look("Office party")
    assert len(calls) == 7
    prune_replies(tmp_path, 3, WEB_NOTES_FOLDER)
    assert len(list(folder.iterdir())) == 1


# Several pieces at once

def test_four_pieces_at_once_give_the_same_file(environment, media, tmp_path):
    busy, most, files = [], [], []

    def slowly(path):
        busy.append(path)
        most.append(len(busy))
        time.sleep(.05)
        busy.remove(path)

    with pieces(tmp_path, media, slowly) as (address, asked):
        for count in (1, 4):
            most.clear()
            with AssetStore().attempt() as attempt:
                progress = attempt.directory / "progress.json"
                files.append(Path(fetch(address, attempt, pieces=count, progress_path=str(progress))["filepath"]).read_bytes())
                assert json.loads(progress.read_text())["percent"] == 99
            assert (max(most) > 1) == (count > 1)
    assert files[0] == files[1] and len(files[0]) > 10_000


def test_four_pieces_survive_a_short_drop_and_stop_at_a_refusal(environment, media, tmp_path):
    seen = []

    def once(path):
        if path == "/video2.ts" and not seen:
            seen.append(path)
            return "drop"
    with pieces(tmp_path, media, once) as (address, _), AssetStore().attempt() as attempt:
        assert validate_media(fetch(address, attempt, pieces=4)["filepath"], required=("video", "audio"))
    assert seen
    for answer in (429, 403):
        with pieces(tmp_path, media, lambda path: answer if path == "/video2.ts" else None) as (address, asked):
            started = time.monotonic()
            with AssetStore().attempt() as attempt:
                with pytest.raises(ProviderError) as caught:
                    fetch(address, attempt, pieces=4)
                status = caught.value.status_code
                del caught
                gc.collect()
        assert status == answer and asked.count("/video2.ts") == 1 and time.monotonic() - started < 5


@pytest.mark.parametrize("status,code,again", [(429, "provider_rate_limited", True), (403, "provider_access_denied", True),
                                               (500, "provider_unavailable", False)])
def test_after_a_refusal_pieces_come_one_at_a_time_for_an_hour(environment, monkeypatch, status, code, again):
    asked = []
    monkeypatch.setattr(youtube, "_careful_until", float("-inf"))
    monkeypatch.setattr(youtube, "get_settings", lambda: replace(get_settings(), youtube_pieces=4))
    monkeypatch.setattr("app.providers.retry.delay_us", lambda *_, **__: 0)

    def download(attempt, url, *, pieces=1, **_):
        asked.append(pieces)
        if len(asked) == 1:
            raise ProviderError(code, "x", stage="import", status=status, retryable=status != 403)
        path = Path(attempt.path(".mp4"))
        path.write_bytes(b"x")
        return path, {}, url
    monkeypatch.setattr(youtube, "download_into", download)
    with AssetStore().attempt() as attempt:
        youtube.download_with_retry(attempt, URL, limits=ImportLimits(), started=time.monotonic())
    assert asked == [4, 1 if again else 4]
    assert youtube.pieces_at_once() == (1 if again else 4)
    monkeypatch.setattr(youtube.time, "monotonic", lambda: 1e12)
    assert youtube.pieces_at_once() == 4
