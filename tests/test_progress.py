"""What the page is told while a job runs, and whether Retry can still work."""
from dataclasses import asdict
from datetime import timedelta
from functools import partial
import json
from pathlib import Path
import shutil
import threading

import pytest

from app.domain.base import new_id
from app.domain.retry import JobRetryRequest
from app.media.assets import AssetStore
from app.media.errors import MediaError
from app.media.import_limits import ImportLimits
from app.media.import_progress import read_pieces, write_pieces
from app.media.probe import binary
from app.media.process import run_process
from app.storage.job_service import JobService
from app.storage.repository import StoreError
from app.worker.contracts import StageOutput
from app.worker.queue import JobQueue
from app.worker.runtime import Worker
from app.worker.workflows import counted, creation_status
from test_imports import INFO, URL, api, environment, media
from test_retries import transient
from test_worker import Clock, queued, repo

PICTURE = {"format_id": "picture", "ext": "mp4", "width": 180, "height": 400, "vcodec": "h264", "acodec": "none"}
SOUND = {"format_id": "sound", "ext": "m4a", "vcodec": "none", "acodec": "aac"}


def report(path):
    return json.loads(path.read_text(encoding="ascii"))


def download(monkeypatch, formats, process):
    """Run the real download code with only YouTube's answers replaced. Returns each saved progress report."""
    import yt_dlp
    from tools import download_source

    seen = []

    class FixtureYouTube(yt_dlp.YoutubeDL):
        def extract_info(self, url, download):
            return {**INFO, "extractor": "youtube", "webpage_url": URL, "formats": formats}

        def process_ie_result(self, info, download):
            hook = self.params["progress_hooks"][0]

            def watched(event):
                hook(event)
                if progress.exists() and (not seen or seen[-1] != report(progress)):
                    seen.append(report(progress))
            if process is None:
                self.add_progress_hook(watched)
                self._progress_hooks.remove(hook)
                return super().process_ie_result(info, download)
            process(watched)
            path = Path(self.params["outtmpl"]["default"].replace("%(ext)s", "mp4"))
            path.write_bytes(b"test")
            self.run_all_pps("after_move", {**info, "filepath": str(path)})
            return info

    clock = iter(range(1_000_000))  # Every event is far enough from the last one to be saved.
    monkeypatch.setattr(download_source, "monotonic", lambda: next(clock))
    with AssetStore().attempt() as attempt:
        progress = attempt.directory / "progress.json"
        download_source.perform({"url": URL, "output_template": str(attempt.directory / "source.%(ext)s"),
            "ffmpeg": binary("ffmpeg"), "progress_path": str(progress), "limits": asdict(ImportLimits())},
            factory=FixtureYouTube)
    return seen


def test_the_size_of_a_download_is_known_although_its_sound_names_none():
    # The formats of a real video: a playlist picture with an estimate, and playlist sound without any size.
    picture = {**PICTURE, "filesize_approx": 250_000_000}
    silent = {key: value for key, value in SOUND.items() if key not in {"filesize", "filesize_approx", "tbr"}}
    direct = {**silent, "filesize": 10_000_000}
    from tools.download_source import announced_size as size
    assert size([picture, silent], [picture, silent, direct], 600) == 260_000_000
    assert size([picture, silent], [picture, silent], 600) == 250_000_000 + 256_000 * 600 // 8
    assert size([{**PICTURE, "filesize": None}, direct], [direct], 600) == 0


def test_an_early_size_estimate_does_not_complete_the_picture(environment, monkeypatch):
    # yt-dlp's estimate equals the bytes received when YouTube does not state the size of each piece.
    def pieces(hook):
        for index in range(200):
            hook({"filename": "picture", "status": "downloading", "downloaded_bytes": 2000 * (index + 1),
                  "total_bytes_estimate": 2000 * (index + 1), "fragment_index": index, "fragment_count": 200,
                  "info_dict": PICTURE})
        hook({"filename": "picture", "status": "finished", "downloaded_bytes": 400_000, "info_dict": PICTURE})
        hook({"filename": "sound", "status": "downloading", "downloaded_bytes": 10, "total_bytes": 100, "info_dict": SOUND})

    seen = download(monkeypatch, [{**SOUND, "url": "https://example.test/a", "filesize": 100},
                                  {**PICTURE, "url": "https://example.test/v", "filesize": 900}], pieces)
    assert seen[0]["percent"] == 0
    middle = next(item for item in seen if item.get("piece") == 100)
    assert middle == {"percent": 45, "track": "picture", "piece": 100, "pieces": 200, "bytes": 1000}  # Half of 90% of the bytes.
    percents = [item["percent"] for item in seen]
    assert percents == sorted(percents)
    assert seen[-1] == {"percent": 91, "track": "sound", "bytes": 1000}


@pytest.mark.parametrize("sizes", [True, False])
def test_real_piece_downloads_count_steadily_with_and_without_stated_sizes(environment, media, tmp_path, monkeypatch, sizes):
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    for track, source in (("video", "narrow_silent.mp4"), ("audio", "audio.m4a")):
        run_process([binary("ffmpeg"), "-v", "error", "-i", str(media / source), "-map", "0:0",
                     *(["-c:v", "libx264", "-preset", "ultrafast", "-g", "5"] if track == "video" else ["-c", "copy"]),
                     "-f", "hls", "-hls_time", "0.1", "-hls_playlist_type", "vod", str(tmp_path / f"{track}.m3u8")])

    class Pieces(SimpleHTTPRequestHandler):
        def do_GET(self):
            if sizes or not self.path.endswith(".ts"):
                return super().do_GET()
            self.send_response(200)
            self.end_headers()
            self.wfile.write((tmp_path / self.path[1:]).read_bytes())
            self.close_connection = True

        def log_message(self, *args): pass

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Pieces, directory=str(tmp_path))) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            seen = download(monkeypatch, [{**SOUND, "url": base + "/audio.m3u8", "protocol": "m3u8_native"},
                                          {**PICTURE, "url": base + "/video.m3u8", "protocol": "m3u8_native"}], None)
        finally:
            server.shutdown()
            thread.join(5)
    picture = [item for item in seen if item["track"] == "picture"]
    total = picture[0]["pieces"]
    assert total == len(list(tmp_path.glob("video*.ts"))) >= 4
    for item in picture:
        if "piece" in item:
            assert item["percent"] == min(99, int(100 * .9 * item["piece"] / total))
    assert picture[0]["percent"] == 0 and picture[-1]["percent"] == 90
    assert seen[-1]["track"] == "sound" and seen[-1]["percent"] == 99


@pytest.mark.parametrize("pieces", [True, False])
def test_the_page_is_told_which_piece_and_how_much_of_the_check_is_done(api, media, monkeypatch, pieces):
    from app.media import youtube
    from app.storage import asset_service

    app, client = api
    repository, seen = app.app.state.repository, []
    full_check = asset_service.validate_media

    def status():
        value = client.get(f"/status/{job.id}").json()
        seen.append((value["progress"], value["message"], value.get("progress_detail")))

    def child(args, *, timeout, monitor, resource):
        payload = json.loads(Path(args[-1]).read_text())
        now = [youtube.time.monotonic()]
        monkeypatch.setattr(youtube, "time", type("Clock", (), {"monotonic": staticmethod(lambda: now[0])}))
        monitor()
        status()
        for value in ({"percent": 0, "track": "picture", "piece": 1, "pieces": 1524},
                      {"percent": 20, "track": "picture", "piece": 340, "pieces": 1524},
                      {"percent": 95, "track": "sound", "piece": 12, "pieces": 24}):
            Path(payload["progress_path"]).write_text(json.dumps(value if pieces else {"percent": value["percent"]}))
            now[0] += 1
            monitor()
            status()
        path = Path(payload["result_path"]).parent / "final.mp4"
        shutil.copyfile(media / "landscape_audio.mp4", path)
        Path(payload["result_path"]).write_text(json.dumps({"filepath": str(path), "metadata": INFO}))

    def check(*args, **kwargs):
        status()
        kwargs["progress"]("out_time_us=600000")
        status()
        return full_check(*args, **kwargs)

    monkeypatch.setattr(youtube, "run_process", child)
    monkeypatch.setattr(asset_service, "validate_media", check)
    job = JobService(repository).submit_creation("clip_extraction", {"url": URL})
    assert Worker(repository).run_once()
    assert repository.get_job(job.id).stages[0].state == "completed"
    downloading, checking = "Downloading video from YouTube.", "Download complete. Checking the video and audio."
    assert [message for _, message, _ in seen] == [downloading] * 4 + [checking] * 2
    assert [detail for *_, detail in seen][:4] == ([None, "1 of 1,524 pieces", "340 of 1,524 pieces", "Sound: 12 of 24 pieces"]
        if pieces else [None, None, "20% downloaded", "95% downloaded"])
    assert seen[4][2] is None and seen[5][2].endswith("% checked")
    assert [percent for percent, *_ in seen] == sorted(percent for percent, *_ in seen)
    # A finished download leaves nothing for the next job to show.
    assert "progress_detail" not in client.get(f"/status/{job.id}").json()


def test_piece_counts_belong_to_one_attempt_and_bad_files_are_ignored(tmp_path):
    first, second = new_id(), new_id()
    assert read_pieces(tmp_path, first) is None
    write_pieces(tmp_path, first, {"percent": 3, "track": "picture", "piece": 5, "pieces": 9})
    assert read_pieces(tmp_path, first) == ("picture", 5, 9) and read_pieces(tmp_path, second) is None
    write_pieces(tmp_path, second, {"percent": 3})
    assert read_pieces(tmp_path, first) is None and read_pieces(tmp_path, second) is None
    for text in ("", "[]", "{", '{"attempt_id": "%s", "piece": "x", "pieces": 2}' % first):
        (tmp_path / "import-progress.json").write_text(text)
        assert read_pieces(tmp_path, first) is None
    assert len(list(tmp_path.iterdir())) == 1
    write_pieces(tmp_path / "missing", first, {"piece": 1, "pieces": 2})  # A problem here never ends a download.


def test_the_page_counts_clips_while_they_are_made(repo, monkeypatch):
    from app.worker import workflows

    queue = JobQueue(repo)
    job = queued(repo, ("selection", "render"), queue=queue)
    claim = queue.claim(new_id())
    clips = [{"clip_number": number} for number in range(1, 6)]
    queue.complete(claim, StageOutput(data={"candidates": clips}))
    claim = queue.claim(new_id())
    context = type("Context", (), {"report_progress": lambda self, value: queue.report_progress(claim, value)})()

    def detail():
        return creation_status(queue, queue.get_job(job.id)).get("progress_detail")

    assert detail() == "Clip 1 of 5"
    seen = []
    for clip in counted(context, iter(clips), len(clips)):
        seen.append(detail())  # The clip is rendered, but not saved yet.
    assert seen == [f"Clip {number} of 5" for number in range(1, 6)]
    queue.complete(claim, StageOutput())
    assert detail() is None


def test_a_busy_database_does_not_end_a_render_over_its_progress():
    import sqlite3
    from sqlalchemy.exc import OperationalError

    def busy(value):
        raise OperationalError("", {}, sqlite3.OperationalError("database is locked"))
    context = type("Context", (), {"report_progress": staticmethod(busy)})()
    assert list(counted(context, iter("ab"), 2)) == ["a", "b"]


def test_retry_is_not_offered_once_the_time_of_the_job_has_run_out(repo):
    clock, queue = Clock(), JobQueue(repo)
    queue.clock = queue.resources.clock = clock
    job = queued(repo, ("only",), queue=queue)
    claim = queue.claim(new_id())
    failed = queue.fail(claim, MediaError("fixture_failure", "Try again.", stage="only", retryable=True))
    status = creation_status(queue, failed)
    assert status["can_retry"] and "retry_expired" not in status
    deadline = queue.usage(job.id).execution.deadline_at
    clock.now = deadline - timedelta(seconds=1)
    assert creation_status(queue, failed)["can_retry"]
    clock.now = deadline
    status = creation_status(queue, failed)
    assert not status["can_retry"] and status["retry_expired"]
    with pytest.raises(StoreError) as refused:
        queue.retry(job.id, JobRetryRequest(expected_attempt_id=claim.attempt_id))
    assert refused.value.code == "job_time_limit"


def test_retry_is_not_offered_when_the_provider_waits_past_the_end_of_the_job(repo):
    queue = JobQueue(repo)
    job = queued(repo, ("only",), queue=queue)
    claim = queue.claim(new_id())
    failed = queue.fail(claim, transient(30 * 24 * 3600))
    assert failed.state == "failed" and failed.errors[0].retryable
    status = creation_status(queue, failed)
    assert not status["can_retry"] and status["retry_expired"]
    with pytest.raises(StoreError) as refused:
        queue.retry(job.id, JobRetryRequest(expected_attempt_id=claim.attempt_id))
    assert refused.value.code == "retry_deadline"
