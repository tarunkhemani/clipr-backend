"""The sound of a link is fetched first and transcribed while its picture is still on its way."""
from contextlib import contextmanager
from dataclasses import asdict, replace
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from app.core.settings import get_settings
from app.domain.records import MediaMetadata
from app.domain.speech import TranscriptionRequest
from app.media import youtube
from app.media.assets import AssetStore
from app.media.errors import MediaError
from app.media.import_limits import ImportLimits
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.providers.speech import ProviderResponse
from app.storage.speech_replies import ending_keys
from app.storage.speech_service import SpeechService
from app.worker.runtime import Worker
from app.worker.workflows import EarlyWork
from test_dialogue_ranking import saved_job
from test_imports import INFO, URL, api, environment
from test_speech import repo
from test_speech_chunks import LIMITS

SECONDS = 12
PARTS = [0, 4_250_000, 8_500_000]
LAST = "/picture11.ts"


@pytest.fixture(scope="module")
def tracks(tmp_path_factory):
    """One video as YouTube offers it: its sound and its picture apart, in pieces."""
    folder = tmp_path_factory.mktemp("tracks")
    sound = ["-f", "lavfi", "-i", f"anoisesrc=d={SECONDS}:c=pink:r=44100:a=0.3:seed=5", "-c:a", "aac"]
    picture = ["-f", "lavfi", "-i", f"testsrc=s=160x90:r=10:d={SECONDS}", "-c:v", "libx264", "-preset", "ultrafast", "-g", "10", "-pix_fmt", "yuv420p"]
    for name, made in (("sound", sound), ("picture", picture)):
        run_process([binary("ffmpeg"), "-v", "error", *made, "-f", "hls", "-hls_time", "1", "-hls_playlist_type", "vod", str(folder / f"{name}.m3u8")])
    run_process([binary("ffmpeg"), "-v", "error", "-i", str(folder / "sound.m3u8"), "-c", "copy", str(folder / "direct.m4a")])
    return folder


def pieces(name, address, **more):
    kind = ({"vcodec": "none", "acodec": "aac", "ext": "m4a"} if name == "sound" else
            {"vcodec": "h264", "acodec": "none", "ext": "mp4", "width": 160, "height": 90, "fps": 10})
    return {"format_id": name, "url": f"{address}/{name}.m3u8", "protocol": "m3u8_native", **kind, **more}


@contextmanager
def server(folder, before=lambda path: None):
    """`before(path)` may hold an answer back, or refuse it with an HTTP status."""
    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            if status := before(self.path):
                self.send_error(status)
            else:
                super().do_GET()

        def log_message(self, *args): pass

    asked = []
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(folder))) as running:
        threading.Thread(target=running.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{running.server_port}", asked
        finally:
            running.shutdown()


def fetch(attempt, formats, **options):
    import yt_dlp
    from tools.download_source import perform

    class Local(yt_dlp.YoutubeDL):
        def extract_info(self, url, download):
            return {**INFO, "duration": SECONDS, "extractor": "youtube", "webpage_url": URL, "formats": formats}
    return perform({"url": URL, "output_template": str(attempt.directory / "source.%(ext)s"), "ffmpeg": binary("ffmpeg"),
                    "limits": asdict(ImportLimits()), **options}, factory=Local)["filepath"]


def contents(path):
    """The order of the tracks, and a checksum of what is in each."""
    return run_process([binary("ffmpeg"), "-v", "error", "-i", str(path), "-map", "0", "-c", "copy", "-f", "streamhash", "-hash", "md5", "-"]).stdout.split()


# The download

@pytest.mark.parametrize("at_once", [1, 4])
def test_the_sound_comes_first_and_the_finished_video_stays_the_same(environment, tracks, at_once):
    early, seen = [], []
    with AssetStore().attempt() as usual, AssetStore().attempt() as attempt:
        copy = attempt.directory / "copy.mka"
        with server(tracks, lambda path: seen.append((path, copy.exists()))) as (address, asked):
            formats = [pieces("sound", address), pieces("picture", address)]
            before = contents(fetch(usual, formats))
            assert asked.index("/picture0.ts") < asked.index("/sound0.ts")
            asked.clear(), seen.clear()
            after = contents(fetch(attempt, formats, pieces=at_once, sound_path=str(copy), progress_path=str(attempt.directory / "p.json")))
        assert max(i for i, path in enumerate(asked) if "sound" in path) < asked.index("/picture0.ts")
        assert after == before and after[0].startswith("0,v") and after[1].startswith("1,a")
        # The copy was there before the last piece of the picture was asked for, and it is the complete sound.
        assert dict(seen)[LAST] and not dict(seen)["/picture0.ts"]
        assert abs(sound_seconds(copy) - SECONDS) < .1 and not copy.with_suffix(".tmp").exists()


def sound_seconds(path):
    result = run_process([binary("ffmpeg"), "-v", "error", "-i", str(path), "-ar", "16000", "-ac", "1", "-f", "s16le", "-c:a", "pcm_s16le", str(path) + ".raw"])
    from pathlib import Path
    return Path(str(path) + ".raw").stat().st_size / 32_000


def test_when_the_picture_is_refused_the_sound_of_the_other_tracks_is_used(environment, tracks):
    with AssetStore().attempt() as attempt:
        copy, there = attempt.directory / "copy.mka", []
        def before(path):
            there.append(copy.exists())
            return 403 if path == "/forbidden.mp4" else None
        with server(tracks, before) as (address, asked):
            direct = {"protocol": "http", "url": address + "/direct.m4a"}
            fetch(attempt, [pieces("sound", address), pieces("picture", address), pieces("sound", address, format_id="direct", **direct),
                            pieces("picture", address, format_id="large", protocol="http", url=address + "/forbidden.mp4", width=320, height=180)],
                  sound_path=str(copy))
        assert asked.index("/direct.m4a") < asked.index("/forbidden.mp4") < asked.index("/sound0.ts") < asked.index("/picture0.ts")
        assert not any(there[:asked.index("/picture0.ts") + 1])
        assert copy.read_bytes() != (tracks / "direct.m4a").read_bytes()


def test_without_room_for_a_copy_the_download_goes_on(environment, tracks, monkeypatch):
    from tools import download_source
    monkeypatch.setattr(download_source.shutil, "copyfile", lambda *_: (_ for _ in ()).throw(OSError("full")))
    with AssetStore().attempt() as attempt, server(tracks) as (address, _):
        copy = attempt.directory / "copy.mka"
        path = fetch(attempt, [pieces("sound", address), pieces("picture", address)], sound_path=str(copy))
        assert probe_media(path, required=("video", "audio")) and not copy.exists()


# The end of a recording

def test_a_last_part_is_recognised_when_it_ends_a_moment_earlier_or_in_silence():
    provider = SimpleNamespace(provider="p", model="m", version="1")
    sound = np.random.default_rng(1).integers(1, 9000, 16_000 * 20, dtype="<i2").tobytes()
    keys = lambda samples, language=None: set(ending_keys(samples, provider, language=language))
    assert keys(sound) & keys(sound[:-18]) and keys(sound) & keys(sound + b"\0" * 90_000) and keys(sound) & keys(sound[:-32_000])
    assert not keys(sound) & keys(sound[:-3 * 32_000]) and not keys(sound) & keys(sound, "hi")
    assert not keys(sound) & keys(b"\1" + sound[1:])
    assert not keys(sound[:32_000]) and not keys(b"\0" * len(sound))  # Too short, or only silence.


# A whole job

class Listener:
    """Names each part after where it starts, so that a transcript shows which parts it was made from."""
    provider, model, version, limits = "offline", "early-fixture", "v1", replace(LIMITS, max_duration_us=5_000_000, max_retries=0)

    def __init__(self, on_call=lambda count: None):
        self.calls, self.on_call = [], on_call

    def transcribe(self, audio):
        self.calls.append(audio.source_start_us)
        self.on_call(len(self.calls))
        middle, end = audio.duration_us / 2e6, audio.duration_us / 1e6
        words = [{"word": f"part{audio.source_start_us // 1000}", "start": middle - .2, "end": middle + .2}]
        assert middle + .2 < end
        return ProviderResponse(json.dumps({"text": words[0]["word"], "language": "english", "words": words}).encode())


CHILD = """
import json, runpy, sys
from yt_dlp import YoutubeDL
info = json.loads(sys.argv.pop())
YoutubeDL.extract_info = lambda self, url, download: info
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@contextmanager
def job(api, tracks, monkeypatch, listener, before=lambda path: None, **options):
    """A job whose download runs in the real child process, against a local server."""
    app, client = api
    monkeypatch.setattr("app.storage.speech_service.GroqTranscriptionProvider", lambda: listener)
    with server(tracks, before) as (address, asked):
        info = {**INFO, "duration": SECONDS, "extractor": "youtube", "webpage_url": URL, "formats": [pieces("sound", address), pieces("picture", address)]}

        def child(args, **options):
            return run_process([*args[:2], "-c", CHILD, *args[2:], json.dumps(info)], **options) if "download_source" in str(args[2]) else run_process(args, **options)
        monkeypatch.setattr(youtube, "run_process", child)
        repository = app.app.state.repository
        created = saved_job(client, include_gameplay=False, include_captions=True, **options)
        yield Worker(repository), repository, created["id"], asked


def step(repository, job_id, name):
    return next(s for s in repository.get_job(job_id).stages if s.name == name)


def transcript(worker, repository, job_id):
    return repository.get_speech_analysis(worker.queue.results(job_id)["transcription"].data["analysis_id"]).transcript


def off(monkeypatch):
    monkeypatch.setenv("CLIPR_TRANSCRIBE_WHILE_DOWNLOADING", "false")
    get_settings.cache_clear()


def test_the_transcription_starts_before_the_picture_has_arrived(api, tracks, monkeypatch):
    heard, waited = threading.Event(), []

    def before(path):
        if path == LAST:  # The last piece comes only after two parts were transcribed.
            waited.append(heard.wait(10))
    listener = Listener(lambda count: heard.set() if count == 2 else None)
    with job(api, tracks, monkeypatch, listener, before) as (worker, repository, job_id, asked):
        assert worker.run_once()
        assert waited == [True], "The picture had to arrive before anything was transcribed."
        assert step(repository, job_id, "import").state == "completed", repository.get_job(job_id).errors
        early = list(listener.calls)
        assert worker.run_once() and step(repository, job_id, "transcription").state == "completed"
        # Every part was asked for exactly once, whether early or in its own step.
        assert len(early) >= 2 and sorted(listener.calls) == PARTS
        text = transcript(worker, repository, job_id).text
        assert not list((repository.store.root / "tmp").iterdir())
    # The same words as when one happens after the other.
    alone = Listener()
    with api[0].app.state.repository.store.attempt() as attempt, server(tracks) as (address, _):
        path = fetch(attempt, [pieces("sound", address), pieces("picture", address)])
        monkeypatch.setenv("CLIPR_KEEP_TRANSCRIPTS_DAYS", "0")
        get_settings.cache_clear()
        from app.storage.asset_service import AssetService
        source = AssetService(repository).import_source_path(path)
        plain = SpeechService(repository, alone).create(source.id)
    assert plain.transcript.text == text and len(alone.calls) == len(listener.calls)


def test_switched_off_one_happens_after_the_other(api, tracks, monkeypatch):
    off(monkeypatch)
    listener = Listener()
    with job(api, tracks, monkeypatch, listener) as (worker, repository, job_id, asked):
        assert worker.run_once() and not listener.calls
        assert asked.index("/picture0.ts") < asked.index("/sound0.ts")
        assert worker.run_once() and listener.calls and step(repository, job_id, "transcription").state == "completed"


@pytest.mark.parametrize("fault", ["limit", "crash", "unreadable"])
def test_a_failed_head_start_harms_nothing(api, tracks, monkeypatch, fault):
    from app.providers.retry import ProviderError
    tried = threading.Event()

    class Failing(Listener):
        def transcribe(self, audio):
            tried.set()
            if self.on_call:
                if fault == "unreadable":
                    return ProviderResponse(b"nonsense")
                raise (ProviderError("transcription_limit", "Used up.", stage="transcription", status=429, retryable=True, retry_after_us=600_000_000)
                       if fault == "limit" else RuntimeError("broken"))
            return super().transcribe(audio)

    failing = Failing()
    with job(api, tracks, monkeypatch, failing, lambda path: tried.wait(20) and None if path == LAST else None) as (worker, repository, job_id, _):
        assert worker.run_once() and tried.is_set()
        assert step(repository, job_id, "import").state == "completed", repository.get_job(job_id).errors
        good = Listener()
        monkeypatch.setattr("app.storage.speech_service.GroqTranscriptionProvider", lambda: good)
        assert worker.run_once() and step(repository, job_id, "transcription").state == "completed"
        assert good.calls and transcript(worker, repository, job_id).text.startswith("part0")


def test_a_cancelled_job_sends_no_more_parts(api, tracks, monkeypatch):
    asked_for = threading.Event()
    listener = Listener(lambda count: (asked_for.set(), time.sleep(1.5)))
    with job(api, tracks, monkeypatch, listener, lambda path: time.sleep(15) if path == LAST else None) as (worker, repository, job_id, _):
        threading.Thread(target=lambda: asked_for.wait(30) and worker.queue.cancel(job_id), daemon=True).start()
        began = time.monotonic()
        assert worker.run_once()
        assert repository.get_job(job_id).state == "cancelled" and len(listener.calls) == 1 and time.monotonic() - began < 14
        assert not list((repository.store.root / "tmp").iterdir())


def test_a_download_that_starts_again_does_not_pay_twice(api, tracks, monkeypatch):
    """The picture is lost after the parts were transcribed. The replies are kept, so the next try asks for nothing."""
    listener, lost = Listener(), []

    def before(path):
        if path == LAST and not lost:
            deadline = time.monotonic() + 20
            while len(listener.calls) < 3 and time.monotonic() < deadline:
                time.sleep(.05)
            lost.append(len(listener.calls))
            time.sleep(.5)
            return 429
    with job(api, tracks, monkeypatch, listener, before) as (worker, repository, job_id, _):
        assert worker.run_once() and step(repository, job_id, "import").state == "waiting_retry" and lost == [len(PARTS)]
        deadline = time.monotonic() + 30
        while step(repository, job_id, "transcription").state != "completed" and time.monotonic() < deadline:
            worker.run_once() or time.sleep(.1)  # The queue tries again by itself after a short pause.
        assert len(step(repository, job_id, "import").attempts) == 2
        assert transcript(worker, repository, job_id) and len(listener.calls) == len(PARTS)


def test_a_pause_for_groq_ends_with_the_download(monkeypatch):
    from app.media.process import process_scope
    from app.providers.pacing import Pacer
    from app.providers.retry import ProviderError
    pacer, stopped = Pacer(1), threading.Event()
    with pacer.turn():
        pass
    def busy(*_, **__):
        raise ProviderError("provider_rate_limited", "Slow down.", stage="transcription", status=429, retryable=True, retry_after_us=30_000_000)
    monkeypatch.setattr("app.storage.speech_service.request_with_retry", busy)  # In a job a refusal comes back at once.
    threading.Timer(.3, stopped.set).start()
    began = time.monotonic()
    with process_scope(stopped):
        with pytest.raises(MediaError, match="cancelled"), pacer.turn():
            pass
        with pytest.raises(MediaError, match="cancelled"):
            SpeechService._ask(None, Listener(), 1_000_000)
    assert time.monotonic() - began < 5


def test_previews_keep_their_place_while_the_sound_is_decoded(repo):
    from app.media import process
    from app.media.process import beside_import
    from app.storage.resource_service import ResourceService, operation
    seen = []

    class Asked(ResourceService):
        def acquire(self, context, resource, key):
            seen.append(resource)
            return super().acquire(context, resource, key)
    import app.storage.resource_service as service
    original, service.ResourceService = service.ResourceService, Asked
    try:
        with operation(repo, "test"):
            run_process([sys.executable, "-c", "pass"])
            with beside_import():
                run_process([sys.executable, "-c", "pass"])
    finally:
        service.ResourceService = original
    assert seen == ["render", "import"]


@pytest.mark.parametrize("change,listens", [({}, True), ({"retained_analysis_id": "a" * 32}, False), ({"transcribe_again": True}, False),
                                            ({"manual_source": True}, False)])
def test_which_jobs_get_a_head_start(change, listens):
    def early(parameters=change, workflow="clip_extraction", stages=("import", "transcription"), **settings):
        plan = SimpleNamespace(workflow=workflow, stages=stages, parameters={"url": URL, **parameters}, versions={"clip_web_notes": "1"})
        work = EarlyWork(SimpleNamespace(claim=SimpleNamespace(plan=plan), queue=SimpleNamespace(settings=replace(get_settings(), **settings))))
        return work.listens, work.looks
    assert early() == (listens, True)
    assert early({}, transcribe_while_downloading=False) == early({}, provider_concurrency=1) == early({}, workflow="analysis") == (False, False)
    assert early({}, keep_transcripts_days=0) == early({}, stages=("import",)) == (False, True)
    assert early({"retained_selection_job_id": "a" * 32}) == (True, False)


# The web lookup

@contextmanager
def searching_job(api, tracks, monkeypatch, look_up, before=lambda path: None):
    for name, value in {"CLIPR_STYLE_CLIPS": "true", "CLIPR_SINGLE_PASS_CLIPS": "true", "CLIPR_TEXT_PROVIDER": "agentrouter", "AGENTROUTER_API_KEY": "offline-placeholder", "CLIPR_AGENTROUTER_TRANSPORT": "codex",
                        "CLIPR_CODEX_BINARY": sys.executable, "CLIPR_AGENTROUTER_MODEL": "gpt-6-luna"}.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    monkeypatch.setattr(api[0], "settings", get_settings())
    monkeypatch.setattr("app.worker.web_notes.look_up", look_up)
    with job(api, tracks, monkeypatch, Listener(), before, clip_style="funny", max_clips=2, min_duration_seconds=1, max_duration_seconds=15) as parts:
        assert "clip_web_notes" in parts[0].queue.plan_for(parts[2]).versions
        yield parts


@pytest.mark.parametrize("answer", [(["Maya hosts the show."], {"status": "found"}), ([], {"status": "failed", "error_code": "provider_timeout"})])
def test_the_web_is_searched_once_while_the_video_downloads(api, tracks, monkeypatch, answer):
    searched, asked_while_downloading, videos = threading.Event(), [], []

    def look_up(context, video):
        videos.append(video)
        searched.set()
        return answer
    with searching_job(api, tracks, monkeypatch, look_up, lambda path: asked_while_downloading.append(searched.wait(10)) if path == LAST else None) as (
            worker, repository, job_id, _):
        assert worker.run_once() and asked_while_downloading == [True]
        saved = worker.queue.results(job_id)["import"].data
        assert videos == [saved["video"]] and saved["video"]["title"] == INFO["title"]
        assert (saved.get("web_notes", []), saved["web_search"]) == answer
        assert worker.run_once() and step(repository, job_id, "transcription").state == "completed"


def test_a_search_that_takes_longer_than_the_download_is_waited_for(api, tracks, monkeypatch):
    from app.media.process import current_cancel
    began, ended = [], []

    def look_up(context, video):
        began.append(time.monotonic())
        cancelled = current_cancel().wait(6)
        ended.append(cancelled)
        return [], {"status": "nothing_found"}
    with searching_job(api, tracks, monkeypatch, look_up) as (worker, repository, job_id, _):
        assert worker.run_once() and step(repository, job_id, "import").state == "completed"
    assert ended == [False] and len(began) == 1


def test_a_failed_import_ends_the_search(api, tracks, monkeypatch):
    from app.media.process import current_cancel
    ended, searching = [], threading.Event()

    def look_up(context, video):
        searching.set()
        ended.append(current_cancel().wait(30))
        raise MediaError("process_cancelled", "Media processing was cancelled.")
    with searching_job(api, tracks, monkeypatch, look_up, lambda path: 404 if path == LAST and searching.wait(10) else None) as (worker, repository, job_id, _):
        began = time.monotonic()
        assert worker.run_once() and repository.get_job(job_id).state == "failed"
        assert ended == [True] and time.monotonic() - began < 25
