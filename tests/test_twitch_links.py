"""Recorded Twitch streams go the same way as YouTube videos, under their own name and without YouTube's cookies."""
from dataclasses import asdict, replace
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.settings import get_settings
from app.domain.youtube import linked_video
from app.media import youtube
from app.media.assets import AssetStore
from app.media.errors import MediaError
from app.media.import_limits import ImportLimits
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.providers.retry import ProviderError
from app.storage.asset_service import AssetService
from app.storage.job_service import JobService
from app.storage.repository import StoreError
from app.worker import clip_evidence
from app.worker.runtime import Worker
from test_clip_posts import SECOND, shop, mp4s, owner
from test_early_speech import pieces, server as site_server
from test_imports import INFO, URL, api, environment, media
from test_part_jobs import CHOSEN, RAW, fail_transcription, imported, saved_draft, submitted
from test_publishing_intake import bind, intake, simulate
from test_publishing_queue import repo, rows
from test_video_length import lengths
from test_video_parts import tracks

TWITCH = "https://www.twitch.tv/videos/2960555530"
PART = TWITCH + "#t=7200-14400"


@pytest.mark.parametrize("link", [
    TWITCH, "https://twitch.tv/videos/2960555530", "http://m.twitch.tv/videos/2960555530/", f" {TWITCH}?t=1h2m3s ",
    TWITCH + "?filter=archives&sort=time", PART])
def test_a_link_to_a_recorded_stream_names_its_site_and_video(link):
    video = linked_video(link)
    assert (video.site, video.name, video.id, video.url) == ("twitch", "Twitch", "2960555530", TWITCH)
    assert youtube.canonical_video_url(link) == TWITCH


@pytest.mark.parametrize("link", ["https://youtu.be/AbCdEfGhI_1?t=60", "https://youtube.com/shorts/AbCdEfGhI_1",
    "https://m.youtube.com/live/AbCdEfGhI_1", "https://music.youtube.com/watch?v=AbCdEfGhI_1&list=PL1", URL + "#t=1-2"])
def test_youtube_links_mean_what_they_did(link):
    video = linked_video(link)
    assert (video.site, video.name, video.id, video.url) == ("youtube", "YouTube", "AbCdEfGhI_1", URL)


@pytest.mark.parametrize("link", [
    "https://www.twitch.tv/monstercat", "https://www.twitch.tv/monstercat/videos", "https://www.twitch.tv/videos/",
    "https://clips.twitch.tv/FaintLightGullWholeWheat", "https://www.twitch.tv/monstercat/clip/FaintLightGullWholeWheat",
    "https://www.twitch.tv/videos/2960555530/extra", "https://www.twitch.tv/videos/0", "https://www.twitch.tv/videos/12a",
    "https://www.twitch.tv/collections/abc", "https://player.twitch.tv/?video=2960555530", "https://www.twitch.tv"])
def test_other_twitch_links_say_what_to_use_instead(link):
    with pytest.raises(StoreError) as caught:
        youtube.canonical_source_link(link)
    assert (caught.value.code, caught.value.status) == ("unsupported_twitch_link", 400)
    assert "https://www.twitch.tv/videos/" in str(caught.value) and "live" in str(caught.value)


@pytest.mark.parametrize("link", [
    "https://someone@www.twitch.tv/videos/2960555530", "https://a:b@twitch.tv/videos/2960555530", "https://www.twitch.tv:443/videos/2960555530",
    "https://twitch.tv.evil.invalid/videos/2960555530", "https://twitch.tv@evil.invalid/videos/2960555530",
    "https://eviltwitch.tv/videos/2960555530", "ftp://www.twitch.tv/videos/2960555530", "https://www.twitch.tv\\videos/2960555530",
    "https://www.twitch.tv/videos/٢٩٦٠", "https://vimeo.com/2960555530", "2960555530", "", None])
def test_links_that_are_not_plainly_one_video_are_refused(link):
    with pytest.raises(StoreError) as caught:
        youtube.canonical_source_link(link)
    assert caught.value.status == 400
    with pytest.raises(StoreError):
        youtube.canonical_youtube_url(TWITCH)  # Where only YouTube will do.


def test_the_details_must_be_of_the_asked_stream():
    info = {"id": "v2960555530", "duration": 5436, "title": "Stream", "is_live": False, "live_status": "was_live"}
    youtube.validate_youtube_metadata(info, TWITCH, ImportLimits())
    for change, code in (({"id": "v2960555531"}, "unsupported_youtube_source"), ({"id": "AbCdEfGhI_1"}, "unsupported_youtube_source"),
                         ({"is_live": True}, "unsupported_live_video"), ({"duration": None}, "unknown_source_duration")):
        with pytest.raises(StoreError) as caught:
            youtube.validate_youtube_metadata({**info, **change}, TWITCH, ImportLimits())
        assert caught.value.code == code and "YouTube" not in str(caught.value)


class Asked(Exception):
    pass


@pytest.fixture
def cookies(environment, monkeypatch, tmp_path):
    path = tmp_path / "cookies.txt"
    path.write_text("# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tprivate\n")
    monkeypatch.setenv("CLIPR_COOKIE_FILE", str(path))
    get_settings.cache_clear()
    assert get_settings().cookie_file == path
    return path


def test_youtube_cookies_never_go_to_another_site(cookies, monkeypatch):
    sent = []

    def child(args, **options):
        sent.append(json.loads(Path(args[-1]).read_text())["cookie_file"])
        raise Asked()
    monkeypatch.setattr(youtube, "run_process", child)

    def ask(url):
        with AssetStore().attempt() as attempt:
            for question in (lambda: youtube.download_into(attempt, url), lambda: youtube.read_details(attempt, url, run=child)):
                with pytest.raises(Asked):
                    question()
    ask(TWITCH)
    ask(URL)
    assert sent == [None, None, str(cookies), str(cookies)]
    cookies.unlink()  # A lost cookie file stops YouTube only.
    with AssetStore().attempt() as attempt:
        with pytest.raises(Asked):
            youtube.download_into(attempt, TWITCH)
        with pytest.raises(StoreError, match="cookie"):
            youtube.download_into(attempt, URL)


@pytest.mark.parametrize("url, given", [(TWITCH, False), (URL, True)])
def test_the_downloader_itself_refuses_cookies_for_another_site(cookies, url, given):
    from tools.download_source import perform
    seen = []

    class Reader:
        def __init__(self, options): seen.append("cookiefile" in options)
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def extract_info(self, link, download): return {"title": "x", "duration": 5, "uploader": "Streamer"}
    perform({"url": url, "details_only": True, "output_template": "x", "ffmpeg": "ffmpeg", "cookie_file": str(cookies),
             "limits": asdict(ImportLimits())}, factory=Reader)
    assert seen == [given]


def test_a_part_of_a_stream_keeps_its_own_sound_and_the_name_of_the_streamer(environment, tracks):
    """Twitch offers picture and sound together, names no `channel`, and lists small preview pictures beside the video."""
    import yt_dlp
    from tools.download_source import perform
    run_process([binary("ffmpeg"), "-v", "error", "-y", "-i", str(tracks / "picture.m3u8"), "-i", str(tracks / "sound.m3u8"), "-c", "copy",
                 "-f", "hls", "-hls_time", "4", "-hls_playlist_type", "vod", str(tracks / "both.m3u8")])
    with AssetStore().attempt() as attempt, site_server(tracks) as (address, asked):
        formats = [{"format_id": "sb0", "ext": "mhtml", "protocol": "mhtml", "vcodec": "none", "acodec": "none", "url": address + "/x.jpg"},
                   pieces("sound", address, format_id="Audio_Only"), pieces("picture", address, url=address + "/both.m3u8", acodec="aac")]

        class Local(yt_dlp.YoutubeDL):
            def extract_info(self, url, download):
                return {"id": "v2960555530", "title": "Stream", "duration": 60, "uploader": "Streamer", "is_live": False,
                        "extractor": "twitch:vod", "webpage_url": url, "formats": formats}
        details, sound = attempt.directory / "details.json", attempt.directory / "early.mka"
        result = perform({"url": TWITCH, "output_template": str(attempt.directory / "source.%(ext)s"), "ffmpeg": binary("ffmpeg"),
                          "limits": asdict(replace(ImportLimits(), full_hd_only=True)), "part": [21, 47], "pieces": 4,
                          "details_path": str(details), "sound_path": str(sound)}, factory=Local)
        found = probe_media(result["filepath"], required=("video", "audio"))
        assert result["metadata"]["part"] == pytest.approx({"start": 20, "end": 48, "video_duration": 60}, abs=.1)
        assert found.duration_us / SECOND == pytest.approx(28, abs=.3)
        assert result["metadata"]["channel"] == "Streamer" == json.loads(details.read_text())["channel"]
        assert not sound.exists() and not [path for path in asked if path.startswith("/sound")]


def refusal(kind):
    from yt_dlp.networking.exceptions import HTTPError
    from yt_dlp.utils import DownloadError, ExtractorError
    import io
    from yt_dlp.networking import Response
    if kind == "missing":
        inner = ExtractorError("Video 2960555530 does not exist", expected=True)
    else:
        # As yt-dlp raises it: the refusal with its HTTP status is still in the background.
        inner = ExtractorError("You must be logged into an account that has access to this subscriber-only content. Use --cookies", expected=True)
        inner.__context__ = ExtractorError("Unable to download", cause=HTTPError(Response(io.BytesIO(b""), TWITCH, {}, status=403)))
    return DownloadError("ERROR: " + str(inner), exc_info=(ExtractorError, inner, None))


@pytest.mark.parametrize("kind, code, words", [("subscribers", "provider_subscribers_only", "only for subscribers"),
                                               ("missing", "provider_source_unavailable", "Check that the link opens")])
def test_a_refused_stream_fails_with_a_clear_message(api, monkeypatch, kind, code, words):
    from tools import download_source
    app, client = api
    tries = []

    def child(args, **options):
        tries.append(args)
        monkeypatch.setattr("sys.argv", args[2:])
        assert download_source.main() == 1
        raise MediaError("process_failed", "Downloader exited")

    def refused(payload):
        raise refusal(kind)
    monkeypatch.setattr(download_source, "perform", refused)
    monkeypatch.setattr(youtube, "run_process", child)
    repo = app.app.state.repository
    job = JobService(repo).submit_creation("clip_extraction", {"url": TWITCH})
    assert Worker(repo).run_once()
    error = repo.get_job(job.id).errors[-1]
    assert error.code == code and words in error.message and "Twitch" in error.message and "YouTube" not in error.message
    assert repo.get_job(job.id).state == "failed" and len(tries) == 1


def test_after_a_refusal_only_that_site_is_asked_more_slowly(environment, monkeypatch):
    monkeypatch.setattr(youtube, "_careful_until", {})
    monkeypatch.setattr(youtube, "get_settings", lambda: replace(get_settings(), youtube_pieces=4))
    asked = []

    def download(attempt, url, *, pieces=1, **_):
        asked.append(pieces)
        if len(asked) == 1:
            raise ProviderError("provider_access_denied", "x", stage="import", status=403)
        path = Path(attempt.path(".mp4"))
        path.write_bytes(b"x")
        return path, {}, url
    monkeypatch.setattr(youtube, "download_into", download)
    with AssetStore().attempt() as attempt:
        youtube.download_with_retry(attempt, TWITCH, limits=ImportLimits(), started=youtube.time.monotonic())
    assert asked == [4, 1] and (youtube.pieces_at_once("twitch"), youtube.pieces_at_once("youtube")) == (1, 4)


@pytest.fixture
def server(api, media, monkeypatch):
    """A pretend site with a long video. It gives the asked part, which begins four seconds early."""
    app, client = api
    asked = []

    def download(attempt, url, *, part=None, **limits):
        asked.append((url, part))
        path = Path(attempt.path(".mp4"))
        shutil.copyfile(media / "landscape_audio.mp4", path)
        info = {**INFO, "title": "A Twitch Stream", "channel": "Streamer"}
        return path, {**info, **({"part": {"start": part[0] - 4.0, "end": float(part[1]), "video_duration": 20_000.0}} if part else {})}, url
    monkeypatch.setattr(youtube, "download_with_retry", download)
    return SimpleNamespace(client=client, repo=app.app.state.repository, worker=Worker(app.app.state.repository), asked=asked)


def test_a_job_on_a_part_of_a_stream_is_saved_under_twitch_and_retried_from_there(server):
    project, revision = saved_draft(server, url=TWITCH + "?t=1h", **CHOSEN)
    job = imported(server, project, revision)
    result = server.worker.queue.results(job)["import"]
    source = server.repo.get_asset(result.data["source_asset_id"])
    assert server.asked == [(TWITCH, (7200, 14400))]
    assert (source.provenance.provider, source.provenance.source_identity) == ("twitch", PART)
    assert result.data["part"]["start_us"] == 7196 * SECOND
    fail_transcription(server, job)
    again = imported(server, project, server.repo.get_job(job).revision, "again", source_job_id=job)
    assert server.worker.queue.results(again)["import"].data == result.data and len(server.asked) == 1
    # The same number at another site is another video.
    assert server.repo.saved_youtube_source_ids(PART) == [source.id] and not server.repo.saved_youtube_source_ids(TWITCH)


def test_the_title_and_the_streamer_are_kept_for_the_choice_of_clips(server):
    service = AssetService(server.repo)
    service.import_youtube(PART)
    assert (service.video_details["title"], service.video_details["channel"]) == ("A Twitch Stream", "Streamer")


def test_the_running_job_names_its_site(server):
    for number, (url, name) in enumerate([(TWITCH, "Twitch"), (URL, "YouTube")]):
        job = submitted(server, *saved_draft(server, url=url), key=f"named-{number}").json()["id"]
        claim = server.worker.queue.claim("a" * 32)
        assert claim.job.id == job
        assert server.client.get(f"/status/{job}").json()["message"] == f"Downloading video from {name}."
        server.worker.queue.fail(claim, MediaError("fixture_failure", "Stopped", retryable=False))


def test_an_upload_can_replace_a_stream_that_could_not_be_downloaded(server, media, monkeypatch):
    def refused(*args, **kwargs):
        raise ProviderError("provider_subscribers_only", "This Twitch recording is only for subscribers.", stage="import")
    monkeypatch.setattr(youtube, "download_with_retry", refused)
    project, revision = saved_draft(server, url=TWITCH, part_start_seconds=7200, part_end_seconds=7202)
    job = imported(server, project, revision)
    upload = server.client.post(f"/api/v1/jobs/{job}/source-upload", content=(media / "landscape_audio.mp4").read_bytes(), headers=RAW)
    assert upload.status_code == 201 and upload.json()["provenance"]["source_identity"] == TWITCH + "#t=7200-7202"
    again = imported(server, project, server.repo.get_job(job).revision, "upload", source_job_id=job, replacement_asset_id=upload.json()["id"])
    assert server.worker.queue.results(again)["import"].data["source_asset_id"] == upload.json()["id"]


def test_comments_and_replay_stay_with_youtube(server):
    source = AssetService(server.repo).import_youtube(TWITCH)
    context = SimpleNamespace(repository=server.repo, check=lambda: None)
    for adapter in ("youtube_comments", "youtube_replay", "youtube_chat"):
        assert clip_evidence.collect_adapter(context, source, adapter, supplied=True) == {"status": "unsupported_source"}


def test_wikimedia_is_not_asked_for_a_stream(server, monkeypatch):
    monkeypatch.setenv("CLIPR_YOUTUBE_COMMONS_FALLBACK", "true")
    get_settings.cache_clear()

    def refused(*args, **kwargs):
        raise ProviderError("provider_verification_required", "x", stage="import")
    monkeypatch.setattr(youtube, "download_with_retry", refused)
    monkeypatch.setattr(youtube, "download_commons_copy", lambda *_: pytest.fail("Wikimedia was asked"))
    with pytest.raises(ProviderError):
        AssetService(server.repo).import_youtube(TWITCH)


def test_the_length_of_a_stream_is_asked_at_its_own_address(lengths):
    assert lengths.length(TWITCH + "?t=5s").json()["duration_seconds"] == 20_703
    assert lengths.questions == [TWITCH]
    assert lengths.length("https://www.twitch.tv/monstercat").json()["error"]["code"] == "unsupported_twitch_link"


def test_the_original_of_another_video_is_never_used_for_a_stream(intake, repo):
    bind(repo)
    project, request = simulate(repo, "stream", url=TWITCH)
    jobs = JobService(repo, publishing_owner="owner", publishing_simulation=True)
    with pytest.raises(StoreError) as error:
        jobs.submit_saved_creation(project, request)
    assert error.value.code == "publishing_original_required"
    entry = intake.enqueue("owner", project, request)
    assert intake.promote_next() is None and intake.get("owner", entry.sequence).state == "needs_original"


def test_a_clip_of_a_stream_can_be_posted_by_hand(shop, repo):
    from app.storage import tables as t
    _, job, (clip, *_) = shop.job([(10, 40), (50, 80), (90, 120)], key="stream", url=PART)
    assert not shop.check(job, clip)["similar"]
    assert shop.post(job, clip).status_code == 202
    post, = rows(repo, t.clip_posts)
    assert post.video_id == "twitch:" + TWITCH.rsplit("/", 1)[1] and (post.start_us, post.end_us) == (7210 * SECOND, 7240 * SECOND)


def test_the_public_page_still_takes_youtube_only(environment, monkeypatch):
    from app.beta.site import Submission, youtube_only
    assert youtube_only(Submission(youtube_url="https://youtu.be/AbCdEfGhI_1", submission_id="a" * 32)) == "https://youtu.be/AbCdEfGhI_1"
    with pytest.raises(StoreError):
        youtube_only(Submission(youtube_url=TWITCH, submission_id="a" * 32))
