"""Recorded Kick streams go the same way as Twitch streams. Their address also names the channel."""
from dataclasses import asdict, replace
import io
import json
from types import SimpleNamespace

import pytest

from app.domain.youtube import linked_video
from app.media import youtube
from app.media.assets import AssetStore
from app.media.import_limits import ImportLimits
from app.media.probe import binary, probe_media
from app.providers.retry import ProviderError
from app.storage.asset_service import AssetService
from app.storage.job_service import JobService
from app.storage.repository import StoreError
from app.worker import clip_evidence
from test_clip_posts import SECOND
from test_early_speech import pieces, server as site_server
from test_imports import URL, api, environment, media
from test_part_jobs import CHOSEN, fail_transcription, imported, saved_draft, submitted
from test_publishing_intake import bind, intake, simulate
from test_publishing_queue import repo
from test_twitch_links import TWITCH, cookies, server
from test_video_length import lengths
from test_video_parts import tracks

VIDEO = "01a2c408-c5d8-7399-a5ae-94aa744f8f2f"
KICK = f"https://kick.com/xqc/videos/{VIDEO}"
PART = KICK + "#t=7200-14400"


@pytest.mark.parametrize("link", [KICK, f"http://www.kick.com/xQc/videos/{VIDEO}/", f" {KICK}?t=60 ", f"https://kick.com/xqc/videos/{VIDEO.upper()}", PART])
def test_a_link_to_a_recorded_stream_names_its_site_and_video(link):
    video = linked_video(link)
    assert (video.site, video.name, video.id, video.reported_id, video.url) == ("kick", "Kick", VIDEO, VIDEO, KICK)
    assert youtube.canonical_video_url(link) == KICK


def test_the_channel_stays_in_the_address():
    assert linked_video(f"https://kick.com/A-Log_Burner1/videos/{VIDEO}").url == f"https://kick.com/a-log_burner1/videos/{VIDEO}"


@pytest.mark.parametrize("link", [
    "https://kick.com/xqc", "https://kick.com/xqc/videos", "https://kick.com/xqc/videos/", "https://kick.com", f"https://kick.com/video/{VIDEO}",
    "https://kick.com/xqc/clips/clip_01GYXVB5Y8PWAPWCWMSBCFB05X", "https://kick.com/xqc?clip=clip_01GYXVB5Y8PWAPWCWMSBCFB05X",
    f"{KICK}/extra", f"{KICK}0", "https://kick.com/xqc/videos/123", f"https://player.kick.com/xqc/videos/{VIDEO}", f"https://kick.com/x%2Fy/videos/{VIDEO}"])
def test_other_kick_links_say_what_to_use_instead(link):
    with pytest.raises(StoreError) as caught:
        youtube.canonical_source_link(link)
    assert (caught.value.code, caught.value.status) == ("unsupported_kick_link", 400)
    assert "https://kick.com/channel/videos/" in str(caught.value) and "live" in str(caught.value) and "Twitch" not in str(caught.value)


@pytest.mark.parametrize("link", [
    KICK.replace("//", "//someone@"), KICK.replace("//", "//a:b@"), KICK.replace(".com", ".com:443"), KICK.replace(".com", ".com.evil.invalid"),
    KICK.replace("//", "//evil"), KICK.replace("https", "ftp"), KICK.replace("/videos", "\\videos")])
def test_links_that_are_not_plainly_one_video_are_refused(link):
    with pytest.raises(StoreError) as caught:
        youtube.canonical_source_link(link)
    assert caught.value.status == 400
    with pytest.raises(StoreError):
        youtube.canonical_youtube_url(KICK)


def test_youtube_cookies_never_go_to_kick(cookies, monkeypatch):
    from tools.download_source import perform
    sent, given = [], []

    class Asked(Exception):
        pass

    def child(args, **options):
        with open(args[-1]) as file:
            sent.append(json.load(file)["cookie_file"])
        raise Asked()
    monkeypatch.setattr(youtube, "run_process", child)
    with AssetStore().attempt() as attempt:
        for question in (lambda: youtube.download_into(attempt, KICK), lambda: youtube.read_details(attempt, KICK, run=child)):
            with pytest.raises(Asked):
                question()

    class Reader:
        def __init__(self, options): given.append("cookiefile" in options)
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def extract_info(self, link, download): return {"id": VIDEO, "title": "x", "duration": 5}
    perform({"url": KICK, "details_only": True, "output_template": "x", "ffmpeg": "ffmpeg", "cookie_file": str(cookies),
             "limits": asdict(ImportLimits())}, factory=Reader)
    assert sent == [None, None] and given == [False]


def test_the_package_that_kick_needs_is_installed_and_yt_dlp_accepts_it():
    import yt_dlp
    from yt_dlp.networking.impersonate import ImpersonateTarget
    with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
        assert ydl._impersonate_target_available(ImpersonateTarget())


RECORD = {"id": VIDEO, "title": "An old stream", "duration": 60, "is_live": False, "status": "public", "channel": {"username": "Streamer", "slug": "xqc"}}


def kick(formats=(), *, listed=False, record=RECORD, asked=None):
    """yt-dlp as it answers for Kick. Without `listed`, the channel's list of its newest videos leaves this one out."""
    import yt_dlp
    from yt_dlp.networking import Response
    from yt_dlp.networking.exceptions import HTTPError

    class Local(yt_dlp.YoutubeDL):
        def extract_info(self, url, download):
            info = {"id": VIDEO, "channel_id": "668", "extractor": "kick:vod", "webpage_url": url, "formats": list(formats), "availability": None}
            return {**info, "title": "A listed stream", "duration": 60, "is_live": False, "channel": "Streamer"} if listed else info

        def urlopen(self, request):
            if "web.kick.com" not in (address := getattr(request, "url", request)):
                return super().urlopen(request)
            if asked is not None:
                asked.append((address, request.extensions))
            if record is None:
                raise HTTPError(Response(io.BytesIO(b"{}"), address, {}, status=404))
            return Response(io.BytesIO(json.dumps({"data": record}).encode()), address, {})
    return Local


def details(factory):
    from tools.download_source import perform
    return perform({"url": KICK, "details_only": True, "output_template": "x", "ffmpeg": "ffmpeg", "limits": asdict(ImportLimits())}, factory=factory)["metadata"]


def test_an_older_recording_that_the_channel_no_longer_lists_still_has_its_title_and_length():
    asked = []
    assert details(kick(asked=asked)) == {"title": "An old stream", "channel": "Streamer", "duration": 60, "live": False}
    (address, extensions), = asked
    assert address == f"https://web.kick.com/api/v1/channels/668/videos/{VIDEO}" and "impersonate" in extensions


def test_a_listed_recording_needs_no_second_question():
    asked = []
    assert details(kick(listed=True, asked=asked))["title"] == "A listed stream" and not asked


@pytest.mark.parametrize("record, live", [({**RECORD, "is_live": True, "duration": 0}, True), (None, False), ({**RECORD, "id": "another"}, False), ({}, False)])
def test_without_an_answer_about_an_older_recording_its_length_stays_unknown(record, live):
    found = details(kick(record=record))
    assert not found["duration"] and found["live"] is live


@pytest.mark.parametrize("listed", [True, False])
def test_a_part_of_a_stream_is_downloaded(environment, tracks, listed):
    from test_video_parts import run_process
    from tools.download_source import perform
    run_process([binary("ffmpeg"), "-v", "error", "-y", "-i", str(tracks / "picture.m3u8"), "-i", str(tracks / "sound.m3u8"), "-c", "copy",
                 "-f", "hls", "-hls_time", "4", "-hls_playlist_type", "event", str(tracks / "both.m3u8")])
    with AssetStore().attempt() as attempt, site_server(tracks) as (address, _):
        formats = [pieces("picture", address, url=address + "/both.m3u8", acodec="aac")]
        early = attempt.directory / "details.json"
        result = perform({"url": KICK, "output_template": str(attempt.directory / "source.%(ext)s"), "ffmpeg": binary("ffmpeg"),
                          "limits": asdict(replace(ImportLimits(), full_hd_only=True)), "part": [21, 47], "pieces": 4,
                          "details_path": str(early)}, factory=kick(formats, listed=listed))
        found = probe_media(result["filepath"], required=("video", "audio"))
        assert found.duration_us / SECOND == pytest.approx(28, abs=.3)
        assert result["metadata"]["part"] == pytest.approx({"start": 20, "end": 48, "video_duration": 60}, abs=.1)
        assert result["metadata"]["channel"] == "Streamer" == json.loads(early.read_text())["channel"]
        assert result["metadata"]["title"] == ("A listed stream" if listed else "An old stream")
        youtube.validate_youtube_metadata(result["metadata"], KICK, ImportLimits())


@pytest.mark.parametrize("address, status, code, words", [
    ("https://web.kick.com/api/v1/channels/668/me", 403, "provider_subscribers_only", "only for subscribers"),
    (f"https://web.kick.com/api/v1/stream/{VIDEO}/playback", 403, "provider_authentication", "denied the import"),
    (None, None, "provider_source_unavailable", "Check that the link opens")])
def test_a_refusal_by_kick_has_a_clear_message(address, status, code, words):
    from tools.download_source import youtube_failure
    from yt_dlp.networking import Response
    from yt_dlp.networking.exceptions import HTTPError
    from yt_dlp.utils import DownloadError, ExtractorError
    if address:
        inner = ExtractorError("Unable to download JSON metadata", cause=HTTPError(Response(io.BytesIO(b""), address, {}, status=status)))
    else:
        inner = ExtractorError("NOT_FOUND: Requested resource not found", expected=True)
    failure = youtube_failure(DownloadError("ERROR: " + str(inner), exc_info=(ExtractorError, inner, None)), site="Kick")
    assert failure.code == code and words in str(failure) and "Kick" in str(failure) and "YouTube" not in str(failure)
    assert not failure.retryable


def test_a_job_on_a_part_of_a_stream_is_saved_under_kick_and_retried_from_there(server):
    project, revision = saved_draft(server, url=KICK + "?t=1h", **CHOSEN)
    job = imported(server, project, revision)
    result = server.worker.queue.results(job)["import"]
    source = server.repo.get_asset(result.data["source_asset_id"])
    assert server.asked == [(KICK, (7200, 14400))]
    assert (source.provenance.provider, source.provenance.source_identity) == ("kick", PART)
    fail_transcription(server, job)
    again = imported(server, project, server.repo.get_job(job).revision, "again", source_job_id=job)
    assert server.worker.queue.results(again)["import"].data == result.data and len(server.asked) == 1
    assert server.repo.saved_youtube_source_ids(PART) == [source.id] and not server.repo.saved_youtube_source_ids(KICK)


def test_the_running_job_names_its_site(server):
    job = submitted(server, *saved_draft(server, url=KICK)).json()["id"]
    assert server.worker.queue.claim("a" * 32).job.id == job
    assert server.client.get(f"/status/{job}").json()["message"] == "Downloading video from Kick."


def test_comments_and_replay_stay_with_youtube(server):
    source = AssetService(server.repo).import_youtube(KICK)
    context = SimpleNamespace(repository=server.repo, check=lambda: None)
    for adapter in ("youtube_comments", "youtube_replay", "youtube_chat"):
        assert clip_evidence.collect_adapter(context, source, adapter, supplied=True) == {"status": "unsupported_source"}


def test_the_length_of_a_stream_is_asked_at_its_own_address(lengths):
    assert lengths.length(KICK + "?t=5s").json()["duration_seconds"] == 20_703
    assert lengths.questions == [KICK]
    assert lengths.length("https://kick.com/xqc").json()["error"]["code"] == "unsupported_kick_link"


def test_the_original_of_another_video_is_never_used_for_a_stream(intake, repo):
    bind(repo)
    project, request = simulate(repo, "stream", url=KICK)
    jobs = JobService(repo, publishing_owner="owner", publishing_simulation=True)
    with pytest.raises(StoreError) as error:
        jobs.submit_saved_creation(project, request)
    assert error.value.code == "publishing_original_required"
    entry = intake.enqueue("owner", project, request)
    assert intake.promote_next() is None and intake.get("owner", entry.sequence).state == "needs_original"


def test_the_public_page_still_takes_youtube_only(environment):
    from app.beta.site import Submission, youtube_only
    with pytest.raises(StoreError):
        youtube_only(Submission(youtube_url=KICK, submission_id="a" * 32))
