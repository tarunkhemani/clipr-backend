"""Only the chosen part of a long video is downloaded."""
from dataclasses import asdict, replace
import json

import numpy as np
import pytest

from app.media import youtube
from app.media.assets import AssetStore
from app.media.errors import MediaError
from app.media.import_limits import ImportLimits
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.media.video_parts import check_part, shorten
from test_early_speech import pieces, server
from test_imports import INFO, URL, environment

SECONDS = 60
SIGNALS = range(5, SECONDS, 10)  # A white picture and a tone start together, and last half a second.
SITE = "https://media.example/video/list.m3u8"


@pytest.fixture(scope="module")
def tracks(tmp_path_factory):
    """Sound in pieces of three seconds and a picture in pieces of four, so that they never begin together."""
    folder = tmp_path_factory.mktemp("part-tracks")
    now = "lt(mod({0}+5\\,10)\\,0.5)"
    picture = ["-f", "lavfi", "-i", f"color=black:s=160x90:r=10:d={SECONDS},drawbox=c=white:t=fill:enable='{now.format('t')}'",
               "-c:v", "libx264", "-preset", "ultrafast", "-g", "10", "-pix_fmt", "yuv420p"]
    sound = ["-f", "lavfi", "-i", f"aevalsrc='{now.format('t')}*sin(880*2*PI*t)':s=44100:d={SECONDS}", "-c:a", "aac"]
    for name, made, length in (("sound", sound, 3), ("picture", picture, 4)):
        run_process([binary("ffmpeg"), "-v", "error", *made, "-f", "hls", "-hls_time", str(length), "-hls_playlist_type", "vod",
                     str(folder / f"{name}.m3u8")])
    return folder


def fetch(attempt, formats, part, *, limits=ImportLimits(), duration=SECONDS, **options):
    import yt_dlp
    from tools.download_source import perform

    class Local(yt_dlp.YoutubeDL):
        def extract_info(self, url, download):
            return {**INFO, "duration": duration, "extractor": "youtube", "webpage_url": URL, "formats": formats}
    return perform({"url": URL, "output_template": str(attempt.directory / "source.%(ext)s"), "ffmpeg": binary("ffmpeg"),
                    "limits": asdict(limits), "part": part, **options}, factory=Local)


def raw(path, *options):
    target = str(path) + ".raw"
    run_process([binary("ffmpeg"), "-v", "error", "-y", "-i", str(path), *options, target])
    return target


def starts(on, rate):
    return [round(i / rate, 2) for i in np.flatnonzero(on & ~np.r_[False, on[:-1]])]


def tones(path):
    sound = np.fromfile(raw(path, "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0", "-ar", "8000", "-ac", "1", "-f", "s16le"), "<i2")
    level = np.abs(sound[:len(sound) // 80 * 80].reshape(-1, 80).astype(float)).max(axis=1)
    return starts(level > 6000, 100)


def flashes(path):
    picture = np.fromfile(raw(path, "-map", "0:v:0", "-vf", "fps=10:start_time=0,scale=1:1", "-pix_fmt", "gray", "-f", "rawvideo"), "u1")
    return starts(picture > 128, 10)


@pytest.mark.parametrize("at_once", [1, 4])
@pytest.mark.parametrize("start, end, begins", [(21, 47, 20), (0, 13, 0), (43, 60, 40)])
def test_a_part_has_its_own_pieces_and_its_sound_in_step(environment, tracks, start, end, begins, at_once):
    with AssetStore().attempt() as attempt, server(tracks) as (address, asked):
        result = fetch(attempt, [pieces("sound", address), pieces("picture", address)], [start, end], pieces=at_once)
        path = result["filepath"]
        seen, heard = flashes(path), tones(path)
        length = probe_media(path, required=("video", "audio")).duration_us / 1_000_000
    expected = [at - begins for at in SIGNALS if begins <= at < end]
    assert len(expected) > 0 and seen == pytest.approx(expected, abs=.11) and heard == pytest.approx(expected, abs=.06)
    assert length == pytest.approx(end - begins, abs=.2)
    assert result["metadata"]["part"] == pytest.approx({"start": begins, "end": end, "video_duration": SECONDS}, abs=.01)
    assert result["metadata"]["duration"] == pytest.approx(end - begins, abs=.01)
    pictures = [name for name in asked if name.startswith("/picture") and name.endswith(".ts")]
    assert sorted(pictures) == sorted(f"/picture{i}.ts" for i in range(begins // 4, -(-end // 4)))
    assert "/sound0.ts" not in asked or start == 0


def test_a_stream_with_its_own_sound_keeps_whole_pieces_within_the_limit(environment, tracks):
    """As Twitch offers it. Nothing is joined afterwards, so the part ends with a piece."""
    run_process([binary("ffmpeg"), "-v", "error", "-y", "-i", str(tracks / "picture.m3u8"), "-i", str(tracks / "sound.m3u8"), "-c", "copy",
                 "-f", "hls", "-hls_time", "4", "-hls_playlist_type", "vod", str(tracks / "both.m3u8")])
    for longest, end in ((7200, 48), (27, 44)):
        with AssetStore().attempt() as attempt, server(tracks) as (address, _):
            result = fetch(attempt, [pieces("picture", address, url=address + "/both.m3u8", acodec="aac")], [21, 47],
                           limits=replace(ImportLimits(), max_duration_seconds=longest))
            assert result["metadata"]["part"] == pytest.approx({"start": 20, "end": end, "video_duration": SECONDS}, abs=.1)
            assert flashes(result["filepath"]) == pytest.approx([5, 15], abs=.11) or longest == 7200
            assert tones(result["filepath"])[:2] == pytest.approx([5, 15], abs=.1)
            assert probe_media(result["filepath"], required=("video", "audio")).duration_us <= longest * 1_000_000


@pytest.mark.parametrize("part, begins, end", [([21, 47], 20, 48), ([0, 13], 0, 16)])
def test_a_stream_in_mp4_pieces_does_not_keep_the_clock_of_the_stream(environment, tracks, part, begins, end):
    """Twitch's newer streams. Their pieces carry the stream's own time, which once counted as the length of the part."""
    run_process([binary("ffmpeg"), "-v", "error", "-y", "-i", str(tracks / "picture.m3u8"), "-i", str(tracks / "sound.m3u8"), "-c", "copy",
                 "-bsf:a", "aac_adtstoasc", "-output_ts_offset", "62", "-f", "hls", "-hls_segment_type", "fmp4", "-hls_fmp4_init_filename", "clock-init.mp4",
                 "-hls_time", "4", "-hls_playlist_type", "vod", (tracks / "clock.m3u8").as_posix()])
    with AssetStore().attempt() as attempt, server(tracks) as (address, _):
        result = fetch(attempt, [pieces("picture", address, url=address + "/clock.m3u8", acodec="aac")], part,
                       limits=replace(ImportLimits(), max_duration_seconds=30))
        file = probe_media(result["filepath"], required=("video", "audio"))
        expected = [at - begins for at in SIGNALS if begins <= at < end]
        assert flashes(result["filepath"]) == pytest.approx(expected, abs=.11) and tones(result["filepath"]) == pytest.approx(expected, abs=.1)
        assert not list(attempt.directory.glob("clock-*"))
    assert file.duration_us == pytest.approx((end - begins) * 1_000_000, abs=200_000) and file.start_us < 200_000
    assert result["metadata"]["part"] == pytest.approx({"start": begins, "end": end, "video_duration": SECONDS}, abs=.1)


def test_the_early_copy_of_the_sound_matches_the_finished_part(environment, tracks):
    with AssetStore().attempt() as attempt, server(tracks) as (address, _):
        copy = attempt.directory / "copy.mka"
        result = fetch(attempt, [pieces("sound", address), pieces("picture", address)], [21, 47], sound_path=str(copy))
        assert tones(copy) == pytest.approx(tones(result["filepath"]), abs=.02)
        early, late = (np.fromfile(raw(path, "-map", "0:a:0", "-ar", "16000", "-ac", "1", "-f", "s16le"), "<i2") for path in (copy, result["filepath"]))
        assert len(early) == len(late) and np.array_equal(early, late)


def test_the_limits_count_the_part_and_not_the_video(environment, tracks):
    day = 100_000
    limits = replace(ImportLimits(), max_duration_seconds=30, max_bytes=20_000_000)
    with AssetStore().attempt() as attempt, server(tracks) as (address, _):
        # The whole video would be too long and too large.
        formats = [pieces("sound", address, filesize_approx=day * 10_000), pieces("picture", address, filesize_approx=day * 90_000)]
        result = fetch(attempt, formats, [21, 51], limits=limits, duration=day)
        assert probe_media(result["filepath"], required=("video", "audio")).duration_us <= 30_000_000
        assert result["metadata"]["part"] == pytest.approx({"start": 20, "end": 49.9, "video_duration": day}, abs=.01)
    for part, change, code in (([10, 41], {}, "import_too_long"), ([10, 40], {"max_bytes": 100_000}, "youtube_format_unavailable")):
        with AssetStore().attempt() as attempt, server(tracks) as (address, asked):
            formats = [pieces("sound", address, filesize_approx=day * 10_000), pieces("picture", address, filesize_approx=day * 90_000)]
            with pytest.raises(MediaError) as caught:
                fetch(attempt, formats, part, limits=replace(limits, full_hd_only=True, **change), duration=day)
            assert caught.value.code == code and not asked


@pytest.mark.parametrize("part, code", [([60, 70], "import_part_outside_video"), ([50, 62], "import_part_outside_video"),
                                        ([30, 30], "import_part_invalid"), ([-5, 30], "import_part_invalid")])
def test_a_part_outside_the_video_is_refused_before_the_download(environment, tracks, part, code):
    with AssetStore().attempt() as attempt, server(tracks) as (address, asked):
        with pytest.raises(MediaError) as caught:
            fetch(attempt, [pieces("sound", address), pieces("picture", address)], part)
        assert caught.value.code == code and not asked
    assert check_part(50, 60.6, 60) == (50, 60)


def test_a_part_is_never_fetched_from_direct_streams(environment, tracks):
    with AssetStore().attempt() as attempt, server(tracks) as (address, asked):
        direct = [pieces("sound", address), pieces("picture", address, protocol="https", url=address + "/large.mp4")]
        with pytest.raises(MediaError) as caught:
            fetch(attempt, direct, [21, 47])
        assert caught.value.code == "youtube_format_unavailable" and not asked


@pytest.mark.parametrize("without", ["playlists", "refused"])
def test_when_cookies_bring_no_playlists_the_part_is_asked_for_without_them(environment, tracks, tmp_path, without):
    import yt_dlp
    from tools.download_source import perform
    cookies, asked_with = tmp_path / "cookies.txt", []
    cookies.write_text("# Netscape HTTP Cookie File\n", "utf8")
    with AssetStore().attempt() as attempt, server(tracks) as (address, asked):
        class Local(yt_dlp.YoutubeDL):
            def extract_info(self, url, download):
                asked_with.append(bool(self.params.get("cookiefile")))
                if not asked_with[-1] and without == "refused":
                    raise yt_dlp.utils.ExtractorError("Sign in to confirm you're not a bot", expected=True)
                direct = {"protocol": "https", "url": address + "/large.mp4"} if asked_with[-1] else {}
                return {**INFO, "duration": SECONDS, "extractor": "youtube", "webpage_url": URL,
                        "formats": [pieces("sound", address, **direct), pieces("picture", address, **direct)]}
        payload = {"url": URL, "output_template": str(attempt.directory / "source.%(ext)s"), "ffmpeg": binary("ffmpeg"),
                   "limits": asdict(ImportLimits()), "part": [21, 47], "cookie_file": str(cookies)}
        if without == "refused":
            with pytest.raises(MediaError) as caught:
                perform(payload, factory=Local)
            assert caught.value.code == "youtube_format_unavailable"
        else:
            assert perform(payload, factory=Local)["metadata"]["part"]["start"] == pytest.approx(20, abs=.01)
        assert asked_with == [True, False] and "/large.mp4" not in asked


def test_a_playlist_that_ends_early_or_is_refused_names_the_problem(environment, tracks):
    with AssetStore().attempt() as attempt, server(tracks) as (address, _):
        with pytest.raises(MediaError) as caught:
            fetch(attempt, [pieces("sound", address), pieces("picture", address)], [200, 220], duration=300)
        assert caught.value.code == "import_part_unavailable"
    with AssetStore().attempt() as attempt, server(tracks, lambda path: 403 if path == "/picture.m3u8" else None) as (address, _):
        with pytest.raises(MediaError) as caught:
            fetch(attempt, [pieces("sound", address), pieces("picture", address)], [21, 47])
        assert caught.value.status_code == 403


def test_the_parent_sends_the_part_and_checks_the_answer(environment, tracks, monkeypatch):
    sent = []
    def child(args, **_):
        from pathlib import Path
        request = json.loads(Path(args[-1]).read_text("utf8"))
        sent.append(request.get("part"))
        path = Path(request["output_template"].replace("%(ext)s", "mp4"))
        path.write_bytes(b"video")
        answer = {**INFO, "duration": 26.0, "part": {"start": 20.0, "end": 47.0, "video_duration": 60}}
        if request.get("part") != [21, 47]:
            del answer["part"]
        Path(request["result_path"]).write_text(json.dumps({"filepath": str(path), "metadata": answer}), "utf8")
    monkeypatch.setattr(youtube, "run_process", child)
    with AssetStore().attempt() as attempt:
        _, info, url = youtube.download_with_retry(attempt, URL, limits=ImportLimits(), started=youtube.time.monotonic(), part=(21, 47))
        assert info["part"] == {"start": 20.0, "end": 47.0, "video_duration": 60} and url == URL
        _, info, _ = youtube.download_into(attempt, URL)
        assert "part" not in info
        with pytest.raises(MediaError) as caught:
            youtube.download_into(attempt, URL, part=(22, 47))
        assert caught.value.code == "invalid_download_result"
    assert sent == [[21, 47], None, [22, 47]]


def test_a_shortened_playlist_keeps_what_its_pieces_need():
    text = "\n".join(["#EXTM3U", "#EXT-X-VERSION:7", "#EXT-X-TARGETDURATION:4", "#EXT-X-MEDIA-SEQUENCE:100",
        '#EXT-X-KEY:METHOD=AES-128,URI="key"', '#EXT-X-MAP:URI="init.mp4",BYTERANGE="700@0"',
        "#EXTINF:4,", "#EXT-X-BYTERANGE:1000@700", "all.mp4", "#EXTINF:4,", "#EXT-X-BYTERANGE:2000", "all.mp4",
        "#EXTINF:4,", "#EXT-X-BYTERANGE:3000", "all.mp4", "#EXTINF:4,", "https://other.example/next.mp4", "#EXT-X-ENDLIST"])
    part = shorten(text, SITE, 5, 12)
    assert (part.start, part.end) == (4, 12)
    assert part.text.splitlines() == ["#EXTM3U", "#EXT-X-VERSION:7", "#EXT-X-TARGETDURATION:4", "#EXT-X-MEDIA-SEQUENCE:101",
        '#EXT-X-KEY:METHOD=AES-128,URI="https://media.example/video/key"',
        '#EXT-X-MAP:URI="https://media.example/video/init.mp4",BYTERANGE="700@0"',
        "#EXTINF:4,", "#EXT-X-BYTERANGE:2000@1700", "https://media.example/video/all.mp4",
        "#EXTINF:4,", "#EXT-X-BYTERANGE:3000@3700", "https://media.example/video/all.mp4", "#EXT-X-ENDLIST"]
    assert (shorten(text, SITE, 5, 16, longest=9).end, shorten(text, SITE, 0, 99).end) == (12, 16)


def test_a_replay_graph_keeps_the_times_of_the_whole_video(environment, tracks):
    import yt_dlp
    from tools.download_source import perform
    heatmap = [{"start_time": at, "end_time": at + 10, "value": at / 100} for at in range(0, SECONDS, 10)]
    with AssetStore().attempt() as attempt, server(tracks) as (address, asked):
        class Local(yt_dlp.YoutubeDL):
            def extract_info(self, url, download):
                return {**INFO, "duration": SECONDS, "extractor": "youtube", "webpage_url": URL, "heatmap": heatmap,
                        "formats": [pieces("sound", address), pieces("picture", address)]}
        result = perform({"url": URL, "output_template": str(attempt.directory / "source.%(ext)s"), "ffmpeg": binary("ffmpeg"),
                          "limits": asdict(ImportLimits()), "part": [21, 47]}, factory=Local, synthetic_replay=True)
    replay = result["metadata"]["synthetic_replay"]
    assert replay["duration_us"] == SECONDS * 1_000_000 and len(replay["bins"]) == 6
