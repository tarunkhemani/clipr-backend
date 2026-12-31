"""The page asks how long a video is before a job starts, so that it can offer a part of a long one."""
from dataclasses import asdict

import pytest

from app.media import youtube
from app.media.errors import MediaError
from app.media.import_limits import ImportLimits
from test_imports import URL, api, environment, media
from test_part_jobs import saved_draft, server, submitted


@pytest.fixture
def lengths(server, monkeypatch):
    """A pretend YouTube that only answers questions."""
    monkeypatch.setattr(youtube, "_lengths", {})
    server.answer, server.questions = {"title": "A long stream", "duration": 20_703, "live": False}, []

    def details(attempt, url, **options):
        server.questions.append(url)
        if isinstance(server.answer, Exception):
            raise server.answer
        return server.answer
    monkeypatch.setattr(youtube, "read_details", details)
    server.length = lambda url=URL: server.client.post("/api/v1/video-length", json={"schema_version": 1, "url": url})
    return server


def test_the_length_is_asked_once_and_the_part_in_a_link_does_not_matter(lengths):
    assert lengths.length().json() == {"schema_version": 1, "duration_seconds": 20_703, "live": False, "title": "A long stream"}
    assert lengths.length("https://youtu.be/AbCdEfGhI_1?t=5#t=1-2").json()["duration_seconds"] == 20_703
    assert lengths.questions == [URL]


@pytest.mark.parametrize("answer, live", [({"duration": None, "live": True}, True), ({"duration": 900, "live": True}, True),
                                          ({"duration": None}, False), ({"duration": float("nan")}, False), ({}, False)])
def test_without_a_usable_length_it_says_so_and_asks_again_next_time(lengths, answer, live):
    lengths.answer = answer
    for _ in range(2):
        found = lengths.length()
        assert found.status_code == 200 and found.json()["duration_seconds"] is None and found.json()["live"] is live
    assert len(lengths.questions) == 2


def test_a_video_of_less_than_a_second_has_a_length_too(lengths):
    lengths.answer = {"title": None, "duration": .4, "live": False}
    assert lengths.length().json()["duration_seconds"] == 1


def test_a_refusal_is_an_error_and_does_not_block_the_next_question(lengths):
    good, lengths.answer = lengths.answer, MediaError("process_failed", "YouTube refused.", stage="import")
    assert lengths.length().status_code == 422
    lengths.answer = good
    assert lengths.length().json()["duration_seconds"] == 20_703
    assert lengths.length("https://www.youtube.com/@channel").json()["error"]["code"] == "invalid_youtube_url"
    assert len(lengths.questions) == 2


def test_only_one_video_is_asked_at_a_time(lengths, monkeypatch):
    monkeypatch.setattr(youtube, "LENGTH_CHECK_SECONDS", .01)
    with youtube._length_check:
        assert lengths.length().json()["error"]["code"] == "length_check_busy"
    assert lengths.length().status_code == 200


def test_a_video_that_was_downloaded_before_is_not_asked_again(lengths):
    project, revision = saved_draft(lengths)
    submitted(lengths, project, revision)
    lengths.worker.run_once()
    assert lengths.length().json()["duration_seconds"] == 1
    assert not lengths.questions


def test_the_real_question_downloads_nothing_and_gives_the_length(environment):
    from tools import download_source

    class Reader:
        def __init__(self, options): pass
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def add_post_processor(self, *_, **__): raise AssertionError("Nothing is downloaded")
        def extract_info(self, url, download):
            assert not download
            return {"title": "A long stream", "duration": 20_703, "live_status": "was_live", "formats": []}
    payload = {"url": URL, "details_only": True, "output_template": "x", "ffmpeg": "ffmpeg",
               "limits": asdict(ImportLimits.configured(youtube=True))}
    assert download_source.perform(payload, factory=Reader)["metadata"] == {"title": "A long stream", "duration": 20_703, "live": False}


def test_the_question_really_runs_in_its_own_process(environment, api, monkeypatch):
    """Through the child process itself, with an address that no network answers."""
    app, client = api
    monkeypatch.setattr(youtube, "_lengths", {})
    monkeypatch.setattr(youtube, "LENGTH_CHECK_SECONDS", 3)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    answer = client.post("/api/v1/video-length", json={"schema_version": 1, "url": URL})
    assert answer.status_code == 422 and answer.json()["error"]["code"] in {"process_timeout", "process_failed"}
    assert not list(app.app.state.repository.store.root.rglob("*.json"))
