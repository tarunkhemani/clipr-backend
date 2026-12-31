"""A job on a part of a long video keeps to that part: its link, its saved source, Retry, comments, posting and clean-up."""
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import sqlalchemy as sa

from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.replay import ReplaySeries, SuppliedReplayGraph
from app.domain.youtube import linked_part, part_link
from app.media import youtube
from app.media.comment_evidence import CommentFixture
from app.media.errors import MediaError
from app.providers.retry import ProviderError
from app.storage import tables as t
from app.storage.asset_service import AssetService
from app.storage.draft_service import DraftService
from app.storage.job_service import JobService
from app.storage.publishing_originals import attach_original
from app.storage.repository import StoreError
from app.worker import clip_evidence
from app.worker.runtime import Worker
from test_clip_posts import SECOND, shop, mp4s, owner
from test_imports import INFO, URL, api, environment, media
from test_publishing_queue import repo, rows
from test_publishing_instagram_queue import PREFIX, request_for, save_link
from test_publishing_intake import bind, intake, simulate

PART = f"{URL}#t=7200-14400"
RAW = {"Content-Type": "application/octet-stream"}


@pytest.mark.parametrize("link, part", [
    (URL, None), (PART, (7200, 14400)), ("https://youtu.be/AbCdEfGhI_1?t=5#t=07200-14400", (7200, 14400)),
    (URL + "#t=120", None), (URL + "#t=1h2m-3h", None), (URL + "#t=5-9x", None), (URL + "#t=5-", None),
    (URL + "#t=123456789-223456789", None)])
def test_only_a_start_and_an_end_make_a_part(link, part):
    assert linked_part(link) == part
    assert youtube.canonical_source_link(link) == (PART if part else URL)
    assert youtube.canonical_youtube_url(link) == URL
    assert part_link(URL, part) == youtube.canonical_source_link(link)


@pytest.fixture
def server(api, media, monkeypatch):
    """A pretend YouTube with a long video. It gives the asked part, which begins four seconds early."""
    app, client = api
    asked = []

    def download(attempt, url, *, part=None, **limits):
        asked.append((url, part))
        path = Path(attempt.path(".mp4"))
        shutil.copyfile(media / "landscape_audio.mp4", path)
        info = {**INFO, **({"part": {"start": part[0] - 4.0, "end": float(part[1]), "video_duration": 20_000.0}} if part else {})}
        return path, info, youtube.canonical_youtube_url(url)
    monkeypatch.setattr(youtube, "download_with_retry", download)
    return SimpleNamespace(client=client, repo=app.app.state.repository, worker=Worker(app.app.state.repository), asked=asked)


def saved_draft(server, *, project=None, revision=1, **draft):
    if project is None:
        project = server.client.post("/api/v1/projects", json={"name": "Part", "kind": "clips"}).json()["id"]
    response = server.client.put(f"/api/v1/projects/{project}/draft", json={"expected_revision": revision, "save_id": new_id(),
        "name": "Part", "draft": {"kind": "clips", "include_gameplay": False, "url": URL, **draft}})
    assert response.status_code == 200, response.text
    return project, response.json()["draft_revision"]


def submitted(server, project, revision, key="submit", **request):
    return server.client.post(f"/api/v1/projects/{project}/creations",
                              json={"expected_revision": revision, "idempotency_key": key, **request})


CHOSEN = {"part_start_seconds": 7200, "part_end_seconds": 14400}


def imported(server, project, revision, key="submit", **request):
    response = submitted(server, project, revision, key, **request)
    assert response.status_code == 202, response.text
    assert server.worker.run_once()
    return response.json()["id"]


def test_a_job_downloads_and_remembers_its_part(server):
    project, revision = saved_draft(server, **CHOSEN)
    assert server.client.get(f"/api/v1/projects/{project}/draft").json()["draft"]["part_end_seconds"] == 14400
    job = imported(server, project, revision)
    plan, result = server.worker.queue.plan_for(job), server.worker.queue.results(job)["import"]
    assert plan.parameters["url"] == PART and not {*CHOSEN} & {*plan.parameters}
    assert server.asked == [(URL, (7200, 14400))]
    source = server.repo.get_asset(result.data["source_asset_id"])
    assert source.provenance.provider == "youtube" and source.provenance.source_identity == PART
    taken = {"start_us": 7_196_000_000, "end_us": 14_400_000_000, "video_duration_us": 20_000_000_000}
    assert result.data["part"] == taken and server.repo.source_part(source.id) == taken


def test_a_whole_video_is_asked_and_kept_as_before(server):
    project, revision = saved_draft(server)
    job = imported(server, project, revision)
    result = server.worker.queue.results(job)["import"]
    assert server.asked == [(URL, None)] and "part" not in result.data
    assert server.worker.queue.plan_for(job).parameters["url"] == URL
    assert server.repo.get_asset(result.data["source_asset_id"]).provenance.source_identity == URL


@pytest.mark.parametrize("draft, code", [
    ({"part_start_seconds": 60}, "import_part_invalid"),
    ({"part_start_seconds": 60, "part_end_seconds": 60}, "import_part_invalid"),
    ({"part_start_seconds": 0, "part_end_seconds": 7201}, "import_too_long"),
    ({"url": URL + "#t=90-60"}, "import_part_invalid")])
def test_a_part_that_cannot_be_used_is_refused_before_a_job_starts(server, draft, code):
    project, revision = saved_draft(server, **draft)
    response = submitted(server, project, revision)
    assert response.json()["error"]["code"] == code and not server.repo.list_jobs(project)


def test_only_an_end_begins_with_the_video_and_a_pasted_part_counts(server):
    for number, (draft, link) in enumerate([({"part_end_seconds": 60}, URL + "#t=0-60"), ({"url": PART}, PART),
                                            ({"url": PART, "part_start_seconds": 5, "part_end_seconds": 9}, URL + "#t=5-9")]):
        job = submitted(server, *saved_draft(server, **draft), key=f"job-{number}").json()
        assert server.worker.queue.plan_for(job["id"]).parameters["url"] == link


def test_an_old_project_opens_with_the_part_of_its_job(server):
    job = JobService(server.repo).submit_creation("clip_extraction", {"url": PART})
    draft = DraftService(server.repo).get(job.project_id).draft
    assert (draft.url, draft.part_start_seconds, draft.part_end_seconds) == (URL, 7200, 14400)


def fail_transcription(server, job):
    claim = server.worker.queue.claim(new_id())
    assert (claim.job.id, claim.stage) == (job, "transcription")
    server.worker.queue.fail(claim, MediaError("fixture_failure", "Stopped", retryable=False))


def test_retry_takes_the_saved_part_and_no_other(server):
    project, revision = saved_draft(server, **CHOSEN)
    first = imported(server, project, revision)
    fail_transcription(server, first)
    kept = server.worker.queue.results(first)["import"]
    again = imported(server, project, server.repo.get_job(first).revision, "again", source_job_id=first)
    result = server.worker.queue.results(again)["import"]
    assert len(server.asked) == 1 and result.data == kept.data  # Also where the part really begins.
    # Another part of the same video, and the whole of it, are other videos.
    fail_transcription(server, again)
    revision = server.repo.get_job(again).revision
    for number, other in enumerate([{**CHOSEN, "part_end_seconds": 14401}, {}]):
        _, revision = saved_draft(server, project=project, revision=revision, **other)
        assert submitted(server, project, revision, f"other-{number}", source_job_id=first).json()["error"]["code"] == "clip_source_job_mismatch"


def blocked(*args, **kwargs):
    raise ProviderError("provider_verification_required", "YouTube declined this request.", stage="import")


def test_a_saved_source_is_reused_for_its_own_part_only(server, monkeypatch):
    first = imported(server, *saved_draft(server, **CHOSEN))
    source = server.worker.queue.results(first)["import"].data["source_asset_id"]
    monkeypatch.setenv("CLIPR_REUSE_SAVED_YOUTUBE_SOURCES", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(youtube, "download_with_retry", blocked)
    service = AssetService(server.repo)
    assert service.import_youtube(PART).id == source
    for link in (URL, URL + "#t=7200-14401"):
        with pytest.raises(ProviderError):
            service.import_youtube(link)


def test_the_whole_copy_at_wikimedia_is_not_used_for_a_part(server, monkeypatch):
    monkeypatch.setenv("CLIPR_YOUTUBE_COMMONS_FALLBACK", "true")
    get_settings.cache_clear()
    looked = []
    monkeypatch.setattr(youtube, "download_with_retry", blocked)
    monkeypatch.setattr(youtube, "download_commons_copy", lambda attempt, url, *rest: looked.append(url))
    for link in (PART, URL):
        with pytest.raises(ProviderError):
            AssetService(server.repo).import_youtube(link)
    assert looked == [URL]


def test_an_interrupted_job_finds_the_part_it_had_downloaded(server):
    service = AssetService(server.repo)
    job = JobService(server.repo).submit_creation("clip_extraction", {"url": PART})
    assert server.worker.queue.claim(new_id()).job.id == job.id
    source = service.import_youtube(PART)
    key = f"uploads/{source.id}.mp4"
    with server.repo.engine.begin() as connection:
        connection.execute(t.execution_paths.insert().values(execution_id=job.id, path=key, directory=False))
    assert service.interrupted_youtube_source(job.id, PART).id == source.id
    assert service.interrupted_youtube_source(job.id, URL) is None


def test_an_uploaded_replacement_must_be_the_part(server, media, monkeypatch):
    monkeypatch.setattr(youtube, "download_with_retry", blocked)
    body = (media / "landscape_audio.mp4").read_bytes()  # 1.2 seconds
    for part, status in ({**CHOSEN}, 422), ({"part_start_seconds": 7200, "part_end_seconds": 7202}, 201):
        project, revision = saved_draft(server, **part)
        job = imported(server, project, revision)
        assert server.repo.get_job(job).state == "failed"
        before = len(list((server.repo.store.root / "uploads").iterdir()))
        response = server.client.post(f"/api/v1/jobs/{job}/source-upload", content=body, headers=RAW)
        assert response.status_code == status, response.text
        assert len(list((server.repo.store.root / "uploads").iterdir())) == before + (status == 201)
        assert status == 201 or "2:00:00 to 4:00:00" in response.json()["error"]["message"]
    assert response.json()["provenance"]["source_identity"] == URL + "#t=7200-7202"
    again = imported(server, project, server.repo.get_job(job).revision, "upload", source_job_id=job,
                     replacement_asset_id=response.json()["id"])
    assert server.worker.queue.results(again)["import"].data["source_asset_id"] == response.json()["id"]
    # It is not the whole video, so it cannot stand for the video when clips are posted automatically.
    with pytest.raises(StoreError) as error:
        attach_original(server.repo, "owner", response.json()["id"], rights_confirmed=True, url=URL)
    assert error.value.code == "publishing_original_conflict"


def source_of_a_part(server):
    job = imported(server, *saved_draft(server, **CHOSEN))
    source = server.repo.get_asset(server.worker.queue.results(job)["import"].data["source_asset_id"])
    # The stand-in file is short. Only the length matters here.
    return source.model_copy(update={"metadata": source.metadata.model_copy(update={"duration_us": 7_204_000_000})})


def fixture_file(server, source, adapter, value):
    path = server.repo.store.root / "clip-evidence" / adapter / f"{source.id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def collected(server, source, adapter, **options):
    found = clip_evidence.collect_adapter(SimpleNamespace(repository=server.repo, check=lambda: None), source, adapter, **options)
    marks = [(mark["interval"]["start_us"], mark["interval"]["end_us"]) for mark in found.get("fixture", {}).get("observations", [])]
    return found["status"], marks


def test_comment_times_move_with_the_part(server):
    source = source_of_a_part(server)
    comments = [dict(comment_id=f"c{number}", author_key=f"a{number}", text=text) for number, text in enumerate(
        ["1:59:55 is before it", "1:59:56 starts it", "2:10:00 is the best", "4:00:01 is after it"])]
    fixture_file(server, source, "youtube_comments", dict(source=clip_evidence.source_binding(source, "youtube_comments").model_dump(mode="json"),
        adapter_version="youtube-comments-fixture-v1", access="synthetic", retention="job", availability="available", pages=[comments]))
    assert collected(server, source, "youtube_comments", supplied=True) == ("available", [(0, SECOND), (604 * SECOND, 605 * SECOND)])


def test_replay_times_move_with_the_part(server):
    source = source_of_a_part(server)
    # 200 bins of 100 seconds. The peaks at 5000 and 15000 lie outside the part, the one at 10000 inside.
    bins = [dict(start_us=at * SECOND, end_us=(at + 100) * SECOND, value=.9 if at in (5000, 10_000, 15_000) else .1)
            for at in range(0, 20_000, 100)]
    fixture_file(server, source, "youtube_replay", dict(source=clip_evidence.source_binding(source, "youtube_replay").model_dump(mode="json"),
        adapter_version="youtube-replay-sample-v1", access="creator_owned", retention="job",
        series=dict(version="youtube-replay-bins-v1", video_id="AbCdEfGhI_1", duration_us=20_000 * SECOND, bins=bins)))
    assert collected(server, source, "youtube_replay", supplied=True) == ("available", [(2804 * SECOND, 2904 * SECOND)])


def test_a_graph_that_came_with_the_download_is_moved_too(server, monkeypatch):
    bins = [dict(start_time=at, end_time=at + 1, value=.9 if at in (7196, 7198) else .1) for at in range(7190, 7210)]
    graph = ReplaySeries.from_heatmap(bins, video_id="AbCdEfGhI_1", duration_us=20_000 * SECOND)
    download = youtube.download_with_retry

    def with_graph(*args, **kwargs):
        path, info, url = download(*args, **kwargs)
        return path, {**info, "synthetic_replay": graph}, url
    monkeypatch.setattr(youtube, "download_with_retry", with_graph)
    source = AssetService(server.repo).import_youtube(PART)  # 1.2 seconds, from 7196.
    saved = json.loads((server.repo.store.root / "clip-evidence" / "youtube_replay" / f"{source.id}.json").read_text())
    assert [mark["interval"] for mark in saved["observations"]] == [{"start_us": 0, "end_us": SECOND}]


def test_times_are_left_out_when_the_real_start_is_not_known(server):
    source = AssetService(server.repo).import_youtube(PART)  # Without a job nobody noted where it begins.
    assert collected(server, source, "youtube_comments") == ("unavailable", [])


def test_a_replay_graph_is_cut_at_both_ends():
    series = ReplaySeries.from_heatmap([dict(start_time=at, end_time=at + 10, value=at / 100) for at in range(0, 100, 10)],
                                       video_id="AbCdEfGhI_1", duration_us=100 * SECOND)
    cut = series.cut(25 * SECOND, 20 * SECOND)
    assert [(item.start_us, item.end_us, item.value) for item in cut.bins] == [
        (0, 5 * SECOND, .2), (5 * SECOND, 15 * SECOND, .3), (15 * SECOND, 20 * SECOND, .4)]
    assert cut.duration_us == 20 * SECOND and series.cut(100 * SECOND, SECOND) is None


def test_clips_of_two_parts_are_compared_on_the_clock_of_the_video(shop, repo):
    _, whole, (_, late, _) = shop.job([(10, 40), (7210, 7240), (500, 530)], key="whole")
    assert shop.post(whole, late).status_code == 202
    shop.work()
    _, part, (same, other, _) = shop.job([(14, 44), (7210, 7240), (100, 130)], key="part", url=PART)
    # The same seconds of the file, but another moment of the video, and the other way round.
    assert not shop.check(part, other)["similar"]
    assert [post["clip_number"] for post in shop.check(part, same)["similar"]] == [2]
    # A downloaded part can begin a little earlier than was chosen. That is what counts then.
    with repo.engine.begin() as connection:
        results = connection.scalar(sa.select(t.job_queue.c.results).where(t.job_queue.c.job_id == part))
        results["import"]["data"]["part"] = {"start_us": 7180 * SECOND, "end_us": 14_400 * SECOND, "video_duration_us": 20_000 * SECOND}
        connection.execute(t.job_queue.update().where(t.job_queue.c.job_id == part).values(results=results))
    assert not shop.check(part, same)["similar"]  # Now 7194 to 7224: less than half of it is in the posted clip.
    assert shop.post(part, same).status_code == 202
    post = rows(repo, t.clip_posts)[-1]
    assert (post.video_id, post.start_us, post.end_us) == ("AbCdEfGhI_1", 7194 * SECOND, 7224 * SECOND)


@pytest.mark.parametrize("draft", [CHOSEN, {"part_end_seconds": 60}, {"url": PART}])
def test_automatic_posting_refuses_a_part_before_anything_runs(owner, repo, draft):
    _, client = owner
    project, revision = save_link(client, URL, "auto")
    saved = client.put(f"/api/v1/projects/{project}/draft", json={"expected_revision": revision, "save_id": new_id(), "name": "auto",
        "draft": {"kind": "clips", "url": URL, "include_gameplay": False, "max_clips": 5, **draft}}).json()
    body = request_for(saved["draft_revision"])
    refused = client.post(f"{PREFIX}/projects/{project}/queue", json=body)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "publishing_part_unsupported"
    assert not rows(repo, t.publishing_intake) and not rows(repo, t.jobs)


def test_the_simulated_queue_and_a_direct_publishing_job_refuse_a_part_too(intake, repo):
    bind(repo)
    project, request = simulate(repo, "part", url=PART)
    jobs = JobService(repo, publishing_owner="owner", publishing_simulation=True)
    for start in (lambda: intake.enqueue("owner", project, request), lambda: jobs.submit_saved_creation(project, request)):
        with pytest.raises(StoreError) as error:
            start()
        assert error.value.code == "publishing_part_unsupported"
    assert not rows(repo, t.jobs)


def test_the_owners_upload_tool_takes_the_part_and_not_the_whole_video(server, media, monkeypatch):
    from deploy.owner.resume_source import resume
    monkeypatch.setattr(youtube, "download_with_retry", blocked)
    body = (media / "landscape_audio.mp4").read_bytes()
    asset = server.client.post("/api/v1/assets/clip-source", content=body, headers=RAW).json()
    for part, fits in ({**CHOSEN}, False), ({"part_start_seconds": 7200, "part_end_seconds": 7202}, True):
        project, revision = saved_draft(server, **part)
        job = imported(server, project, revision)
        call = (job, asset["id"], asset["sha256"], server.repo.get_job(job).revision)
        if fits:
            made = resume(*call)
            assert server.worker.queue.plan_for(made.id).parameters["url"] == URL + "#t=7200-7202"
        else:
            with pytest.raises(StoreError, match="only that part"):
                resume(*call)


def test_a_job_on_a_part_makes_its_clip_and_a_retry_keeps_the_part(api, tmp_path, monkeypatch):
    from app.media.probe import binary, validate_media
    from app.media.process import run_process
    from app.providers.speech import ProviderResponse
    from test_speech import FakeProvider
    from test_worker import finish
    app, client = api
    monkeypatch.setenv("CLIPR_SINGLE_PASS_CLIPS", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(app, "settings", get_settings())
    source = tmp_path / "part.mkv"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=c=navy:s=160x90:r=10", "-f", "lavfi", "-i",
                 "sine=r=16000", "-t", "64", "-c:v", "libx264", "-g", "10", "-c:a", "flac", str(source)])
    asked = []

    def download(attempt, url, *, limits, started, part, **rest):
        asked.append((url, part))
        path = Path(attempt.path(".mkv"))
        shutil.copyfile(source, path)
        return path, {**INFO, "duration": 64, "part": {"start": 7196.0, "end": 7260.0, "video_duration": 20_000.0}}, url
    monkeypatch.setattr(youtube, "download_into", download)
    line, speech = "That last decision changed the result.", FakeProvider()

    def transcribe(audio):
        return ProviderResponse(json.dumps({"language": "en", "text": line, "segments": [{"start": 20, "end": 27, "text": line}]}).encode())
    monkeypatch.setattr(speech, "transcribe", transcribe)
    monkeypatch.setattr("app.storage.speech_service.GroqTranscriptionProvider", lambda: speech)
    working = [False]

    def choose(contents, **kwargs):
        if not working[0]:
            raise ProviderError("provider_rejected", "The choice failed.", stage="model")
        passage, = json.loads(contents.split("\nPassages:\n", 1)[1])
        row, = passage["lines"]
        return SimpleNamespace(text=json.dumps([{"start_line": row[0], "end_line": row[0], "title": "The last decision",
            "why_viral": "The speaker explains the result.", "content_type": "fact", "viral_score": 8}]))
    monkeypatch.setattr("analyzer.generate_text", choose)
    repository = app.app.state.repository
    server = SimpleNamespace(client=client, repo=repository, worker=Worker(repository))
    project, revision = saved_draft(server, part_start_seconds=7200, part_end_seconds=7260, min_duration_seconds=4,
                                    max_duration_seconds=12, max_clips=1, include_captions=True)
    first = finish(server.worker, submitted(server, project, revision).json()["id"])
    assert first.state == "failed", first.errors
    working[0] = True
    retried = submitted(server, project, first.revision, "again", source_job_id=first.id)
    assert retried.status_code == 202, retried.text
    job = finish(server.worker, retried.json()["id"])
    assert job.state == "completed", job.errors
    assert asked == [(URL, (7200, 7260))]  # Downloaded once.
    status = client.get(f"/status/{job.id}").json()
    assert status["selection_source"] == {"url": URL + "#t=7200-7260"}
    assert server.worker.queue.results(job.id)["import"].data["part"]["start_us"] == 7196 * SECOND
    clip, = status["clips"]
    output = tmp_path / "clip.mp4"
    output.write_bytes(client.get(clip["download_url"]).content)
    assert abs(validate_media(output, required=("video", "audio")).duration - 7) < .2


def test_the_page_learns_the_chosen_part_and_where_it_really_begins(server):
    project, revision = saved_draft(server, **CHOSEN)
    job = submitted(server, project, revision).json()["id"]
    assert server.client.get(f"/status/{job}").json()["source_part"] == {"start_seconds": 7200, "end_seconds": 14400}
    server.worker.run_once()
    assert server.client.get(f"/status/{job}").json()["source_part"] == {"start_seconds": 7200, "end_seconds": 14400,
        "start_us": 7196 * SECOND, "end_us": 14400 * SECOND, "video_duration_us": 20_000 * SECOND}
    project, revision = saved_draft(server)
    whole = submitted(server, project, revision, "whole").json()["id"]
    assert "source_part" not in server.client.get(f"/status/{whole}").json()
