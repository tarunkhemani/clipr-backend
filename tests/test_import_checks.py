"""The check of a new video, how often stored files are read again, and what runs beside a job."""
import os
from pathlib import Path
import shutil
import sys
import threading
import time

import pytest
import sqlalchemy as sa

from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.records import Provenance
from app.media import probe
from app.media.probe import binary
from app.media.process import run_process, run_supervised
from app.storage import asset_service
from app.storage.asset_service import AssetService, sha256_file
from app.storage.repository import StoreError
from app.storage.resource_service import ResourceService, capacity, operation
from app.worker.contracts import StageOutput
from app.worker.queue import JobQueue
from app.worker.runtime import LeaseLost, Worker
from test_imports import INFO, URL, api, environment, media
from test_worker import Clock, change_file_without_changing_size_or_mtime, queued, repo

SECONDS = 130


@pytest.fixture(scope="module")
def long(tmp_path_factory):
    """Small videos just over the length where the light check starts."""
    folder = tmp_path_factory.mktemp("long")

    def ffmpeg(*args):
        run_supervised([binary("ffmpeg"), "-v", "error", "-nostdin", "-y", *map(str, args)], timeout=60)
    # Pictures in an open group refer to the group before, as in many downloads.
    ffmpeg("-f", "lavfi", "-i", f"testsrc2=s=320x180:r=15:d={SECONDS}", "-f", "lavfi", "-i", f"sine=d={SECONDS}",
           "-c:v", "libx264", "-preset", "ultrafast", "-bf", 2, "-g", 45, "-x264opts", "open-gop=1", "-c:a", "aac", folder / "good.mp4")
    ffmpeg("-i", folder / "good.mp4", "-c", "copy", folder / "good.mkv")
    ffmpeg("-i", folder / "good.mp4", "-i", folder / "good.mp4", "-map", "0:v", "-map", "1:a", "-c", "copy", "-t", 60, folder / "part.mp4")
    ffmpeg("-i", folder / "good.mp4", "-i", folder / "part.mp4", "-map", "0:v", "-map", "1:a", "-c", "copy", folder / "short_sound.mkv")
    data = (folder / "good.mkv").read_bytes()
    middle = len(data) // 2
    (folder / "hole.mkv").write_bytes(data[:middle] + bytes(200_000) + data[middle + 200_000:])
    (folder / "cut.mkv").write_bytes(data[:middle])
    return folder


def commands(monkeypatch):
    seen = []

    def watched(args, **kwargs):
        seen.append([str(part) for part in args])
        return run_process(args, **kwargs)
    monkeypatch.setattr(probe, "run_process", watched)
    return seen


def decodes_all_pictures(command):
    return "null" in command and "-ss" not in command and "copy" not in command


def bring_in(repo, path, **kwargs):
    with repo.store.attempt() as attempt:
        temporary = attempt.path(Path(path).suffix)
        shutil.copyfile(path, temporary)
        return AssetService(repo).import_owned(attempt, temporary, **kwargs)


@pytest.mark.parametrize("name", ["good.mp4", "good.mkv"])
def test_a_long_import_does_not_decode_every_picture(repo, long, monkeypatch, name):
    seen = commands(monkeypatch)
    asset = bring_in(repo, long / name)
    assert not any(map(decodes_all_pictures, seen))
    assert asset.validator_version == asset_service.LIGHT_VALIDATOR_VERSION
    assert abs(asset.metadata.duration_us - SECONDS * 1_000_000) < 200_000
    assert AssetService(repo).resolve(asset.id)[0] == asset


@pytest.mark.parametrize("name,accepted", [("hole.mkv", False), ("cut.mkv", True), ("short_sound.mkv", True)])
def test_a_doubtful_file_gets_the_full_check_and_its_answer(repo, long, monkeypatch, name, accepted):
    seen = commands(monkeypatch)
    if accepted:  # The full check has always taken these.
        assert bring_in(repo, long / name).validator_version == asset_service.VALIDATOR_VERSION
    else:
        with pytest.raises(asset_service.MediaError) as refused:
            bring_in(repo, long / name)
        assert refused.value.code == "media_decode_failed"
    assert sum(map(decodes_all_pictures, seen)) == 1


@pytest.mark.parametrize("name,switch", [("good.mp4", "full"), ("landscape_audio.mp4", "light")])
def test_the_full_check_stays_for_short_files_and_behind_the_switch(repo, long, media, monkeypatch, name, switch):
    monkeypatch.setenv("CLIPR_IMPORT_CHECK", switch)
    get_settings.cache_clear()
    seen = commands(monkeypatch)
    asset = bring_in(repo, (long if switch == "full" else media) / name)
    assert sum(map(decodes_all_pictures, seen)) == 1 and asset.validator_version == asset_service.VALIDATOR_VERSION


def test_too_little_time_for_the_light_check_is_a_timeout(long):
    from app.media.errors import MediaError
    path = long / "good.mp4"
    metadata = probe.probe_media(path)
    with pytest.raises(MediaError) as late:
        probe.check_media(path, metadata=metadata, timeout=.01)
    assert late.value.code == "process_timeout"


def test_the_light_check_reports_its_progress(long):
    path, lines = long / "good.mp4", []
    assert probe.check_media(path, metadata=probe.probe_media(path), progress=lines.append)
    times = [int(line.removeprefix("out_time_us=")) for line in lines]
    assert times == sorted(times) and len(times) > 20 and times[-1] > (SECONDS - 3) * 1_000_000


def test_a_restarted_job_finds_a_video_that_had_the_light_check(repo, long):
    clock = Clock()
    queue = JobQueue(repo, clock=clock)
    published = []

    def interrupt(context):
        published.append(bring_in(repo, long / "good.mp4", provenance=Provenance(
            origin="provider", provider="youtube", source_identity=URL)))
        raise LeaseLost()
    job = queued(repo, ("import",), queue=queue)
    worker = Worker(repo, handler=interrupt)
    worker.queue = queue
    assert worker.run_once()
    assert AssetService(repo).interrupted_youtube_source(job.id, URL) == published[0]


def test_a_full_check_after_a_doubt_still_moves_the_bar(repo, long, monkeypatch):
    shown = []
    monkeypatch.setattr(JobQueue, "report_progress", lambda self, claim, fraction: shown.append(round(100 * (fraction - .7) / .29)))
    queued(repo, ("import",))
    assert Worker(repo, handler=lambda context: StageOutput(
        artifact_ids=[bring_in(repo, long / "short_sound.mkv").id])).run_once()
    assert shown == sorted(shown) and 45 <= max(value for value in shown if value <= 50)
    assert shown[-1] > 90  # The full check of this small file is over before a second report.


def read_files(monkeypatch):
    reads = []

    def read(path):
        reads.append(Path(path))
        return sha256_file(path)
    monkeypatch.setattr(asset_service, "sha256_file", read)
    return reads


def test_an_unchanged_file_is_read_once_by_all_parts_of_the_program(repo, media, monkeypatch):
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    path = repo.asset_path(source.id)[1]
    time.sleep(.15)  # A change right after another one can carry the same time.
    reads = read_files(monkeypatch)
    for _ in range(5):
        assert AssetService(repo).resolve(source.id)[1] == path
    AssetService(repo, reuse_checkpoint_hashes=True).resolve(source.id)
    assert len(reads) <= 1
    change_file_without_changing_size_or_mtime(path)
    with pytest.raises(StoreError) as changed:
        AssetService(repo).resolve(source.id)
    assert changed.value.code == "asset_changed"


def test_a_file_that_was_just_written_or_checked_long_ago_is_read_again(repo, media, monkeypatch):
    checks = asset_service.FileChecks()
    path = repo.store.root / "uploads" / "fresh.mp4"
    shutil.copyfile(media / "landscape_audio.mp4", path)
    expected = sha256_file(path)
    reads = read_files(monkeypatch)
    now = [time.time_ns()]
    monkeypatch.setattr(asset_service, "time_ns", lambda: now[0])
    os.utime(path)
    now[0] = asset_service._file_signature(path, path.stat())[-1] + 1_000_000
    assert checks.matches(path, expected, path.stat()) and checks.matches(path, expected, path.stat())
    assert len(reads) == 2
    now[0] += 1_000_000_000
    assert checks.matches(path, expected, path.stat()) and checks.matches(path, expected, path.stat())
    assert len(reads) == 3
    monkeypatch.setattr(asset_service.FileChecks, "SECONDS", 0)
    assert checks.matches(path, expected, path.stat()) and len(reads) == 4
    assert not checks.matches(path, "0" * 64, path.stat())


def test_two_requests_for_one_file_read_it_once(repo, media, monkeypatch):
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    time.sleep(.15)
    monkeypatch.setattr(asset_service, "_process_checks", asset_service.FileChecks())
    reads = []

    def slow(path):
        reads.append(path)
        time.sleep(.3)
        return sha256_file(path)
    monkeypatch.setattr(asset_service, "sha256_file", slow)
    threads = [threading.Thread(target=AssetService(repo).resolve, args=(source.id,)) for _ in range(3)]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    assert len(reads) == 1


def test_every_use_reads_the_file_when_the_switch_is_off(repo, media, monkeypatch):
    monkeypatch.setenv("CLIPR_REUSE_FILE_CHECKS", "false")
    get_settings.cache_clear()
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    time.sleep(.15)
    reads = read_files(monkeypatch)
    for _ in range(3):
        AssetService(repo).resolve(source.id)
    assert len(reads) == 3


def test_previews_can_render_while_a_video_downloads(repo, monkeypatch):
    from app.media import youtube
    from app.media.import_limits import ImportLimits
    started, release, preview = threading.Event(), threading.Event(), []

    def transfer(args, **kwargs):
        started.set()
        assert release.wait(10)
        raise asset_service.MediaError("process_failed", "The simulated transfer ended.")
    monkeypatch.setattr("app.media.process.run_supervised", transfer)

    def download():
        with operation(repo, "youtube_import"), capacity("import"), repo.store.attempt() as attempt:
            youtube.download_into(attempt, URL, limits=ImportLimits(), started=time.monotonic())
    thread = threading.Thread(target=lambda: pytest.raises(StoreError, download))
    thread.start()
    try:
        assert started.wait(10)
        with operation(repo, "preview"), capacity("render", busy_code="preview_busy"):
            preview.append("rendered")
    finally:
        release.set()
        thread.join(10)
    assert preview == ["rendered"]


def test_a_running_step_does_not_count_all_files_all_the_time(repo, monkeypatch):
    counted, count = [], ResourceService.owned_bytes

    def counting(service, paths):
        counted.append(time.monotonic())
        return count(service, paths)
    monkeypatch.setattr(ResourceService, "owned_bytes", counting)
    with operation(repo, "import"):
        begin = time.monotonic()
        run_process([sys.executable, "-c", "import time; time.sleep(2.5)"], timeout=20)
        # Twice around the program, once a second beside it.
        assert len([at for at in counted if at >= begin]) <= 7


def test_watching_a_job_does_not_read_its_saved_results(repo):
    queue = JobQueue(repo)
    queued(repo, ("transcription", "selection"), queue=queue)
    queue.complete(queue.claim(new_id()), StageOutput(data={"words": ["word"] * 1000}))
    claim = queue.claim(new_id())
    assert claim.stage == "selection"
    read = []
    sa.event.listen(repo.engine, "before_cursor_execute", lambda *values: read.append(values[2]))
    queue.assert_active(claim)
    queue.report_progress(claim, .5)
    queue.heartbeat(claim)
    assert read and not any("job_queue.results" in statement for statement in read)
