"""Several jobs in line: space is reserved by kind of work, and a download waits until there is room."""
from collections import namedtuple
from dataclasses import replace
import io
import json
from types import SimpleNamespace

import pytest
import sqlalchemy as sa

from app.core.settings import get_settings, load_settings
from app.domain.base import new_id
from app.domain.records import JobRequest, ProjectCreate
from app.domain.retry import JobRetryRequest
from app.media.errors import MediaError
from app.providers.retry import ProviderError
from app.storage import tables as t
from app.storage.asset_service import AssetService
from app.storage.job_service import JobService
from app.storage.publishing_intake import _active_clips
from app.storage.repository import StoreError
from app.storage.resource_service import ResourceService, operation
from app.worker.contracts import StageOutput, WorkPlan
from app.worker.queue import JobQueue, STORAGE_WAIT, counted_attempts
from app.worker.runtime import Worker
from app.worker.workflows import creation_status
from test_worker import Clock, repo

GIB = 1024 ** 3
Disk = namedtuple("Disk", "total used free")


@pytest.fixture
def server(repo, monkeypatch):
    """The limits that deploy/owner/configure.py writes for the server, with its free space of 29 December."""
    clock = Clock()
    settings = replace(get_settings(), youtube_max_bytes=6 * GIB, job_max_bytes=13 * GIB, clip_output_retention_mode="enforce",
                       expire_youtube_sources=True, style_clips=True, single_pass_clips=True)
    assert settings.local_max_storage_bytes == 20 * GIB
    disk, stored = SimpleNamespace(free=16.38), SimpleNamespace(gib=0)
    monkeypatch.setattr("app.storage.admission_service.shutil", SimpleNamespace(
        disk_usage=lambda _: Disk(48 * GIB, 0, int(disk.free * GIB))))
    monkeypatch.setattr(ResourceService, "stored_media_bytes", lambda _: int(stored.gib * GIB))
    place = SimpleNamespace(repo=repo, clock=clock, disk=disk, stored=stored)

    def use(**changes):
        place.settings = replace(settings, **changes)
        place.jobs = JobService(repo, settings=place.settings)
        place.queue = place.jobs.queue
        place.queue.clock = clock
        return place

    def link(name):
        clock.advance(1)
        return place.jobs.submit_creation("clip_extraction", {"url": "https://www.youtube.com/watch?v=" + name.ljust(11, "x")},
                                          idempotency_key=name)

    def change(name):
        """A caption change on a finished clip."""
        clock.advance(1)
        project = repo.create_project(ProjectCreate(name=name, kind="clips"))
        return place.queue.submit(JobRequest(project_id=project.id, revision=1, kind="export", sequence_id=new_id(),
            idempotency_key=name), WorkPlan(workflow="export", stages=["prepare", "render"]))
    place.use, place.link, place.change = use, link, change
    place.claim = lambda: place.queue.claim(new_id())
    return use()


def refused(action, code):
    with pytest.raises(StoreError) as caught:
        action()
    assert caught.value.code == code and caught.value.retryable


def downloaded(server, claim, gib):
    """The import step is done and its video of this size is on disk."""
    record_size(server, claim.job.id, gib)
    server.stored.gib += gib
    server.disk.free -= gib
    return server.queue.complete(claim, StageOutput(data={"title": "x"}))


def record_size(server, job_id, gib):
    with server.queue.transaction() as connection:
        record = connection.scalar(sa.select(t.executions.c.record).where(t.executions.c.id == job_id))
        connection.execute(t.executions.update().where(t.executions.c.id == job_id).values(
            record={**record, "generated_bytes": int(gib * GIB)}))


def test_links_queue_and_clips_stay_editable_while_a_video_is_processed(server):
    first = server.link("first")
    second = server.link("second")
    assert server.claim().job.id == first.id
    changed = server.change("captions")
    try:
        AssetService(server.repo).import_stream(io.BytesIO(b"x" * 10), "a.mp4")
    except MediaError as error:  # These ten bytes are not a video.
        assert error.code not in {"job_storage_limit", "job_disk_capacity"}
    assert [server.repo.get_job(job.id).state for job in (second, changed)] == ["queued"] * 2
    # A download that is running may still need its whole allowance.
    server.stored.gib = 7
    refused(lambda: server.change("too much"), "job_storage_limit")


def test_the_switch_brings_the_old_reservations_back(server, monkeypatch):
    server.use(reserve_by_work=False)
    server.link("first")
    refused(lambda: server.link("second"), "job_storage_limit")
    refused(lambda: server.change("captions"), "job_storage_limit")
    monkeypatch.setenv("CLIPR_ENV_FILE", "")
    assert load_settings().reserve_by_work and load_settings().youtube_pieces == 1
    monkeypatch.setenv("CLIPR_RESERVE_BY_WORK", "false")
    assert not load_settings().reserve_by_work


def test_the_reservation_follows_the_real_size_and_ends_with_the_download(server):
    server.link("first")
    claim = server.claim()
    assert server.queue.usage(claim.job.id).admission.estimate.storage_bytes == 13 * GIB
    server.stored.gib = 7
    refused(lambda: server.change("before"), "job_storage_limit")
    server.queue.reserve_download(claim, 1 * GIB)
    reserved = server.queue.usage(claim.job.id).admission.estimate.storage_bytes
    assert 2.5 * GIB <= reserved < 3 * GIB  # Both tracks, the joined file and some room.
    server.change("after")
    downloaded(server, claim, 1)
    server.stored.gib = 18.4  # Only the working space of the two jobs and of one more is left.
    server.change("later")
    refused(lambda: server.change("full"), "job_storage_limit")


def test_an_unknown_size_keeps_the_largest_reservation(server):
    server.link("first")
    claim = server.claim()
    server.queue.reserve_download(claim, 0)
    assert server.queue.usage(claim.job.id).admission.estimate.storage_bytes == 13 * GIB
    server.queue.reserve_download(claim, 6 * GIB)
    assert server.queue.usage(claim.job.id).admission.estimate.storage_bytes == 13 * GIB


def waiting_download(server, size=4):
    """One finished video of 13 GiB that expires, and a link that turns out to need more than what is left."""
    first = server.link("first")
    claim = server.claim()
    downloaded(server, claim, 13)
    server.disk.free = 40
    second = server.link("second")
    server.queue.cancel(first.id)
    claim = server.claim()
    assert claim.job.id == second.id
    now = int(server.clock.now.timestamp()) * 10 ** 6
    with server.queue.transaction() as connection:  # The first job's files stay for their 20 minutes.
        connection.execute(t.clip_output_windows.update().where(t.clip_output_windows.c.job_id == first.id).values(
            completed_us=now, expires_us=now + 1200 * 10 ** 6))
    with pytest.raises(StoreError) as caught:
        server.queue.reserve_download(claim, size * GIB)
    return claim, caught.value


def test_a_download_waits_for_space_and_starts_by_itself(server):
    claim, error = waiting_download(server)
    assert error.code == STORAGE_WAIT
    waiting = server.queue.fail(claim, error)
    assert waiting.state == "queued" and waiting.stages[0].state == "pending" and not waiting.errors
    assert counted_attempts(waiting.stages[0]) == 0
    status = creation_status(server.queue, waiting)
    assert status["status"] == "pending" and status["waiting_for"] == "storage" and status["retry_at"] is None
    assert "10.0 GB" in status["message"] and "by itself" in status["message"]
    # Meanwhile a clip can be changed, and YouTube is not asked again.
    changed = server.change("captions")
    other = server.claim()
    assert other.job.id == changed.id
    server.queue.complete(other, StageOutput())
    server.queue.cancel(changed.id)
    server.clock.advance(5 * 3600)
    assert server.claim() is None and len(server.repo.get_job(claim.job.id).stages[0].attempts) == 1
    kinds = [event.kind for event in server.queue.events(claim.job.id)]
    assert kinds.count("waiting") == 1
    # The files of the finished job are deleted. The wait did not use up the job's own time.
    server.stored.gib = 0
    server.clock.advance(60)
    again = server.claim()
    assert again.job.id == claim.job.id and again.stage == "import"
    left = server.queue.usage(again.job.id).execution.deadline_at - server.clock.now
    assert left.total_seconds() == pytest.approx(server.settings.youtube_job_timeout_seconds, abs=1)
    assert creation_status(server.queue, again.job)["waiting_for"] is None
    server.queue.reserve_download(again, 4 * GIB)


def test_a_wait_for_space_ends_after_a_day_and_can_be_retried(server):
    claim, error = waiting_download(server)
    server.queue.fail(claim, error)
    server.clock.advance(24 * 3600 + 60)
    assert server.claim() is None
    failed = server.repo.get_job(claim.job.id)
    assert failed.state == "failed" and failed.errors[0].code == "job_storage_limit" and failed.errors[0].retryable
    assert creation_status(server.queue, failed)["can_retry"]
    server.queue.retry(failed.id, JobRetryRequest(expected_attempt_id=failed.stages[0].attempts[-1].id))
    assert server.queue.get_job(failed.id).state == "queued"


def test_a_link_that_never_got_room_to_start_can_be_retried_too(server):
    link = server.link("first")
    server.stored.gib = 19.8
    assert server.claim() is None
    status = creation_status(server.queue, server.repo.get_job(link.id))
    assert status["waiting_for"] == "storage" and " GB" not in status["message"]  # Its size is not known yet.
    server.clock.advance(24 * 3600 + 60)
    assert server.claim() is None
    failed = server.repo.get_job(link.id)
    assert failed.state == "failed" and creation_status(server.queue, failed)["can_retry"]
    server.stored.gib = 0
    server.clock.advance(10 * 60)  # On the server, Retry works for 20 minutes.
    server.queue.retry(link.id, JobRetryRequest(expected_attempt_id=failed.stages[0].attempts[-1].id))
    assert server.claim().job.id == link.id


def test_a_video_that_can_never_fit_stops_at_once_and_says_so(server):
    server.stored.gib = 13  # Nothing of this belongs to a job, so waiting would not help.
    server.link("first")
    claim = server.claim()
    with pytest.raises(StoreError) as caught:
        server.queue.reserve_download(claim, 4 * GIB)
    assert caught.value.code == "job_storage_limit" and "10.0 GB" in str(caught.value)
    assert server.queue.fail(claim, caught.value).state == "failed"


def test_a_full_disk_counts_as_well_as_the_limit(server):
    server.use(local_max_storage_bytes=0, job_max_bytes=0, youtube_max_bytes=0, clip_output_retention_mode="off")
    server.disk.free = 6
    server.link("first")  # As on the owner's PC, which sets no limits.
    claim = server.claim()
    server.queue.reserve_download(claim, 2 * GIB)
    with pytest.raises(StoreError) as caught:
        server.queue.reserve_download(claim, 4 * GIB)
    assert caught.value.code == "job_disk_capacity"


def test_a_job_that_waits_for_chatgpt_does_not_keep_others_out(server):
    first = server.link("first")
    claim = server.claim()
    server.queue.reserve_download(claim, 3 * GIB)
    downloaded(server, claim, 3)
    claim = server.claim()
    limit = ProviderError("provider_usage_limit", "Used up.", stage="model", status=429, retryable=True, retry_after_us=3 * 3600 * 10 ** 6)
    assert server.queue.fail(claim, limit).state == "queued"
    server.change("captions")
    second = server.link("second")
    third = server.link("third")
    claims = [server.claim()]
    assert claims[0].job.kind == "export"
    server.queue.cancel(claims[0].job.id)
    server.queue.finish_cancelled(claims[0])
    claim = server.claim()
    assert claim.job.id == second.id
    server.queue.reserve_download(claim, 3 * GIB)
    assert {server.repo.get_job(job.id).state for job in (first, third)} == {"queued"}


def test_the_place_in_line_is_shown(server, monkeypatch):
    monkeypatch.setattr(server.queue, "status", lambda: {"running": True})
    first, second = server.link("first"), server.link("second")
    server.claim()
    assert creation_status(server.queue, second)["message"] == "In line. 1 other job goes first, then this one starts by itself."
    server.link("third")
    server.queue.cancel(first.id)
    server.clock.advance(60)
    server.queue.reconcile()
    assert creation_status(server.queue, second)["message"] == "Queued for import."


def test_direct_work_reserves_what_it_can_need(server):
    """An upload, and the older address that downloads a video without a job."""
    server.stored.gib = 12
    with operation(server.repo, "import", settings=server.settings) as context, context.capacity("import"):
        server.change("beside an upload")
    with operation(server.repo, "youtube_import", settings=server.settings) as context:
        refused(lambda: context.capacity("import").__enter__(), "job_storage_limit")
    server.stored.gib = 0
    with operation(server.repo, "youtube_import", settings=server.settings) as context, context.capacity("import"):
        server.stored.gib = 7
        refused(lambda: server.change("beside a download"), "job_storage_limit")


def test_later_links_do_not_delay_an_instagram_link(server):
    def active(accepted):
        with server.repo.engine.connect() as connection:
            return _active_clips(connection, accepted)
    server.link("earlier")
    accepted = int(server.clock.now.timestamp() * 1_000_000)
    assert active(accepted)
    claim = server.claim()
    server.clock.advance(5)
    server.link("later")
    assert active(accepted)
    server.queue.cancel(claim.job.id)
    server.queue.finish_cancelled(claim)
    assert not active(accepted) and active(accepted + 10_000_000)


def test_the_download_reports_its_size_to_the_reservation(server, monkeypatch, tmp_path):
    """The real import step, with a stand-in for the program that downloads."""
    from app.media import youtube
    server.link("first")
    seen = []

    def program(arguments, *, monitor, **_):
        request = json.loads(open(arguments[-1], encoding="utf8").read())
        with open(request["progress_path"], "w", encoding="ascii") as file:
            json.dump({"percent": 0, "track": "picture", "bytes": 5 * GIB}, file)
        monitor()
        seen.append("went on")
    monkeypatch.setattr(youtube, "run_process", program)
    monkeypatch.setattr("app.media.import_limits.shutil", SimpleNamespace(disk_usage=lambda _: Disk(0, 0, 64 * GIB)))
    server.stored.gib = 12
    worker = Worker(server.repo, settings=server.settings, handler=lambda context: AssetService(server.repo).import_youtube(
        context.claim.plan.parameters["url"]) and StageOutput())
    worker.queue.clock = server.clock
    monkeypatch.setattr(youtube, "get_settings", lambda: server.settings)
    assert worker.run_once() and not seen
    job, = server.repo.list_jobs(server.repo.list_projects()[0].id)
    assert job.state == "failed" and job.errors[0].code == "job_storage_limit" and len(job.stages[0].attempts) == 1
