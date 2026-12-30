"""Real output capture, clean captions, exact clocks, recovery and protected HTTP."""
from pathlib import Path
import json

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
from pydantic import ValidationError
import pytest
import sqlalchemy as sa

from app.core.settings import get_settings, initialize_storage
from app.domain.base import new_id
from app.domain.export import ExportSpec
from app.domain.playback import PlaybackManifest, PlaybackThumbnail
from app.domain.records import ErrorDetail, JobRequest, ProjectCreate
from app.domain.timeline import AudioItem, CaptionCue, EditSnapshot, Interval, Sequence, SequenceItem
from app.media.captions import track_from_entries
from app.media.export import render_sequence, render_source
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.media.render_capture import capture_renders
from app.storage import tables as t
from app.storage.asset_service import AssetService, sha256_file
from app.storage.database import Database
from app.storage.job_service import JobService
from app.storage.playback_service import PlaybackService, captured_recipe, write_playback_data
from app.storage.repository import Repository, StoreError
from app.storage.retention_service import RetentionService
from app.worker.contracts import StageOutput, WorkPlan
from app.worker.queue import JobQueue
from app.worker.runtime import Worker
from app.worker.workflows import clip_results, publish_creation


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPR_ENV_FILE", "")
    monkeypatch.setenv("CLIPR_DATA_DIR", str(tmp_path / "data"))
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "PEXELS_API_KEY", "PIXABAY_API_KEY"):
        monkeypatch.setenv(name, "")
    get_settings.cache_clear()
    initialize_storage(get_settings())
    database = Database(get_settings().data_dir)
    database.upgrade()
    yield Repository(database)
    database.close()
    get_settings.cache_clear()


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    root = tmp_path_factory.mktemp("playback-sources")
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=3.2",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3.2", "-c:v", "libx264", "-threads", "1",
        "-pix_fmt", "yuv420p", "-c:a", "aac", str(root / "source.mp4")])
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=180x400:r=25:d=0.6",
        "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", "-an", str(root / "background.mp4")])
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=48000:duration=2.4",
        "-c:a", "pcm_s16le", str(root / "narration.wav")])
    Image.new("RGB", (180, 320), "#214c87").save(root / "scene.png")
    return root


def saved_job(repo, media, *, kind="clip_extraction", partial=False, crop_x=None, legacy=False):
    assets = AssetService(repo)
    original = assets.import_source_path(media / "source.mp4")
    background = assets.import_source_path(media / "background.mp4") if kind != "clip_extraction" else None
    narration = assets.import_source_path(media / "narration.wav") if kind != "clip_extraction" else None
    image = assets.import_source_path(media / "scene.png") if kind == "script_video" else None
    sources = [a.id for a in (original, background, narration, image) if a]
    project = repo.create_project(ProjectCreate(name="Saved playback", kind="clips" if kind == "clip_extraction" else "story"))
    revision = repo.save(project.id, 1, EditSnapshot(asset_ids=sources))
    queue = JobQueue(repo)
    job = queue.submit(JobRequest(project_id=project.id, revision=revision.revision, kind=kind, idempotency_key="output"),
        WorkPlan(workflow=kind, stages=["render"]))
    start, duration = (133367, 973469) if kind == "clip_extraction" else (0, 2_400_000)
    entries = [{"id": new_id(), "word": "Go,", "start_us": start + 100003, "end_us": start + 250001},
        {"id": new_id(), "word": "go!", "start_us": start + 500007, "end_us": start + 650009},
        {"id": new_id(), "text": "A timed phrase", "start_us": start + 750011, "end_us": start + 900017}]
    captions = track_from_entries(entries, duration, source_start_us=start)

    def handler(context):
        with capture_renders() as records:
            context.render_recipes = records
            path = repo.store.root / "clips" / f"{new_id()}.mp4"
            if legacy:
                from clipper import process_all_clips
                processed = process_all_clips(str(repo.asset_path(original.id)[1]),
                    [{"start_time": start / 1_000_000, "end_time": (start + duration) / 1_000_000}], entries,
                    str(repo.store.root / "clips"), job.id, arcade_loop=None)
                return clip_results(context, processed)
            spec = ExportSpec(width=96, height=160, duration_us=duration)
            if kind == "clip_extraction":
                render_source(str(repo.asset_path(original.id)[1]), str(path), spec, source_start_us=start,
                    fit="fill" if crop_x is not None else "fit", crop_x=crop_x, captions=captions)
            elif kind == "template_video":
                render_source(str(repo.asset_path(background.id)[1]), str(path), spec,
                    audio_path=str(repo.asset_path(narration.id)[1]), loop=True, original_audio=False, fit="fill", captions=captions)
            else:
                split = 800003
                sequence = Sequence(id=new_id(), width=96, height=160, duration_us=duration,
                    items=[SequenceItem(id=new_id(), asset_id=image.id, timeline=Interval(start_us=0, end_us=split), framing="fit"),
                        SequenceItem(id=new_id(), asset_id=original.id, source=Interval(start_us=100007, end_us=100007 + duration - split),
                            timeline=Interval(start_us=split, end_us=duration), framing="fill")],
                    audio=[AudioItem(id=new_id(), asset_id=narration.id, source=Interval(start_us=0, end_us=duration),
                        timeline=Interval(start_us=0, end_us=duration), role="narration")], narration_required=True)
                render_sequence(sequence, {aid: str(repo.asset_path(aid)[1]) for aid in (image.id, original.id, narration.id)},
                    str(path), spec=spec, captions=captions, image_asset_ids=[image.id])
            asset = publish_creation(context, str(path), "clip" if kind == "clip_extraction" else "short", 1 if kind == "clip_extraction" else 0)
            errors = [ErrorDetail(code="item_failed", stage="render", message="Another suggestion failed.", retryable=False,
                trace_id=context.claim.attempt_id)] if partial else []
            return StageOutput(artifact_ids=[asset.id], errors=errors)

    worker = Worker(repo, handler=handler)
    try:
        assert worker.run_once()
    finally:
        worker.queue.forget_worker(worker.worker_id)
    job = repo.get_job(job.id)
    assert job.state == ("partial" if partial else "completed"), job.model_dump(mode="json")
    return job, job.stages[-1].artifact_ids[0], original, captions


def decoded(repo, asset_id, *, audio=False):
    path = repo.asset_path(asset_id)[1]
    with repo.store.attempt() as attempt:
        raw = attempt.path(".pcm" if audio else ".rgb")
        arguments = (["-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "f32le"] if audio else
            ["-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo"])
        run_process([binary("ffmpeg"), "-v", "error", "-threads", "1", "-i", str(path), *arguments, "-threads", "1", raw])
        return np.fromfile(raw, dtype=np.float32 if audio else np.uint8)


@pytest.mark.parametrize("kind", ["clip_extraction", "template_video", "script_video"])
def test_clean_preview_reuses_retained_media_and_keeps_exact_audio_caption_and_source_clocks(repo, media, kind, monkeypatch):
    job, output, original, captions = saved_job(repo, media, kind=kind)
    source_hash = sha256_file(repo.asset_path(original.id)[1])
    output_hash = sha256_file(repo.asset_path(output)[1])
    old_revision = repo.get_revision(job.project_id, job.revision).model_dump(mode="json")
    old_job = job.model_dump(mode="json")
    service = PlaybackService(repo)
    before = service.read(job.id, output, job.revision)
    assert before.clean_asset_id is None and before.captions == captions
    assert before.sequence.duration_us == captions.duration_us
    # Preparing playback must not be able to invoke provider work.
    monkeypatch.setattr("app.storage.narration_service.NarrationService.create", lambda *a, **k: pytest.fail("Narration reran"))
    record = service.prepare(job.id, output, job.revision)
    assert record.clean_asset_id != output and len(record.thumbnails) == 8
    assert record.captions == captions and record.recipe_hash == before.recipe_hash
    assert np.array_equal(decoded(repo, output, audio=True), decoded(repo, record.clean_asset_id, audio=True))
    assert not np.array_equal(decoded(repo, output), decoded(repo, record.clean_asset_id))
    for thumbnail in record.thumbnails:
        asset, path = AssetService(repo).resolve(thumbnail.asset_id)
        assert asset.media_type == "image/png" and asset.metadata.kind == "image"
        assert Image.open(path).size[0] <= 160 and Image.open(path).size[1] <= 160
    assert sha256_file(repo.asset_path(original.id)[1]) == source_hash
    assert sha256_file(repo.asset_path(output)[1]) == output_hash
    assert repo.get_revision(job.project_id, job.revision).model_dump(mode="json") == old_revision
    assert repo.get_job(job.id).model_dump(mode="json") == old_job
    assert not list((repo.store.root / "tmp").iterdir())
    if kind == "clip_extraction":
        assert record.sequence.items[0].source.start_us == 133367
    if kind == "template_video":
        assert record.loop_asset_ids and record.sequence.audio[0].role == "narration"
    if kind == "script_video":
        assert record.sequence.items[0].source is None and record.sequence.items[1].timeline.start_us == 800003


def test_preparing_playback_decodes_each_new_video_once(repo, media, monkeypatch):
    from app.media import probe
    job, output, *_ = saved_job(repo, media)
    original, decodes = probe.run_process, []
    def observe(arguments, **kwargs):
        if "-count_frames" in arguments or list(arguments[-3:]) == ["-f", "null", "-"]:
            decodes.append(arguments)
        return original(arguments, **kwargs)
    monkeypatch.setattr(probe, "run_process", observe)
    monkeypatch.setattr("app.media.export.run_process", observe, raising=False)
    record = PlaybackService(repo).prepare(job.id, output, job.revision)
    assert len(decodes) == 1 + bool(record.captioned_asset_id)


def test_left_out_captions_are_named_on_the_result(repo, media):
    from app.domain.hashing import digest
    job, output, *_ = saved_job(repo, media)
    service = PlaybackService(repo)
    recipe = service._recipe(job, output)
    groups = [group.model_copy(update={"text": "یہ اچھا", "words": [], "word_ids": []}) if number == 0 else group
              for number, group in enumerate(recipe.captions.groups)]
    changed = recipe.model_copy(update={"captions": recipe.captions.model_copy(update={"groups": groups})})
    assert not any("missing from the video" in warning for warning in service._manifest(recipe).warnings)
    assert "1 caption is missing from the video, because the caption fonts do not have its letters." in service._manifest(changed).warnings
    assert service._manifest(changed).captions.groups[0].text == "یہ اچھا" and digest(recipe) != digest(changed)


def test_captured_preview_survives_project_edits_database_restart_and_never_rerenders_cached_work(repo, media, monkeypatch):
    job, output, original, _ = saved_job(repo, media)
    service = PlaybackService(repo)
    prepared = service.prepare(job.id, output, job.revision)
    snapshot = repo.get_revision(job.project_id, job.revision).snapshot
    repo.save(job.project_id, job.revision, snapshot.model_copy(update={"asset_ids": [original.id]}))
    monkeypatch.setattr("app.storage.playback_service.render_sequence", lambda *a, **k: pytest.fail("Cached playback rerendered"))
    other = Database(repo.store.root)
    other.upgrade()
    try:
        reopened = PlaybackService(Repository(other))
        assert reopened.read(job.id, output, job.revision) == prepared
        assert reopened.prepare(job.id, output, job.revision) == prepared
        with other.engine.connect() as connection:
            assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0021"
            assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []
    finally:
        other.close()


@pytest.mark.parametrize("wrong", ["revision", "source", "other_job"])
def test_playback_requires_captured_render_membership_before_reading_any_recipe(repo, media, wrong):
    job, output, original, _ = saved_job(repo, media)
    service = PlaybackService(repo)
    if wrong == "revision":
        call = lambda: service.read(job.id, output, job.revision + 1)
    elif wrong == "source":
        call = lambda: service.read(job.id, original.id, job.revision)
    else:
        other, _, _, _ = saved_job(repo, media)
        call = lambda: service.read(other.id, output, other.revision)
    with pytest.raises(StoreError) as failure:
        call()
    assert failure.value.code in {"playback_revision_mismatch", "playback_output_mismatch"}


def test_partial_job_retains_its_valid_output_and_timed_text(repo, media):
    job, output, _, captions = saved_job(repo, media, partial=True)
    assert PlaybackService(repo).read(job.id, output, job.revision).captions == captions
    assert repo.get_job(job.id).state == "partial"


def test_unrecorded_historical_output_keeps_exact_bytes_with_explicit_interactive_unavailability(repo, media):
    assets = AssetService(repo)
    project = repo.create_project(ProjectCreate(name="Earlier output"))
    queue = JobQueue(repo)
    job = queue.submit(JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key="historical"),
        WorkPlan(workflow="clip_extraction", stages=["render"]))
    path = repo.store.root / "clips" / f"{new_id()}.mp4"
    path.write_bytes((media / "source.mp4").read_bytes())
    asset = assets.register_legacy_output(path, "clip", job.id, 1)
    claim = queue.claim(new_id())
    queue.complete(claim, StageOutput(artifact_ids=[asset.id]))
    with pytest.raises(StoreError) as failure:
        PlaybackService(repo).read(job.id, asset.id, 1)
    assert failure.value.code == "playback_unavailable"
    assert assets.resolve(asset.id)[0].sha256 == sha256_file(media / "source.mp4")


def test_missing_clean_video_can_be_restored_without_rerendering_the_original(repo, media):
    job, output, _, _ = saved_job(repo, media)
    service = PlaybackService(repo)
    record = service.prepare(job.id, output, job.revision)
    _, path = repo.asset_path(record.clean_asset_id)
    held = repo.store.check(path.with_suffix(".held"))
    assert path.is_relative_to(repo.store.root) and held.is_relative_to(repo.store.root)
    path.rename(held)
    try:
        assert service.read(job.id, output, job.revision).clean_asset_id is None
        assert AssetService(repo).resolve(output)
    finally:
        held.rename(path)
    assert service.read(job.id, output, job.revision).clean_asset_id == record.clean_asset_id


def test_renderer_changes_withhold_new_interactive_work_and_preserve_saved_output(repo, media, monkeypatch):
    job, output, _, _ = saved_job(repo, media)
    original_hash = repo.get_asset(output).sha256
    monkeypatch.setattr("app.storage.playback_service.render_fingerprints", lambda: {"ffmpeg": "changed", "font": "changed"})
    with pytest.raises(StoreError) as failure:
        PlaybackService(repo).prepare(job.id, output, job.revision)
    assert failure.value.code == "playback_renderer_changed"
    assert AssetService(repo).resolve(output)[0].sha256 == original_hash


def test_changed_recipe_bytes_never_supply_unvalidated_timing(repo, media):
    job, output, _, _ = saved_job(repo, media)
    linked = repo.resolve_alias("playback_recipe", output)
    _, path = repo.asset_path(linked)
    original = path.read_bytes()
    changed = json.loads(original)
    changed["sequence"]["items"][0]["source"]["start_us"] += 1
    path.write_text(json.dumps(changed), encoding="utf-8")
    try:
        with pytest.raises(StoreError) as failure:
            PlaybackService(repo).read(job.id, output, job.revision)
        assert failure.value.code == "asset_changed"
    finally:
        path.write_bytes(original)


def test_legacy_clip_adapter_retains_recipe_after_its_attempt_file_is_moved(repo, media, monkeypatch):
    monkeypatch.setattr("face_crop.analyze_face_positions", lambda *a, **k: {"detection_rate": 0})
    job, output, original, _ = saved_job(repo, media, legacy=True)
    record = PlaybackService(repo).read(job.id, output, job.revision)
    assert record.sequence.items[0].asset_id == original.id and record.captions
    assert record.sequence.items[0].source.start_us == 133367


@pytest.mark.parametrize("expression", ["12", "if(lt(t,0.4),12,40)"])
def test_saved_legacy_face_crop_position_and_clock_are_kept_in_clean_preview(repo, media, expression):
    job, output, _, _ = saved_job(repo, media, crop_x=expression)
    record = PlaybackService(repo).prepare(job.id, output, job.revision)
    assert probe_media(repo.asset_path(record.clean_asset_id)[1]).video.width == 96
    assert record.sequence.items[0].source.start_us == 133367
    assert np.array_equal(decoded(repo, output, audio=True), decoded(repo, record.clean_asset_id, audio=True))


def test_retention_keeps_playback_source_recipe_clean_video_and_thumbnail_graph(repo, media):
    job, output, original, _ = saved_job(repo, media)
    record = PlaybackService(repo).prepare(job.id, output, job.revision)
    retention = RetentionService(repo)
    with repo.engine.connect() as connection:
        protected = retention._graph(connection)["protected"]
    expected = {output, original.id, record.clean_asset_id, repo.resolve_alias("playback_recipe", output),
        *(thumbnail.asset_id for thumbnail in record.thumbnails)}
    assert expected <= protected


def test_prepared_http_metadata_video_images_and_ranges_keep_inline_attachment_and_leases(repo, media, monkeypatch):
    job, output, _, _ = saved_job(repo, media)
    import main
    monkeypatch.setattr(main, "settings", get_settings())
    with TestClient(main.app) as client:
        route = f"/api/v1/jobs/{job.id}/outputs/{output}/playback"
        read = client.get(route, params={"revision": job.revision})
        assert read.status_code == 200 and read.json()["clean_asset_id"] is None
        response = client.post(route, json={"schema_version": 1, "revision": job.revision})
        assert response.status_code == 200, response.text
        record = PlaybackManifest.model_validate(response.json())
        assert client.get(route, params={"revision": job.revision}).json() == response.json()
        assert client.get(route, params={"revision": job.revision + 1}).status_code == 409
        assert client.post(route, json={"revision": job.revision, "path": "../source"}).status_code == 422
        for asset_id, media_type in [(output, "video/mp4"), (record.clean_asset_id, "video/mp4"), (record.thumbnails[0].asset_id, "image/png")]:
            path = f"/api/v1/assets/{asset_id}/content"
            inline = client.get(path + "?inline=true", headers={"Range": "bytes=0-0"})
            assert inline.status_code == 206 and len(inline.content) == 1
            assert inline.headers["content-type"] == media_type
            assert inline.headers["content-disposition"].startswith("inline")
            attachment = client.get(path)
            assert attachment.headers["content-disposition"].startswith("attachment")
            assert attachment.content == repo.asset_path(asset_id)[1].read_bytes()
        with repo.engine.connect() as connection:
            assert connection.execute(sa.select(sa.func.count()).select_from(t.download_leases)).scalar_one() == 0


def test_output_window_covers_prepared_playback_and_thumbnails(repo, media, monkeypatch):
    from test_worker import Clock

    monkeypatch.setenv("CLIPR_CLIP_OUTPUT_RETENTION_MODE", "enforce")
    get_settings.cache_clear()
    job, output, source, _ = saved_job(repo, media)
    clock = Clock()
    clock.now = job.updated_at
    monkeypatch.setattr("app.storage.playback_service.utc_now", clock)
    access = RetentionService(repo, clock=clock)
    service = PlaybackService(repo)
    clock.advance(1199)
    manifest = service.prepare(job.id, output, job.revision)
    assert manifest.clean_asset_id and manifest.thumbnails
    ids = [manifest.clean_asset_id, *(item.asset_id for item in manifest.thumbnails)]
    for aid in ids:
        access.release_download(access.acquire_download(aid, job_id=job.id))
    clock.advance(1)
    for aid in ids:
        with pytest.raises(StoreError, match="expired"):
            access.acquire_download(aid)
    for method in (service.read, service.prepare):
        with pytest.raises(StoreError, match="expired"):
            method(job.id, output, job.revision)
    access.release_download(access.acquire_download(source.id))
    access.sweep()
    for aid in [output, *ids]:
        assert repo.get_asset(aid).availability == "expired"
    assert repo.asset_path(source.id)[1].exists()
    assert service._recipe(service._output(job.id, output, job.revision), output).output_asset_id == output


def test_invalid_thumbnail_and_caption_clocks_fail_the_public_contract(repo, media):
    job, output, _, _ = saved_job(repo, media)
    manifest = PlaybackService(repo).read(job.id, output, job.revision)
    with pytest.raises(ValidationError):
        PlaybackManifest.model_validate({**manifest.model_dump(mode="json"), "clean_asset_id": new_id(),
            "thumbnails": [PlaybackThumbnail(asset_id=new_id(), time_us=manifest.sequence.duration_us).model_dump()]})


@pytest.mark.parametrize("kind", ["preview", "export"])
def test_saved_timeline_jobs_recover_playback_from_their_captured_export_record(repo, media, kind):
    original = AssetService(repo).import_source_path(media / "source.mp4")
    project = repo.create_project(ProjectCreate(name="Timeline playback"))
    duration = 973469
    sequence = Sequence(id=new_id(), width=96, height=160, duration_us=duration,
        items=[SequenceItem(id=new_id(), asset_id=original.id, source=Interval(start_us=133367, end_us=133367 + duration),
            timeline=Interval(start_us=0, end_us=duration), framing="fit")],
        captions=[CaptionCue(id=new_id(), text="A saved phrase", timeline=Interval(start_us=100003, end_us=650009))],
        audio=[AudioItem(id=new_id(), asset_id=original.id, source=Interval(start_us=133367, end_us=133367 + duration),
            timeline=Interval(start_us=0, end_us=duration), role="original")])
    revision = repo.save(project.id, 1, EditSnapshot(asset_ids=[original.id], sequences=[sequence]))
    job = JobService(repo).submit(JobRequest(project_id=project.id, revision=revision.revision, kind=kind,
        sequence_id=sequence.id, idempotency_key="timeline"))
    worker = Worker(repo)
    try:
        assert worker.run_once() and worker.run_once()
    finally:
        worker.queue.forget_worker(worker.worker_id)
    job = repo.get_job(job.id)
    assert job.state == "completed", job.model_dump(mode="json")
    record = PlaybackService(repo).read(job.id, job.stages[-1].artifact_ids[0], job.revision)
    assert record.sequence.id == sequence.id and record.captions.groups[0].text == "A saved phrase"
    assert record.sequence.items[0].source.start_us == 133367


def test_recipe_and_output_registration_roll_back_together_on_a_lost_publication(repo, media, monkeypatch):
    original = AssetService(repo).import_source_path(media / "source.mp4")
    project = repo.create_project(ProjectCreate(name="Atomic playback publication"))
    queue = JobQueue(repo)
    job = queue.submit(JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key="atomic"),
        WorkPlan(workflow="clip_extraction", stages=["render"]))
    claim = queue.claim(new_id())
    path = repo.store.root / "clips" / f"{new_id()}.mp4"
    with capture_renders() as records:
        render_source(str(repo.asset_path(original.id)[1]), str(path), ExportSpec(width=96, height=160, duration_us=500003))
    assets = AssetService(repo)
    from app.storage.asset_service import inspect_asset
    from app.domain.records import Provenance
    metadata, media_type = inspect_asset(path)
    output = assets._record(path, metadata, media_type, Provenance(origin="derived", parent_asset_ids=[original.id]))
    recipe = captured_recipe(repo, job, output.id, records, path)
    linked = write_playback_data(repo, recipe)
    register = repo.register_asset
    def interrupted(asset, *args, **kwargs):
        if asset.id == linked[0].id:
            raise StoreError("publication_interrupted", "Publication was interrupted.", 503)
        return register(asset, *args, **kwargs)
    monkeypatch.setattr(repo, "register_asset", interrupted)
    with pytest.raises(StoreError):
        queue.register_asset(claim, output, path, alias=("clip", job.id, 1), playback_recipe=linked)
    with repo.engine.connect() as connection:
        assert connection.execute(sa.select(t.assets.c.id).where(t.assets.c.id.in_([output.id, linked[0].id]))).all() == []
        assert connection.execute(sa.select(t.aliases.c.asset_id).where(t.aliases.c.legacy_id.in_([job.id, output.id]))).all() == []
