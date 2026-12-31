import asyncio
from dataclasses import replace
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from app.core.settings import get_settings, initialize_storage
from app.media.assets import AssetStore, assert_distinct, safe_id, staged_output
from app.media.errors import MediaError
from app.media.probe import binary, parse_probe, probe_media, validate_image, validate_media
from app.media.process import run_process
from app.media.render import render_media


@pytest.fixture
def media_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPR_ENV_FILE", "")
    monkeypatch.setenv("CLIPR_DATA_DIR", str(tmp_path / "data"))
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "PEXELS_API_KEY", "PIXABAY_API_KEY"):
        monkeypatch.setenv(name, "")
    get_settings.cache_clear()
    settings = get_settings()
    initialize_storage(settings)
    yield settings
    get_settings.cache_clear()


@pytest.fixture
def media(media_env, tmp_path):
    from tools.generate_fixtures import generate
    try:
        binary("ffmpeg"), binary("ffprobe")
    except MediaError:
        pytest.skip("Real-media tests require CLIPR_FFMPEG and CLIPR_FFPROBE")
    directory = tmp_path / "fixtures"
    generate(directory)
    return directory


def test_probe_preserves_rational_rates_rotation_and_unknown_sar():
    metadata = parse_probe({"format": {"duration": "2.000001", "format_name": "mov"}, "streams": [{
        "index": 0, "codec_type": "video", "codec_name": "h264", "width": 180, "height": 400,
        "avg_frame_rate": "30000/1001", "r_frame_rate": "60000/1001", "sample_aspect_ratio": "N/A",
        "time_base": "1/90000", "side_data_list": [{"rotation": -90}],
    }]})
    assert metadata.duration_us == 2_000_001
    assert metadata.video.frame_rate == Fraction(30000, 1001)
    assert metadata.video.nominal_frame_rate == Fraction(60000, 1001)
    assert metadata.video.sample_aspect_ratio is None
    assert metadata.video.rotation == -90


@pytest.mark.parametrize("duration", ["NaN", "Infinity", "0", "-1", "N/A"])
def test_unknown_or_invalid_duration_is_not_invented(duration):
    with pytest.raises(MediaError, match="metadata"):
        parse_probe({"format": {"duration": duration}, "streams": [{"index": 0, "codec_type": "video", "width": 10, "height": 10}]})


def test_actual_probe_and_specific_failures(media, media_env, monkeypatch):
    av = probe_media(media / "landscape_audio.mp4", required=("video", "audio"))
    assert av.duration_us == 1_200_000
    assert (av.video.width, av.video.height) == (320, 180)
    assert av.video.frame_rate == Fraction(25, 1)
    assert av.audio.sample_rate == 16000
    for name, code, required in (("corrupt.mp4", "invalid_media", ()), ("missing.mp4", "media_missing", ()), ("narrow_silent.mp4", "no_audio", ("audio",))):
        with pytest.raises(MediaError) as caught:
            probe_media(media / name, required=required)
        assert caught.value.code == code
    monkeypatch.setenv("CLIPR_FFPROBE", str(media / "missing.exe"))
    get_settings.cache_clear()
    with pytest.raises(MediaError) as caught:
        probe_media(media / "landscape_audio.mp4")
    assert caught.value.code == "ffprobe_unavailable"


@pytest.mark.parametrize("getter", ["clipper.get_video_duration", "short_composer.get_video_duration", "scene_video_builder.get_duration", "face_crop.get_video_dimensions"])
def test_legacy_probe_helpers_reject_corrupt_media(media, getter):
    import importlib
    module, name = getter.rsplit(".", 1)
    with pytest.raises(MediaError):
        getattr(importlib.import_module(module), name)(str(media / "corrupt.mp4"))


@pytest.mark.parametrize("identifier", ["..", "../escape", "C:drive", "CON", "x\\y", "x.", "x ", "x:stream", ""])
def test_untrusted_asset_ids_are_rejected(identifier):
    with pytest.raises(MediaError):
        safe_id(identifier)


def test_attempt_ownership_and_aliases(media_env, tmp_path):
    store = AssetStore()
    original = media_env.directory("uploads") / "source.mov"
    original.write_bytes(b"preserved")
    for path in (tmp_path / "escape.mp4", store.root / "tmp" / ".." / "escape.mp4"):
        with pytest.raises(MediaError):
            store.check(path)
    with store.attempt() as attempt:
        temporary = Path(attempt.path(".wav"))
        temporary.write_bytes(b"temporary")
        with pytest.raises(MediaError):
            attempt.owned(original)
        with pytest.raises(MediaError):
            assert_distinct((original,), original)
        alias = media_env.directory("uploads") / "hardlink.mov"
        os.link(original, alias)
        with pytest.raises(MediaError):
            assert_distinct((original,), alias)
    assert not temporary.exists()
    assert original.read_bytes() == b"preserved"


def test_linked_storage_is_rejected(media_env, tmp_path):
    store = AssetStore()
    target = tmp_path / "outside"
    target.mkdir()
    link = store.root / "tmp" / "linked"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        # NTFS junctions do not require Windows Developer Mode. Both paths are
        # inside this test's temporary root; unlink below removes only the link.
        quote = lambda value: "'" + str(value).replace("'", "''") + "'"
        subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                        f"New-Item -ItemType Junction -Path {quote(link)} -Value {quote(target)} | Out-Null"],
                       capture_output=True, check=True, timeout=15)
    with pytest.raises(MediaError):
        store.check(link / "output.mp4")
    if link.is_symlink():
        link.unlink()
    else:
        link.rmdir()


def test_failed_validation_never_publishes(media_env):
    destination = media_env.directory("clips") / "bad.mp4"
    with pytest.raises(MediaError):
        with staged_output(destination) as temporary:
            Path(temporary).write_bytes(b"incomplete")
            assert not destination.exists()
    assert not destination.exists()
    assert not list(media_env.directory("tmp").iterdir())


def test_atomic_publication_preserves_existing_output_and_required_audio(media, media_env):
    destination = media_env.directory("clips") / "good.mp4"
    with staged_output(destination, required=("video", "audio")) as temporary:
        shutil.copy2(media / "landscape_audio.mp4", temporary)
        assert not destination.exists()
    assert destination.read_bytes() == (media / "landscape_audio.mp4").read_bytes()
    before = destination.read_bytes()
    with pytest.raises(MediaError) as caught:
        with staged_output(destination):
            pytest.fail("Existing artifact must not be opened for writing")
    assert caught.value.code == "output_exists"
    assert destination.read_bytes() == before
    with pytest.raises(MediaError) as caught:
        with staged_output(media_env.directory("clips") / "silent.mp4", required=("video", "audio")) as temporary:
            shutil.copy2(media / "narrow_silent.mp4", temporary)
    assert caught.value.code == "no_audio"


def test_real_render_and_decode(media, media_env):
    source = str(media / "landscape_audio.mp4")
    output = str(media_env.directory("clips") / "rendered.mp4")
    progress = []
    render_media(["-i", source, "-t", "0.4", "-c:v", "libx264", "-c:a", "aac"], output,
                 inputs=(source,), required=("video", "audio"), progress=progress.append)
    assert validate_media(output, required=("video", "audio")).duration > 0
    assert any(line == "progress=end" for line in progress)
    with pytest.raises(MediaError):
        render_media(["-i", source, "-c:v", "nonexistent_encoder"], str(media_env.directory("clips") / "failed.mp4"), inputs=(source,))
    assert not (media_env.directory("clips") / "failed.mp4").exists()


@pytest.mark.parametrize("events,stall_at", [
    ([(400, "frame=0")], 600),
    ([(400, "frame=1"), (800, "frame=2"), (1200, "frame=2"), (1399, "progress=continue")], 1400),
])
def test_export_uses_job_deadline_only_while_frames_advance(monkeypatch, events, stall_at):
    from app.media import render
    from app.storage import resource_service

    now = 0
    observed = []
    stop = threading.Event()
    monkeypatch.setattr(render, "monotonic", lambda: now)
    monkeypatch.setattr(resource_service, "current_execution", lambda: SimpleNamespace(remaining=lambda: 1800))

    def simulate(command, *, timeout, cancel, progress, monitor):
        nonlocal now
        assert timeout == 1800 and cancel is stop
        monitor()
        for now, line in events:
            progress(line)
            monitor()
        now = stall_at
        monitor()

    monkeypatch.setattr(render, "run_process", simulate)
    with pytest.raises(MediaError) as error:
        render._run_encoder(["ffmpeg"], timeout=600, cancel=stop, progress=observed.append, use_job_deadline=True)
    assert error.value.code == "render_stalled" and error.value.retryable
    assert observed == [line for _, line in events]


def test_valid_container_with_damaged_frames_fails_decode(media, media_env):
    source = str(media / "landscape_audio.mp4")
    output = media_env.directory("uploads") / "damaged.mp4"
    render_media(["-i", source, "-c", "copy", "-movflags", "+faststart"], str(output), inputs=(source,))
    data = bytearray(output.read_bytes())
    packet = data.index(b"mdat") + 4
    data[packet:packet + 512] = b"\xff" * 512
    output.write_bytes(data)
    assert probe_media(output).video is not None
    with pytest.raises(MediaError) as caught:
        validate_media(output)
    assert caught.value.code == "media_decode_failed"


def test_process_timeout_terminates_descendant_and_keeps_partial_private(media_env):
    beat = media_env.directory("uploads") / "child_heartbeat"
    child = f"import time; from pathlib import Path; p=Path({str(beat)!r});\nwhile True:\n p.write_text(str(time.time())); time.sleep(.02)"
    parent = f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',{child!r}]); time.sleep(60)"
    output = media_env.directory("clips") / "timeout.mp4"
    with pytest.raises(MediaError) as caught:
        with staged_output(output) as temporary:
            Path(temporary).write_bytes(b"partial")
            run_process([sys.executable, "-c", parent], timeout=1.5)
    assert caught.value.code == "process_timeout"
    assert beat.exists(), "Child must have run before timing out"
    before = beat.read_text()
    time.sleep(0.2)
    assert beat.read_text() == before, "Descendant survived its parent's timeout"
    assert not output.exists()
    assert not list(media_env.directory("tmp").iterdir())


def test_process_cancel_and_bounded_capture(media_env):
    cancel = threading.Event()
    timer = threading.Timer(0.3, cancel.set)
    timer.start()
    try:
        with pytest.raises(MediaError) as caught:
            run_process([sys.executable, "-c", "import time; time.sleep(60)"], cancel=cancel)
        assert caught.value.code == "process_cancelled"
    finally:
        timer.join()
    result = run_process([sys.executable, "-c", "import sys; sys.stdout.write('a'*100000); sys.stderr.write('b'*100000)"], capture_limit=1024)
    assert len(result.stdout) == len(result.stderr) == 1024
    with pytest.raises(MediaError) as caught:
        run_process([str(media_env.data_dir / "missing.exe")])
    assert caught.value.code == "binary_unavailable"


def test_cancel_during_validation_cannot_publish(media_env):
    store = AssetStore()
    cancel = threading.Event()
    destination = media_env.directory("clips") / "cancelled.mp4"
    with store.attempt() as attempt:
        temporary = Path(attempt.path(".mp4"))
        temporary.write_bytes(b"fixture")
        with pytest.raises(MediaError) as caught:
            store.publish(attempt, temporary, destination, validate=lambda p: cancel.set(), cancel=cancel)
        assert caught.value.code == "process_cancelled"
    assert not destination.exists()


def test_successful_parent_exit_reaps_descendants(media_env):
    beat = media_env.directory("uploads") / "exit_heartbeat"
    child = f"import time; from pathlib import Path; p=Path({str(beat)!r});\nwhile True:\n p.write_text(str(time.time())); time.sleep(.02)"
    parent = f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',{child!r}]); time.sleep(.7)"
    run_process([sys.executable, "-c", parent], timeout=5)
    before = beat.read_text()
    time.sleep(.2)
    assert beat.read_text() == before


@pytest.mark.parametrize("suffix", [".mov", ".webm", ".MP4"])
def test_non_mp4_original_survives_audio_failures(media, media_env, monkeypatch, suffix):
    import audio_analyzer, transcriber
    original = media_env.directory("uploads") / f"original{suffix}"
    shutil.copy2(media / "landscape_audio.mp4", original)
    before = hashlib.sha256(original.read_bytes()).hexdigest()
    def fail(*args, **kwargs):
        raise RuntimeError("offline provider failure")
    monkeypatch.setattr(audio_analyzer, "compute_energy_timeline", fail)
    assert audio_analyzer.analyze_audio(str(original), []) ["available"] is False
    monkeypatch.setattr(transcriber, "get_groq_client", fail)
    with pytest.raises(MediaError) as caught:
        transcriber.transcribe_audio(str(original))
    assert caught.value.code == "provider_request_failed" and caught.value.retryable is False
    assert hashlib.sha256(original.read_bytes()).hexdigest() == before
    assert not list(media_env.directory("tmp").iterdir())


def test_no_speech_is_distinct_from_no_audio(media, monkeypatch):
    import transcriber
    from app.providers.speech import ProviderResponse, SpeechLimits
    monkeypatch.setattr(transcriber, "GroqTranscriptionProvider", lambda **kwargs: SimpleNamespace(
        provider="offline", model="fixture", version="fixture-v1", limits=SpeechLimits(),
        transcribe=lambda audio: ProviderResponse(b'{"text":"", "segments":[]}')))
    for source, code in (("landscape_audio.mp4", "no_speech"), ("narrow_silent.mp4", "no_audio")):
        with pytest.raises(MediaError) as caught:
            transcriber.transcribe_audio(str(media / source))
        assert caught.value.code == code


def test_html_images_and_failed_scenes_are_not_success(media, media_env, monkeypatch):
    import image_generator, scene_video_builder
    class Response:
        status_code, headers = 200, {}
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def raise_for_status(self):
            pass
        def iter_content(self, **kwargs):
            yield b"<html>" + b"x" * 20000
    response = Response()
    monkeypatch.setattr(image_generator.requests, "get", lambda *a, **k: response)
    image_path = str(media_env.directory("shorts") / "image.jpg")
    assert not image_generator.generate_ai_image("test", image_path)
    assert not Path(image_path).exists()
    with pytest.raises(MediaError) as caught:
        validate_image(media / "provider_html.jpg")
    assert caught.value.code == "invalid_image"
    monkeypatch.setattr(scene_video_builder, "generate_ai_image", lambda *a: False)
    monkeypatch.setattr(scene_video_builder, "fetch_best_video_for_scene", lambda *a: False)
    scene = {"scene_id": "../untrusted", "duration": 1, "visual_description": "test"}
    # build_script_video creates internal IDs; model IDs cannot reach paths.
    with pytest.raises(MediaError) as caught:
        scene_video_builder.build_script_video([scene], str(media / "audio_only.wav"), str(media_env.directory("tmp")), str(media_env.directory("shorts") / "bad.mp4"))
    assert caught.value.code == "scene_asset_failed"
    assert caught.value.items[0]["scene_id"] == 1
    assert not (media_env.directory("shorts") / "bad.mp4").exists()
    assert scene["scene_id"] == "../untrusted"


def test_caption_failure_never_exports_plain_clip(media, media_env, monkeypatch):
    import clipper
    import app.media.ass_captions as captions
    import app.media.export as exporter
    from app.media.captions import track_from_entries
    source = str(media / "landscape_audio.mp4")
    destination = str(media_env.directory("clips") / "captioned.mp4")
    with pytest.raises(MediaError) as caught:
        clipper.add_captions_to_clip(source, [], 0, 1, destination)
    assert caught.value.code == "missing_captions"
    def fail(*args, **kwargs):
        raise MediaError("process_failed", "Caption rendering failed.")
    monkeypatch.setattr(exporter, "render_media", fail)
    with pytest.raises(MediaError) as caught:
        captions.burn_captions(source, track_from_entries([{"text": "hello", "start": 0, "end": .2}], 300_000), destination)
    assert caught.value.code == "process_failed"
    assert not Path(destination).exists()


def test_blank_caption_text_is_not_a_successful_overlay(media_env):
    from app.media.captions import track_from_entries
    destination = str(media_env.directory("clips") / "blank.mp4")
    with pytest.raises(MediaError) as caught:
        track_from_entries([{"text": "  ", "start": 0, "end": 1}], 1_000_000)
    assert caught.value.code == "missing_captions"
    assert not Path(destination).exists()


@pytest.mark.parametrize("events", [[], [{"type": "WordBoundary", "text": " ", "offset": 0, "duration": 1000000}]])
def test_missing_word_timing_does_not_masquerade_as_segments(events):
    from app.domain.timeline import ScriptWord
    from app.providers.narration_alignment import align_boundaries
    with pytest.raises(MediaError) as caught:
        align_boundaries(json.dumps(events).encode(), [ScriptWord(id="a" * 32, text="sentence")], 1_000_000)
    assert caught.value.code in {"missing_narration_timing", "alignment_text_mismatch"}


def test_actual_clip_and_short_composition(media, media_env):
    import clipper, short_composer
    source = str(media / "landscape_audio.mp4")
    clips = clipper.process_all_clips(source, [{"clip_number": 8, "start_time": 0, "end_time": .6}],
                                      [{"start": 0, "end": .6, "text": "Tiny media fixture"}],
                                      str(media_env.directory("clips") / "actual"), "actual")
    assert clips[0]["status"] == "success", clips
    encoded = validate_media(clips[0]["output_path"], required=("video", "audio"))
    assert (encoded.video.width, encoded.video.height) == (1080, 1920)
    assert encoded.video.sample_aspect_ratio == 1
    output = str(media_env.directory("shorts") / "actual.mp4")
    short_composer.compose_short(source, str(media / "audio_only.wav"), [{"start": 0, "end": .8, "text": "Tiny fixture"}], output, 1)
    encoded = validate_media(output, required=("video", "audio"))
    assert (encoded.video.width, encoded.video.height) == (1080, 1920)
    assert not list(media_env.directory("tmp").iterdir())


def test_scene_concatenation_validates_real_media(media, media_env):
    from scene_video_builder import concatenate_scenes
    # Apostrophes and spaces must survive concat-demuxer escaping on Windows.
    special = media_env.directory("uploads") / "creator's clip.mp4"
    shutil.copy2(media / "landscape_audio.mp4", special)
    destination = str(media_env.directory("shorts") / "concat.mp4")
    concatenate_scenes([str(special), str(special)], destination)
    assert 2.3 < validate_media(destination).duration < 3


def test_partial_clips_keep_valid_files_and_ignore_model_numbers(media, media_env, monkeypatch):
    import clipper
    source = str(media / "landscape_audio.mp4")
    def extract(video, start, end, output, vertical=True, **framing_options):
        if start > 0:
            raise MediaError("test_render_failed", "Fixture render failed.")
        shutil.copy2(video, output)
    monkeypatch.setattr(clipper, "extract_clip", extract)
    items = [{"clip_number": "../../escape", "start_time": 0, "end_time": 1}, {"clip_number": "../../escape", "start_time": .1, "end_time": 1}]
    result = clipper.process_all_clips(source, items, [], str(media_env.directory("clips") / "test"), "test", False)
    assert [r["status"] for r in result] == ["success", "error"]
    assert [r["clip_number"] for r in result] == [1, 2]
    assert Path(result[0]["output_path"]).exists()
    assert result[1]["error_detail"]["code"] == "test_render_failed"


@pytest.fixture
def api(media_env, monkeypatch):
    import main
    monkeypatch.setattr(main, "settings", media_env)
    for name in ("DOWNLOADS", "CLIPS", "SHORTS", "UPLOADS"):
        monkeypatch.setattr(main, f"{name}_DIR", str(media_env.directory(name.lower())))
    return main


@pytest.mark.parametrize("outcome", ["empty", "failed", "partial", "no_candidates"])
def test_job_outcomes_and_item_failures(media, api, monkeypatch, outcome):
    from app.domain.records import JobRequest, ProjectCreate
    from app.storage.asset_service import AssetService
    from app.storage.database import Database
    from app.storage.repository import Repository
    from app.worker.contracts import StageOutput, WorkPlan
    from app.worker.queue import JobQueue
    from app.worker.runtime import Worker
    import app.worker.workflows as workflows
    failed = {"status": "error", "clip_number": 2, "error_detail": MediaError("test_error", "Fixture failure.").public()}
    success = {"status": "success", "clip_number": 1, "duration": 1, "output_path": "fixture-output"}
    database = Database(api.settings.data_dir)
    database.upgrade()
    try:
        repo = Repository(database)
        asset = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
        monkeypatch.setattr(workflows, "publish_creation", lambda *args, saved_recipe=None, shot_people=None: asset)
        queue = JobQueue(repo)
        project = repo.create_project(ProjectCreate(name="Aggregation fixture"))
        submitted = queue.submit(JobRequest(project_id=project.id, revision=1, kind="clip_extraction", idempotency_key="fixture"),
            WorkPlan(workflow="clip_extraction", stages=["selection", "render"]))
        def handler(context):
            if context.claim.stage == "selection":
                return StageOutput(no_candidates=outcome == "no_candidates")
            processed = [] if outcome == "empty" else [success, failed] if outcome == "partial" else [failed]
            return workflows.clip_results(context, processed)
        worker = Worker(repo, handler=handler)
        worker.run_once()
        if outcome != "no_candidates":
            worker.run_once()
        job = workflows.creation_status(queue, repo.get_job(submitted.id))
    finally:
        database.close()
    assert job["status"] == {"empty": "error", "failed": "error", "partial": "partial", "no_candidates": "done"}[outcome]
    if outcome in {"empty", "failed"}:
        assert job["error_detail"]["code"] == "no_valid_outputs"
    if outcome in {"failed", "partial"}:
        assert job["failures"][0]["clip_number"] == 2
    if outcome == "no_candidates":
        assert job["outcome"] == "no_candidates" and not job["clips"]


def test_downloads_reject_invalid_paths_and_corrupt_outputs(media, media_env, api):
    directory = media_env.directory("clips") / "fixture"
    directory.mkdir()
    shutil.copy2(media / "landscape_audio.mp4", directory / "fixture_clip1.mp4")
    (directory / "fixture_clip2.mp4").write_bytes(b"interrupted")
    with TestClient(api.app) as client:
        assert client.get("/download/clip/fixture/1").status_code == 404
        asset = api.persist_legacy_output(directory / "fixture_clip1.mp4", "clip", "fixture", 1)
        assert client.get("/download/clip/fixture/1").status_code == 200
        assert client.get(f"/api/v1/assets/{asset.id}/content").status_code == 200
        for path in ("/download/clip/fixture/2", "/download/clip/fixture/-1", "/download/clip/C:drive/1", "/download/short/CON"):
            assert client.get(path).status_code == 404
        for _ in range(6):
            assert client.post("/process", json={"youtube_url": "https://youtube.com.evil.invalid/video"}).status_code == 400
        from app.storage import tables as tables
        import sqlalchemy as sa
        with api.app.state.repository.engine.connect() as connection:
            assert connection.execute(sa.select(sa.func.count()).select_from(tables.job_admissions)).scalar_one() == 0


@pytest.mark.parametrize("lasting", [False, True])
def test_a_path_that_briefly_resolves_elsewhere_is_checked_again(tmp_path, monkeypatch, lasting):
    """Windows gives a file another location while it is being deleted. A real escape is still refused."""
    from app.media.assets import AssetStore
    store = AssetStore(tmp_path)
    target, real, answers = tmp_path / "clips" / "clip.mp4", Path.resolve, []

    def resolve(path, strict=False):
        if path == target and (lasting or not answers):
            answers.append(path)
            return real(tmp_path.parent / "elsewhere" / "clip.mp4")
        return real(path, strict)
    monkeypatch.setattr(Path, "resolve", resolve)
    if lasting:
        with pytest.raises(MediaError) as error:
            store.check(target)
        assert error.value.code == "unsafe_storage_path" and len(answers) == 5
    else:
        assert store.check(target) == target and len(answers) == 1
