"""Original-picture reuse, lossless analysis sampling and one final media encode."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from app.core.settings import get_settings, initialize_storage
from app.domain.base import new_id
from app.domain.export import ExportSpec
from app.domain.timeline import Interval, Sequence, SequenceItem
from app.media.assets import AssetStore
from app.media.captions import track_from_entries
from app.media.errors import MediaError
from app.media.export import render_sequence, render_source
from app.media.frames import extract_source_frame, iter_source_frames
from app.media.probe import binary, probe_media
from app.media.process import run_process


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPR_ENV_FILE", "")
    monkeypatch.setenv("CLIPR_DATA_DIR", str(tmp_path / "data"))
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "PEXELS_API_KEY", "PIXABAY_API_KEY"):
        monkeypatch.setenv(name, "")
    get_settings.cache_clear()
    settings = get_settings()
    initialize_storage(settings)
    yield settings
    get_settings.cache_clear()


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    from tools.generate_proxy_fixtures import generate
    folder = generate(tmp_path_factory.mktemp("original-render-sources"))
    run_process([binary("ffmpeg"), "-v", "error", "-copyts", "-itsoffset", "5", "-i", str(folder / "vfr.mp4"),
                 "-c", "copy", str(folder / "offset-vfr.mkv")])
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=3",
                 "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3", "-c:v", "libx264",
                 "-crf", "6", "-pix_fmt", "yuv420p", "-c:a", "aac", "-threads", "1", str(folder / "detail.mp4")])
    return folder


def decoded(path, *, audio=False):
    media = probe_media(path)
    with AssetStore().attempt() as attempt:
        raw = attempt.path(".pcm" if audio else ".rgb")
        options = (["-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "f32le"] if audio else
                   ["-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo"])
        run_process([binary("ffmpeg"), "-v", "error", "-threads", "1", "-i", str(path), *options, "-threads", "1", raw])
        values = np.fromfile(raw, dtype=np.float32 if audio else np.uint8)
        return values if audio else values.reshape(-1, media.video.height, media.video.width, 3)


@pytest.fixture
def encodes(monkeypatch):
    import app.media.render as renderer
    original, commands = renderer.run_process, []
    def observe(arguments, **kwargs):
        if "libx264" in arguments:
            commands.append(list(arguments))
        return original(arguments, **kwargs)
    monkeypatch.setattr(renderer, "run_process", observe)
    return commands


@pytest.mark.parametrize("name,time_us,expected", [
    ("ntsc.mp4", 0, 0), ("ntsc.mp4", 33366, 0), ("ntsc.mp4", 33367, 1),
    ("ntsc.mp4", 133467, 4), ("vfr.mp4", 99999, 0), ("vfr.mp4", 100000, 1),
    ("vfr.mp4", 349999, 1), ("vfr.mp4", 350000, 2), ("vfr.mp4", 999999, 5),
    ("offset-vfr.mkv", 350000, 2), ("offset-vfr.mkv", 349999, 1),
])
def test_lossless_sample_selects_original_frame_at_canonical_source_time(environment, media, encodes, name, time_us, expected):
    destination = str(environment.directory("clips") / "frame.png")
    original = (media / name).read_bytes()
    if name == "offset-vfr.mkv":
        measured = probe_media(media / name)
        assert (measured.start_us, measured.duration_us) == (5_000_000, 1_000_000)
        assert measured.video.duration_us == 1_000_000
    extract_source_frame(media / name, time_us, destination)
    sample = np.array(Image.open(destination).convert("RGB"))[32, 48].astype(int)
    colors = np.array([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)])
    assert np.square(colors - sample).sum(axis=1).argmin() == expected
    assert not encodes and (media / name).read_bytes() == original


@pytest.mark.parametrize("name,size,corners", [
    ("sar.mp4", (320, 100), ["red", "lime", "blue", "yellow"]),
    ("rotated90.mp4", (100, 160), ["lime", "yellow", "red", "blue"]),
    ("rotated_sar.mp4", (100, 320), ["lime", "yellow", "red", "blue"]),
    ("narrow.mp4", (90, 200), ["red", "lime", "blue", "yellow"]),
])
def test_analysis_frame_uses_the_same_rotation_and_display_aspect_as_final_render(environment, media, name, size, corners):
    destination = str(environment.directory("clips") / "frame.png")
    extract_source_frame(media / name, 250000, destination)
    image = Image.open(destination).convert("RGB")
    assert image.size == size
    values = np.array(image).astype(int)
    observed = [values[y, x] for x, y in ((5, 5), (size[0] - 6, 5), (5, size[1] - 6), (size[0] - 6, size[1] - 6))]
    for value, color in zip(observed, corners):
        from PIL import ImageColor
        assert np.max(np.abs(value - ImageColor.getrgb(color))) < 20


@pytest.mark.parametrize("name,times", [
    ("rotated_sar.mp4", [500000, 0, 250000, 250000, 999999]),
    ("vfr.mp4", [0, 99999, 100000, 349999, 350000, 999999]),
    ("offset-vfr.mkv", [0, 99999, 100000, 349999, 350000, 999999]),
])
def test_batched_samples_match_single_frame_pixels(environment, media, monkeypatch, name, times):
    from app.media import frames

    source = media / name
    metadata = probe_media(source)
    with AssetStore().attempt() as attempt:
        expected = []
        for timestamp in times:
            path = extract_source_frame(source, timestamp, attempt.path(".png"))
            with Image.open(path) as image:
                expected.append((image.size, image.tobytes()))
    def unexpected(*args, **kwargs):
        pytest.fail("The batch must reuse the source probe and avoid single-frame fallback")
    monkeypatch.setattr(frames, "probe_media", unexpected)
    monkeypatch.setattr(frames, "extract_source_frame", unexpected)
    actual = []
    for path in iter_source_frames(source, times, metadata=metadata):
        with Image.open(path) as image:
            actual.append((image.size, image.tobytes()))
    assert actual == expected
    assert not list(environment.directory("tmp").iterdir())


def test_failed_frame_batch_retries_valid_times_independently(environment, media, monkeypatch):
    from app.media import frames

    batch_calls = []
    read_frame = frames.extract_source_frame

    def fail_batch(*args, **kwargs):
        batch_calls.append(args[0].count("-i"))
        raise MediaError("process_failed", "Batch failed")

    def read_one(source, timestamp, path, **kwargs):
        if timestamp == 350000:
            raise MediaError("process_failed", "One sample failed")
        return read_frame(source, timestamp, path, **kwargs)

    monkeypatch.setattr(frames, "run_process", fail_batch)
    monkeypatch.setattr(frames, "extract_source_frame", read_one)
    source = media / "vfr.mp4"
    with AssetStore().attempt() as attempt:
        expected = Path(extract_source_frame(source, 100000, attempt.path(".png"))).read_bytes()
    actual = [Path(path).read_bytes() if path else None for path in iter_source_frames(source, [100000, 350000])]
    assert batch_calls == [2]
    assert actual == [expected, None]
    assert not list(environment.directory("tmp").iterdir())


def test_automatic_crop_uses_original_picture_and_only_one_final_encode(environment, media, encodes, monkeypatch):
    import face_crop
    observed = []
    def analyze(path, duration, start_us, aperture, *, metadata):
        assert aperture is None and metadata.video.width == 320
        observed.append((Path(path), duration, start_us))
        return {"mode": "fit", "detection_rate": 0}
    monkeypatch.setattr(face_crop, "analyze_face_positions", analyze)
    spec = ExportSpec(width=192, height=320, duration_us=800003, preset="ultrafast")
    output = str(environment.directory("clips") / "auto.mp4")
    source = media / "detail.mp4"
    original = source.read_bytes()
    face_crop.smart_crop_to_vertical(str(source), output, .333367, spec.duration_us / 1e6, spec=spec)
    assert observed == [(source, spec.duration_us / 1e6, 333367)]
    assert len(encodes) == 1 and str(source) in encodes[0]
    reference = str(environment.directory("clips") / "direct.mp4")
    render_source(str(source), reference, spec, source_start_us=333367, framing="fit")
    assert np.array_equal(decoded(output), decoded(reference))
    assert np.array_equal(decoded(output, audio=True), decoded(reference, audio=True))
    assert source.read_bytes() == original and not list(environment.directory("tmp").iterdir())


def test_face_samples_keep_clip_relative_crop_times_and_absolute_source_positions(environment, monkeypatch):
    import face_crop
    from app.media import frames
    times = []
    def samples(path, requested, *, metadata):
        times.extend(requested)
        yield from ("frame.png" for _ in requested)
    monkeypatch.setattr(frames, "iter_source_frames", samples)
    monkeypatch.setattr(face_crop, "detect_all_faces", lambda path: [{"kind": "face", "cx_fraction": .25, "size_fraction": .2}])
    data = face_crop.analyze_face_positions("source", 7, 10_123_456)
    assert times == [11_123_456, 13_123_456, 15_123_456]
    assert data["mode"] == "static" and data["detection_rate"] == 1


def test_captioned_clip_renders_once_and_retains_occurrence_ids(environment, media, encodes, monkeypatch):
    import clipper
    import face_crop
    import app.media.export as exporter
    monkeypatch.setattr(face_crop, "analyze_face_positions", lambda *args, **kwargs: {"mode": "fit"})
    entries = [{"id": f"{i:032x}", "word": "Go!", "start_us": start, "end_us": end}
               for i, start, end in ((1, 400003, 520007), (2, 700009, 900003))]
    segments = SimpleNamespace(caption_entries=entries)
    tracks, original = [], exporter.render_sequence
    def render(sequence, paths, output, **options):
        from app.media.arcade_split import loop_identity
        assert sequence.arcade_loop == loop_identity()
        tracks.append(options["captions"])
        return original(sequence, paths, output, **options)
    monkeypatch.setattr(exporter, "render_sequence", render)
    output = environment.directory("clips") / "result"
    result = clipper.process_all_clips(str(media / "detail.mp4"), [{"start_time": .333367, "end_time": 1.13337}],
                                     segments, str(output), "fixture")
    assert result[0]["status"] == "success", result
    assert len(encodes) == 1 and str(media / "detail.mp4") in encodes[0]
    words = [w for g in tracks[0].groups for w in g.words]
    assert [(w.id, w.timeline.start_us, w.timeline.end_us) for w in words] == [
        (e["id"], e["start_us"] - 333367, e["end_us"] - 333367) for e in entries]
    assert len(decoded(result[0]["output_path"])) == ExportSpec(duration_us=800003).frame_count


@pytest.mark.parametrize("kind", ["image", "stock", "mixed"])
def test_scene_originals_narration_and_captions_share_one_final_encode(environment, media, encodes, monkeypatch, kind):
    import scene_video_builder as builder
    import shutil
    import copy
    def image(description, output):
        index = int(description)
        if kind == "stock" or kind == "mixed" and index == 1:
            return False
        Image.new("RGB", (96, 160), ("red", "lime", "blue")[index]).save(output)
        return True
    def stock(scene, output):
        shutil.copyfile(media / "source.mp4", output)
        return True
    monkeypatch.setattr(builder, "generate_ai_image", image)
    monkeypatch.setattr(builder, "fetch_best_video_for_scene", stock)
    plan = [{"scene_id": "../model", "duration": 5, "visual_description": str(i), "mood": "dramatic"} for i in range(3)]
    before = copy.deepcopy(plan)
    duration = probe_media(media / "audio_tail.mp4").duration_us
    entries = [{"id": new_id(), "word": "Go!", "start_us": 100003, "end_us": 330007},
               {"id": new_id(), "text": "A coarse phrase", "start_us": 600009, "end_us": 900003}]
    track = track_from_entries(entries, duration)
    output = str(environment.directory("clips") / "scenes.mp4")
    spec = ExportSpec(width=192, height=320, duration_us=duration, preset="ultrafast")
    builder.build_script_video(plan, str(media / "audio_tail.mp4"), str(environment.directory("tmp")), output,
                               spec=spec, captions=track)
    assert len(encodes) == 1 and plan == before
    frames = decoded(output)
    assert len(frames) == spec.frame_count
    if kind == "image":
        colors = np.array([(255, 0, 0), (0, 255, 0), (0, 0, 255)])
        observed = np.square(frames[:, 80, 96].astype(int)[:, None] - colors[None, :]).sum(axis=2).argmin(axis=1)
        for i in range(3):
            left, right = spec.frame_boundary(duration * i // 3), spec.frame_boundary(duration * (i + 1) // 3)
            assert np.all(observed[left:right] == i)
    samples = decoded(output, audio=True)
    assert spec.sample_count <= len(samples) < spec.sample_count + 1024
    assert np.sqrt(np.mean(samples[spec.sample_count - 4800:spec.sample_count - 1024] ** 2)) > .03
    assert not list(environment.directory("tmp").iterdir())


def test_unusable_still_and_outside_frame_time_cannot_publish(environment, media):
    aid = new_id()
    sequence = Sequence(id=new_id(), width=96, height=160, duration_us=200000, items=[SequenceItem(id=new_id(), asset_id=aid,
                        timeline=Interval(start_us=0, end_us=200000))])
    output = str(environment.directory("clips") / "bad.mp4")
    invalid = environment.directory("clips") / "html.jpg"
    invalid.write_text("<html>provider error</html>")
    with pytest.raises(MediaError) as error:
        render_sequence(sequence, {aid: str(invalid)}, output, image_asset_ids={aid})
    assert error.value.code == "invalid_image" and not Path(output).exists()
    with pytest.raises(MediaError) as error:
        extract_source_frame(media / "source.mp4", 1_000_000, output.replace(".mp4", ".png"))
    assert error.value.code == "invalid_frame_time"
