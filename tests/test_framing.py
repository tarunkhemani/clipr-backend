"""Decoded positions, aspect, safety and persistence for initial framing modes."""
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pydantic import ValidationError
import pytest

from app.core.settings import get_settings, initialize_storage
from app.domain.base import Rational, new_id
from app.domain.export import ExportSpec
from app.domain.timeline import CropKeyframe, Interval, Sequence, SequenceItem
from app.media.assets import AssetStore
from app.media.errors import MediaError
from app.media.export import render_sequence, render_source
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
    folder = generate(tmp_path_factory.mktemp("framing-sources"))
    pixels = np.zeros((180, 320, 3), dtype=np.uint8)
    pixels[:, :, 0] = np.arange(320) * 240 // 319
    pixels[:, :, 1] = np.arange(180)[:, None] * 240 // 179
    pixels[:, :, 2] = 48
    Image.fromarray(pixels).save(folder / "coordinates.png")
    circle = Image.new("RGB", (320, 180), "black")
    ImageDraw.Draw(circle).ellipse((130, 60, 190, 120), fill="white")
    circle.save(folder / "circle.png")
    for name in ("coordinates", "circle"):
        run_process([binary("ffmpeg"), "-v", "error", "-loop", "1", "-framerate", "30", "-i",
                     str(folder / f"{name}.png"), "-t", "3", "-c:v", "libx264", "-crf", "10", "-bf", "0",
                     "-pix_fmt", "yuv420p", "-threads", "1", str(folder / f"{name}.mp4")])
    return folder


def rgb(path):
    metadata = probe_media(path)
    with AssetStore().attempt() as attempt:
        raw = attempt.path(".rgb")
        run_process([binary("ffmpeg"), "-v", "error", "-threads", "1", "-i", str(path), "-map", "0:v:0",
                     "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-threads", "1", raw])
        return np.fromfile(raw, dtype=np.uint8).reshape(-1, metadata.video.height, metadata.video.width, 3)


def output(environment, name="framed.mp4"):
    return str(environment.directory("clips") / name)


@pytest.mark.parametrize("source", ["source.mp4", "narrow.mp4", "sar.mp4", "rotated90.mp4", "rotated180.mp4",
                                    "rotated270.mp4", "rotated_sar.mp4"])
@pytest.mark.parametrize("mode", ["fit", "fill"])
def test_decoded_fit_and_fill_preserve_geometry_and_source(environment, media, source, mode):
    path = media / source
    original = path.read_bytes()
    spec = ExportSpec(width=96, height=160, duration_us=200000, preset="ultrafast")
    target = output(environment)
    render_source(str(path), target, spec, framing=mode)
    frames = rgb(target)
    assert frames.shape == (6, 160, 96, 3)
    assert probe_media(target).video.sample_aspect_ratio == 1
    assert path.read_bytes() == original
    if mode == "fill":
        assert frames[0, 5, 5].max() > 150 and frames[0, -6, -6].max() > 150
    else:
        # Fit contains all four coloured source corners, with intentional bars.
        colors = np.array([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)])
        for color in colors:
            assert np.any(np.max(np.abs(frames[0].astype(int) - color), axis=2) < 25)
        assert frames[0, 2, 2].max() < 15
    assert not list(environment.directory("tmp").iterdir())


@pytest.mark.parametrize("source", ["source.mp4", "sar.mp4", "rotated90.mp4", "rotated180.mp4", "rotated270.mp4",
                                    "rotated_sar.mp4", "narrow.mp4"])
def test_manual_rectangles_use_displayed_coordinates(environment, media, source):
    target = output(environment)
    crop = [CropKeyframe(time_us=100000, x=0, y=0, width=.5, height=.5)]
    spec = ExportSpec(width=96, height=160, duration_us=200000, preset="ultrafast")
    render_source(str(media / source), target, spec, crop=crop)
    frame = rgb(target)[0]
    expected = {"rotated90.mp4": (0, 255, 0), "rotated_sar.mp4": (0, 255, 0),
                "rotated180.mp4": (255, 255, 0), "rotated270.mp4": (0, 0, 255)}.get(source, (255, 0, 0))
    assert np.max(np.abs(frame[80, 48].astype(int) - expected)) < 25
    colored = frame.max(axis=2) > 80
    y, x = np.where(colored)
    assert x.min() >= 0 and x.max() < 96 and y.min() >= 0 and y.max() < 160


def test_manual_pan_holds_first_and_last_and_interpolates_both_axes(environment, media):
    target = output(environment)
    crop = [CropKeyframe(time_us=1000000, x=.1, y=.1, width=.2, height=.4),
            CropKeyframe(time_us=2000000, x=.7, y=.5, width=.2, height=.4)]
    spec = ExportSpec(width=96, height=160, duration_us=3000000, preset="ultrafast")
    render_source(str(media / "coordinates.mp4"), target, spec, framing="manual", crop=crop)
    frames = rgb(target)
    assert np.max(np.abs(frames[0].astype(int) - frames[29].astype(int))) < 10
    for index, center in [(0, (.2, .3)), (30, (.2, .3)), (45, (.5, .5)), (60, (.8, .7)), (89, (.8, .7))]:
        expected = np.array(center) * 240
        assert np.max(np.abs(frames[index, 80, 48, :2].astype(int) - expected)) < 9


def test_manual_zoom_and_changing_rectangular_aspect_keep_position_and_square_pixels(environment, media):
    crop = [CropKeyframe(time_us=700000, x=.1, y=.1, width=.2, height=.4),
            CropKeyframe(time_us=1700000, x=.4, y=.3, width=.5, height=.6)]
    spec = ExportSpec(width=96, height=160, duration_us=3000000, preset="ultrafast")
    target = output(environment)
    render_source(str(media / "coordinates.mp4"), target, spec, framing="manual", crop=crop)
    frames = rgb(target)
    assert frames.shape[0] == 90
    for index, center in [(0, (.2, .3)), (21, (.2, .3)), (36, (.425, .45)), (51, (.65, .6)), (89, (.65, .6))]:
        assert np.max(np.abs(frames[index, 80, 48, :2].astype(int) - np.array(center) * 240)) < 9
    # A circle stays circular even as the selected rectangle changes aspect.
    centered = [CropKeyframe(time_us=0, x=.25, y=.25, width=.5, height=.5),
                CropKeyframe(time_us=2000000, x=0, y=.1, width=1, height=.8)]
    circle_target = output(environment, "circle.mp4")
    render_source(str(media / "circle.mp4"), circle_target, spec, crop=centered)
    for frame in rgb(circle_target)[[0, 30, 60, 89]]:
        y, x = np.where(frame.min(axis=2) > 200)
        assert abs((x.max() - x.min()) - (y.max() - y.min())) <= 3


@pytest.mark.parametrize("resize", [False, True])
def test_accelerated_framing_samples_keys_on_the_original_clock(environment, media, resize):
    aid = new_id()
    span = Interval(start_us=0, end_us=3_000_000)
    crop = [CropKeyframe(time_us=600_000, x=.1, y=.1, width=.2, height=.4),
            CropKeyframe(time_us=1_600_000, x=.4, y=.3, width=.5 if resize else .2, height=.6 if resize else .4)]
    sequence = Sequence(id=new_id(), width=96, height=160, duration_us=span.end_us, items=[
        SequenceItem(id=new_id(), asset_id=aid, source=span, timeline=span, framing="manual", crop=crop)])
    paths = {aid: str(media / "coordinates.mp4")}
    spec = ExportSpec.from_sequence(sequence, preset="ultrafast", crf=0)
    normal, faster = output(environment, "normal.mp4"), output(environment, "faster.mp4")
    render_sequence(sequence, paths, normal, spec=spec)
    render_sequence(sequence, paths, faster, spec=spec, clip_rate="2/1")
    assert np.array_equal(rgb(faster), rgb(normal)[::2])


def test_manual_keyframe_clock_includes_fractional_first_frame_after_ntsc_cut(environment, media):
    aid = new_id()
    rate = Rational(numerator=30000, denominator=1001)
    cuts = (0, 111111, 900007)
    crop = [CropKeyframe(time_us=0, x=0, y=.1, width=.4, height=.5),
            CropKeyframe(time_us=500000, x=.5, y=.1, width=.4, height=.5)]
    sequence = Sequence(id=new_id(), width=96, height=160, frame_rate=rate, duration_us=cuts[-1], items=[
        SequenceItem(id=new_id(), intentional_black=True, timeline=Interval(start_us=0, end_us=cuts[1])),
        SequenceItem(id=new_id(), asset_id=aid, source=Interval(start_us=1000000, end_us=1000000 + cuts[-1] - cuts[1]),
                     timeline=Interval(start_us=cuts[1], end_us=cuts[-1]), framing="manual", crop=crop)])
    spec = ExportSpec.from_sequence(sequence, preset="ultrafast")
    target = output(environment)
    render_sequence(sequence, {aid: str(media / "coordinates.mp4")}, target, spec=spec)
    frames = rgb(target)
    first = spec.frame_boundary(cuts[1])
    assert frames[:first].max() < 15
    for index in range(first, len(frames)):
        local = Fraction(index, 1) / rate.fraction() - Fraction(cuts[1], 1000000)
        expected_x = (.2 + min(.5, float(local))) * 240
        assert abs(int(frames[index, 80, 48, 0]) - expected_x) < 9


def test_legacy_dynamic_crop_holds_opening_position_until_first_detection(environment, media):
    from face_crop import build_dynamic_crop_expression
    from app.media.normalization import geometry_for
    from types import SimpleNamespace
    spec = ExportSpec(width=96, height=160, duration_us=3000000, preset="ultrafast")
    geometry = geometry_for(probe_media(media / "coordinates.mp4").video,
                            SimpleNamespace(width=96, height=160, fit="cover"))
    expression = build_dynamic_crop_expression([
        {"time": 1.0, "cx_fraction": .15}, {"time": 2.0, "cx_fraction": .85},
        {"time": 2.9, "cx_fraction": .75}], geometry.scaled_width, 96)
    target = output(environment)
    render_source(str(media / "coordinates.mp4"), target, spec, fit="fill", crop_x=expression)
    frames = rgb(target)
    assert np.max(np.abs(frames[0].astype(int) - frames[30].astype(int))) < 10
    assert frames[0, 80, 48, 0] < 65 and frames[60, 80, 48, 0] > 170


@pytest.mark.parametrize("framing", ["fixed fill", "moving fill", "manual pan"])
def test_odd_crop_offsets_keep_high_depth_chroma_intact(environment, tmp_path, framing):
    source = tmp_path / "chroma.mkv"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
                 "nullsrc=s=160x90:r=30,format=yuv420p10le,geq=lum=600:cb='if(lt(X,25),512,400)':"
                 "cr='if(lt(X,25),512,640)'", "-frames:v", "6", "-c:v", "ffv1", "-threads", "1", str(source)])
    assert probe_media(source).video.pixel_format == "yuv420p10le"
    spec = ExportSpec(width=80, height=90, duration_us=200_000, preset="ultrafast", crf=0)
    target = output(environment)
    if framing == "manual pan":
        # Both axes cross odd offsets, with an odd-sized crop rectangle.
        crop = [CropKeyframe(time_us=time, x=x / 160, y=y / 90, width=81 / 160, height=83 / 90)
                for time, x, y in ((0, 7, 3), (166_667, 12, 6))]
        render_source(str(source), target, spec, crop=crop)
    else:
        render_source(str(source), target, spec, fit="fill", crop_x="7" if framing == "fixed fill" else "6+n")

    frames = rgb(target).astype(int)
    assert frames.shape == (6, 90, 80, 3)
    neutral = frames[:, 35:55, 12:28]
    assert np.ptp(neutral, axis=-1).max() <= 3
    warm = frames[:, 35:55, 60:72]
    assert (warm[..., 0] - warm[..., 1]).min() >= 35
    assert (warm[..., 0] - warm[..., 2]).min() >= 60


@pytest.mark.parametrize("data", [{"mode": "fit", "detection_rate": 0},
                                 {"mode": "center", "detection_rate": .2},
                                 {"mode": "static", "detection_rate": .1, "median_cx": .8},
                                 {"mode": "static", "detection_rate": .9, "median_cx": float("nan")}])
def test_uncertain_face_analysis_preserves_all_source_corners(environment, media, monkeypatch, data):
    import face_crop
    monkeypatch.setattr(face_crop, "analyze_face_positions", lambda *args, **kwargs: data)
    target = output(environment)
    face_crop.smart_crop_to_vertical(str(media / "source.mp4"), target, 0, .2,
                                    spec=ExportSpec(width=96, height=160, duration_us=200000, preset="ultrafast"))
    frame = rgb(target)[0]
    for color in np.array([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]):
        assert np.any(np.max(np.abs(frame.astype(int) - color), axis=2) < 30)


@pytest.mark.parametrize("faces", [[], [{"kind": "body", "cx_fraction": .5, "size_fraction": .1}],
                                    [{"cx_fraction": .2, "size_fraction": .1}, {"cx_fraction": .8, "size_fraction": .1}]])
def test_face_analysis_uses_whole_frame_for_missing_body_only_and_multiple_subjects(environment, monkeypatch, faces):
    import face_crop
    from app.media import frames
    monkeypatch.setattr(frames, "iter_source_frames",
                        lambda path, times, **kwargs: ("frame.png" for _ in times))
    monkeypatch.setattr(face_crop, "detect_all_faces", lambda *args: faces)
    result = face_crop.analyze_face_positions("unused.mp4", 6)
    assert result["mode"] == "fit" and result["reason"]


def test_portrait_crop_follows_foreground_faces_across_a_crowd_sample(environment, monkeypatch):
    import face_crop
    from app.media import frames
    def face(x, size):
        return {"kind": "face", "cx_fraction": x, "size_fraction": size}
    samples = iter(([face(.2, .12), face(.8, .01)], [face(.2, .1), face(.8, .1)],
                    [face(.7, .12), face(.75, .08)], [face(.75, .12)]))
    monkeypatch.setattr(frames, "iter_source_frames",
                        lambda path, times, **kwargs: ("frame.png" for _ in times))
    monkeypatch.setattr(face_crop, "detect_all_faces", lambda path: next(samples))
    tracked = face_crop.analyze_face_positions("unused.mp4", 8, 0, .32)
    assert tracked["mode"] == "dynamic" and tracked["detection_rate"] == .75
    assert tracked["detections"][0]["cx_fraction"] == .2 and tracked["detections"][-1]["cx_fraction"] > .6


def test_new_clips_follow_the_clear_face_and_ignore_false_haar_faces(environment, monkeypatch):
    import face_crop
    from app.media import clear_faces, frames
    monkeypatch.setattr(frames, "iter_source_frames",
                        lambda path, times, **kwargs: ("frame.png" for _ in times))
    fridge = [{"kind": "face", "cx_fraction": .9, "size_fraction": .01}]
    monkeypatch.setattr(face_crop, "detect_all_faces", lambda path: fridge)
    monkeypatch.setattr(clear_faces, "face_boxes", lambda path: [(.41, .33, .43, .36), (.98, .9, 1.01, .92)])
    assert face_crop.analyze_face_positions("unused.mp4", 8, 0, .32)["median_cx"] == .9
    found = face_crop.analyze_face_positions("unused.mp4", 8, 0, .32, clear_faces=True)
    assert found["median_cx"] == pytest.approx(.42) and found["faces"] == []  # Too far apart, so one is followed.
    crowd = [(x, .3, x + .02, .33) for x in (.1, .3, .5, .7)]
    monkeypatch.setattr(clear_faces, "face_boxes", lambda path: crowd)
    assert face_crop.analyze_face_positions("unused.mp4", 8, 0, .32, clear_faces=True)["mode"] == "fit"
    monkeypatch.setattr(clear_faces, "face_boxes", lambda path: [(.41, .33, .43, .36), (.98, .9, .985, .91)])
    found = face_crop.analyze_face_positions("unused.mp4", 8, 0, .32, clear_faces=True, caption_faces=True)
    assert found["mode"] == "static" and found["median_cx"] == pytest.approx(.42) and len(found["faces"][0][1]) == 2
    monkeypatch.setattr(clear_faces, "face_boxes", lambda path: [])
    assert face_crop.analyze_face_positions("unused.mp4", 8, 0, .32, clear_faces=True)["mode"] == "fit"


@pytest.mark.parametrize("look, expected", [("classic", False), ("big-yellow", True)])
def test_only_clips_with_the_new_look_use_the_clear_face_detector(environment, media, monkeypatch, look, expected):
    import clipper
    import face_crop
    seen = []
    monkeypatch.setattr(face_crop, "analyze_face_positions",
                        lambda *args, **kwargs: seen.append(kwargs.get("clear_faces", False)) or {"mode": "fit"})
    result, = clipper.process_all_clips(str(media / "coordinates.mp4"), [{"start_time": 0, "end_time": .2}], [],
        str(environment.directory("clips")), look, add_captions=False, arcade_loop=None, caption_look=look)
    assert result["status"] == "success" and seen == [expected]


def test_explicit_framing_bypasses_face_analysis(environment, media, monkeypatch):
    import face_crop
    def unexpected(*args, **kwargs):
        pytest.fail("An explicit framing edit must not run automatic face analysis")
    monkeypatch.setattr(face_crop, "analyze_face_positions", unexpected)
    face_crop.smart_crop_to_vertical(str(media / "narrow.mp4"), output(environment), 0, .2, framing="fill",
                                    spec=ExportSpec(width=96, height=160, duration_us=200000, preset="ultrafast"))


@pytest.mark.parametrize("gameplay", [False, True])
@pytest.mark.parametrize("center", [None, .25])
def test_generated_cut_fills_its_panel_and_uses_source_face_coordinates(environment, media, monkeypatch, gameplay, center):
    import clipper
    import face_crop
    from app.media.arcade_split import LEGACY_ID, source_panel_height
    from app.media.render_capture import capture_renders, path_key

    face = {"mode": "fit"} if center is None else {"mode": "static", "median_cx": center, "detection_rate": 1}
    monkeypatch.setattr(face_crop, "analyze_face_positions", lambda *args, **kwargs: face)
    spec = ExportSpec(width=96, height=160, duration_us=200000, preset="ultrafast")
    extract = clipper.extract_clip
    monkeypatch.setattr(clipper, "extract_clip", lambda *args, **kwargs: extract(*args, **kwargs, spec=spec))
    with capture_renders() as recipes:
        result, = clipper.process_all_clips(str(media / "coordinates.mp4"),
            [{"start_time": 0, "end_time": .2, "selection_method": "transcript_draft"}], [], str(environment.directory("clips")),
            "fill", add_captions=False, arcade_loop=LEGACY_ID if gameplay else None)
    assert result["status"] == "success", result
    recipe = recipes[path_key(result["output_path"])]
    assert recipe["fit"] == "fill"
    panel_height = source_panel_height(spec.height) if gameplay else spec.height
    frame = rgb(result["output_path"])[0, :panel_height]
    # The blue channel marks source picture in every row, including both edges.
    assert frame[:, spec.width // 2, 2].min() > 30
    expected_red = 120 if center is None else 240 * (center * .88 + .5 * .12)
    assert abs(int(frame[panel_height // 2, spec.width // 2, 0]) - expected_red) < 7


def test_narrow_auto_source_is_preserved_without_vertical_tracking(environment, media, monkeypatch):
    import face_crop
    monkeypatch.setattr(face_crop, "analyze_face_positions", lambda *args, **kwargs: {
        "mode": "static", "median_cx": .5, "detection_rate": 1})
    target = output(environment)
    face_crop.smart_crop_to_vertical(str(media / "narrow.mp4"), target, 0, .2,
                                    spec=ExportSpec(width=96, height=160, duration_us=200000, preset="ultrafast"))
    frame = rgb(target)[0]
    assert frame[2, 2].max() < 15
    for color in np.array([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]):
        assert np.any(np.max(np.abs(frame.astype(int) - color), axis=2) < 30)


@pytest.mark.parametrize("clip_rate", ["1/1", "3/2"])
def test_caption_occurrences_coarse_phrases_and_protected_area_survive_manual_render(environment, media, clip_rate):
    from app.domain.captions import ProtectedArea
    from app.domain.timeline import CaptionStyle
    from app.media.captions import track_from_entries
    track = track_from_entries([
        {"id": "1" * 32, "word": "Go,", "start_us": 100003, "end_us": 200001},
        {"id": "2" * 32, "word": "go!", "start_us": 400007, "end_us": 550023},
        {"id": "3" * 32, "text": "Keep it whole.", "start_us": 700003, "end_us": 900007},
    ], 1000000, style=CaptionStyle(position="bottom", margin_bottom=30),
       protected_areas=[ProtectedArea(x=0, y=.72, width=1, height=.28)])
    before = track.model_dump()
    spec = ExportSpec(width=216, height=384, duration_us=1000000, preset="ultrafast")
    target = output(environment)
    aid = new_id()
    span = Interval(start_us=0, end_us=spec.duration_us)
    sequence = Sequence(id=new_id(), width=spec.width, height=spec.height, duration_us=span.end_us, items=[
        SequenceItem(id=new_id(), asset_id=aid, source=span, timeline=span, framing="manual",
                     crop=[CropKeyframe(time_us=100003, x=0, y=.5, width=.5, height=.5)])])
    render_sequence(sequence, {aid: str(media / "source.mp4")}, target, spec=spec, captions=track, clip_rate=clip_rate)
    frames = rgb(target)
    assert track.model_dump() == before
    assert [w.id for g in track.groups for w in g.words] == ["1" * 32, "2" * 32]
    assert not track.groups[-1].words and track.groups[-1].text == "Keep it whole."
    assert frames[:, 277:].max() < 15
    centers = []
    for index in ((4, 13) if clip_rate == "1/1" else (3, 9)):
        frame = frames[index]
        yellow = (frame[:, :, 0] > 170) & (frame[:, :, 1] > 150) & (frame[:, :, 2] < 80)
        assert yellow.sum() >= 5
        centers.append(np.nonzero(yellow)[1].mean())
    assert centers[0] < centers[1]  # Same spelling, distinct occurrence positions.
    for index in ((0, 10, 23) if clip_rate == "1/1" else (0, 7, 16)):
        frame = frames[index]
        yellow = (frame[:, :, 0] > 170) & (frame[:, :, 1] > 150) & (frame[:, :, 2] < 80)
        assert not yellow.any()  # Leading silence, pause and explicit coarse phrase.


@pytest.mark.parametrize("resize", [False, True])
def test_supported_keyframe_limit_renders_on_the_actual_frame_grid(environment, media, resize):
    crop = [CropKeyframe(time_us=index * 40000, x=.1 + .3 * index / 63, y=.1 + .2 * index / 63,
                         width=.2 + (.3 * index / 63 if resize else 0),
                         height=.4 + (.2 * index / 63 if resize else 0)) for index in range(64)]
    target = output(environment)
    render_source(str(media / "coordinates.mp4"), target,
                  ExportSpec(width=96, height=160, duration_us=3000000, preset="ultrafast"), crop=crop)
    frames = rgb(target)
    assert len(frames) == 90
    expected = np.array((.65, .6) if resize else (.5, .5)) * 240
    assert np.max(np.abs(frames[-1, 80, 48, :2].astype(int) - expected)) < 9


def test_legacy_larger_crop_track_loads_but_render_limit_is_explicit(environment, media):
    # Schema-v1 revisions predating framing had no keyframe-count restriction.
    # Keep the project readable even when this renderer cannot export its track.
    aid = new_id()
    legacy = {"id": new_id(), "asset_id": aid, "source": {"start_us": 0, "end_us": 200000},
              "timeline": {"start_us": 0, "end_us": 200000}, "crop": [
                  {"time_us": i * 1000, "x": 0, "y": 0, "width": 1, "height": 1} for i in range(65)]}
    item = SequenceItem.model_validate(legacy)
    assert item.framing is None and len(item.crop) == 65
    sequence = Sequence(id=new_id(), width=96, height=160, duration_us=200000, items=[item])
    target = output(environment)
    with pytest.raises(MediaError) as error:
        render_sequence(sequence, {aid: str(media / "source.mp4")}, target)
    assert error.value.code == "crop_keyframe_limit" and not Path(target).exists()
    assert not list(environment.directory("tmp").iterdir())


@pytest.mark.parametrize("change", [
    {"framing": "invented"}, {"framing": "manual"},
    {"framing": "fit", "crop": [{"time_us": 0, "x": 0, "y": 0, "width": 1, "height": 1}]},
    {"crop": [{"time_us": 1000000, "x": 0, "y": 0, "width": 1, "height": 1}]},
    {"crop": [{"time_us": 0, "x": .8, "y": 0, "width": .5, "height": 1}]},
    {"crop": [{"time_us": 0, "x": float("nan"), "y": 0, "width": .5, "height": 1}]},
])
def test_invalid_framing_is_rejected_before_render(change):
    with pytest.raises(ValidationError):
        SequenceItem(id=new_id(), asset_id=new_id(), source=Interval(start_us=0, end_us=1000000),
                     timeline=Interval(start_us=0, end_us=1000000), **change)


def test_subpixel_crop_fails_without_publishing(environment, media):
    target = output(environment)
    with pytest.raises(MediaError) as error:
        render_source(str(media / "source.mp4"), target, ExportSpec(width=96, height=160, duration_us=200000),
                      crop=[CropKeyframe(time_us=0, x=0, y=0, width=.001, height=1)])
    assert error.value.code == "crop_too_small" and not Path(target).exists()
    assert not list(environment.directory("tmp").iterdir())


def test_duplicate_legacy_detection_times_are_explicit(environment):
    from face_crop import build_dynamic_crop_expression
    with pytest.raises(MediaError) as error:
        build_dynamic_crop_expression([{"time": 1, "cx_fraction": .2}, {"time": 1, "cx_fraction": .8}], 320, 96)
    assert error.value.code == "invalid_crop_keyframes"
    assert build_dynamic_crop_expression([], 90, 96) == "0"
