"""One crop for each camera shot: where cuts land, whom the crop keeps and when it may move."""
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
import json
from types import SimpleNamespace

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

import clipper
from app.core.settings import get_settings
from app.domain.base import Rational, new_id
from app.domain.export import ExportSpec
from app.media import clip_framing
from app.media.arcade_split import STOCK_ID, picture_spec
from app.media.clip_framing import (MAX_KEYS, MAX_SHOTS, Shot, crop_size, face_patch, far_apart, halves, join_shortest, living,
                                    places, plan_shot, refit_crops, steady_people)
from app.media.errors import MediaError
from app.media.export import layout_item
from app.media.framing import _fixed_size, framing_geometry
from app.media.probe import binary
from app.media.process import run_process
from app.media.render_capture import capture_renders, path_key
from app.storage.asset_service import AssetService
from app.worker.runtime import Worker
from app.worker.versions import EARLIER_SHOT_CROP_VERSION, SHOT_CROP_VERSION, workflow_versions
from test_dialogue import URL
from test_dialogue_discovery import long_payload
from test_dialogue_ranking import saved_job
from test_framing import environment, output, rgb
from test_speech import FakeProvider
from test_worker import finish, repo

WIDE = 81 / 256  # The part of a 16:9 picture that a 9:16 crop shows.
STEP = 200_000
WIDTH, HEIGHT = 640, 360
FACE = 60, 90
SMALL = dict(width=90, height=160, preset="ultrafast")


def red_faces(image):
    """Red boxes stand in for faces, so that the tests do not need pictures of people."""
    blue, green, red = (image[:, :, channel].astype(int) for channel in range(3))
    mask = ((red > 170) & (green < 90) & (blue < 90)).astype(np.uint8)
    height, width = mask.shape
    _, _, boxes, _ = cv2.connectedComponentsWithStats(mask)
    return [(x / width, y / height, (x + w) / width, (y + h) / height, .95) for x, y, w, h, area in boxes[1:] if area > 200]


def picture(background, face=None):
    """Three backgrounds that differ in every channel, with a face at the given left edge."""
    rng = np.random.default_rng(background)
    base = np.array([(150, 70, 30), (40, 140, 60), (120, 120, 40)][background])
    small = np.clip(base + rng.integers(-25, 25, (9, 16, 1)), 0, 160).astype(np.uint8)
    image = cv2.resize(small, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    if face is not None:
        image[100:100 + FACE[1], face:face + FACE[0]] = (20, 20, 230)
    return image


def film(path, images, rate="30", sound=False):
    raw = path.with_suffix(".bgr")
    np.concatenate([image[None] for image in images]).tofile(raw)
    audio = ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000", "-shortest", "-c:a", "aac"] if sound else []
    run_process([binary("ffmpeg"), "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}", "-r", rate,
                 "-i", str(raw), *audio, "-c:v", "libx264", "-crf", "8", "-g", "45", "-pix_fmt", "yuv420p", "-threads", "2", str(path)])
    raw.unlink()
    return path


@pytest.fixture
def boxes(monkeypatch):
    monkeypatch.setattr(clip_framing, "look", red_faces)


def shot(*people, count=20, missing=()):
    """`people` are functions of the sample number that return (left, top, right, bottom, confidence) or None."""
    samples = [(index * STEP, [face for person in people if index not in missing and (face := person(index))]) for index in range(count)]
    return Shot(0, count * STEP, samples)


def face(left, *, top=.3, width=.08, height=.2, confidence=.9, during=range(10**6)):
    return lambda index: ((x := left(index) if callable(left) else left), top, x + width, top + height, confidence) if index in during else None


def planned_shot(shot, aperture):
    return plan_shot(shot, aperture, steady_people(shot))


def lefts(keys, count=20):
    times, values = zip(*keys)
    return np.interp(np.arange(count) * STEP, times, values)


def render(source, target, start, duration_us, monkeypatch, *, rate=Rational(numerator=30, denominator=1), size=SMALL, **options):
    extract = clipper.extract_clip
    spec = ExportSpec(**size, duration_us=duration_us, frame_rate=rate)
    monkeypatch.setattr(clipper, "extract_clip", lambda *args, **kwargs: extract(*args, **kwargs, spec=spec))
    with capture_renders() as recipes:
        item, = clipper.iter_clips(str(source), [{"start_time": start, "end_time": start + duration_us / 1e6}], options.pop("segments", []),
                                   str(target), new_id(), options.pop("add_captions", False), arcade_loop=options.pop("arcade_loop", None),
                                   caption_look="big-yellow", **options)
    monkeypatch.setattr(clipper, "extract_clip", extract)
    assert item["status"] == "success", item
    return item["output_path"], recipes[path_key(item["output_path"])]


@pytest.mark.parametrize("rate, start, gameplay", [("30", .5, False), ("24000/1001", .613, False), ("50", .5, True)])
def test_every_picture_after_a_cut_has_its_own_crop(environment, tmp_path, monkeypatch, boxes, rate, start, gameplay):
    # A person on the left, one on the right, then nobody. The cuts fall between two face samples.
    per_second = Fraction(rate)
    first, second = round(1.3 * per_second), round(2.7 * per_second)
    left, right, nobody = picture(0, 40), picture(1, 540), picture(2)
    images = [left if number < first else right if number < second else nobody for number in range(round(4 * per_second))]
    monkeypatch.setattr(clip_framing, "is_photo", lambda *args: False)
    source = film(tmp_path / "shots.mp4", images, rate)
    path, recipe = render(source, environment.directory("clips"), start, 3_000_000, monkeypatch, shot_crop=True,
                          arcade_loop=STOCK_ID if gameplay else None)
    items = recipe["sequence"].items
    assert [item.framing for item in items] == ["manual"] * 3 and all(len(item.crop) == 1 for item in items)
    assert items[2].crop[0].x + items[2].crop[0].width / 2 == pytest.approx(.5, abs=.002)
    frames = rgb(path)
    assert len(frames) == 90
    panel = picture_spec(ExportSpec(**SMALL, duration_us=3_000_000), STOCK_ID).height if gameplay else SMALL["height"]
    colors = [np.array(value) for value in ((30, 70, 150), (60, 140, 40), (40, 120, 120))]
    seen = []
    for number, frame in enumerate(frames[:, :panel]):
        corner = frame[panel * 9 // 10, SMALL["width"] // 2].astype(int)
        scene = int(np.argmin([np.abs(corner - color).sum() for color in colors]))
        seen.append(scene)
        red = (frame[:, :, 0] > 150) & (frame[:, :, 1] < 100) & (frame[:, :, 2] < 100)
        across = np.flatnonzero(red.sum(axis=0) > 5)
        if scene == 2:
            assert not len(across)
        else:  # The whole face, from the very first picture of the shot.
            wanted = FACE[0] / WIDTH / items[scene].crop[0].width * SMALL["width"]
            assert abs(len(across) - wanted) <= 2 and across[0] > 0 and across[-1] < SMALL["width"] - 1, number
        assert min(frame[0].max(axis=1).min(), frame[-1].max(axis=1).min(), frame[:, 0].max(axis=1).min(), frame[:, -1].max(axis=1).min()) > 40
    assert sorted(set(seen)) == [0, 1, 2] and seen == sorted(seen)
    changes = [seen.index(1), seen.index(2)]
    assert [ExportSpec(**SMALL, duration_us=3_000_000).frame_boundary(item.timeline.start_us) for item in items[1:]] == changes


def test_dissolve_starts_a_shot_and_fast_movement_does_not(environment, tmp_path, boxes):
    from app.media.clip_framing import plan_clip_framing
    a, b = picture(0, 40), picture(1, 540)
    images = [a] * 40 + [cv2.addWeighted(a, 1 - step / 12, b, step / 12, 0) for step in range(1, 12)] + [b] * 40
    spec = ExportSpec(**SMALL, duration_us=3_000_000)
    layouts, _ = plan_clip_framing(str(film(tmp_path / "dissolve.mp4", images)), 0, spec)
    assert len(layouts) == 2 and 1_330_000 < layouts[1]["source"]["start_us"] < 1_740_000
    # Somebody large crosses the picture in a third of a second.
    images = []
    for number in range(90):
        image = picture(0)
        x = round(np.interp(number, [40, 50], [20, 380]))
        image[60:, x:x + 220] = (90, 190, 190)
        images.append(image)
    layouts, _ = plan_clip_framing(str(film(tmp_path / "fast.mp4", images)), 0, spec)
    assert len(layouts) == 1 and layouts[0]["reason"] == "no_steady_face"


def test_crop_stays_still_until_the_person_leaves_it():
    # Swaying, turning away for a second and one false face change nothing.
    calm = shot(face(lambda index: .6 + .01 * (index % 3)), face(.1, during={7}), missing=range(10, 15))
    reason, keys, _ = planned_shot(calm, WIDE)
    assert reason == "steady_faces" and len(keys) == 1 and keys[0][1] < .6 and keys[0][1] + WIDE > .7
    reason, keys, _ = planned_shot(shot(face(lambda index: float(np.interp(index, [15, 30], [.1, .8]))), count=50), WIDE)
    path = lefts(keys, 50)
    assert reason == "moving_faces" and 2 < len(keys) <= MAX_KEYS
    assert path[0] < .1 and path[-1] + WIDE > .88 and np.all(np.diff(path) >= -1e-6)
    assert np.ptp(path[:8]) < .001 and np.ptp(path[-8:]) < .001
    people = np.interp(np.arange(50), [15, 30], [.1, .8])
    assert np.mean((people >= path) & (people + .08 <= path + WIDE)) > .9


def test_only_steady_faces_count():
    middle = [(0, pytest.approx((1 - WIDE) / 2))]
    assert planned_shot(shot(), WIDE)[:2] == ("no_steady_face", middle)
    assert planned_shot(shot(face(.1, during={3, 4})), WIDE)[:2] == ("no_steady_face", middle)  # Two pictures only.
    assert planned_shot(shot(face(.1, during=range(5), confidence=.65)), WIDE)[:2] == ("no_steady_face", middle)
    assert planned_shot(shot(face(.1, confidence=.65)), WIDE)[0] == "steady_faces"  # Unsure, but it never goes away.
    assert planned_shot(shot(face(.1), count=2), WIDE)[0] == "steady_faces"  # A very short shot.
    assert planned_shot(shot(count=0), WIDE)[:2] == ("no_steady_face", middle)


def test_crop_keeps_neighbours_together_and_the_near_person_before_the_crowd():
    _, keys, _ = planned_shot(shot(face(.6), face(.75)), WIDE)
    assert keys[0][1] <= .6 and keys[0][1] + WIDE >= .83
    crowd = [face(x, width=.02, height=.04) for x in (.7, .75, .8, .85, .9)]
    _, keys, _ = planned_shot(shot(face(.1), *crowd), WIDE)
    assert keys[0][1] <= .1 and len(keys) == 1


VIDEO = SimpleNamespace(width=1920, height=1080, sample_aspect_ratio=Fraction(1), rotation=0, display_matrix=None)
FULL = ExportSpec(duration_us=1_000_000)


def seen(shot):
    return places(shot, steady_people(shot))


def sides_of(*people, target=FULL, **options):
    geometry = framing_geometry(VIDEO, target, "fill")
    width, _ = crop_size(geometry, target)
    sides = far_apart(*seen(shot(*people, **options)), width)
    return sides and halves(sides, geometry, target)


def test_two_people_far_apart_get_a_half_each():
    for people in ((face(.1), face(.8)), (face(.8), face(.1)), (face(.05), face(.16), face(.8)), (face(.05), face(.15), face(.7), face(.82))):
        upper, lower = sides_of(*people)
        assert (upper.destination.y, lower.destination.y) == (0, .5)
        assert upper.crop.x + upper.crop.width <= lower.crop.x  # Nobody is shown twice.
        seen = [person(0)[:4] for person in people]
        for left, top, right, bottom in seen:
            crop = upper.crop if left < .5 else lower.crop
            assert crop.x <= left and crop.y <= top and right <= crop.x + crop.width and bottom <= crop.y + crop.height
        for panel in (upper, lower):  # Each half is filled completely.
            assert _fixed_size(1920, 1080, Fraction(1), panel.crop, SimpleNamespace(width=1080, height=960))[2:] == (1080, 960)


def test_other_shots_keep_one_crop():
    assert sides_of(face(.4), face(.55)) is None  # Neighbours fit together.
    assert sides_of(face(.1)) is None
    assert sides_of(*(face(x) for x in (.05, .25, .45, .65, .85))) is None  # A round table.
    assert sides_of(face(.1), face(.8, width=.03, height=.07)) is None  # Somebody in the background.
    assert sides_of(face(.1), face(.8), face(.45, width=.05, height=.13)) is None  # A wide view with more people in it.
    assert sides_of(face(.1), face(.8), face(.45, width=.02, height=.05))  # A stranger far away does not matter.
    assert sides_of(face(.02, width=.03, height=.07), face(.6, width=.03, height=.07), face(.95, width=.03, height=.07)) is None  # Tiny faces.
    assert sides_of(face(.1), face(.8, during=range(10))) is None  # Gone after half the shot.
    assert sides_of(face(.1), face(.8), count=4) is None  # Too short to read two pictures.
    assert sides_of(face(lambda index: .02 + .02 * index), face(.8)) is None  # Somebody who walks needs a crop that moves.


def moving_face(size, seed, still):
    """Pictures of a face, five a second. A living one changes a little all the time."""
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(40, 220, (12, 9), np.uint8), size, interpolation=cv2.INTER_CUBIC).astype(float)
    for index in range(20):
        change = 0 if still else cv2.resize(rng.normal(0, 25, (4, 3)), size, interpolation=cv2.INTER_CUBIC)
        yield np.clip(base + change + rng.normal(0, .5, base.shape), 0, 255).astype(np.uint8)


def with_pictures(*people, size=(34, 50), sway=1):
    """A shot of (left edge, still) faces with their pictures."""
    wide, tall = size
    films = [list(moving_face(size, seed, still)) for seed, (_, still) in enumerate(people)]
    result = Shot(0, 20 * STEP)
    for index in range(20):
        gray, faces = np.full((360, 640), 90, np.uint8), []
        for (left, _), images in zip(people, films):
            x = round(left * 640) + index % 3 * sway  # A hand-held camera moves photos too.
            gray[100:100 + tall, x:x + wide] = images[index]
            faces.append((x / 640, 100 / 360, (x + wide) / 640, (100 + tall) / 360, .9))
        result.samples.append((index * STEP, faces))
        result.patches.append([face_patch(gray, one) for one in faces])
    return result


def test_a_photo_never_beats_a_person():
    def left_edges(*people, **options):
        shot = with_pictures(*people, **options)
        return [round(min(box[0] for box in person.boxes.values()), 1) for person in living(shot, steady_people(shot))]

    assert left_edges((.1, True), (.7, False)) == [.7]
    assert left_edges((.1, False), (.7, False)) == [.1, .7]
    assert left_edges((.1, True), (.7, True)) == []
    assert left_edges((.1, True), (.7, False), size=(60, 90), sway=0) == [.7]  # Close up.


def test_photos_are_planned_as_people_only_when_alone_or_for_earlier_jobs(monkeypatch):
    def planned(*people, **options):
        monkeypatch.setattr(clip_framing, "watch", lambda *args: [with_pictures(*people)])
        (layout,), _ = clip_framing.plan_clip_framing("unused", 0, FULL, metadata=SimpleNamespace(video=VIDEO), **options)
        return layout

    crop = planned((.1, True), (.7, False))["crop"][0]  # The photo is as large and as steady, but nobody is there.
    assert crop["x"] <= .7 and crop["x"] + crop["width"] >= .75
    assert planned((.1, False), (.7, False))["framing"] == "panels"
    assert planned((.1, True), (.7, True))["framing"] == "manual"  # A picture of two people stays in one piece.
    assert planned((.1, False), (.7, False), both_sides=False)["framing"] == "manual"


def halves_item(*people):
    boxes, sizes = seen(shot(*people))
    geometry = framing_geometry(VIDEO, FULL, "fill")
    width, height = crop_size(geometry, FULL)
    sides = far_apart(boxes, sizes, width)
    layout = {"source": {"start_us": 0, "end_us": 4_000_000}, "framing": "panels", "crop": [], "panels": halves(sides, geometry, FULL),
              "faces": [dict(x=x0, y=y0, width=x1 - x0, height=y1 - y0) for side in sides for x0, y0, x1, y1 in side]}
    return layout_item(layout, new_id(), 0)


def test_halves_follow_the_gameplay_switch():
    above = picture_spec(FULL, STOCK_ID)
    apart, near = halves_item(face(.05), face(.85)), halves_item(face(.25), face(.6))
    wide, joined = refit_crops([apart, near], VIDEO, above)
    assert wide.framing == "panels" and wide.panels != apart.panels and wide.protected_regions == apart.protected_regions
    assert joined.framing == "manual" and not joined.panels and not joined.protected_regions  # Both fit in the wider picture.
    assert joined.crop[0].x <= .25 and joined.crop[0].x + joined.crop[0].width >= .68
    assert refit_crops([apart], VIDEO, FULL)[0].panels == apart.panels
    single, = refit_crops([apart], VIDEO, FULL, both_sides=False)
    assert single.framing == "manual" and not single.protected_regions


def test_many_short_shots_are_joined_and_joined_shots_stay_still():
    shots = [Shot(index * STEP, (index + 1) * STEP, [(index * STEP, [(x, .3, x + .08, .5, .9)])])
             for index, x in enumerate(.1 if index % 2 else .7 for index in range(200))]
    joined = join_shortest(shots)
    assert len(joined) == MAX_SHOTS and joined[0].start_us == 0 and joined[-1].end_us == 200 * STEP
    assert all(left.end_us == right.start_us for left, right in zip(joined, joined[1:]))
    assert sum(len(item.samples) for item in joined) == 200 and any(item.joined for item in joined)
    assert all(len(planned_shot(item, WIDE)[1]) == 1 for item in joined if item.joined)
    assert join_shortest(shots[:MAX_SHOTS]) == shots[:MAX_SHOTS]


@pytest.mark.parametrize("width, height, rotation", [(1920, 1080, 0), (1280, 720, 0), (3840, 2160, 0), (854, 480, 0), (640, 360, 0),
                                                     (1920, 804, 0), (1440, 1080, 0), (1000, 1000, 0), (1080, 1920, 90)])
def test_crop_fills_the_picture_without_a_line_of_padding(width, height, rotation):
    video = SimpleNamespace(width=width, height=height, sample_aspect_ratio=Fraction(1), rotation=rotation, display_matrix=None)
    full = ExportSpec(duration_us=1_000_000)
    for target in (full, picture_spec(full, STOCK_ID)):
        geometry = framing_geometry(video, target, "fill")
        part = SimpleNamespace(**dict(zip(("width", "height"), crop_size(geometry, target))))
        assert part.width <= 1 and .96 < part.height <= 1
        source = (height, width) if rotation else (width, height)
        assert _fixed_size(*source, Fraction(1), part, target)[2:] == (target.width, target.height)


def test_switch_and_earlier_plans_keep_the_previous_crop(environment, tmp_path, monkeypatch):
    on = replace(get_settings(), clip_shot_crop=True)
    off = replace(on, clip_shot_crop=False)
    assert get_settings().clip_shot_crop
    monkeypatch.setenv("CLIPR_CLIP_SHOT_CROP", "false")
    get_settings.cache_clear()
    assert not get_settings().clip_shot_crop
    new, old = (workflow_versions("clip_extraction", settings) for settings in (on, off))
    assert new.pop("clip_shot_crop") == SHOT_CROP_VERSION and new == old
    # Jobs from session 9 are still accepted, and keep one crop for each shot.
    for settings in (on, off):
        assert workflow_versions("clip_extraction", settings, shot_crop=EARLIER_SHOT_CROP_VERSION)["clip_shot_crop"] == EARLIER_SHOT_CROP_VERSION
    # A submitted job is compared with its own choice, whatever the switch says now.
    assert workflow_versions("clip_extraction", on, shot_crop=False) == old
    assert workflow_versions("clip_extraction", off, shot_crop=True) == workflow_versions("clip_extraction", on)
    assert "clip_shot_crop" not in workflow_versions("clip_extraction", on, fill_frame=False)

    monkeypatch.setattr(clip_framing, "plan_clip_framing", lambda *args, **kwargs: pytest.fail("This clip keeps its earlier crop"))
    source = film(tmp_path / "plain.mp4", [picture(0, 40)] * 30)
    _, recipe = render(source, environment.directory("clips"), 0, 600_000, monkeypatch)
    assert recipe["fit"] == "fill" and len(recipe["sequence"].items) == 1


def test_unreadable_pictures_fall_back_and_a_cancelled_job_stops(environment, tmp_path, monkeypatch, boxes):
    source = film(tmp_path / "plain.mp4", [picture(0, 40)] * 30)
    fault = {}

    def broken(*args):
        raise MediaError(fault["code"], "Injected.", stage="framing")

    monkeypatch.setattr(clip_framing, "decode", broken)
    for code in ("process_failed", "clip_pictures_missing"):
        fault["code"] = code
        _, recipe = render(source, environment.directory("clips"), 0, 600_000, monkeypatch, shot_crop=True)
        assert recipe["fit"] == "fill" and len(recipe["sequence"].items) == 1
    fault["code"] = "cancelled"
    item, = clipper.iter_clips(str(source), [{"start_time": 0, "end_time": .6}], [], str(environment.directory("clips")), "stopped", False,
                               arcade_loop=None, shot_crop=True)
    assert item["status"] == "error"


def test_captions_move_away_from_a_large_face(environment, tmp_path, monkeypatch):
    # A close face low in the picture, where the big captions normally sit.
    image = picture(0)
    image[165:250, 400:470] = (20, 20, 230)
    source = film(tmp_path / "close.mp4", [image] * 120)
    words = [{"start": index * .5, "end": index * .5 + .45, "text": "word"} for index in range(8)]
    positions = {}
    for name, detector in (("face", red_faces), ("none", lambda image: [])):
        monkeypatch.setattr(clip_framing, "look", detector)
        with monkeypatch.context() as patch:
            _, recipe = render(source, environment.directory("clips"), 0, 4_000_000, patch, size=dict(width=1080, height=1920, preset="ultrafast"),
                               shot_crop=True, add_captions=True, segments=words)
        positions[name] = recipe["captions"].style.position
    assert positions == {"face": "top", "none": "bottom"}


def two_people():
    image = picture(0, 40)
    image[100:100 + FACE[1], 540:540 + FACE[0]] = (20, 20, 230)
    return image


def test_captions_stay_clear_of_the_faces_in_both_halves(environment, tmp_path, monkeypatch, boxes):
    from app.media.big_captions import layout_big
    from app.media.framing_regions import project_sequence_regions
    from app.media.probe import probe_media
    monkeypatch.setattr(clip_framing, "is_photo", lambda *args: False)
    source = film(tmp_path / "apart.mp4", [two_people()] * 120)
    words = [{"start": index * .5, "end": index * .5 + .45, "text": "word"} for index in range(8)]
    size = dict(width=1080, height=1920, preset="ultrafast")

    def rendered(**options):
        with monkeypatch.context() as patch:
            return render(source, environment.directory("clips"), 0, 4_000_000, patch, size=size, add_captions=True, segments=words, **options)

    path, recipe = rendered(shot_crop=True)
    item, = recipe["sequence"].items
    assert item.framing == "panels" and len(item.protected_regions) == 2
    track, video = recipe["captions"], probe_media(source).video
    areas = project_sequence_regions(recipe["sequence"], ExportSpec(**size, duration_us=4_000_000), {item.asset_id: video}, track)
    for group in track.groups:
        near = [area.area for area in areas if area.timeline.start_us < group.timeline.end_us and group.timeline.start_us < area.timeline.end_us]
        box = layout_big(group, track, 1080, 1920, timed_areas=near)
        assert len(near) == 2 and near[0].y < .5 < near[1].y
        assert all(box.y + box.height <= area.y * 1920 or box.y >= (area.y + area.height) * 1920 for area in near)
    # Each half shows one whole face, and no black.
    frame = rgb(path)[0].reshape(1920, 1080, 3).astype(int)
    for half in (frame[:960], frame[960:]):
        red = (half[:, :, 0] > 170) & (half[:, :, 1] < 80) & (half[:, :, 2] < 80)
        across = np.flatnonzero(red.sum(axis=0) > 50)
        assert len(across) and across[0] > 0 and across[-1] < 1079 and np.ptp(across) == len(across) - 1
        assert half[0].max(axis=1).min() > 40 and half[-1].max(axis=1).min() > 40

    # A job from session 9 keeps one crop, and so does a shot whose captions find no room.
    _, recipe = rendered(shot_crop=EARLIER_SHOT_CROP_VERSION)
    assert recipe["sequence"].items[0].framing == "manual"
    monkeypatch.setattr(clip_framing, "crowded_halves", lambda *args: [0])
    _, recipe = rendered(shot_crop=True)
    assert recipe["sequence"].items[0].framing == "manual" and not recipe["sequence"].items[0].protected_regions


@contextmanager
def clip_server(repo, tmp_path, monkeypatch, images, planned=True):
    """The API with a saved video of `images` whose one clip runs from 1 to 6 seconds."""
    import main

    asset = AssetService(repo).import_source_path(film(tmp_path / "talk.mp4", images, sound=True))
    monkeypatch.setenv("CLIPR_WHOLE_TRANSCRIPT_CLIPS", "true")
    monkeypatch.setenv("CLIPR_CLIP_SHOT_CROP", str(planned).lower())
    get_settings.cache_clear()
    monkeypatch.setattr(main, "settings", get_settings())
    monkeypatch.setattr(AssetService, "import_youtube", lambda self, url: asset)
    speech = FakeProvider(long_payload([(1., 6., "The staff opened the new reading room to visitors.")]))
    monkeypatch.setattr("app.storage.speech_service.GroqTranscriptionProvider", lambda: speech)
    choice = {"title": "Reading room", "why_viral": "It opened.", "viral_score": 8, "content_type": "fact",
              "setup": "L1", "anchor": "L1", "payoff": "L1"}
    monkeypatch.setattr("app.worker.dialogue_selection.generate_text", lambda *args, **kwargs: SimpleNamespace(text=json.dumps([choice])))
    with TestClient(main.app) as client:
        yield client


def test_review_page_keeps_and_corrects_the_two_halves(repo, tmp_path, monkeypatch, boxes):
    monkeypatch.setattr(clip_framing, "is_photo", lambda *args: False)
    with clip_server(repo, tmp_path, monkeypatch, [two_people()] * 210) as client:
        submitted = saved_job(client, max_clips=1, min_duration_seconds=1, max_duration_seconds=6, include_gameplay=False)
        job = finish(Worker(repo), submitted["id"])
        assert job.state == "completed", job.errors
        clip, = client.get(f"/status/{job.id}").json()["clips"]
        outputs, identity = f"/api/v1/jobs/{job.id}/outputs/{clip['asset_id']}", {"revision": job.revision, "output_asset_id": clip["asset_id"]}
        review = f"/api/v1/jobs/{job.id}/clip-review"
        item, = client.get(outputs + "/playback", params={"revision": job.revision}).json()["sequence"]["items"]
        assert item["framing"] == "panels" and len(item["protected_regions"]) == 2

        view = client.get(review, params=identity).json()
        edited = client.post(review + "/sequence", json={**identity, "expected_revision": view["current_revision"],
                                                         "interval": {"start_us": 1_500_000, "end_us": 5_000_000}})
        assert edited.status_code == 200, edited.text
        trimmed, = edited.json()["sequence"]["items"]
        assert trimmed["panels"] == item["panels"] and len(trimmed["protected_regions"]) == 2

        def correct(mode):
            framing = client.get(outputs + "/framing", params={"revision": job.revision, "cut_id": view["cut_id"]}).json()
            saved = client.post(outputs + "/framing", json={"revision": job.revision, "expected_revision": framing["current_revision"],
                "recipe_hash": framing["recipe_hash"], "cut_id": framing["cut_id"], "item_id": trimmed["id"],
                "override": mode and {"mode": mode}, "save_id": new_id()})
            assert saved.status_code == 200, saved.text
            return saved.json()["sequence"]["items"][0]

        assert [correct(mode)["framing"] for mode in ("fill", "fit", "both", None)] == ["fill", "fit", "panels", "panels"]
        assert correct(None)["panels"] == item["panels"]

        def switch(gameplay):
            current = client.get(review, params=identity).json()["current_revision"]
            response = client.post(outputs + "/options", json={"expected_revision": current, "include_gameplay": gameplay})
            assert response.status_code == 200, response.text
            return client.get(review, params=identity).json()["sequence"]["items"][0]

        wide = switch(True)
        assert wide["framing"] == "panels" and wide["panels"] != item["panels"]
        assert switch(False)["panels"] == item["panels"]


@pytest.mark.parametrize("planned", [True, False])
def test_job_saves_the_crop_of_each_shot_for_the_review_page(repo, tmp_path, monkeypatch, boxes, planned):
    images = [picture(0, 40)] * 75 + [picture(1, 540)] * 75 + [picture(2)] * 60
    with clip_server(repo, tmp_path, monkeypatch, images, planned) as client:
        submitted = saved_job(client, max_clips=1, min_duration_seconds=1, max_duration_seconds=6, include_gameplay=False)
        monkeypatch.setenv("CLIPR_CLIP_SHOT_CROP", str(not planned).lower())  # The switch changes only later jobs.
        get_settings.cache_clear()
        worker = Worker(repo)
        job = finish(worker, submitted["id"])
        assert job.state == "completed", job.errors
        assert ("clip_shot_crop" in worker.queue.plan_for(job.id).versions) == planned
        clip, = client.get(f"/status/{job.id}").json()["clips"]
        path, identity = f"/api/v1/jobs/{job.id}/clip-review", {"revision": job.revision, "output_asset_id": clip["asset_id"]}
        playback = client.get(f"/api/v1/jobs/{job.id}/outputs/{clip['asset_id']}/playback", params={"revision": job.revision}).json()["sequence"]
        if not planned:
            assert len(playback["items"]) == 1
            return
        starts = [item["source"]["start_us"] for item in playback["items"]]
        assert starts == [1_000_000, 2_500_000, 5_000_000] and {item["framing"] for item in playback["items"]} == {"manual"}
        crops = [item["crop"][0]["x"] for item in playback["items"]]
        assert crops[0] < crops[2] < crops[1]

        # Trimming on the review page keeps each shot's crop, and one shot can still be corrected by hand.
        # The first cut falls inside a spoken word, which still keeps its own timing.
        words = repo.get_speech_analysis(job.transcription_ids[0]).transcript.words
        assert words[2].source.start_us < starts[1] < words[2].source.end_us
        view = client.get(path, params=identity).json()
        edited = client.post(path + "/sequence", json={**identity, "expected_revision": view["current_revision"],
            "interval": {"start_us": words[2].source.start_us, "end_us": 6_000_000}})
        assert edited.status_code == 200, edited.text
        items = edited.json()["sequence"]["items"]
        assert [item["source"]["start_us"] for item in items] == [words[2].source.start_us, 2_500_000, 5_000_000]
        assert [item["crop"][0]["x"] for item in items] == crops
        assert all(group["words"] for group in edited.json()["captions"]["groups"])
        framing_path = f"/api/v1/jobs/{job.id}/outputs/{clip['asset_id']}/framing"
        framing = client.get(framing_path, params={"revision": job.revision, "cut_id": edited.json()["cut_id"]}).json()
        changed = client.post(framing_path, json={"revision": job.revision, "expected_revision": framing["current_revision"],
            "recipe_hash": framing["recipe_hash"], "cut_id": framing["cut_id"], "item_id": items[1]["id"],
            "override": {"mode": "fit"}, "save_id": "1" * 32})
        assert changed.status_code == 200, changed.json()
        assert [item["framing"] for item in changed.json()["sequence"]["items"]] == ["manual", "fit", "manual"]

        def switch(gameplay):
            current = client.get(path, params=identity).json()["current_revision"]
            response = client.post(f"/api/v1/jobs/{job.id}/outputs/{clip['asset_id']}/options",
                                   json={"expected_revision": current, "include_gameplay": gameplay})
            assert response.status_code == 200, response.text
            return client.get(path, params=identity).json()["sequence"]["items"]

        # The picture above gameplay is wider. Automatic crops fill it around the same centre, and the correction stays.
        before = changed.json()["sequence"]["items"]
        wide = switch(True)
        assert [item["framing"] for item in wide] == ["manual", "fit", "manual"]
        assert wide[2]["crop"][0]["width"] == pytest.approx(330 / 640) and before[2]["crop"][0]["width"] == pytest.approx(198 / 640)
        assert [2 * item["crop"][0]["x"] + item["crop"][0]["width"] for item in (wide[2], before[2])] == [pytest.approx(1, abs=.002)] * 2
        assert wide[0]["crop"][0]["x"] == 0  # This person stands too near the edge to stay in the centre.
        shown = client.get(framing_path, params={"revision": job.revision, "cut_id": framing["cut_id"]}).json()
        assert [item["crop"] for item in shown["automatic_sequence"]["items"]][::2] == [item["crop"] for item in wide][::2]
        assert switch(False) == before
