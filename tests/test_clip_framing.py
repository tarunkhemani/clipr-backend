"""One crop for each camera shot: where cuts land, whom the crop keeps and when it may move."""
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
import json
import math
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
from app.worker.versions import DARK_CUTS_CROP_VERSION, EARLIER_SHOT_CROP_VERSION, SHOT_CROP_VERSION, TWO_SIDES_CROP_VERSION, workflow_versions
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


def dark(background, *, sway=0, level=0):
    """A dim scene. Two of them differ too little for the fixed limit."""
    rng = np.random.default_rng(50 + background)
    small = np.clip(20 + 12 * background + rng.integers(-15, 15, (9, 16, 3)) + level, 0, 80).astype(np.uint8)
    return np.roll(cv2.resize(small, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR), sway, axis=1)


def dark_film_cuts(tmp_path, monkeypatch, images, start=0, **options):
    monkeypatch.setattr(clip_framing, "look", lambda image: [])
    path = film(tmp_path / f"{new_id()}.mp4", images)
    spec = ExportSpec(**SMALL, duration_us=(len(images) - start) * 1_000_000 // 30)
    layouts, _ = clip_framing.plan_clip_framing(str(path), start * 1_000_000 // 30, spec, **options)
    return [round(layout["source"]["start_us"] * 30 / 1e6) for layout in layouts[1:]]


def test_cuts_between_dark_scenes_are_found_and_earlier_jobs_keep_their_shots(environment, tmp_path, monkeypatch):
    images = [dark(0, sway=index) for index in range(40)] + [dark(1, sway=index) for index in range(40)]
    assert clip_framing.distance(cv2.resize(images[39], (64, 64)), cv2.resize(images[40], (64, 64))) < 32
    assert dark_film_cuts(tmp_path, monkeypatch, images) == [40]
    assert dark_film_cuts(tmp_path, monkeypatch, images, dark_cuts=False) == []
    assert dark_film_cuts(tmp_path, monkeypatch, images, start=45) == []  # The cut lies before the clip.
    assert dark_film_cuts(tmp_path, monkeypatch, images, start=39) == [40]


def test_flashes_freezes_and_shaking_in_the_dark_are_not_cuts(environment, tmp_path, monkeypatch):
    flash = [dark(0, sway=index, level=25 if index == 30 else 0) for index in range(60)]
    # The picture stands still for ten frames and then goes on where the camera is by now.
    freeze = [dark(0, sway=8 * (20 if 20 <= index < 30 else index)) for index in range(60)]
    shaking = [dark(0, sway=60 * (index % 2)) for index in range(60)]
    for images in (flash, freeze, shaking):
        assert dark_film_cuts(tmp_path, monkeypatch, images) == []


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
        monkeypatch.setattr(clip_framing, "watch", lambda *args, **options: [with_pictures(*people)])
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


@pytest.mark.parametrize("width, height, rotation, pixel", [
    (1920, 1080, 0, 1), (1280, 720, 0, 1), (3840, 2160, 0, 1), (854, 480, 0, 1), (640, 360, 0, 1), (1920, 804, 0, 1), (1440, 1080, 0, 1),
    (1000, 1000, 0, 1), (1080, 1920, 90, 1),
    # Old formats with pixels that are not square: PAL and NTSC, wide and normal, HDV, and a tape on its side.
    (720, 576, 0, "64/45"), (720, 576, 0, "16/11"), (720, 576, 0, "16/15"), (720, 480, 0, "32/27"), (720, 480, 0, "40/33"),
    (704, 480, 0, "10/11"), (1440, 1080, 0, "4/3"), (720, 576, 90, "64/45")])
def test_crop_fills_the_picture_without_a_line_of_padding(width, height, rotation, pixel):
    video = SimpleNamespace(width=width, height=height, sample_aspect_ratio=Fraction(pixel), rotation=rotation, display_matrix=None)
    source, sar = ((height, width), 1 / Fraction(pixel)) if rotation else ((width, height), Fraction(pixel))
    full = ExportSpec(duration_us=1_000_000)
    for target in (full, picture_spec(full, STOCK_ID)):
        geometry = framing_geometry(video, target, "fill")
        if geometry.scaled_width <= target.width:
            continue  # Too narrow to crop at the sides.
        part = SimpleNamespace(**dict(zip(("width", "height"), crop_size(geometry, target))))
        assert part.width <= 1 and .96 < part.height <= 1
        assert _fixed_size(*source, sar, part, target)[2:] == (target.width, target.height)
        # Nobody gets visibly wider or narrower by it.
        columns, rows = math.floor(source[0] * part.width), math.floor(source[1] * part.height)
        assert abs(Fraction(columns, rows) * sar / Fraction(target.width, target.height) - 1) < .002
    sides = [[(.1, .3, .18, .5)], [(.8, .3, .88, .5)]]
    for panel in halves(sides, framing_geometry(video, full, "fill"), full) or ():
        assert _fixed_size(*source, sar, panel.crop, SimpleNamespace(width=1080, height=960))[2:] == (1080, 960)


def test_a_hand_drawn_region_keeps_its_shape():
    region = SimpleNamespace(width=.5, height=.5)
    assert _fixed_size(1920, 1080, Fraction(1), region, FULL)[2:] == (1080, 606)


def test_switch_and_earlier_plans_keep_the_previous_crop(environment, tmp_path, monkeypatch):
    on = replace(get_settings(), clip_shot_crop=True)
    off = replace(on, clip_shot_crop=False)
    assert get_settings().clip_shot_crop
    monkeypatch.setenv("CLIPR_CLIP_SHOT_CROP", "false")
    get_settings.cache_clear()
    assert not get_settings().clip_shot_crop
    new, old = (workflow_versions("clip_extraction", settings) for settings in (on, off))
    assert new.pop("clip_shot_crop") == SHOT_CROP_VERSION and new.pop("clip_own_subtitles") and new.pop("clip_caption_faces") and new == old
    assert workflow_versions("clip_extraction", replace(on, clip_dark_cuts=False))["clip_shot_crop"] == TWO_SIDES_CROP_VERSION
    assert workflow_versions("clip_extraction", on, shot_crop=TWO_SIDES_CROP_VERSION)["clip_shot_crop"] == TWO_SIDES_CROP_VERSION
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


def two_people(background=0):
    image = picture(background, 40)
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


def test_people_are_saved_with_the_crop_that_follows_each_of_them(monkeypatch):
    walking = lambda index: .1 + .02 * index  # noqa: E731
    monkeypatch.setattr(clip_framing, "watch", lambda *args, **options: [shot(face(.8, width=.06), face(walking, width=.1))])
    monkeypatch.setattr(clip_framing, "is_photo", lambda *args: False)
    (layout,), _ = clip_framing.plan_clip_framing("unused", 0, FULL, metadata=SimpleNamespace(video=VIDEO))
    first, second = layout["people"]
    assert [person["id"] for person in (first, second)] == ["person-0-1", "person-0-2"]
    assert first["box"]["x"] < .15 and len(first["crop"]) > 1 and len(second["crop"]) == 1
    for index, left in enumerate(lefts([(key["time_us"], key["x"]) for key in first["crop"]])):
        assert left <= walking(index) and walking(index) + .1 <= left + first["crop"][0]["width"] + 1e-6
    assert second["crop"][0]["x"] <= .8 and second["crop"][0]["x"] + second["crop"][0]["width"] >= .86


def test_keeping_both_people_fills_the_picture():
    def person(x, size=.01, photo=False):
        return {"id": str(x), "box": {"x": x, "y": .3, "width": .08, "height": .2}, "size": size, "photo": photo, "crop": []}

    near, faces = clip_framing.keep_both([person(.4), person(.55)], VIDEO, FULL)
    assert near["framing"] == "manual" and not faces and near["crop"][0].x <= .4 and near["crop"][0].x + near["crop"][0].width >= .63
    apart, faces = clip_framing.keep_both([person(.05), person(.85), person(.45, photo=True)], VIDEO, FULL)
    assert apart["framing"] == "panels" and [round(box[0], 2) for box in faces] == [.05, .85]
    assert clip_framing.keep_both([person(.4)], VIDEO, FULL) is None
    wide = {**person(.05), "box": {"x": .05, "y": .3, "width": .7, "height": .2}}
    assert clip_framing.keep_both([wide, person(.85)], VIDEO, FULL) is None


@pytest.mark.parametrize("start, end, continues", [(500_000, 1_000_000, [True]), (0, 1_000_000, [False, True]), (0, 200_000, [False])])
def test_added_seconds_continue_the_same_shot_or_get_their_own_crop(environment, tmp_path, boxes, start, end, continues):
    """The clip starts at one second. The camera cuts at 0.3 seconds."""
    from app.domain.timeline import Interval, SequenceItem
    path = film(tmp_path / f"{new_id()}.mp4", [picture(1, 540)] * 9 + [picture(0, 40)] * 81)
    source = Interval(start_us=start, end_us=end if len(continues) == 1 and not continues[0] else 3_000_000)
    item = SequenceItem(id=new_id(), asset_id=new_id(), source=Interval(start_us=start, end_us=end),
                        timeline=Interval(start_us=0, end_us=end - start), framing="fit")
    parts = clip_framing.plan_added(path, "a" * 64, source, ExportSpec(duration_us=3_000_000), item, neighbour="after" if any(continues) else None)
    assert [joined for _, joined in parts] == continues
    assert [(part.source.start_us, part.source.end_us) for part, _ in parts] == (
        [(start, end)] if len(parts) == 1 else [(0, 300_000), (300_000, end)])
    assert all(part.framing == "manual" for part, _ in parts)
    if start == 0:
        crop = parts[0][0].crop[0]
        assert crop.x <= 540 / WIDTH and crop.x + crop.width >= 600 / WIDTH


@pytest.mark.parametrize("speed", ["1/1", "3/2"])
def test_a_run_of_shots_opens_the_video_once_and_gives_the_same_pictures(environment, tmp_path, monkeypatch, boxes, speed):
    import app.media.export as export
    from app.domain.timeline import CropKeyframe, FramingPanel, Interval, ProtectedArea, Sequence, SequenceItem
    walk = [picture(0, 40 + 6 * index) for index in range(60)]
    path = film(tmp_path / "shots.mp4", [*walk, *[picture(1, 540)] * 25, *[picture(2)] * 20, *walk[::-1]], "24000/1001")
    asset_id = new_id()

    def still(x):
        return dict(framing="manual", crop=[CropKeyframe(time_us=0, x=x, y=0, width=81 / 256, height=1)])

    moving = dict(framing="manual", crop=[CropKeyframe(time_us=0, x=.02, y=0, width=81 / 256, height=1),
                                          CropKeyframe(time_us=1_800_000, x=.6, y=0, width=81 / 256, height=1)])
    halves = dict(framing="panels", panels=[FramingPanel(destination=ProtectedArea(x=0, y=y, width=1, height=.5),
                                                         crop=ProtectedArea(x=x, y=0, width=.5, height=.8)) for x, y in ((0, 0), (.5, .5))])
    layouts = [(moving, 2_202_200), (still(.6), 3_245_000), (halves, 4_079_078), (still(.1), 4_600_001), (moving, 6_500_000)]
    items, start = [], 0
    for layout, end in layouts:
        items.append(SequenceItem(id=new_id(), asset_id=asset_id, source=Interval(start_us=start + 300_000, end_us=end + 300_000),
                                  timeline=Interval(start_us=start, end_us=end), **layout))
        start = end
    # The last part shows another moment of the video, so it cannot share the run.
    items.append(SequenceItem(id=new_id(), asset_id=asset_id, source=Interval(start_us=0, end_us=400_000),
                              timeline=Interval(start_us=start, end_us=start + 400_000), **still(.3)))
    sequence = Sequence(id=new_id(), width=90, height=160, duration_us=start + 400_000, items=items)
    opened, frames, render_media = {}, {}, export.render_media
    for joined in ("true", "false"):
        monkeypatch.setenv("CLIPR_JOIN_SHOTS", joined)
        get_settings.cache_clear()
        monkeypatch.setattr(export, "render_media", lambda options, *args, **kwargs: (opened.update({joined: options.count("-i")}),
                                                                                    render_media(options, *args, **kwargs))[1])
        target = str(environment.directory("clips") / f"{joined}.mp4")
        export.render_sequence(sequence, {asset_id: str(path)}, target, clip_rate=speed)
        frames[joined] = rgb(target)
    assert opened == {"true": 2, "false": 6}
    assert np.array_equal(frames["true"], frames["false"])


@pytest.mark.parametrize("speed", ["1/1", "5/4", "3/2", "2/1"])
@pytest.mark.parametrize("rate", [(30, 1), (30000, 1001)])
def test_joined_crops_jump_between_the_same_two_pictures(speed, rate):
    from app.domain.output_transform import OutputClock
    from app.domain.timeline import CropKeyframe, Interval, SequenceItem
    from app.media.export import join_shots
    from app.media.framing_regions import crop_at
    rng, asset_id = np.random.default_rng(5), new_id()
    # Cuts on and just beside the grid of the export.
    cuts = [0, 1_000_000, 1_033_333, 1_066_667, 2_100_001, 2_199_999, 3_333_334, 5_000_000]
    spec = ExportSpec(duration_us=cuts[-1], frame_rate=Rational(numerator=rate[0], denominator=rate[1]))
    clock = OutputClock(spec, speed)
    items = []
    for start, end in zip(cuts, cuts[1:]):
        times = sorted({0, *(int(value) for value in rng.integers(0, end - start, 3))})
        items.append(SequenceItem(id=new_id(), asset_id=asset_id, source=Interval(start_us=start + 7, end_us=end + 7), framing="manual",
                                  timeline=Interval(start_us=start, end_us=end),
                                  crop=[CropKeyframe(time_us=time, x=float(rng.uniform(0, .6)), y=0, width=.3, height=1) for time in times]))

    def positions(parts):
        found = []
        for part in parts:
            for frame in range(clock.frame_boundary(part.timeline.start_us), clock.frame_boundary(part.timeline.end_us)):
                found.append(crop_at(part.crop, Fraction(frame * 1_000_000) / clock.source_fps - part.timeline.start_us).x)
        return found

    joined = join_shots(items, clock)
    assert len(joined) < len(items) and all(len(part.crop) <= 64 for part in joined)
    assert positions(joined) == pytest.approx(positions(items), abs=1e-6)
    halves = items[2].model_copy(update={"framing": "fill", "crop": []})
    assert join_shots([items[1], halves, items[3]], clock) == [items[1], halves, items[3]]


def test_longer_clip_has_no_black_bars_and_any_person_can_be_chosen(repo, tmp_path, monkeypatch, boxes):
    monkeypatch.setattr(clip_framing, "is_photo", lambda *args: False)
    # The clip runs from 1 to 6 seconds. The camera cuts at 0.5 and 2.5 seconds.
    images = [picture(1, 540)] * 15 + [picture(0, 40)] * 60 + [two_people(2)] * 165
    with clip_server(repo, tmp_path, monkeypatch, images) as client:
        submitted = saved_job(client, max_clips=1, min_duration_seconds=1, max_duration_seconds=6, include_gameplay=False)
        job = finish(Worker(repo), submitted["id"])
        assert job.state == "completed", job.errors
        clip, = client.get(f"/status/{job.id}").json()["clips"]
        assert "shot_people" not in clip
        outputs, identity = f"/api/v1/jobs/{job.id}/outputs/{clip['asset_id']}", {"revision": job.revision, "output_asset_id": clip["asset_id"]}
        review = f"/api/v1/jobs/{job.id}/clip-review"
        view = client.get(review, params=identity).json()

        def cut(start, end):
            current = client.get(review, params=identity).json()["current_revision"]
            response = client.post(review + "/sequence", json={**identity, "expected_revision": current, "interval": {"start_us": start, "end_us": end}})
            assert response.status_code == 200, response.text
            return response.json()["sequence"]["items"]

        def opened():
            return client.get(outputs + "/framing", params={"revision": job.revision, "cut_id": view["cut_id"]}).json()

        def correct(item, override):
            framing = opened()
            saved = client.post(outputs + "/framing", json={"revision": job.revision, "expected_revision": framing["current_revision"],
                "recipe_hash": framing["recipe_hash"], "cut_id": framing["cut_id"], "item_id": item["id"], "override": override, "save_id": new_id()})
            assert saved.status_code == 200, saved.text
            return saved.json()["sequence"]["items"]

        monkeypatch.setenv("CLIPR_PLAN_ADDED_SECONDS", "false")
        get_settings.cache_clear()
        assert [item["framing"] for item in cut(0, 7_500_000)] == ["fit", "manual", "panels", "fit"]
        monkeypatch.delenv("CLIPR_PLAN_ADDED_SECONDS")
        get_settings.cache_clear()
        assert [item["framing"] for item in opened()["sequence"]["items"]] == ["fit", "manual", "panels", "fit"]  # What was saved stays.
        cut(1_000_000, 6_000_000)

        items = cut(0, 7_500_000)
        assert [item["framing"] for item in items] == ["manual", "manual", "manual", "panels", "panels"]
        assert [item["source"]["start_us"] for item in items] == [0, 500_000, 1_000_000, 2_500_000, 6_000_000]
        assert items[1]["crop"] == items[2]["crop"] and items[4]["panels"] == items[3]["panels"]
        assert items[0]["crop"][0]["x"] + items[0]["crop"][0]["width"] >= 600 / WIDTH > items[2]["crop"][0]["x"] + items[2]["crop"][0]["width"]

        # A correction of added seconds can be undone, and stays when the clip gets longer again.
        assert correct(items[0], {"mode": "fit"})[0]["framing"] == "fit"
        assert opened()["automatic_sequence"]["items"][0]["crop"] == items[0]["crop"]
        assert cut(0, 7_800_000)[0]["framing"] == "fit"
        assert correct(items[0], None)[0]["crop"] == items[0]["crop"]
        assert correct(items[1], {"mode": "fill"})[1]["framing"] == "fill"
        assert correct(items[1], None)[1]["crop"] == items[2]["crop"]

        subjects = {}
        for subject in opened()["subjects"]:
            subjects.setdefault(subject["item_id"], []).append(subject)
        assert len(subjects[items[2]["id"]]) == 1 and len(subjects[items[3]["id"]]) == 2
        for subject in subjects[items[3]["id"]]:
            chosen = correct(items[3], {"mode": "subject", "subject_id": subject["subject_id"]})[3]
            crop, = chosen["crop"]
            assert crop["x"] <= subject["box"]["x"] and subject["box"]["x"] + subject["box"]["width"] <= crop["x"] + crop["width"]
        assert correct(items[3], {"mode": "both"})[3]["framing"] == "panels"
        longer = cut(0, 7_900_000)
        assert longer[3]["framing_override"]["mode"] == "both" and longer[4]["framing"] == "panels"
        current = client.get(review, params=identity).json()["current_revision"]
        switched = client.post(outputs + "/options", json={"expected_revision": current, "include_gameplay": True})
        assert switched.status_code == 200, switched.text
        assert "fit" not in [item["framing"] for item in client.get(review, params=identity).json()["sequence"]["items"]]
        opened()


def test_somebody_who_sits_still_is_not_a_photo(monkeypatch):
    monkeypatch.setattr(clip_framing, "same_picture", lambda old, new: .995)
    person = with_pictures((.3, True))
    alive, = steady_people(person)
    assert clip_framing.is_photo(alive, person.patches)
    person.bodies = [[.996]] * len(person.samples)  # The face keeps still, but not the shoulders and hands.
    assert not clip_framing.is_photo(alive, person.patches, person.bodies)
    assert living(person, [alive]) == [alive] and living(person, [alive], still_people=False) == []
    person.bodies = [[.999]] * len(person.samples)
    assert clip_framing.is_photo(alive, person.patches, person.bodies)
    monkeypatch.setattr(clip_framing, "same_picture", lambda old, new: .9995)
    person.bodies = [[.7]] * len(person.samples)  # A face cut out for a graphic, with something moving below it.
    assert clip_framing.is_photo(alive, person.patches, person.bodies)


def test_the_picture_below_a_face_tells_whether_it_moves():
    rng = np.random.default_rng(3)
    old = cv2.GaussianBlur(rng.integers(0, 255, (360, 640), np.uint8), (0, 0), 3)
    small, moved = (.4, .3, .45, .4), old.copy()
    moved[150:200, 270:300] = moved[150:200, 262:292]
    assert clip_framing.below_face(old, old, small) > .999 > clip_framing.STILL_BODY > clip_framing.below_face(old, moved, small)
    assert clip_framing.below_face(old, np.roll(old, 6, axis=1), small) > .999  # Only the camera moved.
    assert clip_framing.below_face(old, old, (.4, .3, .5, .6)) is None


def subtitled(background, text, faces=(40,), *, line=332):
    """A picture with a subtitle of its own near the bottom."""
    image = picture(background, faces[0])
    for x in faces[1:]:
        image[100:100 + FACE[1], x:x + FACE[0]] = (20, 20, 230)
    (wide, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, .7, 1)
    for color, thick in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(image, text, ((WIDTH - wide) // 2, line), cv2.FONT_HERSHEY_DUPLEX, .7, color, thick, cv2.LINE_AA)
    return image


LINES = "THE STAFF OPENED", "A NEW READING ROOM", "TO VISITORS", "ON MONDAY MORNING", "AND IT WAS FULL", "BY NOON"


def subtitles_in(images):
    from app.media.own_subtitles import subtitle_rows, text_lines
    large = (cv2.resize(image, (1280, 720), interpolation=cv2.INTER_CUBIC) for image in images)
    return subtitle_rows([text_lines(image) for image in large])


def test_only_changing_centred_lines_count_as_the_videos_own_subtitles():
    top, bottom = subtitles_in([subtitled(0, line) for line in LINES for _ in range(4)])
    assert 305 / HEIGHT < top < 318 / HEIGHT and 332 / HEIGHT < bottom < 345 / HEIGHT
    assert subtitles_in([subtitled(0, "CHANNEL NEWS")] * 24) is None  # A logo or a sign.
    assert subtitles_in([subtitled(0, line) for line in LINES] + [picture(0, 40)] * 24) is None  # Too rare.
    # A logo that is sometimes read only in part, as in a small video.
    assert subtitles_in([subtitled(0, text) for text in ["CHANNEL NEWS"] * 4 + ["NEWS"] + ["CHANNEL NEWS"] * 4 + ["CHANNEL"] for _ in range(3)]) is None
    assert subtitles_in([picture(0, 40)] * 24) is None


@pytest.mark.parametrize("gameplay", [False, True])
def test_the_crop_leaves_out_the_videos_own_subtitles(environment, tmp_path, monkeypatch, boxes, gameplay):
    monkeypatch.setattr(clip_framing, "is_photo", lambda *args: False)
    source = film(tmp_path / "subtitled.mp4", [subtitled(0, line, (290,)) for line in LINES for _ in range(20)])
    options = dict(shot_crop=True, arcade_loop=STOCK_ID if gameplay else None, size=dict(width=540, height=960, preset="ultrafast"))
    for trim in (True, False):
        path, recipe = render(source, environment.directory("clips"), 0, 4_000_000, monkeypatch, trim_subtitles=trim, **options)
        crop, = recipe["sequence"].items[0].crop
        assert (crop.y + crop.height < 318 / HEIGHT) == trim
        if trim:
            assert crop.x <= 290 / WIDTH and crop.x + crop.width >= 350 / WIDTH and crop.y + crop.height > 300 / HEIGHT
        frame = rgb(path)[10].reshape(960, 540, 3).astype(int)
        part = frame[:picture_spec(ExportSpec(width=540, height=960, duration_us=1), gameplay).height]
        assert (part[-len(part) // 8:].min(axis=2) > 200).any() != trim  # White letters.
        if trim:  # No dark line at the edges.
            assert part[:, 0].max(axis=1).min() > 20 and part[:, -1].max(axis=1).min() > 20 and part[-1].max(axis=1).min() > 20


def test_captions_go_around_faces_in_single_shots(environment, tmp_path, monkeypatch, boxes):
    from app.media.big_captions import COVERED, layout_big, overlap_part
    monkeypatch.setattr(clip_framing, "is_photo", lambda *args: False)

    def crowd(background, *rows):
        image = picture(background)
        for row in rows:
            image[row:row + 26, 300:326] = (20, 20, 230)
        return image

    # Nobody, then a small face just where the captions are, then faces nearly everywhere.
    images = [picture(0)] * 60 + [crowd(1, 200)] * 60 + [crowd(2, *range(40, 340, 38))] * 60
    source = film(tmp_path / "crowd.mp4", images)
    words = [{"start": index * .5, "end": index * .5 + .45, "text": "word"} for index in range(12)]
    size = dict(width=1080, height=1920, preset="ultrafast")
    places = {}
    for beside in (False, True):
        with monkeypatch.context() as patch:
            path, recipe = render(source, environment.directory("clips"), 0, 6_000_000, patch, size=size, shot_crop=True, add_captions=True,
                                  segments=words, beside_faces=beside)
        items, track = recipe["sequence"].items, recipe["captions"]
        assert track.style.position == "bottom" and [len(item.protected_regions) for item in items[:2]] == [0, int(beside)]
        areas = clip_framing.project_sequence_regions(recipe["sequence"], ExportSpec(**size, duration_us=6_000_000),
                                                      {items[0].asset_id: SimpleNamespace(width=WIDTH, height=HEIGHT, sample_aspect_ratio=Fraction(1), rotation=0, display_matrix=None)}, track)
        places[beside] = [layout_big(group, track, 1080, 1920, timed_areas=[area.area for area in areas if area.timeline.start_us < group.timeline.end_us
                                                                            and group.timeline.start_us < area.timeline.end_us]) for group in track.groups]
    second = [number for number, group in enumerate(track.groups) if 2_000_000 <= group.timeline.start_us < 4_000_000]
    face_box = 300 / WIDTH, 200 / 360 * 1920, 326 / WIDTH, 226 / 360 * 1920
    left = items[1].crop[0]
    face_box = ((face_box[0] - left.x) / left.width * 1080, face_box[1], (face_box[2] - left.x) / left.width * 1080, face_box[3])
    assert all(overlap_part(face_box, places[False][number]) >= COVERED for number in second)
    assert all(overlap_part(face_box, places[True][number]) < .02 for number in second)
    assert places[True][0] == places[False][0] and all(box.font_size >= .8 * 124 for box in places[True])


def test_captions_avoid_faces_in_vertical_videos(environment, tmp_path, monkeypatch, boxes):
    monkeypatch.setattr(clip_framing, "is_photo", lambda *args: False)
    image = cv2.rotate(picture(0), cv2.ROTATE_90_CLOCKWISE)  # 360 x 640
    image[380:500, 120:220] = (20, 20, 230)
    raw = tmp_path / "vertical.bgr"
    np.repeat(image[None], 120, axis=0).tofile(raw)
    source = tmp_path / "vertical.mp4"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "360x640", "-r", "30", "-i", str(raw),
                 "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p", "-threads", "2", str(source)])
    words = [{"start": index * .5, "end": index * .5 + .45, "text": "word"} for index in range(8)]
    made = {}
    for beside in (False, True):
        with monkeypatch.context() as patch:
            made[beside] = render(source, environment.directory("clips"), 0, 4_000_000, patch, size=dict(width=540, height=960, preset="ultrafast"),
                                  shot_crop=True, add_captions=True, segments=words, beside_faces=beside)
    assert [made[beside][1]["captions"].style.position for beside in (False, True)] == ["bottom", "top"]
    first, second = (rgb(made[beside][0])[5].reshape(960, 540, 3).astype(int) for beside in (False, True))
    assert np.abs(first[720:] - second[720:]).max() < 12  # The picture itself is the same.


def test_each_switch_has_its_own_version(environment):
    on = get_settings()
    versions = workflow_versions("clip_extraction", on)
    assert versions["clip_shot_crop"] == SHOT_CROP_VERSION and {"clip_own_subtitles", "clip_caption_faces"} <= versions.keys()
    assert workflow_versions("clip_extraction", replace(on, clip_still_people=False))["clip_shot_crop"] == DARK_CUTS_CROP_VERSION
    off = workflow_versions("clip_extraction", replace(on, clip_trim_subtitles=False, clip_captions_beside_faces=False))
    assert not {"clip_own_subtitles", "clip_caption_faces"} & off.keys()
    assert workflow_versions("clip_extraction", on, trim_subtitles=False, beside_faces=False) == off  # Jobs from before.


@pytest.mark.parametrize("gameplay", [True, False])
def test_switching_gameplay_uses_the_crop_planned_for_that_picture(repo, tmp_path, monkeypatch, boxes, gameplay):
    """Two people fit side by side above gameplay. Without it, the middle between them shows neither."""
    monkeypatch.setattr(clip_framing, "is_photo", lambda *args: False)
    image = picture(0, 170)
    image[100:100 + FACE[1], 390:390 + FACE[0]] = (20, 20, 230)
    image[100:100 + 40, 390:390 + 60] = image[0, 0]  # The second face is smaller.
    with clip_server(repo, tmp_path, monkeypatch, [image] * 210) as client:
        made = {}
        for wanted in (gameplay, not gameplay):
            submitted = saved_job(client, max_clips=1, min_duration_seconds=1, max_duration_seconds=6, include_gameplay=wanted)
            job = finish(Worker(repo), submitted["id"])
            assert job.state == "completed", job.errors
            clip, = client.get(f"/status/{job.id}").json()["clips"]
            identity = {"revision": job.revision, "output_asset_id": clip["asset_id"]}
            planned = client.get(f"/api/v1/jobs/{job.id}/outputs/{clip['asset_id']}/playback", params={"revision": job.revision}).json()["sequence"]["items"]
            made[wanted] = client.get(f"/api/v1/jobs/{job.id}/clip-review", params=identity).json(), job, clip, identity, planned
        view, job, clip, identity, _ = made[gameplay]
        switched = client.post(f"/api/v1/jobs/{job.id}/outputs/{clip['asset_id']}/options",
                               json={"expected_revision": view["current_revision"], "include_gameplay": not gameplay})
        assert switched.status_code == 200, switched.text
        now = client.get(f"/api/v1/jobs/{job.id}/clip-review", params=identity).json()["sequence"]["items"]
        for item, planned in zip(now, made[not gameplay][4], strict=True):
            assert all(item.get(key) == planned.get(key) for key in ("framing", "crop", "panels"))


def test_edits_keep_captions_off_faces_and_the_videos_own_subtitles_out(repo, tmp_path, monkeypatch, boxes):
    monkeypatch.setattr(clip_framing, "is_photo", lambda *args: False)

    def frame(number):
        image = subtitled(0, LINES[number // 12 % len(LINES)], (560,))
        image[100:100 + FACE[1], 560:560 + FACE[0]] = image[0, 0]
        image[188:212, 300:326] = (20, 20, 230)  # A small face where the captions are.
        return image

    with clip_server(repo, tmp_path, monkeypatch, [frame(number) for number in range(240)]) as client:
        submitted = saved_job(client, max_clips=1, min_duration_seconds=1, max_duration_seconds=6, include_gameplay=False)
        job = finish(Worker(repo), submitted["id"])
        assert job.state == "completed", job.errors
        clip, = client.get(f"/status/{job.id}").json()["clips"]
        outputs, identity = f"/api/v1/jobs/{job.id}/outputs/{clip['asset_id']}", {"revision": job.revision, "output_asset_id": clip["asset_id"]}
        review = f"/api/v1/jobs/{job.id}/clip-review"
        item, = client.get(outputs + "/playback", params={"revision": job.revision}).json()["sequence"]["items"]

        def clean(item, marks=1):
            assert len(item.get("protected_regions", [])) == marks and item["framing"] == "manual"
            assert all(key["y"] + key["height"] < 318 / HEIGHT for key in item["crop"])

        def current():
            return client.get(review, params=identity).json()

        def cut(start, end, **changes):
            response = client.post(review + "/sequence", json={**identity, "expected_revision": current()["current_revision"],
                                                               "interval": {"start_us": start, "end_us": end}, **changes})
            assert response.status_code == 200, response.text
            return response.json()["sequence"]["items"]

        clean(item)
        trimmed, = cut(1_500_000, 5_000_000)
        clean(trimmed)
        assert trimmed["protected_regions"][0]["timeline"] == {"start_us": 0, "end_us": 3_500_000}
        longer = cut(400_000, 7_000_000)
        assert [part["source"]["start_us"] for part in longer] == [400_000, 1_000_000, 6_000_000]
        for part, marks in zip(longer, (0, 1, 0)):
            clean(part, marks)
        # Captions placed by hand stay there.
        assert not any(part.get("protected_regions") for part in cut(1_000_000, 6_000_000, caption_style={**current()["sequence"]["caption_style"], "size": 90}))

        def switch(gameplay):
            response = client.post(outputs + "/options", json={"expected_revision": current()["current_revision"], "include_gameplay": gameplay})
            assert response.status_code == 200, response.text
            return current()["sequence"]["items"][0]

        for gameplay in (True, False):
            clean(switch(gameplay), 0)
        view = client.get(outputs + "/framing", params={"revision": job.revision, "cut_id": current()["cut_id"]}).json()

        def correct(override):
            view = client.get(outputs + "/framing", params={"revision": job.revision, "cut_id": current()["cut_id"]}).json()
            saved = client.post(outputs + "/framing", json={"revision": job.revision, "expected_revision": view["current_revision"], "recipe_hash": view["recipe_hash"],
                "cut_id": view["cut_id"], "item_id": view["sequence"]["items"][0]["id"], "override": override, "save_id": new_id()})
            assert saved.status_code == 200, saved.text
            return saved.json()["sequence"]["items"][0]

        clean(correct({"mode": "subject", "subject_id": view["subjects"][0]["subject_id"]}), 0)
        assert correct({"mode": "fill"})["framing"] == "fill"
        assert correct(None)["crop"] == item["crop"]
