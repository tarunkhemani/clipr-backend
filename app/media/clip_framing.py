"""Plan one portrait crop for each camera shot of a clip.

One decode of the clip gives small pictures of every frame, for finding cuts, and five pictures a second
for finding faces. When people stand too far apart for one crop, both sides are shown, one above the other.
Nothing here knows who is talking. Mouth movement was right in 22 of 33 marked turns and DeepSeek in 25, so neither is used.
"""
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
import math
from functools import lru_cache
from pathlib import Path
import threading
from types import SimpleNamespace

import cv2
import numpy as np

from app.core.observability import log_event
from app.domain.base import Rational
from app.domain.export import ExportSpec, seconds_text
from app.domain.timeline import BIG_LOOK, CropKeyframe, FramingPanel, FramingRegion, Interval, ProtectedArea, caption_style_for
from app.media.ass_captions import drawable_groups, render_ass
from app.media.assets import AssetStore
from app.media.big_captions import COVERED, layout_big, overlap_part, safe_band
from app.media.clear_faces import find_faces
from app.media.errors import MediaError
from app.media.clip_edit import rebase_shot
from app.media.export import _video_clock, layout_item, media_origin, source_spec
from app.media.framing import _upright_pixels, fills_picture, framing_filters, framing_geometry, panel_geometry
from app.media.framing_regions import crop_at, project_sequence_regions
from app.media.own_subtitles import subtitle_rows, text_lines
from app.media.normalization import geometry_for
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.media.shot_detection import FEATURE_SIZE, HARD_CHANGE, Picture, distance, motion_distance, scan_pictures
from app.media.shot_framing import MAX_KEYS, display_pixels, full_height_width
from app.storage.resource_service import capacity, check_execution

FACE_RATE = 5  # Pictures a second.
NARROW_EVERY = 3  # A source that needs no crop is only searched for faces that captions could cover.
FACE_SIDE = 1280
CLOSE_FACE = .16  # A face this tall, as part of the picture, is clear at the detector's normal size.
SAME_FACE = .3
FAR = 2  # Faces that one can move between two samples.
BRIEF = 3  # Samples for which a face may be cut without moving the crop.
MAX_SHOTS = 48  # An export takes at most 64 parts, and the review page may add some.
MAX_GAP = 7  # Samples for which someone can turn away and still be the same person.
SURE = .8  # Mean confidence of a face seen for less than two seconds.
MARGIN = .3  # Room beside a face, as part of its width.
CHANGE_COST = 1.6 * FACE_RATE  # Seconds of a full-size face that a change of person has to win.
EASE_US = 400_000  # A move takes twice this long.
DECODE_TIMEOUT = 600
DARK_CHANGE = 9  # In a dark scene a cut changes less than HARD_CHANGE, but far more than the pictures around it.
NEAR_FRAMES = 6  # On each side.
FROZEN = .2  # Two pictures that differ less than this are the same one.
PHOTO, CLOSE_PHOTO = .993, .999  # How well a photo on a slide matches itself a second later. Close up, a still person reaches .998.
STILL_BODY = .9972  # How well the picture below a small photo matches itself. Below a person who sits still it reached .9963.
BODY_MOVE = 12  # Pixels that the camera may move in a second.
PATCH_SIDE = 80  # Faces are compared at up to this height.
HALVES = [ProtectedArea(x=0, y=y, width=1, height=.5) for y in (0, .5)]
MOST_IN_HALVES = 4  # Two on each side. A round table does not fit in two halves.
NOTICED = .2  # Halves have to show everybody whose face is at least this large, compared with the largest.
STAYS = .8  # The part of a shot for which somebody has to be there to get a half.
FACES_IN_HALF = 3.  # The height of a half, in faces, when there is room for it.
MOST_FACES_IN_HALF = 5.  # Smaller faces are no better than in one crop.
MOST_PEOPLE = 8  # The largest faces of a shot that the framing page can choose from.
PLANNED_US = 10_000_000  # Longer additions only get their cuts found, because somebody is waiting for the answer.
LEAD_US = 1_000_000  # How far to look into the neighbouring shot for a cut.
AT_CUT_US = 50_000  # A part this short joins the next one.
_adding = threading.Lock()
BESIDE_FACE = .06  # Captions avoid faces at least this tall, as a part of the picture width, when there is room elsewhere.
BESIDE_SLICE_US = 2_000_000  # Someone who moves about is avoided for this long at a time.
READABLE = .8  # Captions may shrink to this part of their size to stay off a face.
FOREHEAD = .25  # The upper part of a face. In a close-up it may be covered, if the eyes and the mouth stay clear.
CROWD = 6  # With more faces than this in view, no place is clear of all of them, and the captions stay where they are.
MORE = .7  # Moving captions has to leave at most this part of what they cover.
EDGE = .003  # Marks stay this far inside the crop, because the crop is cut to whole pixels.
EYE_LINES = .42, .54  # Where faces sit in the upper and the lower half. The lower one leaves room for captions.


def fail(code, message):
    return MediaError(code, message, stage="framing")


@dataclass
class Shot:
    start_us: int
    end_us: int
    samples: list = field(default_factory=list)  # (time_us, [(left, top, right, bottom, confidence), ...])
    joined: bool = False
    patches: list = field(default_factory=list)  # For each sample, one small picture of each face.
    bodies: list = field(default_factory=list)  # For each sample, how still the picture below each face is, or None.
    texts: list = field(default_factory=list)  # For each sample, the lines that look like subtitles in the picture.


def overlap(a, b):
    wide, tall = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if min(wide, tall) <= 0:
        return 0.
    shared = wide * tall
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def look(image):
    """Faces in one picture. Without a close face, look again at full size for people further away."""
    faces = find_faces(image)
    if any(face[3] - face[1] >= CLOSE_FACE for face in faces):
        return faces
    kept = []
    for face in sorted([*faces, *find_faces(image, FACE_SIDE)], key=lambda face: -face[4]):
        if all(overlap(face, other) < SAME_FACE for other in kept):
            kept.append(face)
    return kept


def decode(source_path, media, start_us, duration_us, attempt):
    """Write small pictures of every frame, their times and the pictures to look for faces in."""
    video = media.video
    small, times, faces = (attempt.path(suffix) for suffix in (".bin", ".txt", ".mkv"))
    # The export's clock: zero is the start of the clip, and pictures decoded before it have negative times.
    clock = _video_clock(video, Fraction(media_origin(source_path, media) + start_us, 1_000_000), Fraction(FACE_RATE))
    fit = framing_filters(video, source_spec(media, 1_000_000, max_side=FACE_SIDE), "fit")
    graph = ";".join([
        f"[0:{video.index}]" + ",".join([*clock, f"trim=end={seconds_text(duration_us)}"]) + ",split[every][some]",
        f"[every]scale={FEATURE_SIZE[0]}:{FEATURE_SIZE[1]}:flags=area,format=bgr24,split[small][times]",
        f"[some]fps={FACE_RATE}:start_time=0:round=up:eof_action=pass," + ",".join(fit) + "[faces]"])
    run_process([binary("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-copyts", "-filter_threads", "2",
                 "-filter_complex_threads", "2", "-threads", "2", "-noautorotate", f"-display_rotation:{video.index}", "0",
                 "-ss", seconds_text(max(0, start_us - 2_000_000)), "-noaccurate_seek", "-i", str(source_path),
                 "-filter_complex", graph, "-map", "[small]", "-fps_mode", "passthrough", "-f", "rawvideo", small,
                 "-map", "[times]", "-fps_mode", "passthrough", "-enc_time_base", "-1", "-f", "framecrc", times,
                 "-map", "[faces]", "-c:v", "mjpeg", "-q:v", "2", "-threads", "2", faces], timeout=DECODE_TIMEOUT)
    return small, times, faces


def read_times(path):
    """The exact time of each small picture in microseconds, from FFmpeg's list of frames."""
    base, points = None, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("#tb 0:"):
            base = Fraction(line.split(":", 1)[1].strip())
        elif line and not line.startswith("#"):
            points.append(int(line.split(",")[2]))
    if base is None or not points:
        raise fail("clip_pictures_missing", "The clip's pictures could not be read.")
    return [point * base * 1_000_000 for point in points]


def small_pictures(data, times):
    first = max(0, bisect_right(times, 0) - 1)  # The picture already on screen when the clip starts.
    for index in range(first, len(times)):
        gray = cv2.cvtColor(data[index], cv2.COLOR_BGR2GRAY).astype(np.float32)
        yield Picture(index, index, max(0, int(times[index])), data[index], gray)


def dissolve(data, times, change):
    """The middle frame of a dissolve, or None when somebody only moved fast. A dissolve mixes both pictures."""
    first, last = (max(0, bisect_right(times, time) - 1) for time in (change.start_us, change.end_us + 1))
    middle = (first + last) // 2
    mixed = cv2.addWeighted(data[first], .5, data[last], .5, 0)
    return middle if distance(data[middle], mixed) < distance(data[first], data[last]) / 4 else None


def dark_cut_frames(data):
    """Frames that change far more than their neighbours do, although less than a cut in a bright scene."""
    if len(data) < 2:
        return set()
    window = cv2.createHanningWindow(FEATURE_SIZE, cv2.CV_32F)
    change = np.array([0., *(distance(left, right) for left, right in zip(data, data[1:]))])
    found = set()
    for index in np.flatnonzero((change >= DARK_CHANGE) & (change < HARD_CHANGE)):
        before, after = change[max(1, index - NEAR_FRAMES):index], change[index + 1:index + 1 + NEAR_FRAMES]
        if min(len(before), len(after)) < 3 or change[index] < 2 * max(before.max(), after.max()):
            continue
        if change[index] < 4 * np.median([*before, *after]) or before[-2:].max() < FROZEN:
            continue  # After a frozen picture the video only catches up.
        left, right = (Picture(number, number, 0, data[number], cv2.cvtColor(data[number], cv2.COLOR_BGR2GRAY).astype(np.float32))
                       for number in (index - 1, index))
        if motion_distance(left, right, window) >= DARK_CHANGE:  # Not a camera that moved.
            found.add(int(index))
    return found


def cut_times(path, times, spec, *, dark_cuts=True):
    """Clip times at which a new shot starts, each on the first exported frame that shows it."""
    data = np.fromfile(path, np.uint8).reshape(-1, FEATURE_SIZE[1], FEATURE_SIZE[0], 3)
    if len(data) != len(times):
        raise fail("clip_pictures_missing", "The clip's pictures do not match their times.")
    cuts, gradual = scan_pictures(small_pictures(data, times))
    frames = {cut.source_frame for cut in cuts} | {dissolve(data, times, change.source) for change in gradual}
    if dark_cuts:
        # The pictures decoded before the clip only show what is normal there.
        frames |= {frame for frame in dark_cut_frames(data) if times[frame] > 0}
    result = []
    for time in sorted(times[frame] for frame in frames if frame is not None):
        frame = math.ceil(time * spec.frame_rate.fraction() / 1_000_000)
        time_us = int(time) if spec.frame_boundary(int(time)) == frame else int(time) + 1
        if (spec.frame_boundary(result[-1]) if result else 0) < frame < spec.frame_count:
            result.append(time_us)
    return result


def face_patch(gray, face):
    """A small picture of a face with some room around it, where the face is in it, and how much it was shrunk."""
    height, width = gray.shape
    x0, y0, x1, y1 = face[0] * width, face[1] * height, face[2] * width, face[3] * height
    aside, above = (x1 - x0) / 4, (y1 - y0) / 4
    shrink = 1
    while (y1 - y0) / shrink > PATCH_SIDE:
        shrink *= 2
    # Start on a fixed grid, or the same photo would look different after shrinking.
    left, top = (max(0, round(value)) // shrink * shrink for value in (x0 - aside, y0 - above))
    patch = gray[top:max(0, round(y1 + above)), left:max(0, round(x1 + aside))]
    patch = patch[:len(patch) // shrink * shrink, :patch.shape[1] // shrink * shrink]
    if patch.size and shrink > 1:
        patch = cv2.resize(patch, None, fx=1 / shrink, fy=1 / shrink, interpolation=cv2.INTER_AREA)
    inner = [max(0, round(value / shrink)) for value in (x0 - left, y0 - top, x1 - left, y1 - top)]
    return patch.copy(), inner, shrink


def same_picture(old, new):
    """How well a face matches the picture around it a second later, wherever the camera or the person moved it."""
    (before, (x0, y0, x1, y1), shrink), (after, _, other) = old, new
    face = before[y0:y1, x0:x1]
    if shrink != other or min(face.shape) < 8 or face.shape[0] > after.shape[0] or face.shape[1] > after.shape[1] or face.std() < 3:
        return None
    return float(cv2.matchTemplate(after, face, cv2.TM_CCOEFF_NORMED).max())


def below_face(old, new, face):
    """How well the picture below a small face matches itself a second later. Shoulders and hands move, also when a face does not."""
    if face[3] - face[1] >= CLOSE_FACE:
        return None
    height, width = old.shape
    x0, y0, x1, y1 = face[0] * width, face[1] * height, face[2] * width, face[3] * height
    left, right = (int(min(max(0, value), width)) for value in (2 * x0 - x1, 2 * x1 - x0))
    top, bottom = (int(min(max(0, value), height)) for value in (y1, 3 * y1 - 2 * y0))
    part = old[top:bottom, left:right]
    if min(part.shape) < 8 or part.std() < 3:
        return None
    area = new[max(0, top - BODY_MOVE):bottom + BODY_MOVE, max(0, left - BODY_MOVE):right + BODY_MOVE]
    return float(cv2.matchTemplate(area, part, cv2.TM_CCOEFF_NORMED).max())


def is_photo(person, patches, bodies=()):
    """A face on a slide stays the same picture. A living person moves, however little, and more so below the face."""
    pairs = [(patches[index][which], patches[index + FACE_RATE][person.which[index + FACE_RATE]])
             for index, which in person.which.items() if index + FACE_RATE in person.which]
    matches = [match for old, new in pairs if (match := same_picture(old, new)) is not None]
    tall = np.median([box[3] - box[1] for box in person.boxes.values()])
    if len(matches) < FACE_RATE:
        return False
    still = float(np.percentile(matches, 25))
    if still >= CLOSE_PHOTO or tall >= CLOSE_FACE:
        return still >= CLOSE_PHOTO
    below = [bodies[index][which] for index, which in person.which.items()
             if index + FACE_RATE in person.which and bodies[index][which] is not None] if bodies else []
    return still >= PHOTO and (not below or float(np.percentile(below, 25)) >= STILL_BODY)


def face_samples(path, duration_us, every=1):
    """Yield (time_us, faces, small pictures of the faces, lines that look like subtitles, stillness below the faces) five times a second.

    The last list is filled in a second later. With `every`, only one in so many pictures is searched.
    """
    capture = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    try:
        index, earlier = 0, deque(maxlen=FACE_RATE)
        while (time_us := index * 1_000_000 // FACE_RATE) < duration_us:
            check_execution()
            exists, image = capture.read()
            if not exists:
                break
            faces, gray = [] if index % every else look(image), cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if len(earlier) == FACE_RATE:
                before, old, still = earlier[0]
                still[:] = [below_face(before, gray, face) for face in old]
            still = [None] * len(faces)
            earlier.append((gray, faces, still))
            yield time_us, faces, [face_patch(gray, face) for face in faces], text_lines(image), still
            index += 1
    finally:
        capture.release()


def watch(source_path, media, start_us, spec, *, dark_cuts=True, find_people=True, every=1):
    """Split the clip into shots and find the faces in each."""
    with AssetStore().attempt() as attempt:
        small, stamps, faces = decode(source_path, media, start_us, spec.duration_us, attempt)
        starts = [0, *cut_times(small, read_times(stamps), spec, dark_cuts=dark_cuts)]
        shots = [Shot(start, end) for start, end in zip(starts, [*starts[1:], spec.duration_us])]
        if not find_people:
            return shots
        with capacity("render"):
            for time_us, found, patches, texts, still in face_samples(faces, spec.duration_us, every):
                shot = shots[bisect_right(starts, time_us) - 1]
                shot.samples.append((time_us, found))
                shot.patches.append(patches)
                shot.texts.append(texts)
                shot.bodies.append(still)
    return shots


@dataclass
class Person:
    """One face followed through a shot. `boxes` maps a sample's index to its (left, top, right, bottom)."""
    boxes: dict = field(default_factory=dict)
    confidences: list = field(default_factory=list)
    which: dict = field(default_factory=dict)  # The number of the face in each sample.


def link_faces(samples):
    """Join faces in consecutive pictures into people."""
    people = []
    for index, (_, faces) in enumerate(samples):
        pairs = []
        for number, person in enumerate(people):
            last = max(person.boxes)
            if index - last > MAX_GAP:
                continue
            old = person.boxes[last]
            wide, tall = old[2] - old[0], old[3] - old[1]
            for which, face in enumerate(faces):
                # Distances in faces, because the size tells how far a step or a camera move can carry one.
                moved = max(abs(face[0] + face[2] - old[0] - old[2]) / wide, abs(face[1] + face[3] - old[1] - old[3]) / tall) / 2
                if .5 < (face[3] - face[1]) / tall < 2:
                    pairs.append((moved / (1 + (index - last - 1) / 3), number, which))
        used, taken = set(), set()
        # Faces that hardly moved first. A camera that swings carries the others further.
        for moved, number, which in sorted(pairs):
            if moved < FAR and number not in used and which not in taken:
                used.add(number)
                taken.add(which)
                people[number].boxes[index] = faces[which][:4]
                people[number].which[index] = which
                people[number].confidences.append(faces[which][4])
        for which, face in enumerate(faces):
            if which not in taken:
                people.append(Person({index: face[:4]}, [face[4]], {index: which}))
    return people


def reliable(person, sample_count):
    """A face counts only when it stays. The detector also sees faces in dark crowds for a moment."""
    seen, confidence = len(person.boxes), sum(person.confidences) / len(person.confidences)
    if sample_count < 5:  # A shot shorter than a second.
        return seen * 2 >= sample_count and confidence >= SURE
    return seen >= 3 and (confidence >= SURE or seen >= 2 * FACE_RATE)


def fill_gaps(person, sample_count):
    """Place someone who turned away for a moment between the pictures where the face was seen."""
    seen = sorted(person.boxes)
    row = np.full((sample_count, 4), np.nan)
    for index in seen:
        row[index] = person.boxes[index]
    for left, right in zip(seen, seen[1:]):
        for index in range(left + 1, right):
            part = (index - left) / (right - left)
            row[index] = (1 - part) * row[left] + part * row[right]
    return row


def importance(sizes):
    weights = sizes / sizes.max()
    return np.where(weights >= .5, weights, weights * .4)  # People in the background count for less.


def follow(boxes, sizes, aperture):
    """Choose whom to keep in the crop at each sample. Changing to someone further away has to pay off."""
    people, samples = boxes.shape[:2]
    left, right = boxes[:, :, 0], boxes[:, :, 2]
    here = ~np.isnan(left)
    weights = importance(sizes)
    value = np.zeros((people, samples))
    for one in range(people):
        peers = sizes >= sizes[one] / 2
        for index in np.flatnonzero(here[one]):
            starts = [x for x in left[peers, index] if x <= left[one, index] and right[one, index] - x <= aperture]
            most = max((np.sum((left[peers, index] >= x) & (right[peers, index] <= x + aperture)) for x in starts), default=1)
            aside = abs(left[one, index] + right[one, index] - 1) / 2  # Between two equals, prefer the one nearer the middle.
            value[one, index] = weights[one] * (1 + min(3, most - 1) / 4) * (1 - .4 * aside)  # Company helps, but a crowd does not win.
    every = np.arange(samples)
    middle = np.array([np.interp(every, every[here[one]], (left[one] + right[one])[here[one]] / 2) for one in range(people)])
    score, back = value[:, 0].copy(), np.zeros((people, samples), int)
    for index in range(1, samples):
        cost = np.where(np.abs(middle[:, index][:, None] - middle[:, index][None, :]) > aperture / 4, CHANGE_COST, CHANGE_COST / 10)
        cost[~here[:, index]] /= 4  # Someone who has left is easy to leave.
        np.fill_diagonal(cost, 0)
        reach = score[:, None] - cost
        back[:, index] = reach.argmax(axis=0)
        score = reach.max(axis=0) + value[:, index]
    chosen = [int(score.argmax())]
    for index in range(samples - 1, 0, -1):
        chosen.append(int(back[chosen[-1], index]))
    return chosen[::-1]


def lasting(flags):
    """Keep only the stretches of at least two seconds, so that nobody is taken along for a moment."""
    result = flags.copy()
    edges = np.flatnonzero(np.diff(np.concatenate([[False], flags, [False]]).astype(int)))
    for first, last in zip(edges[::2], edges[1::2]):
        if last - first < min(2 * FACE_RATE, .8 * len(flags)):
            result[first:last] = False
    return result


def allowed_positions(boxes, sizes, chosen, aperture):
    """For each sample, the lowest, highest and preferred left edge of a crop that keeps the chosen people whole."""
    samples = len(chosen)
    result = np.tile([0., 1 - aperture, np.nan], (samples, 1))
    start = 0
    while start < samples:
        end = start
        while end < samples and chosen[end] == chosen[start]:
            end += 1
        part = boxes[:, start:end]
        margin = np.clip(MARGIN * (part[:, :, 2] - part[:, :, 0]), .008, .03)
        left, right = part[:, :, 0] - margin, part[:, :, 2] + margin
        low, high = left[chosen[start]].copy(), right[chosen[start]].copy()
        present = ~np.isnan(low)
        for other in np.argsort(-sizes):
            if other == chosen[start] or sizes[other] < sizes[chosen[start]] / 2:
                continue
            wide_low, wide_high = np.fmin(low, left[other]), np.fmax(high, right[other])
            together = lasting(present & ~np.isnan(left[other]) & (wide_high - wide_low <= aperture))
            low, high = np.where(together, wide_low, low), np.where(together, wide_high, high)
        first, last, center = high - aperture, low, (low + high - aperture) / 2
        squeezed = first > last  # A face wider than the crop.
        first, last = np.where(squeezed, center, first), np.where(squeezed, center, last)
        rows = np.clip(np.stack([first, last, center], axis=1), 0, 1 - aperture)
        result[start:end][present] = rows[present]
        start = end
    return result


def steady(values):
    """Drop movements of less than half a second."""
    result = values.copy()
    for index in range(len(values)):
        near = values[max(0, index - 2):index + 3]
        near = near[~np.isnan(near[:, 2])]
        if len(near) and not np.isnan(values[index, 2]):
            result[index] = np.median(near, axis=0)
    return result


def hold_still(allowed, aperture):
    """The left edge at each sample. It changes only when no single position works any longer."""
    result, start = np.empty(len(allowed)), 0
    low, high = 0., 1 - aperture
    for index in range(len(allowed) + 1):
        if index < len(allowed):
            first, last = max(low, allowed[index, 0]), min(high, allowed[index, 1])
            if first <= last:
                low, high = first, last
                continue
        wanted = allowed[start:index, 2]
        wanted = wanted[~np.isnan(wanted)]
        result[start:index] = np.clip(np.median(wanted), low, high) if len(wanted) else (1 - aperture) / 2
        if index < len(allowed):
            start, low, high = index, *allowed[index, :2]
    return result


def shown(boxes, sizes, lefts, aperture):
    """How much of what matters a crop keeps at each sample."""
    whole = (boxes[:, :, 0] >= lefts) & (boxes[:, :, 2] <= lefts + aperture)
    company = np.array([(whole & (sizes >= size / 2)[:, None]).sum(axis=0) for size in sizes])
    return (whole * importance(sizes)[:, None] * (1 + np.clip(company - 1, 0, 3) / 4)).max(axis=0)


def without_needless_moves(held, allowed, boxes, sizes, aperture, *, always=False):
    """Stay still when one position shows nearly as much as moving does, or `always`."""
    if np.ptp(held) == 0:
        return held
    moving, options = shown(boxes, sizes, held, aperture), []
    for left in np.linspace(0, 1 - aperture, 60):
        still = shown(boxes, sizes, left, aperture)
        if always or still.sum() >= .9 * moving.sum() and longest(still < .6 * moving) <= BRIEF:
            options.append((still.sum(), left))
    if not options:
        return held
    good = np.array([left for score, left in options if score >= .98 * max(options)[0]])
    return np.full(len(held), good[np.abs(good - np.nanmedian(allowed[:, 2])).argmin()])


def longest(flags):
    """The longest run of consecutive true samples."""
    run = best = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def smooth_keys(held, times, duration_us):
    """Turn held positions into (time, left edge) keys with eased moves between them."""
    if np.ptp(held) == 0:
        return [(0, float(held[0]))]
    grid = np.arange(0, duration_us, EASE_US // 8)
    changes = (np.array(times[:-1]) + np.array(times[1:])) / 2
    path = held[np.searchsorted(changes, grid, side="right")]
    for _ in range(2):  # Averaging twice speeds the crop up and slows it down gently.
        path = np.convolve(np.pad(path, 4, mode="edge"), np.ones(9) / 9, mode="valid")
    tolerance = .001
    while len(keys := thin(grid, path, tolerance)) > MAX_KEYS:
        tolerance *= 1.5
    return [(int(grid[index]), float(path[index])) for index in keys]


def thin(times, path, tolerance):
    """Keep only the points a straight line would miss."""
    keep, spans = {0, len(path) - 1}, [(0, len(path) - 1)]
    while spans:
        first, last = spans.pop()
        if last - first < 2:
            continue
        line = np.interp(times[first:last + 1], [times[first], times[last]], [path[first], path[last]])
        gap = np.abs(path[first:last + 1] - line)
        if gap.max() > tolerance:
            middle = first + int(gap.argmax())
            keep.add(middle)
            spans += [(first, middle), (middle, last)]
    return sorted(keep)


def steady_people(shot):
    return [person for person in link_faces(shot.samples) if reliable(person, len(shot.samples))]


def living(shot, people, *, still_people=True):
    return [person for person in people if not is_photo(person, shot.patches, shot.bodies if still_people else ())]


def places(shot, people):
    """Where people are at each sample of a shot, and the sizes of their faces."""
    count = len(shot.samples)
    if not people:
        return np.empty((0, count, 4)), np.empty(0)
    boxes = np.stack([fill_gaps(person, count) for person in people])
    return boxes, np.nanmedian((boxes[:, :, 2] - boxes[:, :, 0]) * (boxes[:, :, 3] - boxes[:, :, 1]), axis=1)


def plan_shot(shot, aperture, people):
    """Return the reason, the (time, left edge) keys of one shot's crop and where people are. Times start with the shot."""
    samples = shot.samples
    boxes, sizes = places(shot, people)
    if not len(boxes):
        return "no_steady_face", [(0, (1 - aperture) / 2)], boxes
    allowed = steady(allowed_positions(boxes, sizes, follow(boxes, sizes, aperture), aperture))
    held = without_needless_moves(hold_still(allowed, aperture), allowed, boxes, sizes, aperture, always=shot.joined)
    keys = smooth_keys(held, [time_us - shot.start_us for time_us, _ in samples], shot.end_us - shot.start_us)
    return ("steady_faces" if len(keys) == 1 else "moving_faces"), keys, boxes


def join_shortest(shots):
    """An export holds a limited number of shots. Beyond that, the shortest ones share one still crop."""
    shots = list(shots)
    while len(shots) > MAX_SHOTS:
        index = min(range(len(shots) - 1), key=lambda number: shots[number + 1].end_us - shots[number].start_us)
        first, second = shots[index:index + 2]
        shots[index:index + 2] = [Shot(first.start_us, second.end_us, first.samples + second.samples, True,
                                       first.patches + second.patches, first.bodies + second.bodies, first.texts + second.texts)]
    return shots


def crop_size(geometry, picture):
    """The largest crop, as (width, height) parts of the source, that fills the picture without a line of padding."""
    limit, _, height, width = full_height_width(geometry, picture)
    sar = geometry.source_sar.fraction()
    shape = Fraction(picture.width, picture.height) / (1 / sar if geometry.rotation_degrees in {90, 270} else sar)
    # The largest exact crop, or the one closest to the shape. Old formats with pixels that are not square have no exact one.
    options = [(abs(columns / (rows * shape) - 1), -rows, columns) for rows in range(height, height - height // 25 - 1, -1)
               if 0 < (columns := round(rows * shape)) <= width]
    if not options:
        return limit, 1.
    _, rows, columns = min(options)
    # A hair more, so that rounding down to whole pixels never loses one.
    return tuple(min(1., math.nextafter(part, 2)) for part in (columns / width, -rows / height))


def far_apart(boxes, sizes, aperture):
    """Split the main people of a shot into a left and a right side, or return None when one crop serves them.

    Each side is a list of faces, as the (left, top, right, bottom) that somebody covers during the shot.
    """
    count = boxes.shape[1] if len(boxes) else 0
    if count < FACE_RATE:
        return None
    here = ~np.isnan(boxes[:, :, 0])
    often = here.mean(axis=1) >= 1 / 3
    main = np.flatnonzero((sizes >= sizes.max() / 2) & often)
    if not 2 <= len(main) <= MOST_IN_HALVES or here[main].mean(axis=1).min() < STAYS:
        return None
    if np.sum((sizes >= NOTICED * sizes.max()) & often) > len(main):
        return None  # A wide view of a full table says more in one piece.
    seen = boxes[main][:, here[main].all(axis=0)]
    if seen.shape[1] < FACE_RATE:
        return None
    margin = np.clip(MARGIN * (seen[:, :, 2] - seen[:, :, 0]), .008, .03)
    if np.mean((seen[:, :, 2] + margin).max(axis=0) - (seen[:, :, 0] - margin).min(axis=0) <= aperture) >= .5:
        return None
    faces = []
    for rows in boxes[main]:
        # The finder can place a face a little outside the picture.
        face = covered(rows)
        if face[2] - face[0] > 2.5 * np.nanmedian(rows[:, 2] - rows[:, 0]):
            return None  # Somebody who walks about needs a crop that moves.
        faces.append(face)
    faces.sort(key=lambda face: face[0] + face[2])
    splits = [number for number in range(1, len(faces)) if max(number, len(faces) - number) <= MOST_IN_HALVES // 2]
    split = max(splits, key=lambda number: faces[number][0] - max(face[2] for face in faces[:number]))
    return faces[:split], faces[split:]


def part_of(start, length, whole):
    """Whole pixels as parts of the picture, a hair longer, so that rounding down never loses one of `length`."""
    start, length = start / whole, min(1., math.nextafter(length / whole, 2))
    while start + length > 1:
        start = math.nextafter(start, 0)
    return start, length


def halves(sides, geometry, picture):
    """Two still crops that fill the picture, the left side above the right one. None when a side does not fit in its half."""
    width, height, sar = display_pixels(geometry)
    smallest = float(Fraction(9 * height, 16) / sar)  # The width of a normal crop of the full height.
    panels = []
    for number, (side, half, eyes) in enumerate(zip(sides, HALVES, EYE_LINES)):
        target, _, _ = panel_geometry(picture, half)
        shape = Fraction(target.width, target.height) / sar
        left, top, right, bottom = (pick(face[edge] for face in side) for edge, pick in enumerate((min, min, max, max)))
        wide, tall = max(face[2] - face[0] for face in side), max(face[3] - face[1] for face in side)
        left, right, top, bottom = (left - wide / 4) * width, (right + wide / 4) * width, (top - tall / 6) * height, (bottom + tall / 6) * height
        # Nobody from the other side may show up in this half.
        low = 0 if number == 0 else max(face[2] for face in sides[0]) * width
        high = width if number == 1 else min(face[0] for face in sides[1]) * width
        left, right, top, bottom = max(low, left), min(high, right), max(0, top), min(height, bottom)
        least = max(right - left, float((bottom - top) * shape), .75 * smallest)
        room = min(high - low, float(height * shape))
        if least > min(room, float(MOST_FACES_IN_HALF * tall * height * shape)):
            return None
        # No closer than a normal crop would be, unless that shows somebody twice.
        rows = math.floor(min(room, max(least, smallest, float(FACES_IN_HALF * tall * height * shape))) / shape)
        # The largest exact crop, or the closest one.
        rows = min(range(rows, max(0, rows - 40), -1), key=lambda value: value * shape % 1 / value)
        columns = math.floor(rows * shape)
        x = min(max((left + right - columns) / 2, low), high - columns)
        y = min(max((top + bottom) / 2 - eyes * rows, bottom - rows, 0), max(0, top), height - rows)
        x, y = math.floor(x), math.floor(y)
        if any(face[0] * width < x or face[1] * height < y or face[2] * width > x + columns or face[3] * height > y + rows for face in side):
            return None
        panels.append(FramingPanel(destination=half, crop=ProtectedArea(
            **dict(zip(("x", "width"), part_of(x, columns, width))), **dict(zip(("y", "height"), part_of(y, rows, height))))))
    return panels


def panel_faces(item):
    """The faces that the two halves of an item were made for, as a left and a right side, or None."""
    if not fills_picture(item.panels):
        return None
    faces = [(box.x, box.y, box.x + box.width, box.y + box.height) for box in (region.box for region in item.protected_regions if region.role == "face")]
    middle = [panel.crop.x + panel.crop.width / 2 for panel in item.panels]
    sides = [], []
    for face in dict.fromkeys(faces):
        aside = [abs((face[0] + face[2]) / 2 - place) for place in middle]
        sides[aside.index(min(aside))].append(face)
    return sides if all(sides) else None


def one_crop(item, sides, width, height):
    """A single crop for a shot shown in halves: everybody when they fit, or else the side with the larger face."""
    side = [face for faces in sides for face in faces]
    if max(face[2] for face in side) - min(face[0] for face in side) + .016 > width:
        side = max(sides, key=lambda faces: max((face[2] - face[0]) * (face[3] - face[1]) for face in faces))
    left, right = min(face[0] for face in side), max(face[2] for face in side)
    return item.model_copy(update={"framing": "manual", "panels": [], "protected_regions": without_faces(item), "crop": [
        CropKeyframe(time_us=0, x=min(max(0., (left + right - width) / 2), 1 - width), y=(1 - height) / 2, width=width, height=height)]})


def without_faces(item):
    return [region for region in item.protected_regions if (region.role, region.origin) != ("face", "automatic")]


def without_marks(item):
    """An item without the faces that its captions go around. The faces of two halves stay."""
    return item if item.panels else item.model_copy(update={"protected_regions": [
        region for region in item.protected_regions if not is_mark(region)]})


def is_mark(region):
    return (region.role, region.origin, region.subject_id) == ("face", "automatic", None)


def upper_part(video, kept):
    """The video as if it ended above its own subtitles. Turned videos count as already upright."""
    if kept == 1:
        return video
    width, height, sar = _upright_pixels(video, geometry_for(video, SimpleNamespace(width=1080, height=1920, fit="cover")).rotation_degrees)
    return SimpleNamespace(width=width, height=round(height * kept), sample_aspect_ratio=sar, rotation=0, display_matrix=None)


def _down(value, kept):
    # A hair more, so that rounding down to whole pixels never loses one.
    return value if kept == 1 else min(1., value * kept * (1 + 1e-12))


def onto_whole(area, kept):
    """Move a part of the upper rows of a picture to the whole picture. Takes anything with a `y` and a `height`."""
    return {**area, "y": _down(area["y"], kept), "height": _down(area["height"], kept)}


def _rescaled(item, factor):
    """An item measured in the upper rows instead of the whole picture, or the other way round."""
    def scale(area):
        changed = onto_whole(area.model_dump(), factor) if factor <= 1 else {**area.model_dump(), "y": area.y * factor, "height": min(1., area.height * factor)}
        changed["y"] = min(changed["y"], 1 - changed["height"])
        return type(area).model_validate(changed)
    return item.model_copy(update={"crop": [scale(key) for key in item.crop],
        "panels": [panel.model_copy(update={"crop": scale(panel.crop)}) for panel in item.panels],
        "protected_regions": [region.model_copy(update={"box": scale(region.box)}) for region in item.protected_regions]})


def refit_crops(items, video, picture, *, both_sides=True, kept=1):
    """Give each shot's crop the shape of another picture, such as the one above gameplay. The centre stays where it was.

    With `both_sides=False`, shots shown in halves get one crop. `kept` is the upper part of the picture that is used.
    """
    items = [without_marks(item) for item in items]
    if kept != 1:
        inside = [_rescaled(item, 1 / kept) for item in items]
        return [_rescaled(item, kept) for item in refit_crops(inside, upper_part(video, kept), picture, both_sides=both_sides)]
    geometry = framing_geometry(video, picture, "fill")
    narrow = geometry.scaled_width <= picture.width
    width, height = crop_size(geometry, picture)
    result = []
    for item in items:
        sides = panel_faces(item)
        if narrow and (sides or item.framing == "manual" and item.crop):
            item = item.model_copy(update={"framing": "fill", "crop": [], **({"panels": [], "protected_regions": without_faces(item)} if sides else {})})
        elif sides:
            apart = max(face[2] for side in sides for face in side) - min(face[0] for side in sides for face in side) + .016 > width
            panels = halves(sides, geometry, picture) if both_sides and apart else None
            item = item.model_copy(update={"panels": panels}) if panels else one_crop(item, sides, width, height)
        elif item.framing == "manual" and item.crop:
            item = item.model_copy(update={"crop": [
                key.model_copy(update={"x": min(max(0., key.x + (key.width - width) / 2), 1 - width),
                                       "y": (1 - height) / 2, "width": width, "height": height}) for key in item.crop]})
        result.append(item)
    return result


def crowded_halves(items, captions, video, picture, canvas_height):
    """The positions of shots shown in halves where the captions find no place clear of the faces."""
    areas, crowded = [], []
    for number, item in enumerate(items):
        if captions is None or not panel_faces(item):
            continue
        found = project_sequence_regions(SimpleNamespace(items=[item]), picture, {item.asset_id: video}, captions)
        try:
            render_ass(captions, picture.width, canvas_height, layout_height=picture.height, exclusions=[*areas, *found])
            areas += found
        except MediaError as error:
            if error.code != "caption_safe_area_unavailable":
                raise
            crowded.append(number)
    return crowded


def large_faces(plans, picture, width, height):
    """Faces big enough for captions to avoid, once a second, in pixels of the exported picture."""
    from face_crop import LARGE_FACE
    found = []
    for shot, (_, keys, boxes) in plans:
        for index in range(0, len(shot.samples), FACE_RATE):
            time_us = shot.samples[index][0]
            left = float(np.interp(time_us - shot.start_us, *zip(*keys)))
            rows = []
            for x0, y0, x1, y1 in boxes[:, index]:
                row = ((x0 - left) / width * picture.width, (y0 - (1 - height) / 2) / height * picture.height,
                       (x1 - left) / width * picture.width, (y1 - (1 - height) / 2) / height * picture.height)
                if row[3] - row[1] >= LARGE_FACE * picture.width and 0 < (row[0] + row[2]) / 2 < picture.width:
                    rows.append(row)
            found.append((time_us, rows))
    return found


def covered(row):
    """What a face covers during a shot, apart from its few most extreme places."""
    return tuple(min(1., max(0., float(np.nanpercentile(row[:, edge], part)))) for edge, part in enumerate((3, 3, 97, 97)))


def visible_faces(shot, boxes, sizes, keys, width, height, picture):
    """The faces that captions should go around, largest first, as parts of the picture with the time they are there.

    Somebody who stays in place gets one mark for the whole shot, so that the captions stay in place too.
    """
    duration = shot.end_us - shot.start_us
    crop = [CropKeyframe(time_us=time_us, x=min(max(0., x), 1 - width), y=(1 - height) / 2, width=width, height=height) for time_us, x in keys]
    times = [time_us - shot.start_us for time_us, *_ in shot.samples]
    marks, in_view = [], np.zeros(len(times), int)
    for index in np.argsort(-sizes):
        row = boxes[index]
        here = np.flatnonzero(~np.isnan(row[:, 0]))
        whole = covered(row)
        if np.nanmedian(row[:, 3] - row[:, 1]) / height * picture.height < BESIDE_FACE * picture.width:
            continue
        lefts = np.interp(times, [time_us for time_us, _ in keys], [key.x for key in crop])
        middle = (row[:, 0] + row[:, 2]) / 2
        in_view += (middle > lefts) & (middle < lefts + width)
        steady = len(crop) == 1 and whole[2] - whole[0] <= 1.6 * np.nanmedian(row[:, 2] - row[:, 0])
        slices = [(0, duration)] if steady else [(start, min(duration, start + BESIDE_SLICE_US)) for start in range(0, duration, BESIDE_SLICE_US)]
        for start, end in slices:
            seen = [number for number in here if start <= times[number] < end]
            if not seen or end - start < AT_CUT_US:
                continue
            x0, y0, x1, y1 = whole if steady else (*row[seen][:, :2].min(axis=0), *row[seen][:, 2:].max(axis=0))
            views = [crop_at(crop, time) for time in (start, end - 1, *(key.time_us for key in crop if start < key.time_us < end))]
            left, right = max(view.x for view in views) + EDGE, min(view.x for view in views) + width - EDGE
            top, bottom = (1 - height) / 2 + EDGE, (1 + height) / 2 - EDGE
            shown_x, shown_y = min(x1, right) - max(x0, left), min(y1, bottom) - max(y0, top)
            if shown_x < (x1 - x0) / 2 or shown_y < (y1 - y0) / 2 or min(shown_x, shown_y) <= 0:
                continue
            marks.append({"start_us": int(start), "end_us": int(end), "x": round(float(max(x0, left)), 5), "y": round(float(max(y0, top)), 5),
                          "width": round(float(shown_x), 5), "height": round(float(shown_y), 5)})
    return marks if np.median(in_view) <= CROWD else []


def beside_faces(items, marks, captions, video, picture, canvas_height):
    """Move the captions of single shots off the faces they would cover, where there is room for them elsewhere.

    `marks` holds the visible faces of each item, on the clock of the item. The largest face goes first. Returns the items
    with the faces that their captions go around. The place is found again for every render, so edits keep it.
    """
    items = [without_marks(item) for item in items]
    default = caption_style_for(BIG_LOOK)
    if captions is None or captions.style not in (default, default.model_copy(update={"position": "top"})):
        return items  # Somebody chose another look or place.
    groups = drawable_groups(captions)
    top, bottom = safe_band(captions.style, picture.width, picture.height, canvas_height)

    def areas_of(item):
        return project_sequence_regions(SimpleNamespace(items=[item]), picture, {item.asset_id: video}, captions)

    def placed(cues, areas):
        """Where the cues go around some areas, or None when they would get small or leave the clear part of the screen."""
        found = []
        for cue in cues:
            near = [area.area for area in areas if area.timeline.start_us < cue.timeline.end_us and cue.timeline.start_us < area.timeline.end_us]
            try:
                free = layout_big(cue, captions, picture.width, picture.height, canvas_height=canvas_height)
                box = layout_big(cue, captions, picture.width, picture.height, canvas_height=canvas_height, timed_areas=near) if near else free
            except MediaError:
                return None
            if near and (box.font_size < READABLE * free.font_size or box.y < top or box.y + box.height > bottom):
                return None
            found.append(box)
        return found

    def cost(cues, boxes):
        """How much of the faces in all shots is behind text. Large faces count for more, and a covered forehead for little."""
        total = 0
        for cue, box in zip(cues, boxes):
            for area in every:
                if area.timeline.start_us < cue.timeline.end_us and cue.timeline.start_us < area.timeline.end_us:
                    x0, y0 = area.area.x * picture.width, area.area.y * picture.height
                    x1, y1 = x0 + area.area.width * picture.width, y0 + area.area.height * picture.height
                    parts = (overlap_part((x0, top, x1, y1), box) for top in (y0 + FOREHEAD * (y1 - y0), y0))
                    total += sum(weight * part for weight, part in zip((1, .25), parts) if part >= COVERED) * area.area.width * area.area.height
        return total

    faces, every = [], []
    for item, found in zip(items, marks):
        faces.append([])
        for mark in () if item.panels else found:
            region = FramingRegion(role="face", origin="automatic", timeline=Interval(start_us=mark["start_us"], end_us=mark["end_us"]),
                                   box=ProtectedArea(**{edge: mark[edge] for edge in ("x", "y", "width", "height")}))
            try:
                areas = areas_of(item.model_copy(update={"protected_regions": [region]}))
            except MediaError:
                continue  # Another crop was chosen since.
            every += areas
            faces[-1].append((region, areas))
    fixed = [area for item in items if item.panels and item.protected_regions for area in areas_of(item)]
    for number, (item, found) in enumerate(zip(items, faces)):
        cues = [cue for cue in groups if cue.timeline.start_us < item.timeline.end_us and item.timeline.start_us < cue.timeline.end_us]
        now = placed(cues, fixed) if found and cues else None
        before = cost(cues, now) if now else 0
        if not before:
            continue
        options = []
        for above in (0, FOREHEAD):  # Go around whole faces, or only from the eyes to the chin.
            chosen, areas = [], list(fixed)
            for region, more in found:
                if above:
                    box = region.box
                    region = region.model_copy(update={"box": box.model_copy(update={"y": box.y + above * box.height, "height": (1 - above) * box.height})})
                    more = areas_of(item.model_copy(update={"protected_regions": [region]}))
                if placed(cues, [*areas, *more]) is not None:
                    chosen.append(region)
                    areas += more
            options.append((cost(cues, placed(cues, areas)), above, chosen, areas))
        after, _, chosen, areas = min(options, key=lambda option: option[:2])
        if after <= MORE * before:
            items[number] = item.model_copy(update={"protected_regions": [*item.protected_regions, *chosen]})
            fixed = areas
    return items


def marked_items(items, shots, captions, video, picture, canvas_height, *, other=False):
    """`beside_faces` for the items of a clip, with the faces saved for its shots."""
    marks = []
    for item in items:
        shot = next((shot for shot in shots if shot["source"]["start_us"] <= item.source.start_us
                     and item.source.end_us <= shot["source"]["end_us"]), None) if item.framing_override is None else None
        found = ((shot.get("other") or {}) if other else shot).get("marks", ()) if shot else ()
        shift, length = item.source.start_us - (shot["source"]["start_us"] if shot else 0), item.source.end_us - item.source.start_us
        marks.append([{**mark, "start_us": max(0, mark["start_us"] - shift), "end_us": min(length, mark["end_us"] - shift)}
                      for mark in found if mark["start_us"] < shift + length and mark["end_us"] > shift])
    return beside_faces(items, marks, captions, video, picture, canvas_height)


def followed_people(shot, number, people, alive, aperture, crop):
    """Everybody in a shot with the crop that would follow only them, from left to right, for a choice by hand."""
    if shot.joined or not people:
        return []
    boxes, sizes = places(shot, people)
    found = []
    for index in np.argsort(-sizes)[:MOST_PEOPLE]:
        x0, y0, x1, y1 = covered(boxes[index])
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            continue
        found.append({"box": {"x": x0, "y": y0, "width": min(x1 - x0, 1 - x0), "height": min(y1 - y0, 1 - y0)}, "size": float(sizes[index]),
                      "photo": people[index] not in alive, "crop": crop(plan_shot(shot, aperture, [people[index]])[1])})
    found.sort(key=lambda person: person["box"]["x"] + person["box"]["width"] / 2)
    return [{"id": f"person-{number}-{place}", **person} for place, person in enumerate(found, 1)]


def keep_both(people, video, picture, *, kept=1):
    """How to show the main people of a shot together: in one crop, in two halves, or None when neither works."""
    if kept != 1:
        inside = [{**person, "box": {**person["box"], "y": person["box"]["y"] / kept, "height": person["box"]["height"] / kept}} for person in people]
        found = keep_both(inside, upper_part(video, kept), picture)
        if found is None:
            return None
        layout, faces = found
        return {**layout, "crop": [CropKeyframe(**onto_whole(key.model_dump(), kept)) for key in layout["crop"]],
                "panels": [panel.model_copy(update={"crop": ProtectedArea(**onto_whole(panel.crop.model_dump(), kept))}) for panel in layout["panels"]],
                }, [(x0, y0 * kept, x1, y1 * kept) for x0, y0, x1, y1 in faces]
    geometry = framing_geometry(video, picture, "fill")
    if geometry.scaled_width <= picture.width:
        return {"framing": "fill", "crop": [], "panels": []}, []
    width, height = crop_size(geometry, picture)
    people = sorted([person for person in people if not person["photo"]] or people, key=lambda person: -person["size"])
    main = [person for person in people if person["size"] >= people[0]["size"] / 2][:MOST_IN_HALVES] if people else []
    for chosen in (main, people[:2]):
        if len(chosen) < 2:
            continue
        faces = sorted(((box["x"], box["y"], box["x"] + box["width"], box["y"] + box["height"]) for box in (person["box"] for person in chosen)),
                       key=lambda face: face[0] + face[2])
        left, right = min(face[0] for face in faces), max(face[2] for face in faces)
        if right - left + .016 <= width:
            return {"framing": "manual", "panels": [], "crop": [CropKeyframe(
                time_us=0, x=min(max(0., (left + right - width) / 2), 1 - width), y=(1 - height) / 2, width=width, height=height)]}, []
        splits = [number for number in range(1, len(faces)) if max(number, len(faces) - number) <= MOST_IN_HALVES // 2]
        split = max(splits, key=lambda number: faces[number][0] - max(face[2] for face in faces[:number]))
        if panels := halves((faces[:split], faces[split:]), geometry, picture):
            return {"framing": "panels", "crop": [], "panels": panels}, faces
    return None


@lru_cache(maxsize=16)
def _added_layouts(path, sha256, start_us, end_us, width, height, rate, find_people, kept):
    """The layouts of a stretch of a stored video. The same stretch always gives the same ones."""
    picture = ExportSpec(width=width, height=height, duration_us=end_us - start_us, frame_rate=Rational(numerator=rate.numerator, denominator=rate.denominator))
    with _adding:
        planned = plan_clip_framing(path, start_us, picture, find_people=find_people, kept=kept)
    return planned[0] if planned else None


def plan_added(path, sha256, source, picture, item, *, neighbour, kept=1):
    """Split seconds that were added to a clip into shots.

    `item` covers the added part of `source`, and `neighbour` tells on which side the clip already has a crop: "before",
    "after" or None. Returns (part, continues) pairs. A part that `continues` belongs to the same shot as the neighbour.
    """
    start, end = item.source.start_us, item.source.end_us
    frame_us = 1_000_000 / picture.frame_rate.fraction()
    # Start on a picture of the clip, so that a cut falls on the same one here and in the export.
    first = source.start_us + int((start - source.start_us) // frame_us * frame_us) - (int(LEAD_US // frame_us * frame_us) if neighbour == "before" else 0)
    first, last = max(0, first), end + (LEAD_US if neighbour == "after" else 0)
    try:
        layouts = _added_layouts(str(path), sha256, first, last, picture.width, picture.height, picture.frame_rate.fraction(), end - start <= PLANNED_US, kept)
    except MediaError as error:
        log_event("added_seconds_not_planned", code=error.code, outcome="failed")
        layouts = None
    if layouts is None:
        return [(item.model_copy(update={"framing": "fill"}), neighbour is not None)]
    layouts = [layout for layout in layouts
               if min(layout["source"]["end_us"], end) - max(layout["source"]["start_us"], start) >= AT_CUT_US] or layouts[-1 if neighbour == "after" else 0:][:1]
    parts = []
    for number, layout in enumerate(layouts):
        span = Interval(start_us=layout["source"]["start_us"] if number else start,
                        end_us=layouts[number + 1]["source"]["start_us"] if number + 1 < len(layouts) else end)
        continues = (neighbour == "before" and number == 0 and layout["source"]["start_us"] < start - AT_CUT_US
                     or neighbour == "after" and number == len(layouts) - 1 and layout["source"]["end_us"] > end + AT_CUT_US)
        parts.append((rebase_shot(layout_item(layout, item.asset_id, 0), span, source.start_us), continues))
    return parts


def plan_clip_framing(source_path, start_us, picture, *, metadata=None, both_sides=True, dark_cuts=True, find_people=True,
                      still_people=True, trim_subtitles=False, kept=None, other=None, narrow=False):
    """Plan the crop of every shot in a clip. `picture` is the export's picture, without any gameplay panel.

    Returns the layouts for the per-shot renderer and the large faces for placing captions, or None when the
    source is too narrow to need a crop or the clip could not be examined. A layout with two halves also holds
    the single crop to use `instead`. `both_sides=False` plans a job from session 9: always one crop, and photos
    count as people. `dark_cuts=False` plans a job from before session 5 of the improvements: cuts in dark scenes can be missed.
    `still_people=False` plans one from before session 6: somebody who sits still can count as a photo.
    `find_people=False` only looks for the cuts, which is much quicker, and crops the middle.

    `trim_subtitles` leaves out the rows at the bottom that hold the video's own subtitles, and `kept` names the part of the
    height to use, when that is known. `other` is a second picture, with or without gameplay, that each layout gets a crop for
    too. With `narrow`, a source too narrow to crop is examined as well, so that captions can avoid its faces.
    """
    media = metadata or probe_media(source_path, required=("video",))

    def too_narrow(target):
        return framing_geometry(media.video, target, "fill").scaled_width <= target.width
    if too_narrow(picture) and not narrow:
        return None
    try:
        shots = join_shortest(watch(source_path, media, start_us, picture, dark_cuts=dark_cuts, find_people=find_people,
                                    **({"every": NARROW_EVERY} if too_narrow(picture) else {})))
    except MediaError as error:
        if error.code not in {"process_failed", "clip_pictures_missing"}:
            raise
        log_event("clip_framing_failed", code=error.code, outcome="failed")
        return None
    if kept is None:
        rows = subtitle_rows([texts for shot in shots for texts in shot.texts]) if trim_subtitles and not too_narrow(picture) else None
        kept = whole_rows(media.video, rows[0]) if rows else 1
    video, seen = upper_part(media.video, kept), []
    for shot in shots:
        count = len(shot.samples)
        everybody = [person for person in link_faces(shot.samples) if len(person.boxes) > 1 or reliable(person, count)]
        people = [person for person in everybody if reliable(person, count)]
        alive = living(shot, people, still_people=still_people) if both_sides else []
        if kept != 1:
            upper = {id(person): in_upper_part(person, kept) for person in everybody}
            everybody, people, alive = ([upper[id(person)] for person in group if upper[id(person)]] for group in (everybody, people, alive))
        seen.append((shot, everybody, people, alive))
    layouts, plans, size = plan_layouts(seen, start_us, video, picture, kept, both_sides=both_sides)
    for layout, second in zip(layouts, plan_layouts(seen, start_us, video, other, kept, both_sides=both_sides, choices=False)[0] if other else ()):
        layout["other"] = {key: second[key] for key in ("framing", "crop", "panels", "faces", "marks") if second.get(key)}
    reasons = [layout["reason"] for layout in layouts]
    log_event("clip_framing_planned", shot_count=len(shots), moving_count=reasons.count("moving_faces"),
              no_face_count=reasons.count("no_steady_face"), both_sides_count=reasons.count("both_sides"))
    return layouts, large_faces(plans, picture, *size)


def whole_rows(video, part):
    """An even number of pixel rows, as a part of the height."""
    height = _upright_pixels(video, geometry_for(video, SimpleNamespace(width=1080, height=1920, fit="cover")).rotation_degrees)[1]
    return 2 * math.floor(height * part / 2) / height


def in_upper_part(person, kept):
    """A person measured in the upper rows of the picture, or None for somebody below them."""
    boxes = {index: (x0, y0 / kept, x1, min(1., y1 / kept)) for index, (x0, y0, x1, y1) in person.boxes.items() if (y0 + y1) / 2 < kept}
    return Person(boxes, person.confidences, person.which) if len(boxes) == len(person.boxes) else None


def plan_layouts(seen, start_us, video, picture, kept, *, both_sides=True, choices=True):
    """Crop every shot for one picture. Returns the layouts, the plans of the shots with one crop, and the size of that crop.

    `seen` holds (shot, everybody, people who stay, living people). `video` holds only the `kept` upper part, and the layouts are for the whole one.
    """
    geometry = framing_geometry(video, picture, "fill")
    narrow = geometry.scaled_width <= picture.width
    width, height = (1., picture.height / geometry.scaled_height) if narrow else crop_size(geometry, picture)
    layouts, plans = [], []

    def crop(keys):
        return [onto_whole(CropKeyframe(time_us=time_us, x=min(max(0., x), 1 - width), y=(1 - height) / 2, width=width, height=height).model_dump(), kept)
                for time_us, x in keys]
    for number, (shot, everybody, people, alive) in enumerate(seen):
        source = {"start_us": start_us + shot.start_us, "end_us": start_us + shot.end_us}
        if narrow:
            boxes, sizes = places(shot, alive or people)
            plan = "narrow_source", [(0, 0.)], boxes
            layout = {"source": source, "framing": "fill", "reason": plan[0], "crop": []}
            sides = None
        else:
            plan = reason, keys, _ = plan_shot(shot, width, alive or people)  # A photo counts when nobody else is there.
            layout = {"source": source, "framing": "manual", "reason": reason, "crop": crop(keys)}
            sides = far_apart(*places(shot, alive), width) if alive and not shot.joined else None
        if panels := halves(sides, geometry, picture) if sides else None:
            faces = [onto_whole(ProtectedArea(x=x0, y=y0, width=x1 - x0, height=y1 - y0).model_dump(), kept) for side in sides for x0, y0, x1, y1 in side]
            layout = {"source": source, "framing": "panels", "reason": "both_sides", "crop": [],
                      "panels": [{**dumped, "crop": onto_whole(dumped["crop"], kept)} for dumped in (panel.model_dump() for panel in panels)],
                      "faces": faces, "instead": layout}
        else:
            plans.append((shot, plan))
        single = layout.get("instead", layout)
        if everybody and (marks := visible_faces(shot, *places(shot, everybody), plan[1], width, height, picture)):
            single["marks"] = [{**mark, "y": mark["y"] * kept, "height": mark["height"] * kept} for mark in marks]
        if choices and not narrow and (found := followed_people(shot, number, people, alive, width, crop)):
            layout["people"] = [{**person, "box": onto_whole(person["box"], kept)} for person in found]
        if kept != 1:
            layout["kept"] = kept
        layouts.append(layout)
    return layouts, plans, (width, height)
