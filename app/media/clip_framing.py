"""Plan one portrait crop for each camera shot of a clip.

One decode of the clip gives small pictures of every frame, for finding cuts, and five pictures a second
for finding faces. When people stand too far apart for one crop, both sides are shown, one above the other.
Nothing here knows who is talking. Mouth movement was right in 22 of 33 marked turns and DeepSeek in 25, so neither is used.
"""
from bisect import bisect_right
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
from app.domain.timeline import CropKeyframe, FramingPanel, Interval, ProtectedArea
from app.media.ass_captions import render_ass
from app.media.assets import AssetStore
from app.media.clear_faces import find_faces
from app.media.errors import MediaError
from app.media.clip_edit import rebase_shot
from app.media.export import _video_clock, layout_item, media_origin, source_spec
from app.media.framing import fills_picture, framing_filters, framing_geometry, panel_geometry
from app.media.framing_regions import project_sequence_regions
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.media.shot_detection import FEATURE_SIZE, HARD_CHANGE, Picture, distance, motion_distance, scan_pictures
from app.media.shot_framing import MAX_KEYS, display_pixels, full_height_width
from app.storage.resource_service import capacity, check_execution

FACE_RATE = 5  # Pictures a second.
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


def is_photo(person, patches):
    """A face on a slide stays the same picture. A living person moves, however little."""
    pairs = [(patches[index][which], patches[index + FACE_RATE][person.which[index + FACE_RATE]])
             for index, which in person.which.items() if index + FACE_RATE in person.which]
    matches = [match for old, new in pairs if (match := same_picture(old, new)) is not None]
    tall = np.median([box[3] - box[1] for box in person.boxes.values()])
    return len(matches) >= FACE_RATE and float(np.percentile(matches, 25)) >= (CLOSE_PHOTO if tall >= CLOSE_FACE else PHOTO)


def face_samples(path, duration_us):
    """Yield (time_us, faces, small pictures of the faces) five times a second."""
    capture = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    try:
        index = 0
        while (time_us := index * 1_000_000 // FACE_RATE) < duration_us:
            check_execution()
            exists, image = capture.read()
            if not exists:
                break
            faces, gray = look(image), cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            yield time_us, faces, [face_patch(gray, face) for face in faces]
            index += 1
    finally:
        capture.release()


def watch(source_path, media, start_us, spec, *, dark_cuts=True, find_people=True):
    """Split the clip into shots and find the faces in each."""
    with AssetStore().attempt() as attempt:
        small, stamps, faces = decode(source_path, media, start_us, spec.duration_us, attempt)
        starts = [0, *cut_times(small, read_times(stamps), spec, dark_cuts=dark_cuts)]
        shots = [Shot(start, end) for start, end in zip(starts, [*starts[1:], spec.duration_us])]
        if not find_people:
            return shots
        with capacity("render"):
            for time_us, found, patches in face_samples(faces, spec.duration_us):
                shot = shots[bisect_right(starts, time_us) - 1]
                shot.samples.append((time_us, found))
                shot.patches.append(patches)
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


def living(shot, people):
    return [person for person in people if not is_photo(person, shot.patches)]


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
        shots[index:index + 2] = [Shot(first.start_us, second.end_us, first.samples + second.samples, True, first.patches + second.patches)]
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


def refit_crops(items, video, picture, *, both_sides=True):
    """Give each shot's crop the shape of another picture, such as the one above gameplay. The centre stays where it was.

    With `both_sides=False`, shots shown in halves get one crop.
    """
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


def keep_both(people, video, picture):
    """How to show the main people of a shot together: in one crop, in two halves, or None when neither works."""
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
def _added_layouts(path, sha256, start_us, end_us, width, height, rate, find_people):
    """The layouts of a stretch of a stored video. The same stretch always gives the same ones."""
    picture = ExportSpec(width=width, height=height, duration_us=end_us - start_us, frame_rate=Rational(numerator=rate.numerator, denominator=rate.denominator))
    with _adding:
        planned = plan_clip_framing(path, start_us, picture, find_people=find_people)
    return planned[0] if planned else None


def plan_added(path, sha256, source, picture, item, *, neighbour):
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
        layouts = _added_layouts(str(path), sha256, first, last, picture.width, picture.height, picture.frame_rate.fraction(), end - start <= PLANNED_US)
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


def plan_clip_framing(source_path, start_us, picture, *, metadata=None, both_sides=True, dark_cuts=True, find_people=True):
    """Plan the crop of every shot in a clip. `picture` is the export's picture, without any gameplay panel.

    Returns the layouts for the per-shot renderer and the large faces for placing captions, or None when the
    source is too narrow to need a crop or the clip could not be examined. A layout with two halves also holds
    the single crop to use `instead`. `both_sides=False` plans a job from session 9: always one crop, and photos
    count as people. `dark_cuts=False` plans a job from before session 5 of the improvements: cuts in dark scenes can be missed.
    `find_people=False` only looks for the cuts, which is much quicker, and crops the middle.
    """
    media = metadata or probe_media(source_path, required=("video",))
    try:
        geometry = framing_geometry(media.video, picture, "fill")
        if geometry.scaled_width <= picture.width:
            return None
        width, height = crop_size(geometry, picture)
        shots = join_shortest(watch(source_path, media, start_us, picture, dark_cuts=dark_cuts, find_people=find_people))
    except MediaError as error:
        if error.code not in {"process_failed", "clip_pictures_missing"}:
            raise
        log_event("clip_framing_failed", code=error.code, outcome="failed")
        return None
    layouts, plans, reasons = [], [], []

    def crop(keys):
        return [CropKeyframe(time_us=time_us, x=min(max(0., x), 1 - width), y=(1 - height) / 2, width=width, height=height).model_dump()
                for time_us, x in keys]
    for number, shot in enumerate(shots):
        people = steady_people(shot)
        alive = living(shot, people) if both_sides else []
        plan = reason, keys, _ = plan_shot(shot, width, alive or people)  # A photo counts when nobody else is there.
        layout = {"source": {"start_us": start_us + shot.start_us, "end_us": start_us + shot.end_us},
                  "framing": "manual", "reason": reason, "crop": crop(keys)}
        sides = far_apart(*places(shot, alive), width) if alive and not shot.joined else None
        if panels := halves(sides, geometry, picture) if sides else None:
            faces = [ProtectedArea(x=x0, y=y0, width=x1 - x0, height=y1 - y0).model_dump() for side in sides for x0, y0, x1, y1 in side]
            layout = {"source": layout["source"], "framing": "panels", "reason": "both_sides", "crop": [],
                      "panels": [panel.model_dump() for panel in panels], "faces": faces, "instead": layout}
        else:
            plans.append((shot, plan))
        if found := followed_people(shot, number, people, alive, width, crop):
            layout["people"] = found
        layouts.append(layout)
        reasons.append(layout["reason"])
    log_event("clip_framing_planned", shot_count=len(shots), moving_count=reasons.count("moving_faces"),
              no_face_count=reasons.count("no_steady_face"), both_sides_count=reasons.count("both_sides"))
    return layouts, large_faces(plans, picture, width, height)
