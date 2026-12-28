"""Plan one portrait crop for each camera shot of a clip.

One decode of the clip gives small pictures of every frame, for finding cuts, and five pictures a second
for finding faces.
"""
from bisect import bisect_right
from dataclasses import dataclass, field
from fractions import Fraction
import math
from pathlib import Path

import cv2
import numpy as np

from app.core.observability import log_event
from app.domain.export import seconds_text
from app.domain.timeline import CropKeyframe
from app.media.assets import AssetStore
from app.media.clear_faces import find_faces
from app.media.errors import MediaError
from app.media.export import _video_clock, media_origin, source_spec
from app.media.framing import framing_filters, framing_geometry
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.media.shot_detection import FEATURE_SIZE, Picture, distance, scan_pictures
from app.media.shot_framing import MAX_KEYS, full_height_width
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


def fail(code, message):
    return MediaError(code, message, stage="framing")


@dataclass
class Shot:
    start_us: int
    end_us: int
    samples: list = field(default_factory=list)  # (time_us, [(left, top, right, bottom, confidence), ...])
    joined: bool = False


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


def cut_times(path, times, spec):
    """Clip times at which a new shot starts, each on the first exported frame that shows it."""
    data = np.fromfile(path, np.uint8).reshape(-1, FEATURE_SIZE[1], FEATURE_SIZE[0], 3)
    if len(data) != len(times):
        raise fail("clip_pictures_missing", "The clip's pictures do not match their times.")
    cuts, gradual = scan_pictures(small_pictures(data, times))
    frames = {cut.source_frame for cut in cuts} | {dissolve(data, times, change.source) for change in gradual}
    result = []
    for time in sorted(times[frame] for frame in frames if frame is not None):
        frame = math.ceil(time * spec.frame_rate.fraction() / 1_000_000)
        time_us = int(time) if spec.frame_boundary(int(time)) == frame else int(time) + 1
        if (spec.frame_boundary(result[-1]) if result else 0) < frame < spec.frame_count:
            result.append(time_us)
    return result


def face_samples(path, duration_us):
    """Yield (time_us, faces) for five pictures a second."""
    capture = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    try:
        index = 0
        while (time_us := index * 1_000_000 // FACE_RATE) < duration_us:
            check_execution()
            exists, image = capture.read()
            if not exists:
                break
            yield time_us, look(image)
            index += 1
    finally:
        capture.release()


def watch(source_path, media, start_us, spec):
    """Split the clip into shots and find the faces in each."""
    with AssetStore().attempt() as attempt:
        small, stamps, faces = decode(source_path, media, start_us, spec.duration_us, attempt)
        starts = [0, *cut_times(small, read_times(stamps), spec)]
        shots = [Shot(start, end) for start, end in zip(starts, [*starts[1:], spec.duration_us])]
        with capacity("render"):
            for time_us, found in face_samples(faces, spec.duration_us):
                shots[bisect_right(starts, time_us) - 1].samples.append((time_us, found))
    return shots


@dataclass
class Person:
    """One face followed through a shot. `boxes` maps a sample's index to its (left, top, right, bottom)."""
    boxes: dict = field(default_factory=dict)
    confidences: list = field(default_factory=list)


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
                people[number].confidences.append(faces[which][4])
        for which, face in enumerate(faces):
            if which not in taken:
                people.append(Person({index: face[:4]}, [face[4]]))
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


def plan_shot(shot, aperture):
    """Return the reason, the (time, left edge) keys of one shot's crop and where people are. Times start with the shot."""
    samples = shot.samples
    people = [person for person in link_faces(samples) if reliable(person, len(samples))]
    if not people:
        return "no_steady_face", [(0, (1 - aperture) / 2)], np.empty((0, len(samples), 4))
    boxes = np.stack([fill_gaps(person, len(samples)) for person in people])
    sizes = np.nanmedian((boxes[:, :, 2] - boxes[:, :, 0]) * (boxes[:, :, 3] - boxes[:, :, 1]), axis=1)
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
        shots[index:index + 2] = [Shot(first.start_us, second.end_us, first.samples + second.samples, joined=True)]
    return shots


def crop_size(geometry, picture):
    """The largest crop, as (width, height) parts of the source, that fills the picture without a line of padding."""
    limit, _, height, width = full_height_width(geometry, picture)
    sar = geometry.source_sar.fraction()
    shape = Fraction(picture.width, picture.height) / (1 / sar if geometry.rotation_degrees in {90, 270} else sar)
    for rows in range(height, height - height // 25 - 1, -1):
        columns = rows * shape
        if columns.denominator == 1 and columns <= width:
            # A hair more, so that rounding down to whole pixels never loses one.
            return tuple(min(1., math.nextafter(part, 2)) for part in (columns.numerator / width, rows / height))
    return limit, 1.


def refit_crops(items, video, picture):
    """Give each shot's crop the shape of another picture, such as the one above gameplay. The centre stays where it was."""
    geometry = framing_geometry(video, picture, "fill")
    narrow = geometry.scaled_width <= picture.width
    width, height = crop_size(geometry, picture)
    result = []
    for item in items:
        if item.framing == "manual" and item.crop:
            keys = [] if narrow else [key.model_copy(update={"x": min(max(0., key.x + (key.width - width) / 2), 1 - width),
                                                             "y": (1 - height) / 2, "width": width, "height": height}) for key in item.crop]
            item = item.model_copy(update={"framing": "fill" if narrow else "manual", "crop": keys})
        result.append(item)
    return result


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


def plan_clip_framing(source_path, start_us, picture, *, metadata=None):
    """Plan the crop of every shot in a clip. `picture` is the export's picture, without any gameplay panel.

    Returns the layouts for the per-shot renderer and the large faces for placing captions, or None when the
    source is too narrow to need a crop or the clip could not be examined.
    """
    media = metadata or probe_media(source_path, required=("video",))
    try:
        geometry = framing_geometry(media.video, picture, "fill")
        if geometry.scaled_width <= picture.width:
            return None
        width, height = crop_size(geometry, picture)
        shots = join_shortest(watch(source_path, media, start_us, picture))
    except MediaError as error:
        if error.code not in {"process_failed", "clip_pictures_missing"}:
            raise
        log_event("clip_framing_failed", code=error.code, outcome="failed")
        return None
    plans = [(shot, plan_shot(shot, width)) for shot in shots]
    log_event("clip_framing_planned", shot_count=len(plans), moving_count=sum(len(keys) > 1 for _, (_, keys, _) in plans),
              no_face_count=sum(reason == "no_steady_face" for _, (reason, _, _) in plans))
    layouts = [{"source": {"start_us": start_us + shot.start_us, "end_us": start_us + shot.end_us}, "framing": "manual", "reason": reason,
                "crop": [CropKeyframe(time_us=time_us, x=min(max(0., x), 1 - width), y=(1 - height) / 2, width=width, height=height).model_dump()
                         for time_us, x in keys]} for shot, (reason, keys, _) in plans]
    return layouts, large_faces(plans, picture, width, height)
