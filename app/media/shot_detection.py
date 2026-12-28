"""Detect shot boundaries on sequential, whole-picture proxy frames."""
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic

import cv2
import numpy as np

from app.domain.shots import CutBoundary, UncertainTransition
from app.domain.timeline import Interval
from app.media.errors import MediaError
from app.storage.resource_service import current_execution

FEATURE_SIZE = (64, 64)
HARD_CHANGE = 32.0
GRADUAL_STEP = 2.0
SCAN_TIMEOUT = 120


@contextmanager
def proxy_decoder(path):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_N_THREADS, 2])
    try:
        if not capture.isOpened():
            raise MediaError("shot_proxy_open_failed", "The shot analyzer could not open the validated proxy.", stage="framing")
        yield capture
    finally:
        capture.release()


def picture_area(frame, geometry):
    x, y = geometry.offset_x, geometry.offset_y
    return frame[y:y + geometry.scaled_height, x:x + geometry.scaled_width]


@dataclass
class Picture:
    proxy_frame: int
    source_frame: int
    time_us: int
    colors: np.ndarray
    gray: np.ndarray


def distance(left, right):
    return float(cv2.absdiff(left, right).mean())


def motion_distance(left, right, window):
    raw = distance(left.colors, right.colors)
    if raw < GRADUAL_STEP:
        return raw
    (dx, dy), response = cv2.phaseCorrelate(left.gray.copy(), right.gray.copy(), window)
    if response < .33 or not np.isfinite([dx, dy]).all():
        return raw
    x, y = round(dx), round(dy)
    h, w = left.gray.shape
    x0, x1 = max(0, x), min(w, w + x)
    y0, y1 = max(0, y), min(h, h + y)
    if x == y == 0 or (x1 - x0) * (y1 - y0) < .55 * w * h:
        return raw
    aligned = distance(left.colors[y0 - y:y1 - y, x0 - x:x1 - x], right.colors[y0:y1, x0:x1])
    if aligned < .45 * raw and aligned < HARD_CHANGE:
        # A clear translated match leaves small resampling and encoding residue.
        return min(aligned, GRADUAL_STEP / 2)
    return min(raw, aligned)


def is_flash(left, middle, right):
    if distance(left.colors, right.colors) > 14:
        return False
    # A flash is a brief global exposure change with a matching return image.
    delta = middle.gray - left.gray
    return max(np.mean(delta > 24), np.mean(delta < -24)) >= .85


def decoded_pictures(path, proxy, frame_map):
    execution = current_execution()
    started = monotonic()
    next_check = started
    previous_source = None
    with proxy_decoder(path) as capture:
        for index, source_frame in enumerate(frame_map.proxy_source_frames):
            now = monotonic()
            if execution is not None and now >= next_check:
                execution.check()
                next_check = now + .1
            if now - started >= SCAN_TIMEOUT:
                raise MediaError("shot_scan_timeout", "The shot analysis exceeded its time limit.", stage="framing")
            exists, frame = capture.read()
            if not exists or frame.shape[:2] != (proxy.spec.height, proxy.spec.width):
                raise MediaError("shot_proxy_decode_failed", "The decoded proxy does not match its frame map.", stage="framing")
            if source_frame == previous_source:
                continue
            previous_source = source_frame
            area = picture_area(frame, proxy.geometry)
            colors = cv2.resize(area, FEATURE_SIZE, interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(colors, cv2.COLOR_BGR2GRAY).astype(np.float32)
            yield Picture(index, source_frame, frame_map.source_frame_time_us(source_frame), colors, gray)
        if capture.grab():
            raise MediaError("shot_proxy_decode_failed", "The proxy has more frames than its frame map.", stage="framing")


def skipped_intervals(frame_map):
    previous = -1
    for source in frame_map.proxy_source_frames:
        if source == previous:
            continue
        if source > previous + 1:
            yield max(0, frame_map.source_frame_time_us(previous + 1)), frame_map.source_frame_time_us(source)
        previous = source
    if previous < len(frame_map.source_pts) - 1:
        yield max(0, frame_map.source_frame_time_us(previous + 1)), frame_map.source_duration_us


def detect_shots(path, proxy, frame_map):
    uncertain = [UncertainTransition(source=Interval(start_us=start, end_us=end), reason="unmapped_frames")
                 for start, end in skipped_intervals(frame_map) if start < end]
    cuts, gradual = scan_pictures(decoded_pictures(path, proxy, frame_map))
    return cuts, sorted([*uncertain, *gradual], key=lambda change: change.source.start_us)


def scan_pictures(pictures):
    """Find hard cuts and gradual changes in consecutive small pictures from a generator."""
    cuts, uncertain = [], []
    window = cv2.createHanningWindow(FEATURE_SIZE, cv2.CV_32F)
    try:
        left, middle = None, next(pictures)
        previous_score, gradual_start, gradual_steps, skipped_flash = 0., None, 0, False
        for right in pictures:
            score = motion_distance(middle, right, window)
            flash = (left is not None and previous_score >= HARD_CHANGE and score >= HARD_CHANGE and
                     right.source_frame == left.source_frame + 2 and is_flash(left, middle, right))
            if left is not None and not flash and not skipped_flash:
                if previous_score >= HARD_CHANGE:
                    append_cut(cuts, left, middle)
                if not (GRADUAL_STEP <= previous_score < HARD_CHANGE and middle.source_frame == left.source_frame + 1):
                    record_gradual(uncertain, gradual_start, left, gradual_steps)
                    gradual_start, gradual_steps = None, 0
                else:
                    gradual_start = gradual_start or left
                    gradual_steps += 1
            else:
                record_gradual(uncertain, gradual_start, left, gradual_steps)
                gradual_start, gradual_steps = None, 0
            left, middle, previous_score, skipped_flash = middle, right, score, flash
        if left is not None and not skipped_flash:
            if previous_score >= HARD_CHANGE:
                append_cut(cuts, left, middle)
            if GRADUAL_STEP <= previous_score < HARD_CHANGE and middle.source_frame == left.source_frame + 1:
                gradual_start, gradual_steps, left = gradual_start or left, gradual_steps + 1, middle
            record_gradual(uncertain, gradual_start, left, gradual_steps)
    finally:
        pictures.close()
    return cuts, uncertain


def append_cut(cuts, left, right):
    if right.source_frame == left.source_frame + 1 and right.time_us > max(0, left.time_us):
        cuts.append(CutBoundary(source_us=right.time_us, proxy_frame=right.proxy_frame, source_frame=right.source_frame))


def record_gradual(uncertain, start, end, count):
    if (count >= 3 and end.time_us > max(0, start.time_us) and distance(start.colors, end.colors) >= HARD_CHANGE):
        uncertain.append(UncertainTransition(source=Interval(start_us=max(0, start.time_us), end_us=end.time_us), reason="gradual_change"))
