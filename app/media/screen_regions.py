"""Find a persistent, localized change in an upright screen panel near a citation."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import cv2
import numpy as np

from app.domain.timeline import Interval

CITATION_NEIGHBOR_US = 125_000
CONFIRM_US = 100_000
MAX_SAMPLE_GAP_US = 375_000
PIXEL_CHANGE = 24


@dataclass
class ScreenSample:
    source: Interval
    gray: np.ndarray
    subjects: list[dict]


def citation_windows(citations, source):
    windows = []
    for citation in citations:
        start = max(source.start_us, citation["source"]["start_us"])
        end = min(source.end_us, citation["source"]["end_us"])
        if start < end:
            windows.append((citation["ref"], max(source.start_us, start - CITATION_NEIGHBOR_US),
                            min(source.end_us, end + CITATION_NEIGHBOR_US)))
    return windows


def brightness_range(samples):
    low = high = samples[0].gray
    for sample in samples[1:]:
        low = cv2.min(low, sample.gray)
        high = cv2.max(high, sample.gray)
    return low, high


def persistent_change(before, after):
    old_low, old_high = brightness_range(before)
    new_low, new_high = brightness_range(after)
    brighter = cv2.subtract(new_low, old_high) >= PIXEL_CHANGE
    darker = cv2.subtract(old_low, new_high) >= PIXEL_CHANGE
    changed = (brighter | darker).astype(np.uint8)
    height, width = changed.shape
    for sample in before + after:
        for subject in sample.subjects:
            box = subject["box"]
            x0 = max(0, int((box["x"] - .025) * width))
            y0 = max(0, int((box["y"] - .025) * height))
            x1 = min(width, int((box["x"] + box["width"] + .025) * width) + 1)
            y1 = min(height, int((box["y"] + box["height"] + .025) * height) + 1)
            changed[y0:y1, x0:x1] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)
    kept = stats[:, cv2.CC_STAT_AREA] >= 5
    kept[0] = False
    changed = kept[labels].astype(np.uint8)
    if cv2.countNonZero(changed) >= max(16, height * width * .00035):
        return cv2.boundingRect(changed)
    return None


def enclosing_panel(samples, change):
    edges = cv2.Canny(samples[0].gray, 50, 120)
    for sample in samples[1:]:
        edges &= cv2.Canny(sample.gray, 50, 120)
    height, width = edges.shape
    dx, dy, dw, dh = change
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    panels = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < .18 * width or h < .24 * height or w * h > .90 * width * height:
            continue
        if not (x < dx and y < dy and dx + dw < x + w and dy + dh < y + h
                and dw <= .50 * w and dh <= .45 * h):
            continue
        corners = cv2.approxPolyDP(contour, .018 * cv2.arcLength(contour, True), True)
        if len(corners) == 4 and cv2.isContourConvex(corners) and cv2.contourArea(corners) >= .91 * w * h:
            panels.append((x, y, w, h))
    return max(panels, key=lambda box: box[2] * box[3], default=None)


def result_region(before, after, later, change, panel, refs):
    height, width = after.gray.shape

    def normalized(x, y, w, h):
        return {"x": x / width, "y": y / height, "width": w / width, "height": h / height}

    x, y, w, h = panel
    dx, dy, dw, dh = change
    margin_x, margin_y = max(2, round(w * .08)), max(2, round(h * .08))
    left, top = max(x, dx - margin_x), max(y, dy - margin_y)
    right, bottom = min(x + w, dx + dw + margin_x), min(y + h, dy + dh + margin_y)
    return {
        "source": {"start_us": after.source.start_us, "end_us": later.source.end_us},
        "transition": {"earliest_us": before.source.end_us, "latest_us": after.source.start_us},
        "box": normalized(left, top, right - left, bottom - top),
        "panel": normalized(*panel),
        "role": "screen_result", "origin": "persistent_panel_change", "confidence": "supported",
        "citation_refs": refs,
    }


def inspect_screen(samples, windows, uncertainties, execution):
    """Require two observations of each state, separated in source time."""
    times = [sample.source.start_us for sample in samples]
    result = None
    for index in range(1, len(samples)):
        before, after = samples[index - 1], samples[index]
        refs = sorted({ref for ref, start, end in windows
                       if before.source.end_us < end and start <= after.source.start_us})
        if not refs or after.source.start_us - before.source.start_us > MAX_SAMPLE_GAP_US:
            continue
        first = bisect_right(times, before.source.start_us - CONFIRM_US) - 1
        last = bisect_left(times, after.source.start_us + CONFIRM_US)
        if first < 0 or last == len(samples):
            continue
        earlier, later = samples[first], samples[last]
        if (before.source.start_us - earlier.source.start_us > MAX_SAMPLE_GAP_US
                or later.source.start_us - after.source.start_us > MAX_SAMPLE_GAP_US
                or any(change.source.start_us < later.source.end_us and earlier.source.start_us < change.source.end_us
                       for change in uncertainties)):
            continue
        if execution is not None:
            execution.check()
        if cv2.minMaxLoc(cv2.absdiff(before.gray, after.gray))[1] < PIXEL_CHANGE:
            continue
        change = persistent_change(samples[first:index], samples[index:last + 1])
        if change is None:
            continue
        panel = enclosing_panel(samples[first:last + 1], change)
        if panel is None or result is not None:
            return {"framing_review": "unresolved_visual_change"}
        result = result_region(before, after, later, change, panel, refs)
    return {"regions": [result]} if result else {}
