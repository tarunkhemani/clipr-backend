"""Plan a steady portrait aperture for each observed shot."""
from bisect import bisect_right
from fractions import Fraction
import math

from app.domain.timeline import CropKeyframe, FramingPanel, ProtectedArea
from app.media.framing import _contain, _fixed_size, panel_geometry
from app.media.subject_tracking import MAX_MISSED_US

LEGACY_SHOT_COMPOSITION_VERSION = "shot-portrait-v1"
FACE_COMPOSITION_VERSION = "shot-portrait-v2"
SHOT_COMPOSITION_VERSION = "shot-portrait-v3"
SHOT_CAPTION_CLEARANCE_VERSION = "shot-caption-clearance-v1"
SHOT_PANEL_VERSION = "shot-panels-v1"
MARGIN = .025
MAX_PAN_SPEED = .35  # Display widths per second.
MAX_PAN_ACCELERATION = .45  # Display widths per second squared.
MAX_KEYS = 64
MIN_FACE_PHONE_PX = 36  # A conservative fixture heuristic; real-footage review remains required.
MIN_FACE_SOURCE_PX = 12
PANEL_DESTINATIONS = [ProtectedArea(x=0, y=y, width=1, height=.4) for y in (0, .6)]


def display_pixels(geometry):
    width, height, sar = geometry.source_width, geometry.source_height, geometry.source_sar.fraction()
    if geometry.rotation_degrees in {90, 270}:
        width, height, sar = height, width, 1 / sar
    return width, height, sar


def union_boxes(boxes):
    left, top = min(box["x"] for box in boxes), min(box["y"] for box in boxes)
    right = max(box["x"] + box["width"] for box in boxes)
    bottom = max(box["y"] + box["height"] for box in boxes)
    return {"x": left, "y": top, "width": right - left, "height": bottom - top}


def face_regions(shot):
    tracks = {}
    for sample in shot["samples"]:
        for subject in sample["subjects"]:
            tracks.setdefault(subject["id"], []).append(subject["box"])
    return [{"source": shot["source"], "role": "face", "subject_id": identity, "box": union_boxes(boxes)}
            for identity, boxes in sorted(tracks.items(), key=lambda entry: min(box["x"] for box in entry[1]))], tracks


def minimum_face_size(boxes, width, height, cw, ch, sw, sh, spec):
    return min(min(box["width"] * width * sw / cw, box["height"] * height * sh / ch)
               for box in boxes) * 360 / spec.width


def panel_crop(box, width, height, sar, target):
    """Include the whole observed envelope with context and integer source edges."""
    left, top = math.floor(box["x"] * width) - 1, math.floor(box["y"] * height) - 1
    right = math.ceil((box["x"] + box["width"]) * width) + 1
    bottom = math.ceil((box["y"] + box["height"]) * height) + 1
    aspect = float(Fraction(target.width, target.height) / sar)
    ch = min(height, max(2, math.ceil(2 * (bottom - top)), math.ceil((right - left) / aspect)))
    cw = min(width, max(2, math.ceil(2 * (right - left)), math.ceil(ch * aspect)))
    x = min(width - cw, max(0, math.floor((left + right - cw) / 2)))
    y = min(height - ch, max(0, math.floor((top + bottom - ch) / 2)))
    return ProtectedArea(x=x / width, y=y / height, width=cw / width, height=ch / height)


def compose_faces(shot, geometry, spec, regions, tracks, layout):
    """Compare fit with stable panels; use no speaker or loudness guesses."""
    width, height, sar = display_pixels(geometry)
    sw, sh = _contain(Fraction(width, height) * sar, spec)
    boxes = [box for values in tracks.values() for box in values]
    fit_size = minimum_face_size(boxes, width, height, width, height, sw, sh, spec)
    candidates = {"fit": {"minimum_face_size_phone_px": round(fit_size, 2), "readable": fit_size >= MIN_FACE_PHONE_PX}}
    if layout["framing"] != "fit":
        return layout
    if candidates["fit"]["readable"]:
        return {**layout, "reason": "both_subjects_readable_in_fit", "composition_candidates": candidates}
    review = "The required faces are small in the full picture; stable, readable panels could not be verified. Review this shot's framing."
    if len(regions) != 2 or any(len(values) < 2 for values in tracks.values()):
        candidates["panels"] = {"readable": False, "reason": "insufficient_two_subject_evidence"}
    elif layout["reason"] in {"unresolved_transition", "preserve_source_composition"}:
        candidates["panels"] = {"readable": False, "reason": layout["reason"]}
    else:
        panels, sizes = [], []
        for region, destination in zip(regions, PANEL_DESTINATIONS, strict=True):
            target, _, _ = panel_geometry(spec, destination)
            crop = panel_crop(region["box"], width, height, sar, target)
            panel = FramingPanel(crop=crop, destination=destination)
            key = CropKeyframe(time_us=0, **crop.model_dump())
            cw, ch, sw, sh = _fixed_size(width, height, sar, key, target)
            sizes.append(minimum_face_size(tracks[region["subject_id"]], width, height, cw, ch, sw, sh, spec))
            panels.append(panel)
        shared_subjects = any(
            panel.crop.x < other["box"]["x"] + other["box"]["width"] and other["box"]["x"] < panel.crop.x + panel.crop.width
            and panel.crop.y < other["box"]["y"] + other["box"]["height"] and other["box"]["y"] < panel.crop.y + panel.crop.height
            for index, panel in enumerate(panels) for other in regions[:index] + regions[index + 1:])
        source_size = min(min(box["width"] * width, box["height"] * height) for box in boxes)
        readable = min(sizes) >= MIN_FACE_PHONE_PX and source_size >= MIN_FACE_SOURCE_PX and not shared_subjects
        candidates["panels"] = {"minimum_face_size_phone_px": round(min(sizes), 2), "readable": readable,
            "reason": "distinct_readable_subjects" if readable else "subject_envelopes_overlap" if shared_subjects
                      else "insufficient_source_detail" if source_size < MIN_FACE_SOURCE_PX else "subjects_still_too_small"}
        if readable:
            return {"source": shot["source"], "framing": "panels", "crop": [], "reason": "steady_synchronized_subjects",
                    "panels": [panel.model_dump() for panel in panels], "composition_candidates": candidates}
    return {**layout, "review": review, "composition_candidates": candidates}


def full_height_width(geometry, spec):
    width, height = geometry.source_width, geometry.source_height
    if geometry.rotation_degrees in {90, 270}:
        width, height = height, width
    sar = geometry.source_sar.fraction()
    if geometry.rotation_degrees in {90, 270}:
        sar = 1 / sar
    desired = Fraction(spec.width, spec.height) * height / sar
    pixels = min(width, math.ceil(desired))
    return min(1., math.nextafter(pixels / width, 1.)), pixels, height, width


def apertures(samples, width):
    bounds, ids = [], set()
    held, seen = [], None
    for sample in samples:
        time_us, subjects = sample["source_us"], sample["subjects"]
        if subjects:
            seen, held = time_us, subjects
        elif seen is None or time_us - seen >= MAX_MISSED_US:
            return [], ids
        ids.update(subject["id"] for subject in held)
        boxes = [subject["box"] for subject in held]
        left = max(0., min(box["x"] for box in boxes) - MARGIN)
        right = min(1., max(box["x"] + box["width"] for box in boxes) + MARGIN)
        bounds.append((time_us, max(0., right - width), min(left, 1. - width)))
    return bounds, ids


def bounded_pan(bounds, start_us, *, start_x=None, end_x=None):
    first, last = bounds[0], bounds[-1]
    duration = (last[0] - first[0]) / 1_000_000
    x0 = (first[1] + first[2]) / 2 if start_x is None else start_x
    x1 = (last[1] + last[2]) / 2 if end_x is None else end_x
    if duration == 0:
        x = x1 if start_x is None else x0
        return [(first[0] - start_us, x)] if (end_x is None or x == end_x) and first[1] <= x <= first[2] else []
    movement = abs(x1 - x0)
    if 1.5 * movement > MAX_PAN_SPEED * duration or 6 * movement > MAX_PAN_ACCELERATION * duration ** 2:
        return []
    segments = min(MAX_KEYS - 1, max(1, math.ceil(duration * 10)))
    points = []
    for i in range(segments + 1):
        progress = i / segments
        smooth = progress ** 2 * (3 - 2 * progress)
        points.append((round(first[0] - start_us + progress * duration * 1_000_000), x0 + smooth * (x1 - x0)))
    if end_x is not None:
        points[-1] = (last[0] - start_us, end_x)
    times = [time for time, _ in points]
    for time_us, low, high in bounds:
        index = bisect_right(times, time_us - start_us) - 1
        x = points[index][1]
        if index + 1 < len(times):
            x += (points[index + 1][1] - x) * (time_us - start_us - times[index]) / (times[index + 1] - times[index])
        if not low <= x <= high:
            return []
    return points


def pan_with_holds(bounds, samples, start_us):
    points = []
    previous = first = 0
    held_x = None
    for index, sample in enumerate(samples[1:], 1):
        if not sample["subjects"]:
            continue
        if index > previous + 1:
            low = max(bounds[previous][1], bounds[index][1])
            high = min(bounds[previous][2], bounds[index][2])
            if low > high:
                return []
            resume_x = (low + high) / 2
            ramp = bounded_pan(bounds[first:previous + 1], start_us, start_x=held_x, end_x=resume_x)
            if not ramp:
                return []
            points.extend(ramp)
            first, held_x = index, resume_x
        previous = index
    ramp = bounded_pan(bounds[first:previous + 1], start_us, start_x=held_x)
    return points + ramp if ramp and len(points) + len(ramp) <= MAX_KEYS else []


def coverage_spans(shot):
    """Keep detections and short holds together, carving out any sustained gaps."""
    start, end = shot["source"]["start_us"], shot["source"]["end_us"]
    covered, hold_until = [], start
    for sample in shot["samples"]:
        time_us, visible = sample["source_us"], bool(sample["subjects"])
        if covered and (time_us > hold_until or (time_us == hold_until and not visible)):
            yield {"source": {"start_us": start, "end_us": hold_until}, "samples": covered}
            start, covered = hold_until, []
        if visible:
            if not covered and start < time_us:
                yield {"source": {"start_us": start, "end_us": time_us}, "samples": []}
                start = time_us
            hold_until = min(end, time_us + MAX_MISSED_US)
        if covered or visible:
            covered.append(sample)
    if covered:
        yield {"source": {"start_us": start, "end_us": hold_until}, "samples": covered}
        start = hold_until
    if start < end:
        yield {"source": {"start_us": start, "end_us": end}, "samples": []}


def _plan_shot(shot, geometry, spec, uncertainties, *, legacy=False, multi_region=False):
    source = shot["source"]

    def fit(reason):
        return {"source": source, "framing": "fit", "reason": reason, "crop": []}

    width, pixels, height, image_width = full_height_width(geometry, spec)
    if width == 1. or pixels < 2 or max(height, image_width) > 8192 or height * image_width > 33_554_432:
        return fit("preserve_source_composition")
    if any(transition.source.start_us < source["end_us"] and source["start_us"] < transition.source.end_us
           for transition in uncertainties):
        return fit("unresolved_transition")
    if shot.get("framing_review"):
        return fit(shot["framing_review"])
    if shot.get("regions"):
        box = union_boxes([region["box"] for region in shot["regions"]]) if multi_region else shot["regions"][0]["box"]
        low = max(0., min(1., box["x"] + box["width"] + MARGIN) - width)
        high = min(1. - width, max(0., box["x"] - MARGIN))
        if low > high:
            return fit("screen_result_needs_wider_view")
        crop = CropKeyframe(time_us=0, x=(low + high) / 2, y=0., width=width, height=1.)
        return {"source": source, "framing": "manual", "reason": "steady_screen_result", "crop": [crop.model_dump()]}
    bounds, subjects = apertures(shot["samples"], width)
    if not bounds:
        return fit("insufficient_subject_coverage")
    low, high = max(row[1] for row in bounds), min(row[2] for row in bounds)
    if low <= high:
        reason, points = "steady_subjects", [(0, (low + high) / 2)]
    else:
        if len(subjects) != 1 or any(left > right for _, left, right in bounds):
            return fit("subjects_need_wider_view")
        reason = "sustained_subject_motion"
        points = (bounded_pan(bounds, source["start_us"]) if legacy else
                  pan_with_holds(bounds, shot["samples"], source["start_us"]))
        if not points:
            return fit("motion_needs_wider_view")
    crop = [CropKeyframe(time_us=time, x=min(x, 1. - width), y=0., width=width, height=1.) for time, x in points]
    return {"source": source, "framing": "manual", "reason": reason, "crop": [key.model_dump() for key in crop]}


def plan_shot(shot, geometry, spec, uncertainties, *, legacy=False, multi_region=False):
    layout = _plan_shot(shot, geometry, spec, uncertainties, legacy=legacy, multi_region=multi_region)
    if multi_region and not shot.get("regions") and not shot.get("framing_review"):
        regions, tracks = face_regions(shot)
        if len(regions) > 1:
            layout = compose_faces(shot, geometry, spec, regions, tracks, layout)
            layout["required_regions"] = regions
    return layout


def plan_clip(shots, geometry, spec, uncertainties, *, legacy=False, protect_screen_result=False, multi_region=False):
    start, end = shots[0]["source"]["start_us"], shots[-1]["source"]["end_us"]
    layouts = []
    for shot in shots:
        for span in (shot,) if legacy or shot.get("regions") or shot.get("framing_review") else coverage_spans(shot):
            source = span["source"]
            if spec.frame_boundary(source["start_us"] - start) == spec.frame_boundary(source["end_us"] - start):
                layouts[-1]["source"] = {**layouts[-1]["source"], "end_us": source["end_us"]}
            else:
                layouts.append(plan_shot(span, geometry, spec, uncertainties, legacy=legacy, multi_region=multi_region))
    if len(layouts) > 64:
        required = [region for layout in layouts for region in layout.get("required_regions", ())]
        layouts = [{"source": {"start_us": start, "end_us": end}, "framing": "fit", "reason": "too_many_shots", "crop": []}]
        if required:
            layouts[0].update(required_regions=required,
                review="This rapid montage uses the full picture. Review the size of the required face regions.")
    if protect_screen_result:
        regions = [region for shot in shots for region in shot.get("regions", ()) if region["role"] == "screen_result"]
        for layout in layouts:
            source = layout["source"]
            selected = []
            for region in regions:
                left = max(source["start_us"], region["source"]["start_us"])
                right = min(source["end_us"], region["source"]["end_us"])
                if left < right and spec.frame_boundary(left - start) < spec.frame_boundary(right - start):
                    selected.append({"source": {"start_us": left, "end_us": right}, "box": region["box"]})
            if selected:
                layout["caption_regions"] = selected
            for index, region in enumerate(layout.get("required_regions", ())):
                protected = {"source": region["source"], "box": region["box"]}
                if layout.get("panels"):
                    protected["panel"] = index
                layout.setdefault("caption_regions", []).append(protected)
    return layouts
