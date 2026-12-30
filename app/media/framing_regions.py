"""Project timed source marks over the actual export grid and each caption cue.

Visibility is checked throughout the marked range. Each cue reserves the union
of its projected regions so the caption band stays still through pans and cuts.
No caption occurrence or speech timing is regenerated here.
"""
from bisect import bisect_right
from fractions import Fraction
import math

from app.domain.captions import TimedCaptionArea
from app.domain.timeline import CropKeyframe, Interval, ProtectedArea
from app.media.big_captions import HOLD_US
from app.media.errors import MediaError
from app.media.framing import project_protected_area

MAX_PROJECTIONS = 200_000


def crop_at(keys, time_us):
    index = max(0, bisect_right([key.time_us for key in keys], time_us) - 1)
    left = keys[index]
    if time_us <= left.time_us or index == len(keys) - 1:
        return left.model_copy(update={"time_us": 0})
    right = keys[index + 1]
    fraction = float((time_us - left.time_us) / (right.time_us - left.time_us))
    values = {field: getattr(left, field) + fraction * (getattr(right, field) - getattr(left, field))
              for field in ("x", "y", "width", "height")}
    # Floating point interpolation must not move a valid edge beyond one.
    values["x"] = min(values["x"], 1 - values["width"])
    values["y"] = min(values["y"], 1 - values["height"])
    return CropKeyframe(time_us=0, **values)


def union_areas(areas):
    x, y = min(area.x for area in areas), min(area.y for area in areas)
    right = min(1., max(area.x + area.width for area in areas))
    bottom = min(1., max(area.y + area.height for area in areas))
    return ProtectedArea(x=x, y=y, width=right - x, height=bottom - y)


def project_sequence_regions(sequence, spec, videos, captions=None, *, source_fps=None):
    exclusions, count = [], 0
    frame_us = Fraction(1_000_000, 1) / (source_fps or spec.frame_rate.fraction())
    for item in sequence.items:
        if (not item.protected_regions
                or math.ceil(item.timeline.start_us / frame_us) == math.ceil(item.timeline.end_us / frame_us)):
            continue
        video = videos[item.asset_id]
        continuous = bool(item.crop) and any((key.width, key.height) != (item.crop[0].width, item.crop[0].height) for key in item.crop)
        for region in item.protected_regions:
            start = item.timeline.start_us + region.timeline.start_us
            end = item.timeline.start_us + region.timeline.end_us
            cache = {}

            def project(time_us):
                nonlocal count
                if time_us not in cache:
                    count += 1
                    if count > MAX_PROJECTIONS:
                        raise MediaError("framing_region_limit", "The timed regions exceed the supported framing check. Reduce the marks or crop keys.", stage="framing")
                    if item.panels:
                        areas = []
                        for panel in item.panels:
                            box, crop = region.box, panel.crop
                            if (box.x >= crop.x and box.y >= crop.y and box.x + box.width <= crop.x + crop.width
                                    and box.y + box.height <= crop.y + crop.height):
                                areas.append(project_protected_area(video, spec, "manual",
                                    [CropKeyframe(time_us=0, **crop.model_dump())], box, destination=panel.destination))
                        if not areas:
                            raise MediaError("protected_region_outside_crop", "A panel cuts off part of a protected region. Widen its crop or choose fit.", stage="framing")
                        cache[time_us] = union_areas(areas)
                    else:
                        crop = [crop_at(item.crop, time_us - item.timeline.start_us)] if item.crop else []
                        cache[time_us] = project_protected_area(video, spec, item.framing or "fit", crop,
                                                               region.box, continuous=continuous)
                return cache[time_us]

            # Include both range edges and every displayed frame, even when no
            # caption overlaps the mark. A hidden required region is an error.
            times = {Fraction(start), Fraction(end) - 1}
            first, last = math.ceil(Fraction(start) / frame_us), math.ceil(Fraction(end) / frame_us)
            times.update(index * frame_us for index in range(first, last))
            for time_us in sorted(times):
                project(time_us)
            # A caption stays a moment after its last word. Near a face that it only goes around, that moment is covered too.
            hold = HOLD_US if (region.role, region.origin, region.subject_id) == ("face", "automatic", None) and not item.panels else 0
            following = [*(group.timeline.start_us for group in captions.groups[1:]), captions.duration_us] if captions else []
            spans = [Interval(start_us=start, end_us=end)] if captions is None else [
                Interval(start_us=max(start, group.timeline.start_us), end_us=min(end, max(group.timeline.end_us, min(group.timeline.end_us + hold, after))))
                for group, after in zip(captions.groups, following) if group.timeline.start_us < end and group.timeline.end_us > start]
            for span in spans:
                relevant = [project(time_us) for time_us in times if span.start_us <= time_us < span.end_us]
                relevant.extend((project(Fraction(span.start_us)), project(Fraction(span.end_us) - 1)))
                exclusions.append(TimedCaptionArea(timeline=span, area=union_areas(relevant)))
    return exclusions
