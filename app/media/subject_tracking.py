"""Associate upright face boxes within the confirmed shot that produced them."""
from bisect import bisect_right
from dataclasses import dataclass
from math import hypot

import cv2

from app.domain.timeline import CropKeyframe, Interval
from app.media.errors import MediaError
from app.media.screen_regions import CITATION_NEIGHBOR_US, ScreenSample, citation_windows, inspect_screen
from app.media.shot_detection import picture_area, proxy_decoder
from app.storage.resource_service import capacity, current_execution

TRACKER_VERSION = "haar-overlap-motion-v1"
FACE_REGIONS_VERSION = "shot-regions-v1"
SHOT_REGIONS_VERSION = "shot-regions-v2"
SAMPLE_STEP_US = 250_000
LEGACY_SAMPLE_STEP_US = 500_000
MAX_MISSED_US = 750_000


def overlap(a, b):
    width = max(0., min(a.x + a.width, b.x + b.width) - max(a.x, b.x))
    height = max(0., min(a.y + a.height, b.y + b.height) - max(a.y, b.y))
    shared = width * height
    return shared / (a.width * a.height + b.width * b.height - shared)


def haar_boxes(picture):
    from face_crop import face_candidates

    height, width = picture.shape[:2]
    boxes = []
    proposals = sorted(face_candidates(picture), key=lambda item: -item["size_fraction"])
    for face in proposals:
        if face["kind"] != "face":
            continue
        box = CropKeyframe(time_us=0, x=face["x"] / width, y=face["y"] / height,
            width=min(face["w"] / width, 1 - face["x"] / width), height=min(face["h"] / height, 1 - face["y"] / height))
        if all(overlap(box, kept) < .4 for kept in boxes):
            boxes.append(box)
    return boxes


@dataclass
class Track:
    time_us: int
    box: CropKeyframe
    previous: "Track | None" = None

    def cost(self, time_us, box):
        vx = vy = 0.
        if self.previous and self.time_us > self.previous.time_us:
            dt = (time_us - self.time_us) / (self.time_us - self.previous.time_us)
            vx = (self.box.x - self.previous.box.x) * dt
            vy = (self.box.y - self.previous.box.y) * dt
        dx = box.x + box.width / 2 - self.box.x - self.box.width / 2
        dy = box.y + box.height / 2 - self.box.y - self.box.height / 2
        distance = hypot(dx - vx, dy - vy)
        return distance, overlap(self.box, box)


class SubjectTracker:
    def __init__(self, shot):
        self.shot = shot
        self.tracks = {}
        self.next_id = 0

    def update(self, time_us, boxes):
        self.tracks = {i: track for i, track in self.tracks.items() if time_us - track.time_us <= MAX_MISSED_US}
        matches = []
        for identity, track in self.tracks.items():
            for index, box in enumerate(boxes):
                distance, common = track.cost(time_us, box)
                if distance <= .15 or common >= .25:
                    matches.append((distance + .1 * (1 - common), identity, index))
        assigned, used = {}, set()
        for _, identity, index in sorted(matches):
            if index in assigned or identity in used:
                continue
            assigned[index] = identity
            used.add(identity)
        for index, box in enumerate(boxes):
            if index not in assigned:
                assigned[index] = self.next_id
                self.next_id += 1
            identity = assigned[index]
            old = self.tracks.get(identity)
            previous = Track(old.time_us, old.box) if old else None
            self.tracks[identity] = Track(time_us, box, previous)
        return [{"id": f"{self.shot}:{assigned[index]}", "box": box.model_dump(exclude={"time_us"})}
                for index, box in enumerate(boxes)]


def cited_samples(citations, start, end, times):
    """Sample a cited line's entry, middle and exit, with neighbors in the same shot."""
    indices = {}
    for citation in citations:
        source = citation["source"]
        first, last = max(start, source["start_us"]), min(end, source["end_us"]) - 1
        if first > last:
            continue
        for anchor in (first, (first + last) // 2, last):
            for offset in (-CITATION_NEIGHBOR_US, 0, CITATION_NEIGHBOR_US):
                target = min(end - 1, max(start, anchor + offset))
                index = max(0, bisect_right(times, target) - 1)
                indices.setdefault(index, set()).add(citation["ref"])
    return indices


def observe_cuts(path, proxy, frame_map, shot_map, cuts, *, citations=None, legacy=False, screen_regions=True):
    """Sample each shot in source time, sharing detections across overlapping cuts."""
    times, frame_indices = [], []
    previous = None
    for index, source in enumerate(frame_map.proxy_source_frames):
        if source != previous:
            times.append(frame_map.source_frame_time_us(source))
            frame_indices.append(index)
            previous = source
    execution = current_execution()
    step = LEGACY_SAMPLE_STEP_US if legacy else SAMPLE_STEP_US
    boxes = {}
    results = []
    with capacity("render"), proxy_decoder(path) as capture:
        for cut, cut_citations in zip(cuts, citations if citations is not None else [()] * len(cuts), strict=True):
            shots = []
            for shot_index, intersection in shot_map.intersect(cut):
                tracker = SubjectTracker(shot_index)
                start, end = intersection.start_us, intersection.end_us
                start_item = start - cut.start_us
                targets = [*range(start, end, step), end - 1]
                cited = cited_samples(cut_citations, start, end, times)
                windows = citation_windows(cut_citations, intersection) if screen_regions and not legacy else []
                sample_indices = sorted({max(0, bisect_right(times, target) - 1) for target in targets} | cited.keys())
                samples, screen_samples = [], []
                for index in sample_indices:
                    if execution is not None:
                        execution.check()
                    frame = frame_indices[index]
                    picture = None
                    if frame not in boxes or windows:
                        sought = capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                        exists, picture = capture.read() if sought else (False, None)
                        if not exists or picture.shape[:2] != (proxy.spec.height, proxy.spec.width):
                            raise MediaError("shot_sample_failed", "A subject sample could not be decoded.", stage="framing")
                        picture = picture_area(picture, proxy.geometry)
                    if frame not in boxes:
                        boxes[frame] = haar_boxes(picture)
                    source_frame = frame_map.proxy_source_frames[frame]
                    visible_from = max(start, times[index])
                    visible_until = min(end, frame_map.source_frame_time_us(source_frame + 1)
                                        if source_frame + 1 < len(frame_map.source_pts) else frame_map.source_duration_us)
                    sample_time = min(end - 1, visible_from)
                    found = tracker.update(sample_time, boxes[frame] if legacy or visible_from < visible_until else [])
                    sample = {"source_us": sample_time, "subjects": found}
                    if not legacy:
                        sample["source_frame"] = source_frame
                        if index in cited:
                            sample["citation_refs"] = sorted(cited[index])
                        for subject in found:
                            subject.update(source={"start_us": visible_from, "end_us": visible_until},
                                           role="face", origin="haar", confidence="unscored")
                    samples.append(sample)
                    if windows and visible_from < visible_until:
                        screen_samples.append(ScreenSample(
                            Interval(start_us=visible_from, end_us=visible_until),
                            cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), found))
                shot = {"shot_index": shot_index, "source": intersection.model_dump(), "item_start_us": start_item,
                        "reset": bool(shots), "samples": samples}
                if windows:
                    uncertainties = [change for change in shot_map.uncertain
                                     if change.source.start_us < end and start < change.source.end_us]
                    shot.update(inspect_screen(screen_samples, windows, uncertainties, execution))
                shots.append(shot)
            results.append(shots)
    return results
