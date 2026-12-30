from app.media.probe import binary as media_binary
from contextlib import closing
import cv2
import subprocess
import os
import statistics
import math


# ─────────────────────────────────────────────
# CASCADE CLASSIFIERS
# ─────────────────────────────────────────────

CASCADE_FRONTAL_ALT2    = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
CASCADE_FRONTAL_DEFAULT = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
CASCADE_PROFILE         = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
CASCADE_UPPERBODY       = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_upperbody.xml")


LARGE_FACE = .15  # Face height that captions should avoid, as a part of the picture width.


def get_video_dimensions(video_path: str) -> tuple:
    from app.media.probe import probe_media
    stream = probe_media(video_path, required=("video",)).video
    return stream.width, stream.height


def detect_all_faces(frame_path: str) -> list:
    """
    Detects ALL faces in a frame using multiple cascades.
    Returns list of { cx_fraction, cy_fraction, size_fraction }
    This is key for multi-person videos.
    """
    img = cv2.imread(frame_path)
    if img is None:
        return []
    return deduplicate_faces(face_candidates(img))


def face_candidates(img) -> list:
    """Raw Haar proposals in upright picture coordinates."""
    height, width = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    min_size = int(min(width, height) * 0.05)
    all_faces = []

    for cascade in [CASCADE_FRONTAL_ALT2, CASCADE_FRONTAL_DEFAULT]:
        detections = cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4,
            minSize=(min_size, min_size),
        )
        for (x, y, w, h) in detections:
            all_faces.append({
                "kind": "face",
                "cx_fraction":   (x + w / 2) / width,
                "cy_fraction":   (y + h / 2) / height,
                "size_fraction": (w * h) / (width * height),
                "x": x, "y": y, "w": w, "h": h,
            })

    # Profile faces
    for flip in [False, True]:
        src = cv2.flip(gray, 1) if flip else gray
        detections = CASCADE_PROFILE.detectMultiScale(
            src, scaleFactor=1.1, minNeighbors=4,
            minSize=(min_size, min_size),
        )
        for (x, y, w, h) in detections:
            cx = (x + w / 2) / width
            all_faces.append({
                "kind": "face",
                "cx_fraction":   (1.0 - cx) if flip else cx,
                "cy_fraction":   (y + h / 2) / height,
                "size_fraction": (w * h) / (width * height),
                "x": width - x - w if flip else x, "y": y, "w": w, "h": h,
            })

    # Fallback: upper body if no faces found
    if not all_faces:
        detections = CASCADE_UPPERBODY.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=3,
            minSize=(int(min(width, height) * 0.1),) * 2,
        )
        for (x, y, w, h) in detections:
            all_faces.append({
                "kind": "body",
                "cx_fraction":   (x + w / 2) / width,
                "cy_fraction":   (y + h / 2) / height,
                "size_fraction": (w * h) / (width * height),
            })

    return all_faces


def deduplicate_faces(faces: list, threshold: float = 0.08) -> list:
    """Remove duplicate detections that are too close to each other."""
    if len(faces) <= 1:
        return faces

    unique = []
    for face in sorted(faces, key=lambda f: -f["size_fraction"]):
        is_dup = False
        for kept in unique:
            if abs(face["cx_fraction"] - kept["cx_fraction"]) < threshold:
                is_dup = True
                break
        if not is_dup:
            unique.append(face)

    return unique


def get_frame_crop_center(faces: list) -> float | None:
    """
    Given all faces in a frame, decide the best crop center x (0.0-1.0).

    Logic:
    - No faces       → None (will use fallback)
    - 1 face         → center on that face
    - 2-3 faces      → centroid of all faces if spread < 50% of frame
                       otherwise center on largest face
    - 4+ faces       → center crop (group shot)
    """
    if not faces:
        return None

    if len(faces) == 1:
        return faces[0]["cx_fraction"]

    if len(faces) >= 4:
        # Group shot — just use center
        return 0.5

    # 2-3 faces: check how spread they are
    cx_values = [f["cx_fraction"] for f in faces]
    spread    = max(cx_values) - min(cx_values)

    if spread <= 0.50:
        # Faces close together — use their centroid
        return sum(cx_values) / len(cx_values)
    else:
        # Faces far apart — pick the largest (dominant speaker usually biggest)
        largest = max(faces, key=lambda f: f["size_fraction"])
        return largest["cx_fraction"]


# ─────────────────────────────────────────────
# SMOOTHING
# ─────────────────────────────────────────────

def smooth_positions_ema(detections: list, alpha: float = 0.35) -> list:
    """
    Exponential moving average smoothing.
    alpha: 0 = no smoothing (jittery), 1 = max smoothing (never moves)
    0.35 gives good balance — responsive but not jittery.
    """
    if len(detections) < 2:
        return detections

    smoothed = [detections[0].copy()]
    for i in range(1, len(detections)):
        prev_cx = smoothed[-1]["cx_fraction"]
        curr_cx = detections[i]["cx_fraction"]
        new_cx  = (1 - alpha) * curr_cx + alpha * prev_cx
        smoothed.append({**detections[i], "cx_fraction": new_cx})

    return smoothed


def enforce_dwell_time(detections: list,
                       min_dwell: float = 2.5,
                       min_move: float  = 0.12) -> list:
    """
    Only allow crop position to change if:
    - At least min_dwell seconds have passed since last change AND
    - Position has shifted by more than min_move (12% of frame width)

    This stops the rapid oscillation between people.
    """
    if len(detections) < 2:
        return detections

    filtered = [detections[0]]

    for det in detections[1:]:
        last          = filtered[-1]
        time_elapsed  = det["time"] - last["time"]
        pos_change    = abs(det["cx_fraction"] - last["cx_fraction"])

        if time_elapsed >= min_dwell and pos_change >= min_move:
            filtered.append(det)

    return filtered


# ─────────────────────────────────────────────
# MAIN ANALYSIS
# ─────────────────────────────────────────────

def portrait_group_center(faces, aperture_width):
    """Compose around comparable foreground faces when they fit one aperture."""
    faces = [face for face in faces if face.get("kind", "face") == "face"]
    if not faces:
        return None
    largest = max(face["size_fraction"] for face in faces)
    centers = [face["cx_fraction"] for face in faces if face["size_fraction"] >= largest / 2]
    left, right = min(centers), max(centers)
    return (left + right) / 2 if right - left <= aperture_width * .6 else None


def nearest_face(faces, center):
    """Of two or three comparable faces too far apart for one crop, stay with the one nearest the last crop."""
    largest = max((face["size_fraction"] for face in faces), default=0)
    centers = [face["cx_fraction"] for face in faces if face["size_fraction"] >= largest / 2]
    return min(centers, key=lambda x: abs(x - center)) if 2 <= len(centers) <= 3 else None


def analyze_face_positions(video_path: str, clip_duration: float, source_start_us: int = 0, aperture_width=None,
                           *, metadata=None, caption_faces=False, clear_faces=False) -> dict:
    """
    Samples frames every 2s, detects all faces, computes smooth crop positions.
    `caption_faces` also returns where faces are, for placing captions.
    `clear_faces` also crops around those faces. The Haar cascades can take a fridge or a wheel for a face.
    """
    from app.media.captions import seconds_us
    from app.media.clear_faces import face_boxes
    from app.media.frames import iter_source_frames

    # Sample every 2 seconds
    sample_times = []
    t = 1.0
    while t < clip_duration - 0.5:
        sample_times.append(round(t, 1))
        t += 2.0

    if not sample_times:
        sample_times = [clip_duration * 0.5]

    from app.core.observability import log_event
    log_event("face_sampling_started", sample_count=len(sample_times))

    detections, visible = [], []
    uncertain_samples = 0

    source_times = [seconds_us(source_start_us / 1_000_000 + time) for time in sample_times]
    with closing(iter_source_frames(video_path, source_times, metadata=metadata)) as frames:
        for timestamp, frame_path in zip(sample_times, frames, strict=True):
            if frame_path is None:
                log_event("face_sample_failed", cause="MediaError", outcome="failed")
                continue
            boxes = None
            if caption_faces or clear_faces:
                try:
                    boxes = face_boxes(frame_path)
                    if caption_faces:
                        visible.append((timestamp, boxes))
                except Exception as e:
                    log_event("caption_face_sample_failed", cause=type(e).__name__, outcome="failed")
            try:
                if clear_faces:
                    faces = [{"kind": "face", "cx_fraction": min(1., max(0., (x0 + x1) / 2)),
                              "size_fraction": (x1 - x0) * (y1 - y0)} for x0, y0, x1, y1 in boxes or ()]
                else:
                    faces = detect_all_faces(frame_path)
                if aperture_width is not None:
                    crop_center = portrait_group_center(faces, aperture_width)
                    if clear_faces and crop_center is None:
                        crop_center = nearest_face(faces, detections[-1]["cx_fraction"] if detections else .5)
                else:
                    crop_center = get_frame_crop_center(faces)
                if aperture_width is None and faces and (len(faces) != 1 or faces[0].get("kind", "face") != "face"):
                    uncertain_samples += 1
                if crop_center is not None:
                    detections.append({
                        "time":        timestamp,
                        "cx_fraction": crop_center,
                        "face_count":  len(faces),
                    })
            except Exception as e:
                log_event("face_sample_failed", cause=type(e).__name__, outcome="failed")

    detection_rate = len(detections) / len(sample_times) if sample_times else 0
    log_event("face_sampling_completed", detection_count=len(detections), sample_count=len(sample_times))

    if not detections or detection_rate < 0.5 or len(detections) < 2 or uncertain_samples:
        reason = ("ambiguous_subjects" if uncertain_samples else
                  "no_faces" if not detections else "insufficient_face_coverage")
        log_event("face_framing_uncertain", code=reason)
        return {"mode": "fit", "detection_rate": detection_rate, "reason": reason, "faces": visible}

    dwell, movement, pan_range, minimum_points = 2.5, .12, .15, 3
    if aperture_width is not None:
        # A narrow phone crop needs to follow smaller displacements. Still
        # require a sustained movement before starting a pan.
        movement = min(.12, aperture_width / 4)
        dwell, pan_range, minimum_points = 2, movement, 2
    smoothed = smooth_positions_ema(detections)
    stable = enforce_dwell_time(smoothed, min_dwell=dwell, min_move=movement)
    cx_values = [d["cx_fraction"] for d in stable]
    cx_range  = max(cx_values) - min(cx_values)
    log_event("face_smoothing_completed", detection_count=len(detections))

    centers = [d["cx_fraction"] for d in detections] if aperture_width is not None else cx_values
    median_cx = statistics.median(centers)
    if cx_range > pan_range and len(stable) >= minimum_points:
        log_event("dynamic_framing_selected", keyframe_count=len(stable))
        return {
            "mode":           "dynamic",
            "detections":     stable,
            "median_cx":      median_cx,
            "detection_rate": detection_rate,
            "faces":          visible,
        }

    log_event("static_framing_selected")
    return {
        "mode":           "static",
        "median_cx":      median_cx,
        "detection_rate": detection_rate,
        "faces":          visible,
    }


def crop_left(face_data, geometry, picture, time):
    """Left edge of the portrait crop at a sampled time. Pans finish before the sample that asked for them."""
    moves = face_data["detections"] if face_data.get("mode") == "dynamic" else []
    center = next((move["cx_fraction"] for move in reversed(moves) if move["time"] <= time),
                  moves[0]["cx_fraction"] if moves else face_data.get("median_cx"))
    return (cx_to_crop_x(center, geometry.scaled_width, picture.width) if center is not None
            else (geometry.scaled_width - picture.width) // 2)


def output_faces(face_data, geometry, picture):
    """Large faces at each sampled time, in pixels of the filled portrait picture."""
    samples = []
    for time, boxes in face_data.get("faces", ()):
        left = crop_left(face_data, geometry, picture, time)
        # Both axes share one scale, and a wide source has no rows cut off.
        rows = [(x0 * geometry.scaled_width - left, y0 * picture.height, x1 * geometry.scaled_width - left, y1 * picture.height)
                for x0, y0, x1, y1 in boxes]
        samples.append((round(time * 1_000_000), [
            row for row in rows if row[3] - row[1] >= LARGE_FACE * picture.width and 0 < (row[0] + row[2]) / 2 < picture.width]))
    return samples


def cx_to_crop_x(cx_fraction: float, scaled_width: int,
                  target_width: int, safety: float = 0.12) -> int:
    """
    Convert face center fraction to crop x offset.
    safety: bias toward center to give buffer room for movement.
    """
    from app.media.errors import MediaError
    if (type(scaled_width) is not int or type(target_width) is not int or min(scaled_width, target_width) <= 0
            or not math.isfinite(cx_fraction) or not 0 <= cx_fraction <= 1
            or not math.isfinite(safety) or not 0 <= safety <= 1):
        raise MediaError("invalid_crop_keyframes", "Crop positions and dimensions must be finite and bounded.", stage="framing")
    face_x  = cx_fraction * scaled_width
    center  = scaled_width / 2
    biased  = face_x * (1 - safety) + center * safety
    crop_x  = int(biased - target_width / 2)
    return max(0, min(crop_x, scaled_width - target_width))


def build_dynamic_crop_expression(detections: list,
                                   scaled_width: int,
                                   target_width: int) -> str:
    """
    Smooth piecewise linear crop expression for FFmpeg.
    Uses 1-second transition window between positions.
    """
    keyframes = []
    from app.media.errors import MediaError
    if not detections:
        return str(cx_to_crop_x(0.5, scaled_width, target_width))
    if len(detections) > 64:
        raise MediaError("invalid_crop_keyframes", "This crop exceeds the supported keyframe limit.", stage="framing")
    for d in sorted(detections, key=lambda x: x["time"]):
        if not math.isfinite(d["time"]) or d["time"] < 0 or (keyframes and d["time"] <= keyframes[-1]["t"]):
            raise MediaError("invalid_crop_keyframes", "Crop keyframe times must be finite, unique and ordered.", stage="framing")
        crop_x = cx_to_crop_x(d["cx_fraction"], scaled_width, target_width)
        keyframes.append({"t": d["time"], "x": crop_x})

    if len(keyframes) == 1:
        return str(keyframes[0]["x"])

    TRANSITION = 1.0  # seconds to smoothly move between positions

    expr = str(keyframes[-1]["x"])

    for i in range(len(keyframes) - 2, -1, -1):
        k0 = keyframes[i]
        k1 = keyframes[i + 1]
        t_end   = k1["t"]
        t_trans = min(TRANSITION, (t_end - k0["t"]) * 0.4)

        # Hold at k0 position until transition starts
        # Then smoothly slide to k1 over t_trans seconds
        lerp = (
            f"({k0['x']}+({k1['x']}-{k0['x']})"
            f"*(t-{t_end - t_trans})/{t_trans})"
        )
        segment = (
            f"if(lt(t\\,{t_end - t_trans})\\,{k0['x']}\\,"
            f"if(lt(t\\,{t_end})\\,{lerp}\\,{k1['x']}))"
        )
        # A leading hold must include times before the first detection. The
        # former between() guard selected the final position during that span.
        expr = f"if(lt(t\\,{t_end})\\,{segment}\\,{expr})"

    return f"max(0\\,min({max(0, scaled_width - target_width)}\\,{expr}))"


def smart_crop_to_vertical(video_path: str, output_path: str, start_time: float, duration: float, *,
                           framing=None, crop=(), spec=None, captions=None, arcade_loop=None, clear_faces=False, gain=1.0) -> str:
    from app.media.arcade_split import picture_spec
    from app.media.errors import MediaError
    from app.media.framing import framing_geometry
    from app.media.probe import probe_media
    from app.domain.export import ExportSpec
    from app.domain.timeline import BIG_LOOK
    from app.media.big_captions import clear_of_faces
    from app.media.captions import seconds_us
    from app.media.export import render_source
    metadata = probe_media(video_path, required=("video",))
    start_us, duration_us = seconds_us(start_time), seconds_us(duration)
    spec = spec or ExportSpec(duration_us=duration_us)
    if spec.duration_us != duration_us:
        raise MediaError("export_spec_mismatch", "The crop and export durations must match.", stage="framing")
    if framing not in (None, "auto_fill") or crop:
        return render_source(video_path, output_path, spec, source_start_us=start_us, framing=framing,
                             crop=crop, captions=captions, arcade_loop=arcade_loop, gain=gain)
    picture = picture_spec(spec, arcade_loop)
    mode, crop_x = "fit", None
    try:
        geometry = framing_geometry(metadata.video, picture, "fill")
        # New automatic clips fill the actual source panel. On ambiguous shots
        # the centered aperture stays still. Historical jobs keep their fit fallback.
        if framing == "auto_fill":
            mode = "fill"
        if geometry.scaled_width > picture.width:
            aperture = picture.width / geometry.scaled_width if framing == "auto_fill" else None
            avoid_faces = framing == "auto_fill" and captions is not None and captions.style.look == BIG_LOOK
            face_data = analyze_face_positions(video_path, duration, start_us, aperture, metadata=metadata,
                                               **({"caption_faces": True} if avoid_faces else {}),
                                               **({"clear_faces": True} if clear_faces and aperture else {}))
            rate = face_data.get("detection_rate", 0)
            if isinstance(rate, (int, float)) and math.isfinite(rate) and 0.5 <= rate <= 1:
                if face_data.get("mode") == "dynamic" and face_data.get("detections"):
                    crop_x = build_dynamic_crop_expression(face_data["detections"], geometry.scaled_width, picture.width)
                elif face_data.get("mode") == "static":
                    crop_x = cx_to_crop_x(face_data["median_cx"], geometry.scaled_width, picture.width)
                if crop_x is not None:
                    mode = "fill"
            if avoid_faces:
                captions = clear_of_faces(captions, picture.width, picture.height, spec.height,
                                          output_faces(face_data if crop_x is not None else {"faces": face_data.get("faces", ())},
                                                       geometry, picture))
    except (MediaError, ValueError, KeyError, TypeError):
        from app.core.observability import log_event
        log_event("face_framing_uncertain", code="invalid_positions")
    return render_source(video_path, output_path, spec, source_start_us=start_us, fit=mode,
                         crop_x=crop_x, captions=captions, arcade_loop=arcade_loop, gain=gain)
# import cv2
# import subprocess
# import os
# import statistics


# # ─────────────────────────────────────────────
# # MULTIPLE CASCADE CLASSIFIERS
# # Frontal default + alt2 catches more angles
# # Profile catches side-facing speakers
# # Upper body as last resort fallback
# # ─────────────────────────────────────────────

# CASCADE_FRONTAL_DEFAULT = cv2.CascadeClassifier(
#     cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
# )
# CASCADE_FRONTAL_ALT2 = cv2.CascadeClassifier(
#     cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
# )
# CASCADE_PROFILE = cv2.CascadeClassifier(
#     cv2.data.haarcascades + "haarcascade_profileface.xml"
# )
# CASCADE_UPPERBODY = cv2.CascadeClassifier(
#     cv2.data.haarcascades + "haarcascade_upperbody.xml"
# )


# def get_video_dimensions(video_path: str) -> tuple:
#     """Returns (width, height) using ffprobe."""
#     try:
#         result = subprocess.run([
#             "ffprobe", "-v", "error",
#             "-select_streams", "v:0",
#             "-show_entries", "stream=width,height",
#             "-of", "csv=p=0",
#             video_path,
#         ], capture_output=True, text=True, timeout=30)
#         parts = result.stdout.strip().split(",")
#         return int(parts[0]), int(parts[1])
#     except Exception:
#         return 1920, 1080


# def extract_frame(video_path: str, timestamp: float, output_path: str) -> bool:
#     """Extract a single frame at given timestamp."""
#     command = [
#         "ffmpeg", "-ss", str(timestamp),
#         "-i", video_path,
#         "-vframes", "1",
#         "-q:v", "2",
#         "-y", output_path,
#     ]
#     result = subprocess.run(command, capture_output=True, timeout=30)
#     return os.path.exists(output_path) and os.path.getsize(output_path) > 100


# def detect_subject_center(frame_path: str) -> dict | None:
#     """
#     Detects face or upper body in frame using multiple cascades.
#     Returns center x as fraction of frame width (0.0 to 1.0).
#     This makes it resolution-independent.

#     Priority: frontal face → alt2 face → profile face → upper body → None
#     """
#     img = cv2.imread(frame_path)
#     if img is None:
#         return None

#     height, width = img.shape[:2]
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#     # Enhance contrast to help detection in different lighting
#     gray = cv2.equalizeHist(gray)

#     def find_largest(cascade, scale=1.1, neighbors=4, min_size_ratio=0.05):
#         min_dim = int(min(width, height) * min_size_ratio)
#         detections = cascade.detectMultiScale(
#             gray,
#             scaleFactor=scale,
#             minNeighbors=neighbors,
#             minSize=(min_dim, min_dim),
#         )
#         if len(detections) == 0:
#             return None
#         largest = max(detections, key=lambda d: d[2] * d[3])
#         x, y, w, h = largest
#         return {
#             "cx_fraction": (x + w / 2) / width,
#             "cy_fraction": (y + h / 2) / height,
#             "size_fraction": (w * h) / (width * height),
#         }

#     # Try each cascade in priority order
#     result = (
#         find_largest(CASCADE_FRONTAL_ALT2, scale=1.1, neighbors=5) or
#         find_largest(CASCADE_FRONTAL_DEFAULT, scale=1.1, neighbors=4) or
#         find_largest(CASCADE_PROFILE, scale=1.1, neighbors=4) or
#         # Flip image for other profile direction
#         _detect_flipped_profile(gray, width, height) or
#         find_largest(CASCADE_UPPERBODY, scale=1.05, neighbors=3, min_size_ratio=0.1)
#     )

#     return result


# def _detect_flipped_profile(gray, width, height):
#     """Detect profile faces looking the other direction by flipping the image."""
#     flipped = cv2.flip(gray, 1)
#     detections = CASCADE_PROFILE.detectMultiScale(
#         flipped, scaleFactor=1.1, minNeighbors=4,
#         minSize=(int(min(width, height) * 0.05),) * 2,
#     )
#     if len(detections) == 0:
#         return None
#     largest = max(detections, key=lambda d: d[2] * d[3])
#     x, y, w, h = largest
#     # Un-flip the x coordinate
#     cx_flipped = (x + w / 2) / width
#     return {
#         "cx_fraction":   1.0 - cx_flipped,
#         "cy_fraction":   (y + h / 2) / height,
#         "size_fraction": (w * h) / (width * height),
#     }


# def remove_outliers_median(values: list) -> float:
#     """
#     Returns median of values after removing top/bottom 15% outliers.
#     Much more robust than mean for noisy face detection.
#     """
#     if not values:
#         return 0.5
#     if len(values) <= 2:
#         return statistics.median(values)

#     values_sorted = sorted(values)
#     trim = max(1, int(len(values_sorted) * 0.15))
#     trimmed = values_sorted[trim:-trim] if trim > 0 else values_sorted

#     return statistics.median(trimmed)


# def analyze_face_positions(video_path: str, clip_duration: float) -> dict:
#     """
#     Samples frames every 2 seconds across the clip.
#     Returns face position data with confidence score.
#     """
#     temp_dir = os.path.dirname(os.path.abspath(video_path))

#     # Sample every 2 seconds — much more reliable than 4 fixed points
#     sample_interval = 2.0
#     sample_times = []
#     t = 1.0
#     while t < clip_duration - 0.5:
#         sample_times.append(t)
#         t += sample_interval

#     if not sample_times:
#         sample_times = [clip_duration * 0.5]

#     print(f"Face detection: sampling {len(sample_times)} frames...")

#     # Collect detections with timestamps
#     detections = []

#     for i, timestamp in enumerate(sample_times):
#         frame_path = os.path.join(temp_dir, f"_face_frame_{i}.jpg")
#         try:
#             if extract_frame(video_path, timestamp, frame_path):
#                 result = detect_subject_center(frame_path)
#                 if result:
#                     detections.append({
#                         "time":        timestamp,
#                         "cx_fraction": result["cx_fraction"],
#                         "size":        result["size_fraction"],
#                     })
#         except Exception as e:
#             print(f"Frame {i} detection error: {e}")
#         finally:
#             if os.path.exists(frame_path):
#                 try:
#                     os.remove(frame_path)
#                 except Exception:
#                     pass

#     detection_rate = len(detections) / len(sample_times) if sample_times else 0
#     print(f"Face detection rate: {len(detections)}/{len(sample_times)} ({detection_rate:.0%})")

#     if not detections or detection_rate < 0.25:
#         print("Low detection rate — using center crop")
#         return {"mode": "center", "detection_rate": detection_rate}

#     # Get all cx fractions
#     cx_values = [d["cx_fraction"] for d in detections]

#     # Robust median position
#     median_cx = remove_outliers_median(cx_values)

#     # Check how much the face moves across the clip
#     cx_range = max(cx_values) - min(cx_values)

#     print(f"Face position: median={median_cx:.2f}, range={cx_range:.2f}, detections={len(detections)}")

#     # If face moves a lot, use dynamic crop
#     if cx_range > 0.20 and len(detections) >= 4:
#         return {
#             "mode":           "dynamic",
#             "detections":     detections,
#             "median_cx":      median_cx,
#             "cx_range":       cx_range,
#             "detection_rate": detection_rate,
#         }

#     return {
#         "mode":           "static",
#         "median_cx":      median_cx,
#         "detection_rate": detection_rate,
#     }


# def cx_to_crop_x(cx_fraction: float, scaled_width: int, target_width: int) -> int:
#     """
#     Convert face center fraction to FFmpeg crop x offset.
#     Adds safety margin toward center so face doesn't get clipped on movement.
#     """
#     face_x = cx_fraction * scaled_width

#     # Bias toward center by 15% — safety margin for movement
#     center_x    = scaled_width / 2
#     biased_x    = face_x * 0.85 + center_x * 0.15

#     crop_x = int(biased_x - target_width / 2)
#     crop_x = max(0, min(crop_x, scaled_width - target_width))
#     return crop_x


# def build_dynamic_crop_expression(detections: list, scaled_width: int,
#                                    target_width: int, scale_factor: float) -> str:
#     """
#     Builds a smooth FFmpeg crop x expression that follows face movement over time.
#     Uses linear interpolation between detected positions.
#     """
#     # Convert to crop_x positions
#     keyframes = []
#     for d in sorted(detections, key=lambda x: x["time"]):
#         cx_scaled = d["cx_fraction"] * scaled_width
#         # Bias toward center (safety margin)
#         center    = scaled_width / 2
#         cx_biased = cx_scaled * 0.85 + center * 0.15
#         crop_x    = max(0, min(int(cx_biased - target_width / 2),
#                                scaled_width - target_width))
#         keyframes.append({"t": d["time"], "x": crop_x})

#     if len(keyframes) == 1:
#         return str(keyframes[0]["x"])

#     # Build piecewise linear interpolation expression
#     # FFmpeg: if(lt(t, T1), lerp(x0, x1, (t-t0)/(t1-t0)), ...)
#     def lerp_segment(t0, x0, t1, x1):
#         dt = t1 - t0
#         if dt <= 0:
#             return str(x0)
#         return f"({x0}+({x1}-{x0})*(t-{t0})/{dt})"

#     # Build nested if expression
#     expr = str(keyframes[-1]["x"])  # Default to last position
#     for i in range(len(keyframes) - 2, -1, -1):
#         k0 = keyframes[i]
#         k1 = keyframes[i + 1]
#         segment = lerp_segment(k0["t"], k0["x"], k1["t"], k1["x"])
#         expr = f"if(between(t\\,{k0['t']}\\,{k1['t']})\\,{segment}\\,{expr})"

#     return expr


# def smart_crop_to_vertical(
#     video_path: str,
#     output_path: str,
#     start_time: float,
#     duration: float,
# ) -> str:
#     """
#     Main function — smart face-aware vertical crop.

#     Modes:
#     - static:  face barely moves → single optimal crop position
#     - dynamic: face moves a lot  → smooth following crop expression
#     - center:  no face detected  → safe center crop
#     """
#     os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

#     # Step 1: Extract raw clip for analysis
#     raw_path = output_path.replace(".mp4", "_raw_nocrop.mp4")
#     extract_command = [
#         "ffmpeg",
#         "-ss", str(start_time),
#         "-i", video_path,
#         "-t", str(duration),
#         "-c:v", "libx264",
#         "-preset", "ultrafast",
#         "-crf", "28",
#         "-pix_fmt", "yuv420p",
#         "-c:a", "aac",
#         "-avoid_negative_ts", "make_zero",
#         "-y", raw_path,
#     ]
#     result = subprocess.run(extract_command, capture_output=True, text=True, timeout=120)
#     if result.returncode != 0:
#         raise RuntimeError(f"Raw extraction failed:\n{result.stderr[-300:]}")

#     # Step 2: Analyze face positions
#     face_data = analyze_face_positions(raw_path, duration)

#     # Step 3: Get dimensions and calculate scale
#     input_width, input_height = get_video_dimensions(raw_path)
#     target_width  = 1080
#     target_height = 1920
#     scale_factor  = target_height / input_height
#     scaled_width  = int(input_width * scale_factor)
#     scaled_width  = scaled_width + (scaled_width % 2)  # Ensure even number

#     # Step 4: Build crop filter based on mode
#     mode = face_data.get("mode", "center")

#     if mode == "dynamic":
#         crop_x_expr = build_dynamic_crop_expression(
#             face_data["detections"], scaled_width, target_width, scale_factor
#         )
#         # Clamp expression to valid range
#         crop_x_expr = f"max(0\\,min({scaled_width - target_width}\\,{crop_x_expr}))"
#         vf_filter = (
#             f"scale={scaled_width}:{target_height},"
#             f"crop={target_width}:{target_height}:{crop_x_expr}:0"
#         )
#         print(f"Dynamic crop — face follows {len(face_data['detections'])} keyframes")

#     elif mode == "static":
#         crop_x = cx_to_crop_x(face_data["median_cx"], scaled_width, target_width)
#         vf_filter = (
#             f"scale={scaled_width}:{target_height},"
#             f"crop={target_width}:{target_height}:{crop_x}:0"
#         )
#         print(f"Static smart crop — face at {face_data['median_cx']:.2f}, crop_x={crop_x}")

#     else:
#         # Center crop fallback
#         crop_x = (scaled_width - target_width) // 2
#         vf_filter = (
#             f"scale={scaled_width}:{target_height},"
#             f"crop={target_width}:{target_height}:{crop_x}:0"
#         )
#         print(f"Center crop fallback — crop_x={crop_x}")

#     # Step 5: Apply crop
#     crop_command = [
#         "ffmpeg",
#         "-i", raw_path,
#         "-vf", vf_filter,
#         "-c:v", "libx264",
#         "-preset", "fast",
#         "-crf", "23",
#         "-pix_fmt", "yuv420p",
#         "-c:a", "aac",
#         "-b:a", "128k",
#         "-movflags", "+faststart",
#         "-avoid_negative_ts", "make_zero",
#         "-y", output_path,
#     ]
#     result = subprocess.run(crop_command, capture_output=True, text=True, timeout=300)

#     # Cleanup
#     if os.path.exists(raw_path):
#         try:
#             os.remove(raw_path)
#         except Exception:
#             pass

#     if result.returncode != 0:
#         raise RuntimeError(f"Crop failed:\n{result.stderr[-300:]}")

#     return output_path
# import cv2
# import subprocess
# import os
# import numpy as np


# # ─────────────────────────────────────────────
# # FACE DETECTION USING OPENCV
# # Uses Haar Cascade — free, no API needed
# # ─────────────────────────────────────────────

# # OpenCV's built-in face detector
# FACE_CASCADE = cv2.CascadeClassifier(
#     cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
# )


# def extract_frame(video_path: str, timestamp: float, output_path: str) -> bool:
#     """Extract a single frame from video at given timestamp."""
#     command = [
#         "ffmpeg",
#         "-ss", str(timestamp),
#         "-i", video_path,
#         "-vframes", "1",
#         "-q:v", "2",
#         "-y",
#         output_path,
#     ]
#     result = subprocess.run(command, capture_output=True, timeout=30)
#     return os.path.exists(output_path) and os.path.getsize(output_path) > 100


# def detect_face_position(frame_path: str) -> dict | None:
#     """
#     Detects the largest face in a frame.
#     Returns { cx, cy, x, y, w, h } — center x/y and bounding box.
#     Returns None if no face found.
#     """
#     img = cv2.imread(frame_path)
#     if img is None:
#         return None

#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     height, width = img.shape[:2]

#     faces = FACE_CASCADE.detectMultiScale(
#         gray,
#         scaleFactor=1.1,
#         minNeighbors=5,
#         minSize=(30, 30),
#     )

#     if len(faces) == 0:
#         return None

#     # Pick the largest face (most likely the main subject)
#     largest = max(faces, key=lambda f: f[2] * f[3])
#     x, y, w, h = largest

#     return {
#         "x":  int(x),
#         "y":  int(y),
#         "w":  int(w),
#         "h":  int(h),
#         "cx": int(x + w // 2),   # Face center x
#         "cy": int(y + h // 2),   # Face center y
#         "frame_width":  width,
#         "frame_height": height,
#     }


# def analyze_face_position(video_path: str, clip_duration: float) -> dict:
#     """
#     Samples multiple frames across the clip to find the average face position.
#     Sampling multiple frames handles cases where the speaker moves.
#     Returns crop position info.
#     """
#     # Sample at 4 points: 20%, 40%, 60%, 80% through the clip
#     sample_points = [0.2, 0.4, 0.6, 0.8]
#     face_cx_values = []

#     temp_dir = os.path.dirname(video_path)

#     for i, pct in enumerate(sample_points):
#         timestamp = clip_duration * pct
#         frame_path = os.path.join(temp_dir, f"_sample_frame_{i}.jpg")

#         try:
#             if extract_frame(video_path, timestamp, frame_path):
#                 face = detect_face_position(frame_path)
#                 if face:
#                     face_cx_values.append({
#                         "cx": face["cx"],
#                         "frame_width": face["frame_width"],
#                         "frame_height": face["frame_height"],
#                     })
#         except Exception as e:
#             print(f"Frame sampling error at {pct}: {e}")
#         finally:
#             if os.path.exists(frame_path):
#                 os.remove(frame_path)

#     if not face_cx_values:
#         print("No face detected in any sample frame — using center crop")
#         return {"mode": "center"}

#     # Average face center x across all samples
#     avg_cx = sum(f["cx"] for f in face_cx_values) / len(face_cx_values)
#     frame_width = face_cx_values[0]["frame_width"]
#     frame_height = face_cx_values[0]["frame_height"]

#     print(f"Face detected — average center x: {avg_cx:.0f} / {frame_width}")

#     return {
#         "mode":         "face",
#         "avg_cx":       avg_cx,
#         "frame_width":  frame_width,
#         "frame_height": frame_height,
#     }


# def calculate_crop_x(face_data: dict, input_width: int, output_width: int) -> int:
#     """
#     Calculates the x offset for cropping to keep the face centered.
#     Clamps to valid range so crop never goes out of frame.
#     """
#     if face_data["mode"] == "center":
#         # Fallback: center crop
#         return (input_width - output_width) // 2

#     # Scale face position to the actual video dimensions
#     scale = input_width / face_data["frame_width"]
#     face_x_scaled = face_data["avg_cx"] * scale

#     # Center the crop window on the face
#     crop_x = int(face_x_scaled - output_width // 2)

#     # Clamp so crop stays within frame
#     crop_x = max(0, min(crop_x, input_width - output_width))

#     return crop_x


# def get_video_dimensions(video_path: str) -> tuple[int, int]:
#     """Returns (width, height) of video using ffprobe."""
#     try:
#         result = subprocess.run([
#             "ffprobe", "-v", "error",
#             "-select_streams", "v:0",
#             "-show_entries", "stream=width,height",
#             "-of", "csv=p=0",
#             video_path,
#         ], capture_output=True, text=True, timeout=30)

#         parts = result.stdout.strip().split(",")
#         return int(parts[0]), int(parts[1])
#     except Exception:
#         return 1920, 1080  # Safe fallback


# def smart_crop_to_vertical(
#     video_path: str,
#     output_path: str,
#     start_time: float,
#     duration: float,
# ) -> str:
#     """
#     Main function — extracts a clip with smart face-centered vertical crop.
#     Falls back to center crop if no face detected.

#     Steps:
#     1. Extract raw clip first (no crop, fast)
#     2. Analyze face position in the raw clip
#     3. Apply smart crop based on face position
#     """
#     os.makedirs(os.path.dirname(output_path), exist_ok=True)

#     # Step 1: Extract raw clip without crop for analysis
#     raw_path = output_path.replace(".mp4", "_raw_nocrop.mp4")

#     extract_command = [
#         "ffmpeg",
#         "-ss", str(start_time),
#         "-i", video_path,
#         "-t", str(duration),
#         "-c:v", "libx264",
#         "-preset", "ultrafast",   # Fast — this is just for analysis
#         "-crf", "28",
#          "-pix_fmt", "yuv420p", 
#         "-c:a", "aac",
#         "-avoid_negative_ts", "make_zero",
#         "-y",
#         raw_path,
#     ]

#     result = subprocess.run(extract_command, capture_output=True, text=True, timeout=120)
#     if result.returncode != 0:
#         raise RuntimeError(f"Raw clip extraction failed:\n{result.stderr[-300:]}")

#     # Step 2: Analyze face position
#     face_data = analyze_face_position(raw_path, duration)

#     # Step 3: Get video dimensions
#     input_width, input_height = get_video_dimensions(raw_path)

#     # Target: 9:16 vertical (1080x1920)
#     target_width  = 1080
#     target_height = 1920

#     # Calculate scale factor to make height = 1920
#     scale_factor = target_height / input_height
#     scaled_width = int(input_width * scale_factor)

#     # Calculate face-aware crop x on the scaled video
#     # Scale face position to match scaled dimensions
#     if face_data["mode"] == "face":
#         face_data_scaled = {
#             "mode":        "face",
#             "avg_cx":      face_data["avg_cx"] * (scaled_width / face_data["frame_width"]),
#             "frame_width": scaled_width,
#         }
#     else:
#         face_data_scaled = {"mode": "center"}

#     crop_x = calculate_crop_x(face_data_scaled, scaled_width, target_width)

#     print(f"Smart crop — mode: {face_data['mode']}, crop_x: {crop_x}")

#     # Step 4: Apply scale + smart crop in one FFmpeg pass
#     vf_filter = f"scale={scaled_width}:{target_height},crop={target_width}:{target_height}:{crop_x}:0"

#     crop_command = [
#         "ffmpeg",
#         "-i", raw_path,
#         "-vf", vf_filter,
#         "-c:v", "libx264",
#         "-preset", "fast",
#         "-crf", "23",
#         "-pix_fmt", "yuv420p",
#         "-c:a", "aac",
#         "-b:a", "128k",
#         "-movflags", "+faststart",
#         "-avoid_negative_ts", "make_zero",
#         "-y",
#         output_path,
#     ]

#     result = subprocess.run(crop_command, capture_output=True, text=True, timeout=300)

#     # Clean up raw clip
#     if os.path.exists(raw_path):
#         os.remove(raw_path)

#     if result.returncode != 0:
#         raise RuntimeError(f"Smart crop failed:\n{result.stderr[-300:]}")

#     return output_path
