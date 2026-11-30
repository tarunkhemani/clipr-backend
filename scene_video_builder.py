from app.media.probe import binary as media_binary
import os
import subprocess
import concurrent.futures
from contextvars import copy_context
from app.core.settings import get_settings
from app.storage.resource_service import check_execution, current_execution
from stock_fetcher import fetch_best_video_for_scene
from image_generator import generate_ai_image, apply_ken_burns_effect, get_effect_for_scene


def get_duration(path: str) -> float:
    from app.media.probe import probe_media
    return probe_media(path).duration


def crop_and_trim_video(input_path: str, output_path: str, duration: float) -> bool:
    """Crop to 9:16 and trim to duration. Loops if too short."""
    try:
        from app.domain.export import ExportSpec
        from app.media.captions import seconds_us
        from app.media.export import render_source
        render_source(input_path, output_path, ExportSpec(duration_us=seconds_us(duration)),
                      loop=True, original_audio=False, fit="cover")
        return True
    except Exception as e:
        from app.core.observability import log_event
        log_event("scene_render_failed", cause=type(e).__name__, outcome="failed")
        return False


def create_black_video(output_path: str, duration: float):
    """Reserved for an intentional black scene; never an automatic fallback."""
    from app.domain.base import new_id
    from app.domain.timeline import Interval, Sequence, SequenceItem
    from app.media.captions import seconds_us
    from app.media.export import render_sequence
    duration_us = seconds_us(duration)
    sequence = Sequence(id=new_id(), duration_us=duration_us, items=[SequenceItem(id=new_id(), intentional_black=True,
                         timeline=Interval(start_us=0, end_us=duration_us))])
    return render_sequence(sequence, {}, output_path)


def _acquire_scene_asset(scene: dict, image_path: str, stock_path: str) -> dict:
    """Acquire validated originals; all geometry, motion and encoding happens later."""
    from app.media.errors import MediaError
    from app.media.probe import validate_image, validate_media
    if generate_ai_image(scene["visual_description"], image_path):
        width, height = validate_image(image_path)
        effect = get_effect_for_scene(int(scene["scene_id"]), scene.get("mood", "calm"))
        return {"path": image_path, "kind": "image", "effect": effect, "width": width, "height": height}
    if fetch_best_video_for_scene(scene, stock_path):
        validate_media(stock_path, required=("video",))
        return {"path": stock_path, "kind": "video", "loop": True}
    raise MediaError("scene_asset_failed", "No usable visual could be prepared for this scene.", stage="scene_assets", retryable=True)


def prepare_scene_asset(scene: dict, image_path: str, stock_path: str) -> dict:
    from app.storage.database import Database
    from app.storage.repository import Repository
    from app.storage.scene_asset_service import SceneAssetService
    execution = current_execution()
    database = None
    if execution is None:
        database = Database(get_settings().data_dir)
        database.upgrade()
        repository = Repository(database)
    else:
        repository = execution.service.repository
    try:
        return SceneAssetService(repository).create(scene, lambda: _acquire_scene_asset(scene, image_path, stock_path))
    finally:
        if database is not None:
            database.close()


def prepare_scene_video(scene: dict, output_path: str, work_dir: str) -> bool:
    """Compatibility entry point for one scene, without a lossy preparation pass."""
    from app.media.assets import AssetStore
    from app.media.captions import seconds_us
    with AssetStore().attempt() as attempt:
        asset = prepare_scene_asset(scene, attempt.path(".jpg"), attempt.path(".mp4"))
        concatenate_scenes([asset], output_path, durations_us=[seconds_us(scene["duration"])])
    return True


def prepare_scene_parallel(args):
    from app.media.errors import public_error
    scene, image_path, stock_path = args
    try:
        check_execution()
        asset = prepare_scene_asset(scene, image_path, stock_path)
        check_execution()
        return {"scene_id": scene["scene_id"], **asset, "status": "success"}
    except Exception as error:
        return {"scene_id": scene["scene_id"], "path": None, "status": "error", "error": public_error(error, "scene_assets")}


def scene_motion(duration_us, effect, width, height):
    """The existing slow zoom/pan as edit-relative rectangles, also used by previews."""
    from app.domain.timeline import CropKeyframe
    frames = duration_us * 30 / 1_000_000
    start_zoom = 1.4 if effect == "zoom_out" else 1.25 if effect.startswith("pan_") else 1.0
    end_zoom = (max(1.0, start_zoom - frames * .0008) if effect == "zoom_out" else
                min(1.4, start_zoom + frames * .0008) if effect == "zoom_in" else start_zoom)
    def region(zoom, time_us):
        size = 1 / zoom
        x = y = (1 - size) / 2
        if time_us:
            if effect == "pan_left":
                x = min(1 - size, x + frames * .4 / width)
            elif effect == "pan_right":
                x = max(0, x - frames * .4 / width)
            elif effect == "pan_up":
                y = min(1 - size, y + frames * .3 / height)
        return CropKeyframe(time_us=time_us, x=x, y=y, width=size, height=size)
    return [region(start_zoom, 0), region(end_zoom, duration_us - 1)] if duration_us > 1 else [region(start_zoom, 0)]


def concatenate_scenes(scene_videos: list, output_path: str, *, durations_us=None, audio_path=None,
                       captions=None, spec=None) -> str:
    from app.domain.base import new_id
    from app.domain.timeline import AudioItem, Interval, Sequence, SequenceItem
    from app.media.export import render_sequence
    from app.media.probe import probe_media
    from app.domain.export import ExportSpec
    if not scene_videos:
        raise ValueError("No scenes to concatenate")
    durations_us = durations_us if durations_us is not None else [
        probe_media(value["path"] if isinstance(value, dict) else value).duration_us for value in scene_videos]
    if len(durations_us) != len(scene_videos):
        raise ValueError("Each scene requires one explicit duration")
    paths, items, start, images, loops = {}, [], 0, set(), set()
    for value, duration in zip(scene_videos, durations_us):
        asset = value if isinstance(value, dict) else {"path": value, "kind": "video"}
        aid = new_id()
        paths[aid] = str(asset["path"])
        crop = []
        if asset["kind"] == "image":
            images.add(aid)
            crop = scene_motion(duration, asset["effect"], asset["width"], asset["height"])
        elif asset.get("loop"):
            loops.add(aid)
        items.append(SequenceItem(id=new_id(), asset_id=aid,
                                  source=None if aid in images else Interval(start_us=0, end_us=duration),
                                  timeline=Interval(start_us=start, end_us=start + duration),
                                  framing="manual" if crop else "fill", crop=crop))
        start += duration
    audio = []
    if audio_path is not None:
        aid = new_id()
        paths[aid] = str(audio_path)
        span = Interval(start_us=0, end_us=start)
        audio = [AudioItem(id=new_id(), asset_id=aid, source=span, timeline=span, role="narration")]
    spec = spec or ExportSpec(duration_us=start)
    sequence = Sequence(id=new_id(), width=spec.width, height=spec.height, frame_rate=spec.frame_rate,
                        duration_us=start, items=items, audio=audio, narration_required=audio_path is not None)
    return render_sequence(sequence, paths, output_path, spec=spec, captions=captions,
                           image_asset_ids=images, loop_asset_ids=loops)


def build_script_video(scenes: list, audio_path: str, work_dir: str, output_path: str, *, captions=None, spec=None) -> str:
    import math
    from app.media.assets import AssetStore
    from app.media.errors import MediaError
    from app.media.probe import probe_media
    from fractions import Fraction
    from app.domain.export import ExportSpec
    audio_duration_us = probe_media(audio_path, required=("audio",)).duration_us
    if (not scenes or len(scenes) > 64 or
            any(not math.isfinite(float(s["duration"])) or float(s["duration"]) <= 0 for s in scenes)):
        raise MediaError("invalid_scenes", "The scene plan has no valid positive durations.", stage="scene_assets")
    weights = [Fraction(str(s["duration"])) for s in scenes]
    total = sum(weights)
    # Immutable local copy. Narration-aligned scene timing is implemented in P12.
    planned, weight, start = [], Fraction(0), 0
    for index, (scene, fraction) in enumerate(zip(scenes, weights), 1):
        weight += fraction
        end = int(audio_duration_us * weight / total)
        planned.append({**scene, "scene_id": index, "duration_us": end - start, "duration": (end - start) / 1_000_000})
        start = end
    scenes = planned
    spec = spec or ExportSpec(duration_us=audio_duration_us)
    if spec.duration_us != audio_duration_us:
        raise MediaError("export_spec_mismatch", "The scene export must match narration duration.", stage="export")
    start = 0
    for scene in scenes:
        end = start + scene["duration_us"]
        if spec.frame_boundary(start) == spec.frame_boundary(end):
            raise MediaError("edit_shorter_than_frame", "A scene contains no output frame.", stage="export")
        start = end
    with AssetStore().attempt() as attempt:
        args = [(s, attempt.path(".jpg"), attempt.path(".mp4")) for s in scenes]
        execution = current_execution()
        settings = execution.service.settings if execution is not None else get_settings()
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(scenes), settings.scene_concurrency)) as executor:
            futures = [executor.submit(copy_context().run, prepare_scene_parallel, arg) for arg in args]
            results = [future.result() for future in futures]
        check_execution()
        failures = [r for r in results if r["status"] == "error"]
        if failures:
            from app.providers.retry import automatic, ProviderError
            from app.domain.records import ErrorDetail
            details = [ErrorDetail.model_validate(f["error"]) for f in failures]
            if all(automatic(detail) for detail in details):
                error = ProviderError(details[0].code, f"{len(failures)} scene(s) had transient provider failures.", stage="scene_assets", retryable=True,
                    retry_after_us=max((detail.retry_after_us or 0 for detail in details), default=0))
            else:
                permanent = next((detail for detail in details if not detail.retryable), details[0])
                error = ProviderError(permanent.code, permanent.message, stage="scene_assets", retryable=permanent.retryable,
                    retry_after_us=permanent.retry_after_us)
            error.items = failures
            raise error
        return concatenate_scenes(results, output_path, durations_us=[s["duration_us"] for s in scenes],
                                  audio_path=audio_path, captions=captions, spec=spec)
# import os
# import subprocess
# import random
# from stock_fetcher import fetch_best_video_for_scene
# from image_generator import generate_ai_image, apply_ken_burns_effect, get_effect_for_scene


# def prepare_scene_video(
#     scene:      dict,
#     output_path: str,
#     work_dir:   str,
# ) -> bool:
#     """
#     Gets the best video for a scene.
#     Order of attempts:
#     1. Stock footage (Pexels + Pixabay)
#     2. AI generated image + Ken Burns animation
#     3. Black fallback (last resort)
#     """
#     scene_id = scene["scene_id"]
#     duration = scene["duration"]
#     mood     = scene.get("mood", "calm")

#     print(f"Scene {scene_id}: '{scene['text'][:50]}...' ({duration:.1f}s)")

#     # Attempt 1: Stock footage
#     raw_stock = os.path.join(work_dir, f"scene_{scene_id}_stock_raw.mp4")
#     if fetch_best_video_for_scene(scene, raw_stock):
#         # Crop and trim stock footage to scene duration
#         cropped = crop_and_trim_video(raw_stock, output_path, duration)
#         if os.path.exists(raw_stock):
#             os.remove(raw_stock)
#         if cropped:
#             print(f"  Scene {scene_id}: stock footage ready")
#             return True

#     # Attempt 2: AI generated image + Ken Burns
#     print(f"  Scene {scene_id}: stock failed, generating AI image...")
#     ai_image  = os.path.join(work_dir, f"scene_{scene_id}_ai.jpg")
#     effect    = get_effect_for_scene(scene_id, mood)

#     if generate_ai_image(scene["visual_description"], ai_image):
#         if apply_ken_burns_effect(ai_image, output_path, duration, effect):
#             if os.path.exists(ai_image):
#                 os.remove(ai_image)
#             print(f"  Scene {scene_id}: AI image ready")
#             return True
#         if os.path.exists(ai_image):
#             os.remove(ai_image)

#     # Attempt 3: Black fallback
#     print(f"  Scene {scene_id}: using black fallback")
#     create_black_video(output_path, duration)
#     return True


# def crop_and_trim_video(
#     input_path:  str,
#     output_path: str,
#     duration:    float,
# ) -> bool:
#     """
#     Crops stock footage to 9:16 vertical and trims to required duration.
#     Loops if clip is shorter than needed.
#     """
#     try:
#         # Get actual duration
#         result = subprocess.run([
#             "ffprobe", "-v", "error",
#             "-show_entries", "format=duration",
#             "-of", "default=noprint_wrappers=1:nokey=1",
#             input_path,
#         ], capture_output=True, text=True, timeout=30)

#         actual_dur = float(result.stdout.strip())
#         loops      = max(1, int(duration / actual_dur) + 2) if actual_dur < duration else 1

#         command = [
#             "ffmpeg",
#             "-stream_loop", str(loops - 1),
#             "-i", input_path,
#             "-t", str(duration),
#             "-vf", "scale=-2:1920,crop=1080:1920",
#             "-c:v", "libx264",
#             "-preset", "fast",
#             "-crf", "23",
#             "-pix_fmt", "yuv420p",
#             "-an",
#             "-avoid_negative_ts", "make_zero",
#             "-y", output_path,
#         ]

#         r = subprocess.run(command, capture_output=True, text=True, timeout=120)
#         return r.returncode == 0 and os.path.exists(output_path)

#     except Exception as e:
#         print(f"Crop/trim error: {e}")
#         return False


# def create_black_video(output_path: str, duration: float):
#     """Create a black video as last resort fallback."""
#     subprocess.run([
#         "ffmpeg",
#         "-f", "lavfi", "-i", "color=c=black:s=1080x1920:r=30",
#         "-t", str(duration),
#         "-c:v", "libx264", "-pix_fmt", "yuv420p",
#         "-y", output_path,
#     ], capture_output=True, timeout=30)


# def concatenate_scenes_with_transitions(
#     scene_videos: list,
#     output_path:  str,
# ) -> str:
#     """
#     Concatenates scene videos with smooth crossfade transitions.
#     """
#     if len(scene_videos) == 1:
#         subprocess.run([
#             "ffmpeg", "-i", scene_videos[0],
#             "-c", "copy", "-y", output_path,
#         ], capture_output=True, timeout=60)
#         return output_path

#     # Write concat file
#     concat_file = output_path.replace(".mp4", "_concat.txt")
#     with open(concat_file, "w") as f:
#         for v in scene_videos:
#             f.write(f"file '{os.path.abspath(v)}'\n")

#     command = [
#         "ffmpeg",
#         "-f", "concat",
#         "-safe", "0",
#         "-i", concat_file,
#         "-c:v", "libx264",
#         "-preset", "fast",
#         "-crf", "23",
#         "-pix_fmt", "yuv420p",
#         "-y", output_path,
#     ]

#     result = subprocess.run(command, capture_output=True, text=True, timeout=300)

#     if os.path.exists(concat_file):
#         os.remove(concat_file)

#     if result.returncode != 0:
#         raise RuntimeError(f"Scene concatenation failed:\n{result.stderr[-300:]}")

#     return output_path


# def build_script_video(
#     scenes:     list,
#     audio_path: str,
#     work_dir:   str,
#     output_path: str,
# ) -> str:
#     """
#     Full pipeline:
#     1. Get video for each scene
#     2. Concatenate scenes
#     3. Add audio + captions
#     """
#     os.makedirs(work_dir, exist_ok=True)

#     # Step 1: Prepare each scene video
#     scene_video_paths = []
#     for scene in scenes:
#         scene_out = os.path.join(work_dir, f"scene_{scene['scene_id']}_final.mp4")
#         prepare_scene_video(scene, scene_out, work_dir)
#         scene_video_paths.append(scene_out)

#     print(f"All {len(scene_video_paths)} scenes ready. Concatenating...")

#     # Step 2: Concatenate
#     concat_out = os.path.join(work_dir, "scenes_concat.mp4")
#     concatenate_scenes_with_transitions(scene_video_paths, concat_out)

#     # Step 3: Add audio
#     final_with_audio = os.path.join(work_dir, "with_audio.mp4")
#     command = [
#         "ffmpeg",
#         "-i", concat_out,
#         "-i", audio_path,
#         "-map", "0:v",
#         "-map", "1:a",
#         "-c:v", "copy",
#         "-c:a", "aac",
#         "-b:a", "128k",
#         "-shortest",
#         "-avoid_negative_ts", "make_zero",
#         "-y", final_with_audio,
#     ]
#     result = subprocess.run(command, capture_output=True, text=True, timeout=300)
#     if result.returncode != 0:
#         raise RuntimeError(f"Audio add failed:\n{result.stderr[-300:]}")

#     # Cleanup scene files
#     for p in scene_video_paths + [concat_out]:
#         if os.path.exists(p):
#             try:
#                 os.remove(p)
#             except Exception:
#                 pass

#     return final_with_audio
