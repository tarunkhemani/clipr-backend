from app.media.probe import binary as media_binary
import os
import subprocess
import shutil
import math
from app.media.assets import AssetStore, safe_id
from app.media.arcade_split import loop_identity, picture_spec
from app.media.errors import MediaError, public_error
from app.media.probe import probe_media, validate_media
from app.media.render import render_media


def validate_file(file_path: str, min_size_bytes: int = 44) -> bool:
    try:
        validate_media(file_path)
        return True
    except Exception:
        return False


def get_video_duration(video_path: str) -> float:
    return probe_media(video_path).duration


def split_segments_into_chunks(segments: list, words_per_chunk: int = 4) -> list:
    """Legacy name: coarse phrases keep their entire measured interval."""
    return [dict(segment) for segment in segments]


def extract_clip(
    video_path: str,
    start_time: float,
    end_time:   float,
    output_path: str,
    vertical:   bool = True,
    *, framing=None, crop=(), captions=None, spec=None, shot_layouts=(), arcade_loop=None, clear_faces=False, gain=1.0,
) -> str:
    from face_crop import smart_crop_to_vertical
    metadata = probe_media(video_path, required=("video",))
    if not all(math.isfinite(t) for t in (start_time, end_time)) or not 0 <= start_time < end_time <= metadata.duration:
        raise MediaError("invalid_clip_bounds", "The clip interval is outside the source video.", stage="clip_render")
    from app.media.captions import seconds_us
    from app.domain.export import ExportSpec
    from app.media.export import render_source
    start_us, end_us = seconds_us(start_time), seconds_us(end_time)
    duration = (end_us - start_us) / 1_000_000

    if vertical and shot_layouts:
        return render_source(video_path, output_path, spec or ExportSpec(duration_us=end_us - start_us),
                             source_start_us=start_us, captions=captions, shot_layouts=shot_layouts,
                             framing=framing or "fit", crop=crop, arcade_loop=arcade_loop, gain=gain)
    if vertical:
        return smart_crop_to_vertical(
            video_path=video_path,
            output_path=output_path,
            start_time=start_us / 1_000_000,
            duration=duration,
            framing=framing or ("fit" if arcade_loop else None),
            crop=crop,
            captions=captions,
            spec=spec,
            arcade_loop=arcade_loop,
            **({"gain": gain} if gain != 1 else {}),
            **({"clear_faces": True} if clear_faces else {}),
        )
    return render_source(video_path, output_path, spec or ExportSpec(width=1920, height=1080, duration_us=end_us - start_us),
                         source_start_us=start_us, fit="contain", framing=framing, crop=crop, captions=captions, gain=gain)


def add_captions_to_clip(clip_path: str, segments: list, start_time: float,
                         end_time: float, output_path: str) -> str:
    from caption_renderer import burn_captions
    from app.media.captions import seconds_us, track_from_entries
    start_us, end_us = seconds_us(start_time), seconds_us(end_time)
    entries = getattr(segments, "caption_entries", segments)
    track = track_from_entries(entries, end_us - start_us, source_start_us=start_us)
    return burn_captions(clip_path, track, output_path)


def process_all_clips(video_path: str, clips_data: list, segments: list, output_dir: str, unique_id: str,
                      add_captions: bool = True, **options) -> list:
    return list(iter_clips(video_path, clips_data, segments, output_dir, unique_id, add_captions, **options))


def iter_clips(video_path: str, clips_data: list, segments: list, output_dir: str, unique_id: str,
               add_captions: bool = True, *, clip_numbers=None, layouts=None, fit_caption_band=True,
               fill_frame=True, arcade_loop="bundled", caption_look="classic", shot_crop=False,
               fast_encode=False, even_loudness=False, trim_subtitles=False, beside_faces=False):
    from app.media.ass_captions import left_out_captions
    from app.media.export import EXPORT_VALIDATOR_VERSION
    from app.media.render_capture import relocated_render, render_validation
    from app.storage.resource_service import check_execution
    # A job passes its captured identity or None for a clip-only render.
    if arcade_loop == "bundled":
        arcade_loop = loop_identity()
    # Only the worker supplies server-assigned numbers. Keep caller data out of filenames.
    if clip_numbers is None:
        clip_numbers = range(1, len(clips_data) + 1)
    elif (len(clip_numbers) != len(clips_data) or any(type(num) is not int or not 1 <= num <= 1000 for num in clip_numbers)
          or len(set(clip_numbers)) != len(clip_numbers)):
        raise MediaError("invalid_clip_numbers", "The render items require distinct server clip numbers.", stage="clip_render")
    store = AssetStore()
    store.check(output_dir)
    safe_id(unique_id)
    metadata = probe_media(video_path, required=("video",))
    required = ("video", "audio") if metadata.audio else ("video",)
    for clip_num, clip in zip(clip_numbers, clips_data):
        check_execution()
        item = {**clip, "clip_number": clip_num}
        try:
            framing_options = {}
            if layouts and layouts.get(clip_num):
                framing_options = {"shot_layouts": layouts[clip_num]}
            elif fill_frame:
                # Finished jobs keep the crop they were made with, so the better detector follows the newer look.
                framing_options = {"framing": "auto_fill", **({"clear_faces": True} if caption_look == "big-yellow" else {})}
            elif arcade_loop or clip.get("selection_method") in {"transcript_draft", "model_shortlist", "model_transcript"}:
                framing_options = {"framing": "fit"}
            if arcade_loop:
                framing_options["arcade_loop"] = arcade_loop
            start, end = float(clip["start_time"]), float(clip["end_time"])
            final_path = os.path.join(output_dir, f"{unique_id}_clip{clip_num}.mp4")
            with store.attempt() as attempt:
                rendered = attempt.path(".mp4")
                track = None
                if add_captions:
                    from app.domain.export import ExportSpec
                    from app.domain.timeline import caption_style_for
                    from app.media.captions import captions_for_fit_clip, fit_clip_phrases, seconds_us, track_from_entries
                    start_us, end_us = seconds_us(start), seconds_us(end)
                    track = track_from_entries(getattr(segments, "caption_entries", segments),
                                               end_us - start_us, source_start_us=start_us,
                                               style=caption_style_for(caption_look))
                    full = ExportSpec(duration_us=end_us - start_us)
                    canvas = picture_spec(full, arcade_loop)
                    if (arcade_loop or fit_caption_band) and framing_options.get("framing") == "fit":
                        track = captions_for_fit_clip(track, metadata.video, canvas, canvas_height=full.height)
                    else:
                        track = fit_clip_phrases(track, canvas.width, canvas.height)
                if shot_crop and framing_options.get("framing") == "auto_fill":
                    from app.domain.base import new_id
                    from app.domain.export import ExportSpec
                    from app.media.big_captions import clear_of_faces
                    from app.media.captions import seconds_us
                    from app.media.clip_framing import crowded_halves, marked_items, plan_clip_framing
                    from app.media.export import layout_item
                    from app.worker.versions import DARK_CUTS_CROP_VERSION, EARLIER_SHOT_CROP_VERSION, SHOT_CROP_VERSION
                    start_us, full = seconds_us(start), ExportSpec(duration_us=seconds_us(end) - seconds_us(start))
                    canvas = picture_spec(full, arcade_loop)
                    planned = plan_clip_framing(video_path, start_us, canvas, metadata=metadata,
                                                both_sides=shot_crop != EARLIER_SHOT_CROP_VERSION,
                                                dark_cuts=shot_crop in (True, SHOT_CROP_VERSION, DARK_CUTS_CROP_VERSION),
                                                still_people=shot_crop in (True, SHOT_CROP_VERSION), trim_subtitles=trim_subtitles,
                                                # Gameplay can be switched on or off later, and the other picture has its own best crop.
                                                other=picture_spec(full, not arcade_loop),
                                                narrow=beside_faces and track is not None)
                    if planned:
                        layouts_by_shot, faces = planned
                        item["shot_people"] = [{"source": layout["source"], "people": layout.get("people", []),
                                                **{key: layout.get("instead", layout)[key] for key in ("marks",) if key in layout.get("instead", layout)},
                                                **{key: layout[key] for key in ("other", "kept") if key in layout}}
                                               for layout in layouts_by_shot]
                        framing_options = {**({"arcade_loop": arcade_loop} if arcade_loop else {}), "shot_layouts": layouts_by_shot}
                        if track is not None:
                            track = clear_of_faces(track, canvas.width, canvas.height, full.height, faces)
                            asset_id = new_id()
                            items = [layout_item(layout, asset_id, start_us) for layout in layouts_by_shot]
                            for number in crowded_halves(items, track, metadata.video, canvas, full.height):
                                layouts_by_shot[number] = layouts_by_shot[number]["instead"]
                            if beside_faces:
                                items = [layout_item(layout, asset_id, start_us) for layout in layouts_by_shot]
                                for layout, shown in zip(layouts_by_shot, marked_items(items, item["shot_people"], track, metadata.video, canvas, full.height)):
                                    if not shown.panels:
                                        layout["beside"] = [region.model_dump() for region in shown.protected_regions]
                if fast_encode:
                    from app.domain.export import NEW_CLIP_ENCODING, ExportSpec
                    from app.media.captions import seconds_us
                    framing_options["spec"] = ExportSpec(duration_us=seconds_us(end) - seconds_us(start), **NEW_CLIP_ENCODING)
                if even_loudness and metadata.audio:
                    from app.media.captions import seconds_us
                    from app.media.loudness import clip_gain
                    framing_options["gain"] = clip_gain(video_path, metadata.audio, seconds_us(start), seconds_us(end) - seconds_us(start))
                if add_captions:
                    extract_clip(video_path, start, end, rendered, vertical=True, captions=track, **framing_options)
                else:
                    extract_clip(video_path, start, end, rendered, vertical=True, **framing_options)
                checked = render_validation(rendered, EXPORT_VALIDATOR_VERSION, required=required)
                validate = checked.verify if checked else lambda path: validate_media(path, required=required)
                store.publish(attempt, rendered, final_path, validate=validate, inputs=(video_path,))
            duration = (clip["end_us"] - clip["start_us"]) / 1_000_000 if "recommendation" in clip else end - start
            relocated_render(rendered, final_path, keep_validation=checked is not None)
            result = {**item, "duration": duration, "output_path": final_path,
                      "filename": os.path.basename(final_path), "status": "success"}
            if track is not None and (left_out := left_out_captions(track)):
                result["captions_left_out"] = left_out
        except Exception as error:
            detail = public_error(error, "clip_render")
            result = {**item, "output_path": None, "filename": None, "status": "error",
                      "error": detail["message"], "error_detail": detail}
        yield result
# import os
# import subprocess
# import shutil


# # ─────────────────────────────────────────────
# # SAFE VIDEO PROBING (using ffprobe, NOT moviepy reader)
# # Avoids the "Duration: N/A" crash from Bug 1 in ShortGPT
# # ─────────────────────────────────────────────

# def get_video_duration(video_path: str) -> float:
#     """
#     Uses ffprobe directly to get video duration.
#     Never uses MoviePy's reader — avoids the FFmpeg metadata parsing bug.
#     Falls back to 60.0 seconds if probing fails.
#     """
#     try:
#         command = [
#             "ffprobe",
#             "-v", "error",
#             "-show_entries", "format=duration",
#             "-of", "default=noprint_wrappers=1:nokey=1",
#             video_path,
#         ]
#         result = subprocess.run(command, capture_output=True, text=True, timeout=30)
#         duration = float(result.stdout.strip())
#         return duration
#     except Exception:
#         print("Warning: ffprobe could not read duration. Using 60.0s fallback.")
#         return 60.0


# def validate_file(file_path: str, min_size_bytes: int = 44) -> bool:
#     """
#     Validates a file exists and is not a ghost/empty file.
#     min_size_bytes=44 matches the ShortGPT patch (blank WAV header size).
#     Protects against Windows pipe interruption bug.
#     """
#     try:
#         return os.path.exists(file_path) and os.path.getsize(file_path) > min_size_bytes
#     except Exception:
#         return False

# def extract_clip(
#     video_path: str,
#     start_time: float,
#     end_time: float,
#     output_path: str,
#     vertical: bool = True,
# ) -> str:
#     from face_crop import smart_crop_to_vertical

#     os.makedirs(os.path.dirname(output_path), exist_ok=True)
#     duration = max(0.1, end_time - start_time)

#     if vertical:
#         # Use smart face-aware crop instead of blind center crop
#         return smart_crop_to_vertical(
#             video_path=video_path,
#             output_path=output_path,
#             start_time=start_time,
#             duration=duration,
#         )
#     else:
#         # Horizontal — just scale
#         command = [
#             "ffmpeg",
#             "-ss", str(start_time),
#             "-i", video_path,
#             "-t", str(duration),
#             "-vf", "scale=1920:-2",
#             "-c:v", "libx264",
#             "-preset", "fast",
#             "-crf", "23",
#              "-pix_fmt", "yuv420p",
#             "-c:a", "aac",
#             "-b:a", "128k",
#             "-movflags", "+faststart",
#             "-avoid_negative_ts", "make_zero",
#             "-y",
#             output_path,
#         ]
#         result = subprocess.run(command, capture_output=True, text=True, timeout=300)
#         if result.returncode != 0:
#             raise RuntimeError(f"FFmpeg failed:\n{result.stderr[-500:]}")
#         if not validate_file(output_path, min_size_bytes=1000):
#             raise RuntimeError("Clip extraction produced an empty file.")
#         return output_path
# # def extract_clip(
# #     video_path: str,
# #     start_time: float,
# #     end_time: float,
# #     output_path: str,
# #     vertical: bool = True,
# # ) -> str:
# #     """
# #     Extracts a clip from a video between start_time and end_time.
# #     Crops to 9:16 vertical format if vertical=True.
# #     Uses subprocess directly — never MoviePy reader.
# #     """
# #     os.makedirs(os.path.dirname(output_path), exist_ok=True)

# #     # Safety clamp duration always positive
# #     duration = max(0.1, end_time - start_time)

# #     if vertical:
# #         vf_filter = "scale=-2:1920,crop=1080:1920"
# #     else:
# #         vf_filter = "scale=1920:-2"

# #     command = [
# #         "ffmpeg",
# #         "-ss", str(start_time),
# #         "-i", video_path,
# #         "-t", str(duration),
# #         "-vf", vf_filter,
# #         "-c:v", "libx264",
# #         "-preset", "fast",
# #         "-crf", "23",
# #         "-c:a", "aac",
# #         "-b:a", "128k",
# #         "-movflags", "+faststart",
# #         "-avoid_negative_ts", "make_zero",
# #         "-y",
# #         output_path,
# #     ]

# #     result = subprocess.run(command, capture_output=True, text=True, timeout=300)

# #     if result.returncode != 0:
# #         raise RuntimeError(f"FFmpeg clip extraction failed:\n{result.stderr[-500:]}")

# #     if not validate_file(output_path, min_size_bytes=1000):
# #         raise RuntimeError(f"Clip extraction produced an empty or corrupt file: {output_path}")

# #     return output_path
# def split_segments_into_chunks(segments: list, words_per_chunk: int = 4) -> list:
#     """
#     Breaks sentence-level segments into smaller word chunks.
#     Distributes timing evenly so captions change more frequently.
#     """
#     chunks = []

#     for seg in segments:
#         words = seg["text"].strip().split()
#         if not words:
#             continue

#         seg_duration = seg["end"] - seg["start"]
#         time_per_word = seg_duration / len(words)

#         # Split into groups of words_per_chunk
#         i = 0
#         while i < len(words):
#             chunk_words = words[i:i + words_per_chunk]
#             chunk_start = seg["start"] + (i * time_per_word)
#             chunk_end   = seg["start"] + ((i + len(chunk_words)) * time_per_word)

#             chunks.append({
#                 "start": round(chunk_start, 3),
#                 "end":   round(chunk_end, 3),
#                 "text":  " ".join(chunk_words),
#             })
#             i += words_per_chunk

#     return chunks
# def add_captions_to_clip(
#     clip_path:  str,
#     segments:   list,
#     start_time: float,
#     end_time:   float,
#     output_path: str,
# ) -> str:
#     from caption_renderer import (
#         build_caption_chunks_from_words,
#         create_caption_overlay_video,
#         composite_captions_onto_video,
#     )
#     from clipper import split_segments_into_chunks

#     # Filter and retime segments
#     clip_segments = []
#     for seg in segments:
#         if seg["end"] > start_time and seg["start"] < end_time:
#             clip_segments.append({
#                 "start": round(max(0.0, seg["start"] - start_time), 3),
#                 "end":   round(min(end_time - start_time, seg["end"] - start_time), 3),
#                 "text":  seg["text"],
#             })

#     if not clip_segments:
#         shutil.copy2(clip_path, output_path)
#         return output_path

#     # Break into 4-word chunks
#     word_chunks = split_segments_into_chunks(clip_segments, words_per_chunk=4)

#     # Convert to highlight format
#     caption_chunks = [
#         {"text": c["text"], "highlight_word": None,
#          "start": c["start"], "end": c["end"]}
#         for c in word_chunks
#     ]

#     if not caption_chunks:
#         shutil.copy2(clip_path, output_path)
#         return output_path

#     duration      = end_time - start_time
#     cap_video     = output_path.replace(".mp4", "_captions_overlay.mp4")
#     composited    = output_path.replace(".mp4", "_composited.mp4")

#     try:
#         create_caption_overlay_video(
#             caption_chunks, duration, cap_video, fps=15, mode="chunk"
#         )
#         composite_captions_onto_video(clip_path, cap_video, composited)

#         if validate_file(composited, min_size_bytes=1000):
#             if os.path.exists(output_path):
#                 os.remove(output_path)
#             os.rename(composited, output_path)
#         else:
#             shutil.copy2(clip_path, output_path)

#     except Exception as e:
#         print(f"Beautiful captions failed ({e}), using drawtext fallback")
#         shutil.copy2(clip_path, output_path)
#     finally:
#         for f in [cap_video, composited]:
#             if os.path.exists(f):
#                 try:
#                     os.remove(f)
#                 except Exception:
#                     pass

#     return output_path
# # def add_captions_to_clip(
# #     clip_path: str,
# #     segments: list[dict],
# #     start_time: float,
# #     end_time: float,
# #     output_path: str,
# # ) -> str:
# #     # Filter segments that fall within this clip
# #     clip_segments = []
# #     for seg in segments:
# #         if seg["end"] > start_time and seg["start"] < end_time:
# #             clip_segments.append({
# #                 "start": round(max(0.0, seg["start"] - start_time), 3),
# #                 "end":   round(min(end_time - start_time, seg["end"] - start_time), 3),
# #                 "text":  seg["text"],
# #             })

# #     if not clip_segments:
# #         shutil.copy2(clip_path, output_path)
# #         return output_path

# #     # Break into smaller chunks so captions change frequently
# #     chunks = split_segments_into_chunks(clip_segments, words_per_chunk=4)

# #     drawtext_filters = []
# #     for seg in chunks:        # ← now iterating chunks, not clip_segments
# #         if seg["end"] <= seg["start"]:
# #             continue

# #         text = (
# #             seg["text"]
# #             .replace("\\", "")
# #             .replace("'",  "")
# #             .replace('"',  "")
# #             .replace(":",  " ")
# #             .replace(",",  " ")
# #             .replace("[",  "")
# #             .replace("]",  "")
# #             .replace("%",  "")
# #         )
# #         if not text.strip():
# #             continue

# #         # Already 4 words max so no need to wrap into multiple lines
# #         drawtext_filters.append(
# #             f"drawtext="
# #             f"text='{text}':"
# #             f"fontsize=38:"
# #             f"fontcolor=white:"
# #             f"bordercolor=black:"
# #             f"borderw=3:"
# #             f"x=(w-text_w)/2:"
# #             f"y=h-text_h-160:"
# #             f"fix_bounds=1:"
# #             f"enable='between(t,{seg['start']},{seg['end']})'"
# #         )

# #     if not drawtext_filters:
# #         shutil.copy2(clip_path, output_path)
# #         return output_path

# #     command = [
# #         "ffmpeg",
# #         "-i", clip_path,
# #         "-vf", ",".join(drawtext_filters),
# #         "-c:v", "libx264",
# #         "-preset", "fast",
# #         "-crf", "23",
# #         "-c:a", "copy",
# #         "-y",
# #         output_path,
# #     ]

# #     result = subprocess.run(command, capture_output=True, text=True, timeout=300)

# #     if result.returncode != 0 or not validate_file(output_path, min_size_bytes=1000):
# #         print(f"Warning: Caption burn failed. Returning clip without captions.")
# #         shutil.copy2(clip_path, output_path)

# #     return output_path
# # def add_captions_to_clip(
# #     clip_path: str,
# #     segments: list[dict],
# #     start_time: float,
# #     end_time: float,
# #     output_path: str,
# # ) -> str:
# #     clip_segments = []
# #     for seg in segments:
# #         if seg["end"] > start_time and seg["start"] < end_time:
# #             clip_segments.append({
# #                 "start": round(max(0.0, seg["start"] - start_time), 3),
# #                 "end":   round(min(end_time - start_time, seg["end"] - start_time), 3),
# #                 "text":  seg["text"],
# #             })

# #     if not clip_segments:
# #         shutil.copy2(clip_path, output_path)
# #         return output_path

# #     drawtext_filters = []
# #     for seg in clip_segments:
# #         if seg["end"] <= seg["start"]:
# #             continue

# #         text = (
# #             seg["text"]
# #             .replace("\\", "")
# #             .replace("'",  "")
# #             .replace('"',  "")
# #             .replace(":",  " ")
# #             .replace(",",  " ")
# #             .replace("[",  "")
# #             .replace("]",  "")
# #             .replace("%",  "")
# #         )
# #         if not text.strip():
# #             continue

# #         # Max 5 words per line, 2 lines max — fits 1080px width at fontsize 44
# #         words = text.split()
# #         lines = []
# #         line  = []
# #         for word in words:
# #             line.append(word)
# #             if len(line) >= 4:
# #                 lines.append(" ".join(line))
# #                 line = []
# #         if line:
# #             lines.append(" ".join(line))
# #         # Cap at 2 lines so text never overflows vertically
# #         lines = lines[:2]
# #         wrapped = "\\n".join(lines)

# #         drawtext_filters.append(
# #             f"drawtext="
# #             f"text='{wrapped}':"
# #             f"fontsize=38:"
# #             f"fontcolor=white:"
# #             f"bordercolor=black:"
# #             f"borderw=3:"
# #             f"x=(w-text_w)/2:"
# #             f"y=h-text_h-160:"
# #             f"fix_bounds=1:"
# #             f"enable='between(t,{seg['start']},{seg['end']})'"
# #         )

# #     if not drawtext_filters:
# #         shutil.copy2(clip_path, output_path)
# #         return output_path

# #     command = [
# #         "ffmpeg",
# #         "-i", clip_path,
# #         "-vf", ",".join(drawtext_filters),
# #         "-c:v", "libx264",
# #         "-preset", "fast",
# #         "-crf", "23",
# #         "-c:a", "copy",
# #         "-y",
# #         output_path,
# #     ]

# #     result = subprocess.run(command, capture_output=True, text=True, timeout=300)

# #     if result.returncode != 0 or not validate_file(output_path, min_size_bytes=1000):
# #         print(f"Warning: Caption burn failed. Returning clip without captions.")
# #         shutil.copy2(clip_path, output_path)

# #     return output_path
# # def add_captions_to_clip(
# #     clip_path: str,
# #     segments: list[dict],
# #     start_time: float,
# #     end_time: float,
# #     output_path: str,
# # ) -> str:
# #     """
# #     Burns captions into a clip using FFmpeg drawtext.
# #     Falls back to returning the uncaptioned clip if anything goes wrong.
# #     """
# #     clip_segments = []
# #     for seg in segments:
# #         seg_start = seg["start"]
# #         seg_end = seg["end"]

# #         if seg_end > start_time and seg_start < end_time:
# #             clip_segments.append({
# #                 "start": round(max(0.0, seg_start - start_time), 3),
# #                 "end": round(min(end_time - start_time, seg_end - start_time), 3),
# #                 "text": seg["text"],
# #             })

# #     if not clip_segments:
# #         shutil.copy2(clip_path, output_path)
# #         return output_path

# #     drawtext_filters = []
# #     for seg in clip_segments:
# #         if seg["end"] <= seg["start"]:
# #             continue

# #         text = (
# #             seg["text"]
# #             .replace("\\", "\\\\")
# #             .replace("'", "\u2019")
# #             .replace(":", "\\:")
# #             .replace(",", "\\,")
# #             .replace("[", "\\[")
# #             .replace("]", "\\]")
# #         )

# #         words = text.split()
# #         lines = []
# #         current_line = []
# #         for word in words:
# #             current_line.append(word)
# #             if len(current_line) >= 6:
# #                 lines.append(" ".join(current_line))
# #                 current_line = []
# #         if current_line:
# #             lines.append(" ".join(current_line))
# #         wrapped = "\\n".join(lines)

# #         drawtext_filters.append(
# #             f"drawtext="
# #             f"text='{wrapped}':"
# #             f"fontsize=52:"
# #             f"fontcolor=white:"
# #             f"bordercolor=black:"
# #             f"borderw=3:"
# #             f"x=(w-text_w)/2:"
# #             f"y=h-text_h-150:"
# #             f"enable='between(t,{seg['start']},{seg['end']})'"
# #         )

# #     if not drawtext_filters:
# #         shutil.copy2(clip_path, output_path)
# #         return output_path

# #     vf = ",".join(drawtext_filters)

# #     command = [
# #         "ffmpeg",
# #         "-i", clip_path,
# #         "-vf", vf,
# #         "-c:v", "libx264",
# #         "-preset", "fast",
# #         "-crf", "23",
# #         "-c:a", "copy",
# #         "-y",
# #         output_path,
# #     ]

# #     result = subprocess.run(command, capture_output=True, text=True, timeout=300)

# #     if result.returncode != 0 or not validate_file(output_path, min_size_bytes=1000):
# #         print(f"Warning: Caption burn failed. Returning clip without captions.")
# #         shutil.copy2(clip_path, output_path)

# #     return output_path


# def process_all_clips(
#     video_path: str,
#     clips_data: list[dict],
#     segments: list[dict],
#     output_dir: str,
#     unique_id: str,
#     add_captions: bool = True,
# ) -> list[dict]:
#     """
#     Processes all viral clips: extracts, crops to 9:16, burns captions.
#     Validates every file before and after processing (Windows pipe bug protection).
#     """
#     os.makedirs(output_dir, exist_ok=True)

#     if not validate_file(video_path, min_size_bytes=10000):
#         raise RuntimeError(f"Source video is missing or corrupt: {video_path}")

#     processed_clips = []

#     for clip in clips_data:
#         clip_num = clip["clip_number"]
#         start = max(0.0, float(clip["start_time"]))
#         end = max(start + 1.0, float(clip["end_time"]))

#         raw_clip_path = os.path.join(output_dir, f"{unique_id}_clip{clip_num}_raw.mp4")
#         final_clip_path = os.path.join(output_dir, f"{unique_id}_clip{clip_num}.mp4")

#         try:
#             print(f"Processing clip {clip_num}: {start:.1f}s to {end:.1f}s")

#             extract_clip(video_path, start, end, raw_clip_path, vertical=True)

#             if not validate_file(raw_clip_path, min_size_bytes=1000):
#                 raise RuntimeError("Raw clip extraction produced empty file.")

#             if add_captions:
#                 add_captions_to_clip(raw_clip_path, segments, start, end, final_clip_path)
#                 if os.path.exists(raw_clip_path) and raw_clip_path != final_clip_path:
#                     os.remove(raw_clip_path)
#             else:
#                 os.rename(raw_clip_path, final_clip_path)

#             if not validate_file(final_clip_path, min_size_bytes=1000):
#                 raise RuntimeError("Final clip is empty after processing.")

#             print(f"Clip {clip_num} done.")

#             processed_clips.append({
#                 **clip,
#                 "output_path": final_clip_path,
#                 "filename": os.path.basename(final_clip_path),
#                 "status": "success",
#             })

#         except Exception as e:
#             print(f"Clip {clip_num} failed: {e}")

#             for path in [raw_clip_path, final_clip_path]:
#                 if os.path.exists(path):
#                     try:
#                         os.remove(path)
#                     except Exception:
#                         pass

#             processed_clips.append({
#                 **clip,
#                 "output_path": None,
#                 "filename": None,
#                 "status": "error",
#                 "error": str(e),
#             })

#     return processed_clips
