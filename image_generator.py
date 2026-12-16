from app.core.settings import get_settings
from app.media.probe import binary as media_binary
import os
import subprocess
import requests
import urllib.parse
import time
from app.providers.usage import request_with_retry
from app.providers.retry import ProviderError
from app.providers.http import response_file, transport_timeout
from app.storage.repository import StoreError


def generate_ai_image(description: str, output_path: str,
                      width: int = 1080, height: int = 1920) -> bool:
    """
    Generates AI image using Pollinations (free, no API key).
    Adds cinematic style modifiers for better visual quality.
    """
    try:
        # Add cinematic style descriptors for better results
        style_suffix = (
            ", cinematic photography, professional lighting, "
            "8K quality, highly detailed, dramatic composition, "
            "vertical portrait format"
        )
        clean = description.replace("\n", " ").strip()
        clean = " ".join(clean.split()[:25])  # Max 25 words from description
        full_prompt = clean + style_suffix

        encoded = urllib.parse.quote(full_prompt)
        model = urllib.parse.quote(get_settings().image_model, safe="")
        url = (
            f"https://image.pollinations.ai/prompt/{encoded}"
            f"?width={width}&height={height}"
            f"&nologo=true&enhance=true&model={model}"
        )

        from app.core.observability import log_event
        log_event("image_request_started")
        from app.media.assets import staged_output
        def generate(receipt):
            with staged_output(output_path, image=True) as temporary:
                started = time.monotonic()
                with requests.get(url, stream=True, timeout=transport_timeout(90)) as resp:
                    receipt.status(resp.status_code)
                    resp.raise_for_status()
                    response_file(resp, temporary, maximum=min(get_settings().import_max_bytes or float("inf"), 32 * 1024 * 1024),
                                  started=started, seconds=90)
            return True
        return request_with_retry(generate, "pollinations", get_settings().image_model, stage="scene_assets",
            requested_input_units=len(full_prompt), input_unit="characters")
    except (StoreError, ProviderError):
        raise
    except Exception as e:
        from app.core.observability import log_event
        log_event("image_request_failed", cause=type(e).__name__, outcome="failed")

    return False


def apply_ken_burns_effect(image_path: str, output_path: str,
                            duration: float, effect: str = "zoom_in") -> bool:
    """
    Applies Ken Burns effect (slow zoom/pan) to create cinematic video from still image.
    Duration includes 0.5s buffer to prevent timing gaps.
    """
    try:
        from app.media.probe import validate_image
        validate_image(image_path)
        fps    = 30
        frames = int(duration * fps)

        effects = {
            "zoom_in": (
                f"zoompan="
                f"z='min(zoom+0.0008,1.4)':"
                f"x='iw/2-(iw/zoom/2)':"
                f"y='ih/2-(ih/zoom/2)':"
                f"d={frames}:s=1080x1920:fps={fps}"
            ),
            "zoom_out": (
                f"zoompan="
                f"z='if(lte(zoom,1.0),1.4,max(zoom-0.0008,1.0))':"
                f"x='iw/2-(iw/zoom/2)':"
                f"y='ih/2-(ih/zoom/2)':"
                f"d={frames}:s=1080x1920:fps={fps}"
            ),
            "pan_left": (
                f"zoompan="
                f"z='1.25':"
                f"x='min(iw/2-(iw/zoom/2)+on*0.4,iw-(iw/zoom))':"
                f"y='ih/2-(ih/zoom/2)':"
                f"d={frames}:s=1080x1920:fps={fps}"
            ),
            "pan_right": (
                f"zoompan="
                f"z='1.25':"
                f"x='max(iw/2-(iw/zoom/2)-on*0.4,0)':"
                f"y='ih/2-(ih/zoom/2)':"
                f"d={frames}:s=1080x1920:fps={fps}"
            ),
            "pan_up": (
                f"zoompan="
                f"z='1.25':"
                f"x='iw/2-(iw/zoom/2)':"
                f"y='min(ih/2-(ih/zoom/2)+on*0.3,ih-(ih/zoom))':"
                f"d={frames}:s=1080x1920:fps={fps}"
            ),
        }

        vf = effects.get(effect, effects["zoom_in"])

        command = [
            media_binary('ffmpeg'),
            "-loop", "1",
            "-i", image_path,
            "-vf", vf,
            "-t", str(duration),
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-an",
            "-y", output_path,
        ]

        from app.media.render import render_media
        render_media(command[1:-2], output_path, inputs=(image_path,), timeout=120)
        return True

    except Exception as e:
        from app.core.observability import log_event
        log_event("scene_motion_failed", cause=type(e).__name__, outcome="failed")
        return False


KEN_BURNS_EFFECTS = ["zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up"]

def get_effect_for_scene(scene_id: int, mood: str) -> str:
    mood_map = {
        "dramatic":   "zoom_in",
        "tense":      "zoom_in",
        "exciting":   "pan_left",
        "uplifting":  "zoom_out",
        "calm":       "pan_right",
        "mysterious": "zoom_in",
        "energetic":  "pan_left",
    }
    return mood_map.get(mood, KEN_BURNS_EFFECTS[scene_id % len(KEN_BURNS_EFFECTS)])
# import os
# import subprocess
# import requests
# import urllib.parse


# def generate_ai_image(
#     description: str,
#     output_path: str,
#     width:  int = 1080,
#     height: int = 1920,
# ) -> bool:
#     """
#     Generates an AI image using Pollinations (completely free, no API key).
#     Returns True if successful.
#     """
#     try:
#         # Clean description for URL
#         clean = description.replace("\n", " ").strip()
#         clean = " ".join(clean.split()[:30])  # Max 30 words
#         clean += ", cinematic, high quality, professional photography"

#         encoded = urllib.parse.quote(clean)
#         url     = (
#             f"https://image.pollinations.ai/prompt/{encoded}"
#             f"?width={width}&height={height}&nologo=true&enhance=true"
#         )

#         print(f"  Generating AI image for: {clean[:60]}...")
#         resp = requests.get(url, timeout=60)

#         if resp.status_code == 200 and len(resp.content) > 1000:
#             os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
#             with open(output_path, "wb") as f:
#                 f.write(resp.content)
#             print(f"  AI image generated.")
#             return True

#     except Exception as e:
#         print(f"  AI image generation failed: {e}")

#     return False


# def apply_ken_burns_effect(
#     image_path:  str,
#     output_path: str,
#     duration:    float,
#     effect:      str = "zoom_in",
# ) -> bool:
#     """
#     Applies Ken Burns effect to a still image to create a cinematic video.
#     Makes AI-generated images look professional and dynamic.

#     Effects: zoom_in, zoom_out, pan_left, pan_right
#     """
#     try:
#         fps    = 30
#         frames = int(duration * fps)

#         if effect == "zoom_in":
#             vf = (
#                 f"zoompan="
#                 f"z='min(zoom+0.0008,1.3)':"
#                 f"x='iw/2-(iw/zoom/2)':"
#                 f"y='ih/2-(ih/zoom/2)':"
#                 f"d={frames}:s=1080x1920:fps={fps}"
#             )
#         elif effect == "zoom_out":
#             vf = (
#                 f"zoompan="
#                 f"z='if(lte(zoom,1.0),1.3,max(zoom-0.0008,1.0))':"
#                 f"x='iw/2-(iw/zoom/2)':"
#                 f"y='ih/2-(ih/zoom/2)':"
#                 f"d={frames}:s=1080x1920:fps={fps}"
#             )
#         elif effect == "pan_left":
#             vf = (
#                 f"zoompan="
#                 f"z='1.2':"
#                 f"x='iw/2-(iw/zoom/2)+on*0.5':"
#                 f"y='ih/2-(ih/zoom/2)':"
#                 f"d={frames}:s=1080x1920:fps={fps}"
#             )
#         else:  # pan_right
#             vf = (
#                 f"zoompan="
#                 f"z='1.2':"
#                 f"x='iw/2-(iw/zoom/2)-on*0.5':"
#                 f"y='ih/2-(ih/zoom/2)':"
#                 f"d={frames}:s=1080x1920:fps={fps}"
#             )

#         command = [
#             "ffmpeg",
#             "-loop", "1",
#             "-i", image_path,
#             "-vf", vf,
#             "-t", str(duration),
#             "-c:v", "libx264",
#             "-preset", "fast",
#             "-crf", "23",
#             "-pix_fmt", "yuv420p",
#             "-an",
#             "-y", output_path,
#         ]

#         result = subprocess.run(command, capture_output=True, text=True, timeout=120)
#         return result.returncode == 0 and os.path.exists(output_path)

#     except Exception as e:
#         print(f"  Ken Burns effect failed: {e}")
#         return False


# # Cycle through effects for variety
# KEN_BURNS_EFFECTS = ["zoom_in", "zoom_out", "pan_left", "pan_right"]

# def get_effect_for_scene(scene_id: int, mood: str) -> str:
#     """Pick Ken Burns effect based on scene mood."""
#     mood_effects = {
#         "dramatic":  "zoom_in",
#         "tense":     "zoom_in",
#         "exciting":  "pan_left",
#         "uplifting": "zoom_out",
#         "calm":      "pan_right",
#         "mysterious":"zoom_in",
#     }
#     return mood_effects.get(mood, KEN_BURNS_EFFECTS[scene_id % len(KEN_BURNS_EFFECTS)])
