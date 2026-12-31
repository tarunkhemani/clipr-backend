from app.media.probe import binary as media_binary
import os
import subprocess
from app.media.assets import AssetStore
from app.media.errors import MediaError
from app.media.probe import probe_media, validate_media
from app.media.render import render_media
from caption_renderer import burn_captions
from caption_builder import track_from_chunks
from app.domain.export import ExportSpec
from app.media.captions import seconds_us
from app.media.export import render_source



def validate_file(path: str, min_bytes: int = 100) -> bool:
    try:
        validate_media(path, required=("video", "audio"))
        return True
    except Exception:
        return False


def get_video_duration(video_path: str) -> float:
    return probe_media(video_path).duration


def prepare_background_video(bg_video_path: str, target_duration: float, output_path: str) -> str:
    return render_source(bg_video_path, output_path, ExportSpec(duration_us=seconds_us(target_duration)),
                         loop=True, original_audio=False, fit="cover")


def compose_short(bg_video_path: str, audio_path: str, caption_chunks: list, output_path: str, audio_duration: float) -> str:
    if not caption_chunks:
        raise MediaError("missing_captions", "Narration captions are unavailable.", stage="captions")
    duration_us = probe_media(audio_path, required=("audio",)).duration_us
    track = track_from_chunks(caption_chunks, duration_us)
    return render_source(bg_video_path, output_path, ExportSpec(duration_us=duration_us), audio_path=audio_path,
                         loop=True, original_audio=False, fit="cover", captions=track)
