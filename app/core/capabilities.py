"""Bounded, local-only diagnostics; configured providers are never called here."""
import platform
import shutil
import subprocess
import tempfile

from PIL import ImageFont

from app.core.settings import Settings, media_binary
from app.media.errors import MediaError
from app.media.process import run_process


def inspect_capabilities(settings: Settings) -> dict:
    result = {"python": platform.python_version(), "binaries": {}, "storage": {}, "font": {}}
    for name in ("ffmpeg", "ffprobe"):
        try:
            path = media_binary(name, settings)
            probe = run_process([path, "-version"], timeout=10)
            binary = {"available": True, "path": path, "version": probe.stdout.splitlines()[0]}
            if name == "ffmpeg":
                filters = run_process([path, "-hide_banner", "-filters"], timeout=10).stdout
                encoders = run_process([path, "-hide_banner", "-encoders"], timeout=10).stdout
                filter_names = {line.split()[1] for line in filters.splitlines() if len(line.split()) > 1}
                encoder_names = {line.split()[1] for line in encoders.splitlines() if len(line.split()) > 1}
                binary["features"] = {"libass": "ass" in filter_names and "subtitles" in filter_names,
                    "manual_framing": {"crop", "scale", "pad", "perspective"} <= filter_names,
                    **{codec: codec in encoder_names for codec in ("libx264", "aac", "libmp3lame")}}
            result["binaries"][name] = binary
        except (OSError, MediaError, IndexError):
            result["binaries"][name] = {"available": False, "code": f"{name}_unavailable", "message": f"Check CLIPR_{name.upper()} and executable permissions"}
    try:
        # Exercise a real write. Only this named temporary file is removed.
        with tempfile.TemporaryFile(dir=settings.data_dir) as stream:
            stream.write(b"clipr-storage-check")
            stream.flush()
        result["storage"] = {"writable": True, "data_dir": str(settings.data_dir), "automatic_retention": False,
            "worker_retention": settings.retention_enabled, "retention_grace_seconds": settings.retention_grace_seconds}
    except OSError:
        result["storage"] = {"writable": False, "code": "data_dir_unwritable"}
    try:
        font = ImageFont.truetype(str(settings.font_path), 24)
        result["font"] = {"available": True, "family": font.getname()[0], "path": str(settings.font_path)}
    except OSError:
        result["font"] = {"available": False, "code": "caption_font_unavailable"}
    result["cookies"] = {"configured": settings.cookie_file is not None, "exists": settings.cookie_file.is_file() if settings.cookie_file else False}
    if settings.text_provider == "codex":
        text_configured = shutil.which(settings.codex_binary)
    elif settings.text_provider == "agentrouter":
        text_configured = settings.agentrouter_api_key and settings.agentrouter_model
        if settings.agentrouter_transport == "codex":
            text_configured = text_configured and shutil.which(settings.codex_binary)
    else:
        text_configured = settings.openrouter_api_key if settings.text_provider == "openrouter" else settings.gemini_api_key
    result["providers"] = {
        settings.text_provider: {"configured": bool(text_configured), "model": settings.text_model},
        "groq": {"configured": bool(settings.groq_api_key), "model": settings.transcription_model},
        "pexels": {"configured": bool(settings.pexels_api_key)},
        "pixabay": {"configured": bool(settings.pixabay_api_key)},
        "edge_tts": {"requires_api_key": False},
        "pollinations": {"model": settings.image_model, "requires_api_key": False},
    }
    for provider in result["providers"].values():
        provider["live_verified"] = False
    result["local_media_ready"] = (
        all(binary["available"] for binary in result["binaries"].values())
        and all(result["binaries"]["ffmpeg"].get("features", {}).values())
        and result["storage"]["writable"] and result["font"]["available"]
    )
    return result
