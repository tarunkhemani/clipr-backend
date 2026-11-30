"""Compatibility entry point for the bounded single-video importer."""
from app.media.youtube import download_video


def cleanup_file(file_path: str):
    """Retention remains disabled until reference-aware lifecycle management in P05."""
    return None
