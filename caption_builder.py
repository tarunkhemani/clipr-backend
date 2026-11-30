"""Compatibility grouping that retains exact occurrence timing for the renderer."""
from app.domain.timeline import CaptionStyle
from app.media.ass_captions import export_sidecar
from app.media.captions import seconds_us, track_from_entries


def build_caption_chunks(word_timestamps: list, words_per_chunk: int = 4) -> list:
    if not word_timestamps:
        return []
    duration = max(w["end_us"] if "end_us" in w else seconds_us(w["end"]) for w in word_timestamps)
    track = track_from_entries(word_timestamps, duration, style=CaptionStyle(words_per_cue=words_per_chunk))
    return [group.model_dump() for group in track.groups]


def track_from_chunks(chunks: list, duration_us: int):
    from app.domain.captions import CaptionTrack
    if chunks and "timeline" in chunks[0]:
        return CaptionTrack(duration_us=duration_us, groups=chunks)
    return track_from_entries(chunks, duration_us)


def write_srt_file(chunks: list, output_path: str) -> str:
    duration = max(c["timeline"]["end_us"] if "timeline" in c else seconds_us(c["end"]) for c in chunks)
    return export_sidecar(track_from_chunks(chunks, duration), output_path)


def build_srt_from_words(word_timestamps: list, output_path: str, words_per_chunk: int = 4) -> str:
    return write_srt_file(build_caption_chunks(word_timestamps, words_per_chunk), output_path)
