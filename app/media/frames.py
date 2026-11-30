"""Lossless, bounded display frames sampled directly from canonical source time."""
from fractions import Fraction

from app.domain.export import seconds_text
from app.media.errors import MediaError
from app.media.export import _video_clock, media_origin, source_spec
from app.media.framing import framing_filters
from app.media.probe import probe_media
from app.media.render import render_media


def extract_source_frame(source_path, source_us, output_path, *, max_side=960, cancel=None):
    media = probe_media(source_path, required=("video",))
    if type(source_us) is not int or not 0 <= source_us < media.duration_us:
        raise MediaError("invalid_frame_time", "The frame time lies outside the source.", stage="framing")
    canvas = source_spec(media, 1_000_000, max_side=max_side)
    origin = media_origin(source_path, media)
    # Keep the preceding keyframe's timestamps so fps chooses the frame already
    # visible at the requested instant, including VFR and nonzero media origins.
    chain = _video_clock(media.video, Fraction(origin + source_us, 1_000_000), Fraction(1))
    chain += ["tpad=stop_mode=clone:stop_duration=2",
              "fps=fps=1:start_time=0:round=up:eof_action=pass", "trim=end_frame=1"]
    chain += framing_filters(media.video, canvas, "fit")
    return render_media(["-copyts", "-noautorotate", f"-display_rotation:{media.video.index}", "0",
                         "-ss", seconds_text(source_us), "-noaccurate_seek", "-i", str(source_path),
                         "-map", f"0:{media.video.index}", "-vf", ",".join(chain), "-frames:v", "1",
                         "-an", "-map_metadata", "-1"],
                        output_path, inputs=(source_path,), image=True, timeout=30, cancel=cancel)
