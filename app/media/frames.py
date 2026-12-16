"""Lossless, bounded display frames sampled directly from canonical source time."""
from fractions import Fraction

from app.domain.export import seconds_text
from app.media.assets import AssetStore
from app.media.errors import MediaError
from app.media.export import _video_clock, media_origin, source_spec
from app.media.framing import framing_filters
from app.media.probe import binary, probe_media, validate_image
from app.media.process import run_process
from app.media.render import render_media


_BATCH_SIZE = 4


def _frame_input(source_path, video, source_us):
    return ["-noautorotate", f"-display_rotation:{video.index}", "0", "-ss", seconds_text(source_us),
            "-noaccurate_seek", "-i", str(source_path)]


def _frame_output(media, origin, canvas, source_us, input_index):
    if type(source_us) is not int or not 0 <= source_us < media.duration_us:
        raise MediaError("invalid_frame_time", "The frame time lies outside the source.", stage="framing")
    # Keep the preceding keyframe's timestamps so fps chooses the frame already
    # visible at the requested instant, including VFR and nonzero media origins.
    chain = _video_clock(media.video, Fraction(origin + source_us, 1_000_000), Fraction(1))
    chain += ["tpad=stop_mode=clone:stop_duration=2",
              "fps=fps=1:start_time=0:round=up:eof_action=pass", "trim=end_frame=1"]
    chain += framing_filters(media.video, canvas, "fit")
    return ["-map", f"{input_index}:{media.video.index}", "-vf", ",".join(chain), "-frames:v", "1",
            "-an", "-map_metadata", "-1"]


def extract_source_frame(source_path, source_us, output_path, *, max_side=960, cancel=None):
    media = probe_media(source_path, required=("video",))
    canvas = source_spec(media, 1_000_000, max_side=max_side)
    origin = media_origin(source_path, media)
    selection = _frame_output(media, origin, canvas, source_us, 0)
    return render_media(["-copyts", *_frame_input(source_path, media.video, source_us), *selection],
                        output_path, inputs=(source_path,), image=True, timeout=30, cancel=cancel)


def iter_source_frames(source_path, source_times, *, metadata=None, max_side=960, cancel=None):
    """Yield one private PNG (or None) per time. Consume each path before advancing the batch."""
    store = AssetStore()
    for start in range(0, len(source_times), _BATCH_SIZE):
        times = source_times[start:start + _BATCH_SIZE]
        with store.attempt() as attempt:
            paths = [attempt.path(".png") for _ in times]
            try:
                metadata = metadata or probe_media(source_path, required=("video",))
                canvas = source_spec(metadata, 1_000_000, max_side=max_side)
                origin = media_origin(source_path, metadata)
                command = [binary("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-copyts",
                           "-filter_threads", "2"]
                # Keep an independent seek for each time so a batch samples the
                # same demuxer/keyframe decisions as the single-frame reader.
                outputs = []
                for index, (timestamp, path) in enumerate(zip(times, paths, strict=True)):
                    selection = _frame_output(metadata, origin, canvas, timestamp, index)
                    command += ["-threads", "2", *_frame_input(source_path, metadata.video, timestamp)]
                    outputs += [*selection, "-threads", "2", "-update", "1", path]
                run_process(command + outputs, timeout=30, cancel=cancel)
            except MediaError as error:
                if error.code == "process_cancelled":
                    raise
                paths = [None] * len(times)

            for timestamp, path in zip(times, paths, strict=True):
                try:
                    if path is not None:
                        validate_image(path)
                except MediaError:
                    path = None
                if path is None:
                    try:
                        path = extract_source_frame(source_path, timestamp, attempt.path(".png"),
                                                    max_side=max_side, cancel=cancel)
                    except MediaError as error:
                        if error.code == "process_cancelled":
                            raise
                yield path
