"""One supervised FFmpeg output, decoded before becoming visible to readers."""
from pathlib import Path

from app.media.assets import staged_output
from app.media.probe import binary
from app.media.process import run_process


def render_media(arguments: list[str], output_path: str, *, inputs=(), required=("video",), image=False,
                 timeout: float = 300, cancel=None, progress=None, validate=None) -> str:
    with staged_output(output_path, inputs=inputs, required=required, image=image, cancel=cancel, validate=validate) as temporary:
        # Bound decoder/filter/encoder threads. Application-wide admission is P05.
        args = []
        for argument in arguments:
            if argument == "-i":
                args.extend(["-threads", "2"])
            args.append(str(argument))
        run_process([binary("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-filter_threads", "2",
                     "-filter_complex_threads", "2", "-progress", "pipe:1", *args, "-threads", "2", "-y", temporary],
                    timeout=timeout, cancel=cancel, progress=progress)
    return str(Path(output_path))
