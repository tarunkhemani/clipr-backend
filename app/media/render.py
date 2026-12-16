"""One supervised FFmpeg output, decoded before becoming visible to readers."""
from pathlib import Path
from time import monotonic

from app.media.assets import staged_output
from app.media.errors import MediaError
from app.media.probe import binary
from app.media.process import run_process


def _run_encoder(command, *, timeout, cancel, progress, use_job_deadline):
    from app.storage.resource_service import current_execution

    execution = current_execution() if use_job_deadline else None
    if execution is None:
        return run_process(command, timeout=timeout, cancel=cancel, progress=progress)

    # A long export can keep producing frames past the per-process limit. The
    # enclosing execution still has a hard deadline even if frames keep moving.
    last_frame = 0
    last_advance = None

    def observe(line):
        nonlocal last_advance, last_frame
        field, _, value = line.partition("=")
        if field == "frame" and value.strip().isdecimal():
            frame = int(value)
            if frame > last_frame:
                last_frame, last_advance = frame, monotonic()
        if progress:
            progress(line)

    def check_progress():
        nonlocal last_advance
        now = monotonic()
        if last_advance is None:
            last_advance = now  # Start after the render slot is acquired.
        elif now - last_advance >= timeout:
            raise MediaError("render_stalled", f"The video encoder produced no new frames for {timeout:g} seconds.",
                             stage="export", retryable=True)

    return run_process(command, timeout=execution.remaining(), cancel=cancel, progress=observe, monitor=check_progress)


def render_media(arguments: list[str], output_path: str, *, inputs=(), required=("video",), image=False,
                 timeout: float = 300, cancel=None, progress=None, validate=None, use_job_deadline=False,
                 validation_version=None) -> str:
    with staged_output(output_path, inputs=inputs, required=required, image=image, cancel=cancel,
                       validate=validate, validation_version=validation_version) as temporary:
        # Bound decoder/filter/encoder threads. Application-wide admission is P05.
        args = []
        for argument in arguments:
            if argument == "-i":
                args.extend(["-threads", "2"])
            args.append(str(argument))
        _run_encoder([binary("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-filter_threads", "2",
                     "-filter_complex_threads", "2", "-progress", "pipe:1", *args, "-threads", "2", "-y", temporary],
                     timeout=timeout, cancel=cancel, progress=progress, use_job_deadline=use_job_deadline)
    return str(Path(output_path))
