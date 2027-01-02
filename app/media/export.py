"""Render validated source intervals on a rational output frame/sample grid.

Canonical source time is relative to the measured media origin, not the first
packet of each stream. Video holds the first/last frame across media-only audio
heads/tails. Audio retains its timestamps and fills uncovered intervals with
silence. Neither -shortest nor timestamp shifting determines the edit duration.
"""
from fractions import Fraction
import math
from pathlib import Path

from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.captions import TimedCaptionArea
from app.domain.export import ExportSpec, seconds_text
from app.domain.output_transform import NORMAL_RATE, OutputClock, SpeedRate, retime_captions, retime_interval
from app.domain.timeline import BIG_LOOK, AudioItem, CropKeyframe, FramingRegion, Interval, ProtectedArea, Sequence, SequenceItem
from app.media.assets import AssetStore
from app.media.arcade_split import (REEL_FRAMES, STOCK_CREDIT, STOCK_ID, accelerated_gameplay,
                                  default_gameplay_rate, gameplay_start_seconds, picture_spec,
                                  resolve_loop, source_panel_height)
from app.media.errors import MediaError
from app.media.framing import framing_filters, layout_mode, panel_filters, project_protected_area, reserved_panels
from app.media.framing_regions import crop_at
from app.media.loudness import LIMITER
from app.media.probe import MediaStream, probe_media, validate_image
from app.media.render import render_media
from app.media.speech_audio import measured_audio_origin
from app.media.versions import reel_export_enabled, reel_mark

LEGACY_EXPORT_VERSION = "ass-original-export-v4"
EXPORT_VERSION = "ass-original-export-v5"
EXPORT_VALIDATOR_VERSION = "decode-frame-count-export-v1"
SEEK_EARLY_US = 2_000_000
# Every packet in these files carries its own time, so a jump lands exactly. MP3 and raw AAC only estimate it.
TIMED_FORMATS = {"mov", "matroska"}
MAX_CROP_KEYS = 64  # The limit of framing_filters.


def fail(code, message):
    return MediaError(code, message, stage="export")


def media_origin(path, media):
    if media.start_us is not None:
        return media.start_us
    starts = [s.start_us for s in media.streams if s.kind in {"audio", "video"} and s.start_us is not None]
    if starts:
        return min(starts)
    if media.audio:
        return measured_audio_origin(path, media)
    raise fail("missing_time_origin", "The source video has no measured timeline origin.")


def _ratio(value):
    return f"{value.numerator}/{value.denominator}"


def _video_clock(video, offset, rate):
    if video.time_base is None:
        raise fail("missing_time_base", "Source video has no measured time base.")
    denominator = math.lcm(video.time_base.denominator, offset.denominator, rate.numerator)
    if denominator > 2_147_483_647:
        raise fail("unsupported_time_base", "This source time base cannot represent the export grid exactly.")
    return [f"settb=expr=1/{denominator}", f"setpts=PTS-({offset * denominator})"]


def validate_export(media, pictures, spec, has_audio, clip_rate=NORMAL_RATE):
    video, audio, rate = media.video, media.audio, spec.frame_rate.fraction()
    clock = OutputClock(spec, clip_rate)
    if (video.width, video.height, video.codec, video.pixel_format) != (spec.width, spec.height, "h264", "yuv420p"):
        raise fail("export_format_mismatch", "Encoded video does not match the export format.")
    if video.rotation not in (None, 0) or video.sample_aspect_ratio != 1 or video.start_us != 0 or video.frame_rate != rate:
        raise fail("export_video_timing", "Encoded video geometry or timestamps do not match the export.")
    expected_duration = Fraction(clock.frame_count * 1_000_000, 1) / rate
    if video.duration_us is None or abs(video.duration_us - expected_duration) > 2:
        raise fail("export_video_timing", "Encoded video duration does not match its frame grid.")
    if pictures is None:
        raise fail("export_video_timing", "Encoded video frame count could not be verified.")
    if pictures != clock.frame_count:
        raise fail("export_video_timing", "Encoded video is missing expected timeline frames.")
    if has_audio:
        if not audio or (audio.codec, audio.sample_rate, audio.channels) != ("aac", spec.sample_rate, spec.channels):
            raise fail("export_audio_format", "Encoded audio does not match the export format.")
        # Ordinary MP4s use edit lists for AAC priming. Check logical stream
        # duration separately from raw decoder padding (<=1023 samples).
        if audio.start_us != 0 or audio.duration_us is None or abs(audio.duration_us - Fraction(clock.sample_count * 1_000_000, spec.sample_rate)) > 2:
            raise fail("export_audio_timing", "Encoded audio does not cover the intended timeline.")
    elif audio is not None:
        raise fail("export_audio_format", "The export contains unrequested audio.")


def join_shots(items, clock):
    """Neighbouring shots of one video, cropped at the same size, as one part whose crop jumps at each cut.

    Every part needs its own crop and scale filters, so fewer parts need less memory. The jump lies half a frame
    before the first picture of the new shot, so each picture keeps the crop it had. Only the renderer sees these parts.
    """
    def frames(item):
        return clock.frame_boundary(item.timeline.start_us), clock.frame_boundary(item.timeline.end_us)

    def crops(item):
        return item.framing == "manual" and item.source and len({(key.width, key.height) for key in item.crop}) == 1

    joined = []
    for item in items:
        last = joined[-1] if joined else None
        first, end = frames(item)
        if not (last and crops(last) and crops(item) and first < end and last.asset_id == item.asset_id
                and last.source.end_us == item.source.start_us and last.timeline.end_us == item.timeline.start_us
                and (last.crop[0].width, last.crop[0].height) == (item.crop[0].width, item.crop[0].height)
                and frames(last)[0] < first):
            joined.append(item)
            continue
        jump = math.floor((first - Fraction(1, 2)) / clock.source_fps * 1_000_000) - last.timeline.start_us
        shift = item.timeline.start_us - last.timeline.start_us
        keys = [*(key for key in last.crop if key.time_us < jump),
                crop_at(last.crop, jump).model_copy(update={"time_us": jump}),
                crop_at(item.crop, jump + 1 - shift).model_copy(update={"time_us": jump + 1}),
                *(key.model_copy(update={"time_us": key.time_us + shift}) for key in item.crop if key.time_us + shift > jump + 1)]
        if jump < 0 or len(keys) > MAX_CROP_KEYS:
            joined.append(item)
            continue
        joined[-1] = SequenceItem(id=last.id, asset_id=last.asset_id, framing="manual", crop=keys,
                                  source=Interval(start_us=last.source.start_us, end_us=item.source.end_us),
                                  timeline=Interval(start_us=last.timeline.start_us, end_us=item.timeline.end_us))
    return joined


def shared_runs(items):
    """Neighbouring shots that lie one after the other in the same video, as {first number: how many}.

    Opening the video again for each shot costs about 20 MB of memory. A run opens it once.
    """
    runs, first = {}, 0
    for number, item in enumerate(items):
        last = items[number - 1] if number else None
        if not (last and last.source and item.source and last.asset_id == item.asset_id and last.source.end_us == item.source.start_us
                and last.timeline.end_us == item.timeline.start_us):
            first = number
        runs[first] = number - first + 1
    return {first: count for first, count in runs.items() if count > 1}


def render_sequence(sequence: Sequence, paths: dict[str, str], output_path: str, *, spec: ExportSpec | None = None,
                    captions=None, fit="contain", loop_asset_ids=(), image_asset_ids=(), crop_x=None,
                    caption_exclusions=(), caption_canvas=None, cancel=None, progress=None, capture_ass=None,
                    clip_rate: SpeedRate = NORMAL_RATE, gameplay_rate: SpeedRate = NORMAL_RATE):
    sequence = Sequence.model_validate(sequence.model_dump())
    spec = ExportSpec.model_validate((spec or ExportSpec.from_sequence(sequence)).model_dump())
    if (sequence.width, sequence.height, sequence.frame_rate.fraction(), sequence.duration_us) != (
            spec.width, spec.height, spec.frame_rate.fraction(), spec.duration_us):
        raise fail("export_spec_mismatch", "Export dimensions, rate and duration must match the sequence.")
    if Path(output_path).suffix.lower() != ".mp4":
        raise fail("unsupported_export", "Choose an MP4 export.")
    default_mode = layout_mode(fit)
    picture = picture_spec(spec, sequence.arcade_loop)
    if len(sequence.items) > 64 or len(sequence.audio) > 64:
        raise fail("export_track_limit", "This export exceeds the supported number of media intervals.")
    if any(i.transition_in_us for i in sequence.items):
        raise fail("unsupported_edit", "Transitions require the transition renderer.")
    if crop_x is not None and (len(sequence.items) != 1 or sequence.items[0].intentional_black):
        raise fail("invalid_framing", "A legacy crop position requires one source item.")
    if sequence.captions_required and captions is None:
        raise fail("missing_captions", "The required caption track is missing.")
    if captions is not None and captions.duration_us != spec.duration_us:
        raise fail("caption_duration_mismatch", "Caption and export timelines must match.")
    if captions is not None:
        caption_exclusions = list(caption_exclusions)
        caption_exclusions.extend(area for area in reserved_panels(sequence.items) if area not in caption_exclusions)
    rate = spec.frame_rate.fraction()
    clock = OutputClock(spec, clip_rate)
    speed, source_fps = clock.speed, clock.source_fps
    args, filters, inputs, video_labels, audio_labels = [], [], [], [], []
    input_index = 0
    probes = {}

    def source(asset_id, kind, interval, loop=False):
        nonlocal input_index
        if asset_id not in paths:
            raise fail("export_asset_missing", "An export source is missing.")
        path = str(paths[asset_id])
        if path not in probes:
            probes[path] = probe_media(path)
        media = probes[path].require(kind)
        if interval.end_us > media.duration_us and not loop:
            raise fail("export_source_bounds", "An edit interval lies outside its source media.")
        index = input_index
        input_index += 1
        if loop:
            args.extend(["-stream_loop", "-1"])
        if media.video:
            args.extend(["-noautorotate", f"-display_rotation:{media.video.index}", "0"])
        if kind == "video" and not loop and media.start_us is not None:
            # Keep original PTS and the preceding keyframe. Decoding an hour
            # of HD video before every late cut can exceed the render deadline.
            seek_us = interval.start_us
            if media.video.duration_us is not None and media.video.start_us is not None:
                seek_us = min(seek_us, media.video.start_us - media.start_us + media.video.duration_us)
            if seek_us > SEEK_EARLY_US:
                args.extend(["-ss", seconds_text(seek_us - SEEK_EARLY_US), "-noaccurate_seek"])
        elif kind == "audio" and media.video and media.start_us is not None and TIMED_FORMATS & set(media.format_name.split(",")):
            # The same jump for sound. The early start lets the decoder and the resampler settle;
            # the kept timestamps decide the exact sample. A jump after the last sound gives silence.
            if interval.start_us > SEEK_EARLY_US:
                args.extend(["-ss", seconds_text(interval.start_us - SEEK_EARLY_US), "-noaccurate_seek"])
        args.extend(["-i", path])
        inputs.append(path)
        return index, media, media_origin(path, media)

    parts, runs = sequence.items, {}
    if get_settings().join_shots and not {item.asset_id for item in sequence.items} & {*loop_asset_ids, *image_asset_ids}:
        parts = join_shots(parts, clock) if crop_x is None else parts
        runs = shared_runs(parts)
    shared = {}  # The label of the prepared pictures of a shot, by its number.
    for number, item in enumerate(parts):
        first, end = (clock.frame_boundary(t) for t in (item.timeline.start_us, item.timeline.end_us))
        count = end - first
        if not count:
            if clip_rate == NORMAL_RATE:
                raise fail("edit_shorter_than_frame", "An edit contains no output frame. Extend it or increase the frame rate.")
            continue
        label = f"v{len(video_labels)}"
        if item.intentional_black:
            filters.append(f"color=c=black:s={picture.width}x{picture.height}:r={_ratio(rate)},trim=end_frame={count}[{label}]")
        else:
            if item.asset_id in image_asset_ids:
                if item.source is not None:
                    raise fail("image_time", "Still images have sequence time, not source time.")
                if item.asset_id not in paths:
                    raise fail("export_asset_missing", "An export source is missing.")
                path = str(paths[item.asset_id])
                width, height = validate_image(path)
                video = MediaStream(index=0, kind="video", codec=None, duration_us=None, start_us=0,
                                    width=width, height=height, rotation=0, sample_aspect_ratio=Fraction(1))
                index, input_index = input_index, input_index + 1
                args.extend(["-loop", "1", "-framerate", _ratio(rate), "-i", path])
                inputs.append(path)
                stream = f"{index}:{video.index}"
                chain = [f"trim=end_frame={count}", f"settb=expr=1/{rate.numerator}", f"setpts=N*{rate.denominator}"]
            else:
                if item.source is None:
                    raise fail("missing_source_interval", "An export item needs explicit source bounds.")
                run = parts[number:number + runs.get(number, 1)]
                if number in shared:
                    stream, video = shared[number]
                    chain = []
                else:
                    span = Interval(start_us=item.source.start_us, end_us=run[-1].source.end_us)
                    index, media, origin = source(item.asset_id, "video", span, item.asset_id in loop_asset_ids)
                    video, stream = media.video, f"{index}:{media.video.index}"
                    # Offset the source to the exact first eligible global frame.
                    # Separately rounding scene durations would accumulate frames.
                    offset = Fraction(origin + item.source.start_us - item.timeline.start_us, 1_000_000) + Fraction(first, 1) / source_fps
                    chain = _video_clock(video, offset, source_fps)
                    chain += [f"tpad=stop_mode=clone:stop_duration={seconds_text(span.end_us)}",
                              f"fps=fps={_ratio(source_fps)}:start_time=0:round=up:eof_action=pass"]
                    if len(run) > 1:
                        # Every shot takes its own pictures from the same grid.
                        spans = [[clock.frame_boundary(time) - first for time in (part.timeline.start_us, part.timeline.end_us)] for part in run]
                        shown = [place for place, (begin, stop) in enumerate(spans) if begin < stop]
                        filters.append(f"[{stream}]" + ",".join([*chain, f"trim=end_frame={spans[-1][1]}", f"split={len(shown)}"])
                                       + "".join(f"[{label}_every{place}]" for place in shown))
                        for place in shown:
                            begin, stop = spans[place]
                            filters.append(f"[{label}_every{place}]trim=start_frame={begin}:end_frame={stop}[{label}_part{place}]")
                            shared[number + place] = f"{label}_part{place}", video
                        stream, chain = shared[number][0], []
                chain += [f"trim=end_frame={count}", f"settb=expr=1/{rate.numerator}", f"setpts=N*{rate.denominator}"]
            phase = Fraction(first, 1) / source_fps - Fraction(item.timeline.start_us, 1_000_000)
            mode = item.framing or ("manual" if item.crop else default_mode)
            if mode == "panels":
                if crop_x is not None:
                    raise fail("invalid_framing", "Synchronized panels use their saved source crops.")
                timed_label = f"{label}_timed"
                filters.append(f"[{stream}]" + ",".join(chain) + f"[{timed_label}]")
                filters.extend(panel_filters(video, picture, item.panels, timed_label, label, phase=phase))
            else:
                chain += framing_filters(video, picture, mode, crop=item.crop, crop_x=crop_x, phase=phase, speed=speed)
                filters.append(f"[{stream}]" + ",".join(chain) + f"[{label}]")
        video_labels.append(f"[{label}]")
    join = "".join(video_labels) + (f"concat=n={len(video_labels)}:v=1:a=0," if len(video_labels) > 1 else "")
    output_timing = f"settb=expr=1/{rate.numerator},setpts=N*{rate.denominator},"
    if clip_rate != NORMAL_RATE:
        # Advertise the output cadence so the MP4 last-frame duration uses
        # the same grid as the already positioned frames.
        output_timing += f"fps={_ratio(rate)}:start_time=0:round=up:eof_action=pass,trim=end_frame={clock.frame_count},"
    # JPEG/RGB stills can carry full-range colour into H.264 even when the
    # encoder requests yuv420p. Convert sample values and signal limited range.
    filters.append(join + output_timing +
                   "scale=iw:ih:in_range=auto:out_range=tv,format=yuv420p,setparams=range=limited[picture]")

    layout = "mono" if spec.channels == 1 else "stereo"
    for item in sequence.audio:
        first, end = (spec.sample_boundary(t) for t in (item.timeline.start_us, item.timeline.end_us))
        if first == end:
            raise fail("edit_shorter_than_sample", "An audio edit contains no output sample.")
        index, media, origin = source(item.asset_id, "audio", item.source)
        offset = Fraction(origin + item.source.start_us - item.timeline.start_us, 1_000_000) + Fraction(first, spec.sample_rate)
        label = f"a{len(audio_labels)}"
        chain = [f"asetpts=PTS-({_ratio(offset)})/TB", f"aresample={spec.sample_rate}:async=1:first_pts=0",
                 f"aformat=sample_fmts=fltp:channel_layouts={layout}", f"atrim=end_sample={end - first}",
                 f"asetpts=N/{spec.sample_rate}/TB", f"volume={item.gain}", f"adelay={first}S:all=1"]
        filters.append(f"[{index}:{media.audio.index}]" + ",".join(chain) + f"[{label}]")
        audio_labels.append(f"[{label}]")
    if audio_labels:
        filters.append(f"anullsrc=r={spec.sample_rate}:cl={layout},atrim=end_sample={spec.sample_count}[silence]")
        mix = f"amix=inputs={len(audio_labels) + 1}:duration=first:normalize=0,atrim=end_sample={spec.sample_count}"
        if clip_rate != NORMAL_RATE:
            # Flush the overlap window without reading beyond the source cut.
            mix += (f",apad=pad_dur=0.1,atempo={float(speed)},"
                    f"apad=whole_len={clock.sample_count},atrim=end_sample={clock.sample_count}")
        if any(item.gain != 1 for item in sequence.audio):
            # Raised sound can pass the highest level a file can hold, which distorts.
            mix += f",{LIMITER},apad=whole_len={clock.sample_count},atrim=end_sample={clock.sample_count}"
        filters.append("[silence]" + "".join(audio_labels) + f"{mix},asetpts=N/{spec.sample_rate}/TB[audio]")

    visual = "picture"
    if sequence.arcade_loop:
        loop = str(resolve_loop(sequence.arcade_loop))
        first_source = sequence.items[0].source
        start = gameplay_start_seconds(sequence.arcade_loop, first_source.start_us if first_source else 0, spec.duration_us)
        if gameplay_rate == NORMAL_RATE:
            args.extend(["-ss", str(start)] if start else ["-stream_loop", "-1"])
            args.extend(["-i", loop])
            inputs.append(loop)
            label = f"[{input_index}:v:0]"
            reel_clock = f"setpts=PTS-STARTPTS,fps={_ratio(rate)}:eof_action=pass" if start else f"fps={_ratio(rate)}"
        else:
            reel_args, reel_inputs, reel_filters, label, reel_clock = accelerated_gameplay(
                loop, input_index, start, spec, gameplay_rate, frame_count=clock.frame_count,
                reel_frames=REEL_FRAMES.get(sequence.arcade_loop))
            args.extend(reel_args)
            inputs.extend(reel_inputs)
            filters.extend(reel_filters)
        bottom = spec.height - picture.height
        filters.append(f"{label}{reel_clock},trim=end_frame={clock.frame_count},"
                       f"settb=expr=1/{rate.numerator},setpts=N*{rate.denominator},"
                       f"scale={spec.width}:{bottom}:force_original_aspect_ratio=increase,"
                       f"crop={spec.width}:{bottom},setsar=1[game]")
        filters.append("[picture][game]vstack=inputs=2:shortest=1[stacked]")
        visual = "stacked"
    output_captions = retime_captions(captions, clock)
    with AssetStore().attempt() as attempt:
        if output_captions is not None:
            from app.media.framing_regions import project_sequence_regions
            videos = {item.asset_id: probes[str(paths[item.asset_id])].video for item in sequence.items
                      if item.protected_regions and str(paths[item.asset_id]) in probes}
            caption_exclusions.extend(project_sequence_regions(sequence, picture, videos, captions, source_fps=source_fps))
            output_exclusions = caption_exclusions
            if clip_rate != NORMAL_RATE:
                output_exclusions = [area.model_copy(update={"timeline": timeline}) for area in caption_exclusions
                                     if (timeline := retime_interval(area.timeline, speed)) is not None]
            from app.media.ass_captions import _filter_value, caption_fonts_directory, render_ass
            subtitle = Path(attempt.path(".ass"))
            width, height = caption_canvas or (spec.width, spec.height)
            layout_height = source_panel_height(height) if sequence.arcade_loop else height
            subtitle.write_text(render_ass(output_captions, width, height, layout_height=layout_height,
                                           exclusions=output_exclusions), encoding="utf-8")
            fonts = caption_fonts_directory(attempt, big=output_captions.style.look == BIG_LOOK)
            filters.append(f"[{visual}]ass=filename={_filter_value(subtitle)}:fontsdir={_filter_value(fonts)}:shaping=complex[captioned]")
            visual = "captioned"
        # A script avoids command-line size limits for multi-item Windows exports.
        graph = Path(attempt.path(".txt"))
        graph.write_text(";\n".join(filters), encoding="utf-8")
        options = ["-copyts", *args, "-filter_complex_script", str(graph), "-map", f"[{visual}]",
                   "-c:v", "libx264", "-preset", spec.preset, "-crf", str(spec.crf), "-pix_fmt", spec.pixel_format,
                   "-fps_mode:v", "passthrough", "-enc_time_base:v", f"1/{rate.numerator}", "-video_track_timescale", str(rate.numerator)]
        reel = reel_export_enabled.get()
        if reel:
            # No B-frame reordering or negative AAC priming packet. Both tracks must
            # still pass the exact frame and sample checks without MP4 edit lists.
            # A cut soon after another one must also start with an IDR picture, or our own check holds the file back from Instagram.
            options += ["-bf", "0", "-flags:v", "+cgop", "-keyint_min:v", "1", "-maxrate:v", "16M", "-bufsize:v", "8M", "-use_editlist", "0"]
        if audio_labels:
            options += ["-map", "[audio]", "-c:a", "aac", "-ar", str(spec.sample_rate), "-ac", str(spec.channels),
                        "-b:a", "124k" if reel else "128k"]
            if reel:
                options += ["-bsf:a", "noise=drop='lt(pts,0)'"]
        else:
            options += ["-an"]
        options += ["-map_metadata", "-1", "-map_chapters", "-1", "-movflags", "+faststart",
                    "-movie_timescale", str(spec.movie_timescale), "-avoid_negative_ts", "disabled"]
        if sequence.arcade_loop == STOCK_ID:
            options.extend(["-metadata", f"comment={STOCK_CREDIT}"])
        elif reel and reel_mark.get():
            options.extend(["-metadata", f"comment={reel_mark.get()}"])
        from app.media.render_capture import captures_clip_validation, record_render
        result = render_media(options, output_path, inputs=inputs, required=("video", "audio") if audio_labels else ("video",),
                            timeout=600, cancel=cancel, progress=progress, use_job_deadline=True,
                            validate=lambda path, media, pictures: validate_export(media, pictures, spec, bool(audio_labels), clip_rate),
                            validation_version=EXPORT_VALIDATOR_VERSION if captures_clip_validation() else None)
        if capture_ass is not None and output_captions is not None:
            capture_ass(subtitle.read_bytes())
        record_render(output_path, sequence, paths, spec, captions=captions, fit=fit, gameplay_rate=gameplay_rate,
            loop_asset_ids=loop_asset_ids, image_asset_ids=image_asset_ids, crop_x=crop_x, caption_exclusions=caption_exclusions)
        return result


def source_spec(media, duration_us, *, max_side=2048, **encoding):
    """Square-pixel display canvas for a source-sized intermediate or caption pass."""
    video = media.require("video").video
    width = Fraction(video.width) * (video.sample_aspect_ratio or 1)
    height = Fraction(video.height)
    if (video.rotation or 0) % 180:
        width, height = height, width
    scale = min(Fraction(1), Fraction(max_side) / max(width, height))
    def even(value):
        return max(16, 2 * math.ceil(value * scale / 2))
    return ExportSpec(width=even(width), height=even(height), duration_us=duration_us, **encoding)


def layout_item(layout, asset_id, source_start_us):
    """One planned shot as an item of a clip that starts at `source_start_us`."""
    source = Interval.model_validate(layout["source"])
    whole = Interval(start_us=0, end_us=source.end_us - source.start_us)
    return SequenceItem(id=new_id(), asset_id=asset_id, source=source,
                        timeline=Interval(start_us=source.start_us - source_start_us, end_us=source.end_us - source_start_us),
                        framing=layout["framing"], crop=layout["crop"], panels=layout.get("panels", []),
                        framing_review=layout.get("review"),
                        protected_regions=[FramingRegion(timeline=whole, box=face, role="face", origin="automatic")
                                           for face in layout.get("faces", ())] + [
                                           FramingRegion.model_validate(region) for region in layout.get("beside", ())])


def render_source(video_path, output_path, spec: ExportSpec, *, source_start_us=0, audio_path=None,
                  audio_start_us=0, original_audio=True, loop=False, fit="contain", crop_x=None, framing=None,
                  crop=(), captions=None, cancel=None, shot_layouts=(), arcade_loop=None, gain=1.0):
    """Compatibility adapter; all time and stream decisions become a sequence."""
    video_id, audio_id = new_id(), new_id()
    span = Interval(start_us=0, end_us=spec.duration_us)
    source_span = Interval(start_us=source_start_us, end_us=source_start_us + spec.duration_us)
    exclusions = []
    protects_captions = captions is not None and any(layout.get("caption_regions") for layout in shot_layouts)
    media = probe_media(video_path) if protects_captions or (original_audio and audio_path is None) else None
    if shot_layouts:
        picture = picture_spec(spec, arcade_loop)
        items = []
        for layout in shot_layouts:
            item = layout_item(layout, video_id, source_start_us)
            items.append(item)
            if protects_captions:
                for region in layout.get("caption_regions", ()):
                    bounds = Interval.model_validate(region["source"])
                    interval = Interval(start_us=item.source_to_sequence_us(bounds.start_us),
                                        end_us=item.source_to_sequence_us(bounds.end_us))
                    box = ProtectedArea.model_validate(region["box"])
                    if item.panels:
                        panel = item.panels[region["panel"]]
                        area = project_protected_area(media.require("video").video, picture, "manual",
                            [CropKeyframe(time_us=0, **panel.crop.model_dump())], box, destination=panel.destination)
                    else:
                        area = project_protected_area(media.require("video").video, picture, item.framing, item.crop, box)
                    exclusions.append(TimedCaptionArea(timeline=interval, area=area))
    else:
        items = [SequenceItem(id=new_id(), asset_id=video_id, source=source_span, timeline=span, framing=framing, crop=list(crop))]
    paths, audio = {video_id: str(video_path)}, []
    if audio_path is not None:
        paths[audio_id] = str(audio_path)
        audio_span = Interval(start_us=audio_start_us, end_us=audio_start_us + spec.duration_us)
        audio = [AudioItem(id=new_id(), asset_id=audio_id, source=audio_span, timeline=span, role="narration")]
    elif original_audio and media.audio:
        audio = [AudioItem(id=new_id(), asset_id=video_id, source=source_span, timeline=span, role="original", gain=gain)]
    sequence = Sequence(id=new_id(), width=spec.width, height=spec.height, frame_rate=spec.frame_rate,
                        duration_us=spec.duration_us, items=items, audio=audio, arcade_loop=arcade_loop)
    return render_sequence(sequence, paths, output_path, spec=spec, fit=fit, crop_x=crop_x, captions=captions,
                           gameplay_rate=default_gameplay_rate(arcade_loop),
                           caption_exclusions=exclusions, loop_asset_ids={video_id} if loop else (), cancel=cancel)
