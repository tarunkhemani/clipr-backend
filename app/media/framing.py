"""Bounded display-space fit/fill and item-relative manual pan/zoom.

Keyframes interpolate rectangles, holding the first/last rectangle outside the
keyframe span. Crop filters run on the export frame grid, including a fractional
first-frame offset after a cut. Manual regions retain their display aspect and
fit inside the canvas; selecting a region never stretches it to fill the canvas.
"""
from fractions import Fraction
import math
import re
from types import SimpleNamespace

from app.domain.captions import TimedCaptionArea
from app.domain.export import seconds_text
from app.domain.timeline import CropKeyframe, ProtectedArea
from app.media.errors import MediaError
from app.media.normalization import geometry_for

FRAMING_VERSION = "framing-v1"
INTERLEAVED_CHROMA_FORMATS = {"nv12", "nv16", "nv21", "uyvy422", "yuyv422", "yvyu422"}


def fail(code, message):
    return MediaError(code, message, stage="framing")


def layout_mode(value):
    aliases = {"contain": "fit", "cover": "fill", "fit": "fit", "fill": "fill", "manual": "manual"}
    if not isinstance(value, str) or value not in aliases:
        raise fail("invalid_framing", "Choose fit, fill or manual framing.")
    return aliases[value]


def _linear(crop, field, clock):
    values = [getattr(k, field) for k in crop]
    if all(v == values[0] for v in values):
        return str(values[0])
    expression = str(values[-1])
    for left, right in reversed(list(zip(crop, crop[1:]))):
        a, b = getattr(left, field), getattr(right, field)
        start, end = seconds_text(left.time_us), seconds_text(right.time_us)
        duration = seconds_text(right.time_us - left.time_us)
        lerp = f"({a}+({b}-{a})*(({clock})-{start})/{duration})"
        expression = f"if(lt(({clock}),{end}),{lerp},{expression})"
    return f"if(lt(({clock}),{seconds_text(crop[0].time_us)}),{values[0]},{expression})"


def _contain(aspect, spec):
    target = Fraction(spec.width, spec.height)
    def even_floor(value):
        return max(2, 2 * (value.numerator // (2 * value.denominator)))
    return ((spec.width, even_floor(Fraction(spec.width) / aspect)) if aspect >= target
            else (even_floor(spec.height * aspect), spec.height))


def framing_geometry(video, spec, mode):
    return geometry_for(video, SimpleNamespace(width=spec.width, height=spec.height,
                                              fit="cover" if mode == "fill" else "contain"))


def resized_crop_x(path, expression, original, target, *, changed_aperture=False):
    if (original.width, original.height) == (target.width, target.height):
        return expression
    from app.media.probe import probe_media
    video = probe_media(path, required=("video",)).video
    before = framing_geometry(video, original, "fill").scaled_width
    after = framing_geometry(video, target, "fill").scaled_width
    if changed_aperture:
        # A layout switch keeps the captured centre in source coordinates.
        return f"(({expression})+{original.width}/2)*{after}/{before}-{target.width}/2"
    # Preview downscaling preserves both ends of the original pan range.
    return f"({expression})*{after - target.width}/{before - original.width}" if before > original.width else "0"


def _upright_pixels(video, rotation):
    sar = video.sample_aspect_ratio or Fraction(1)
    if rotation in (90, 270):
        return video.height, video.width, 1 / sar
    return video.width, video.height, sar


def _fixed_size(width, height, sar, key, spec):
    cw, ch = math.floor(width * key.width), math.floor(height * key.height)
    sw, sh = _contain(Fraction(cw, ch) * sar, spec)
    if spec.width - sw <= 2 and spec.height - sh <= 2:
        # Pixels that are not square rarely allow an exact crop. Stretching it by under two pixels hides the dark line beside it.
        sw, sh = spec.width, spec.height
    return cw, ch, sw, sh


def _exact_crop(video, width, height, x, y):
    pixel_format = video.pixel_format or ""
    if pixel_format.endswith(("le", "be")) or pixel_format in INTERLEAVED_CHROMA_FORMATS:
        # An unaligned exact crop can start inside a multi-byte chroma sample.
        # Align the origin on the filter's negotiated grid and keep the aperture size.
        x = f"hsub*floor((({x})+0.5)/hsub)"
        y = f"vsub*floor((({y})+0.5)/vsub)"
    return f"crop={width}:{height}:x='{x}':y='{y}':exact=1"


def panel_geometry(spec, destination):
    """Round destination edges inward on the common square-pixel chroma grid."""
    x, y = 2 * math.ceil(destination.x * spec.width / 2), 2 * math.ceil(destination.y * spec.height / 2)
    right = 2 * math.floor((destination.x + destination.width) * spec.width / 2)
    bottom = 2 * math.floor((destination.y + destination.height) * spec.height / 2)
    if right - x < 2 or bottom - y < 2:
        raise fail("panel_too_small", "Each panel must cover at least two canvas pixels in each direction.")
    return SimpleNamespace(width=right - x, height=bottom - y, frame_rate=spec.frame_rate), x, y


def fills_picture(panels):
    """Whether panels leave no room beside them, so that captions have to go over the picture."""
    return bool(panels) and sum(panel.destination.width * panel.destination.height for panel in panels) > .99


def reserved_panels(items):
    """The areas of panels that captions stay out of. Halves that fill the picture protect only their faces."""
    return [TimedCaptionArea(timeline=item.timeline, area=panel.destination)
            for item in items if not fills_picture(item.panels) for panel in item.panels]


def project_protected_area(video, spec, mode, crop, box, *, destination=None, continuous=False):
    """Map an upright region through the rendered aperture, including its padding."""
    canvas = spec
    px = py = 0
    if destination is not None:
        spec, px, py = panel_geometry(spec, destination)
    geometry = framing_geometry(video, spec, mode)
    width, height, sar = _upright_pixels(video, geometry.rotation_degrees)
    left, top = box.x * width, box.y * height
    right, bottom = (box.x + box.width) * width, (box.y + box.height) * height
    if mode == "fit":
        cw, ch, x, y = width, height, 0, 0
        sw, sh = geometry.scaled_width, geometry.scaled_height
        dx, dy = geometry.offset_x, geometry.offset_y
    elif mode == "fill":
        cw, ch = width, height
        x = y = 0
        sw, sh = geometry.scaled_width, geometry.scaled_height
        dx, dy = geometry.offset_x, geometry.offset_y
        if left * sw / cw + dx < 0 or top * sh / ch + dy < 0 or right * sw / cw + dx > spec.width or bottom * sh / ch + dy > spec.height:
            raise fail("protected_region_outside_crop", "Fill cuts off part of the protected region. Widen the crop or choose fit.")
    else:
        if mode != "manual" or len(crop) != 1:
            raise fail("unsupported_region_projection", "The protected region needs a fixed crop or full-picture fit.")
        key, = crop
        if continuous:
            cw, ch = key.width * width, key.height * height
            sw, sh = _contain(Fraction(str(cw)) / Fraction(str(ch)) * sar, spec)
            x, y = min(width - cw, key.x * width), min(height - ch, key.y * height)
        else:
            cw, ch, sw, sh = _fixed_size(width, height, sar, key, spec)
            # FFmpeg's crop x/y expressions truncate to integer source pixels.
            x, y = min(width - cw, math.floor(key.x * width)), min(height - ch, math.floor(key.y * height))
        dx, dy = 2 * ((spec.width - sw) // 4), 2 * ((spec.height - sh) // 4)
        if left < x or top < y or right > x + cw or bottom > y + ch:
            raise fail("protected_region_outside_crop", "The saved crop cuts off part of the protected region.")
    # Allow for source sampling and chroma/scale rounding in the draft and exact canvases.
    x0 = (px + max(0, math.floor(dx + (left - x - 1) * sw / cw) - 2)) / canvas.width
    y0 = (py + max(0, math.floor(dy + (top - y - 1) * sh / ch) - 2)) / canvas.height
    x1 = (px + min(spec.width, math.ceil(dx + (right - x + 1) * sw / cw) + 2)) / canvas.width
    y1 = (py + min(spec.height, math.ceil(dy + (bottom - y + 1) * sh / ch) + 2)) / canvas.height
    return ProtectedArea(x=x0, y=y0, width=x1 - x0, height=y1 - y0)


def panel_filters(video, spec, panels, input_label, output_label, *, phase=Fraction(0)):
    """Split one timed picture; no extra media input, audio track or time shift."""
    branches = [f"{output_label}_source{i}" for i in range(len(panels))]
    filters = [f"[{input_label}]split={len(panels)}" + "".join(f"[{branch}]" for branch in branches)]
    canvas = None
    for index, (panel, branch) in enumerate(zip(panels, branches, strict=True)):
        target, x, y = panel_geometry(spec, panel.destination)
        crop = CropKeyframe(time_us=0, **panel.crop.model_dump())
        chain = framing_filters(video, target, "manual", crop=[crop], phase=phase)
        label = f"{output_label}_panel{index}"
        if canvas is None:
            chain.append(f"pad={spec.width}:{spec.height}:{x}:{y}:color=black")
        filters.append(f"[{branch}]" + ",".join(chain) + f"[{label}]")
        if canvas is not None:
            joined = output_label if index == len(panels) - 1 else f"{output_label}_canvas{index}"
            filters.append(f"[{canvas}][{label}]overlay=x={x}:y={y}:shortest=1:eof_action=endall[{joined}]")
            label = joined
        canvas = label
    return filters


def framing_filters(video, spec, mode, *, crop=(), crop_x=None, phase=Fraction(0), speed=Fraction(1)):
    mode = layout_mode(mode)
    geometry = framing_geometry(video, spec, mode)
    rotation = geometry.rotation_degrees
    filters = {0: [], 90: ["transpose=cclock"], 180: ["hflip", "vflip"], 270: ["transpose=clock"]}[rotation]
    seconds = "t" if speed == 1 else f"t*{speed.numerator}/{speed.denominator}"
    clock = f"({seconds}+{phase.numerator}/{phase.denominator})"
    if mode != "manual":
        if crop:
            raise fail("invalid_framing", "Saved crop rectangles require manual framing.")
        filters += [f"scale={geometry.scaled_width}:{geometry.scaled_height}:flags=lanczos", "setsar=1"]
        if mode == "fit":
            if crop_x is not None:
                raise fail("invalid_framing", "A crop position requires fill framing.")
            return filters + [f"pad={spec.width}:{spec.height}:{geometry.offset_x}:{geometry.offset_y}:color=black"]
        x = str(-geometry.offset_x)
        if crop_x is not None:
            expression = str(crop_x).replace("\\,", ",")
            if len(expression) > 16000 or not re.fullmatch(r"[a-z0-9.,()+*/ -]+", expression):
                raise fail("invalid_crop_expression", "The crop position is not a supported expression.")
            expression = re.sub(r"\bt\b", clock, expression)
            x = f"max(0,min(({expression}),{geometry.scaled_width - spec.width}))"
        return filters + [_exact_crop(video, spec.width, spec.height, x, -geometry.offset_y)]

    if not crop or crop_x is not None:
        raise fail("invalid_framing", "Manual framing requires saved rectangles without a second crop expression.")
    if len(crop) > 64:
        raise fail("crop_keyframe_limit", "This render supports at most 64 crop keyframes per item. Reduce the track before exporting.")
    width, height, sar = _upright_pixels(video, rotation)
    if max(width, height) > 8192 or width * height > 33_554_432:
        raise fail("unsupported_framing_geometry", "This source exceeds the supported manual image area. Choose fit.")
    if any(k.width * width < 2 or k.height * height < 2 for k in crop):
        raise fail("crop_too_small", "A manual region must cover at least two source pixels in each direction.")
    aspect = Fraction(width, height) * sar
    constant_size = all((k.width, k.height) == (crop[0].width, crop[0].height) for k in crop)
    if constant_size:
        # Crop directly for fixed apertures: no perspective resampling is needed.
        cw, ch, sw, sh = _fixed_size(width, height, sar, crop[0], spec)
        x, y = (_linear(crop, field, clock) for field in ("x", "y"))
        filters.append(_exact_crop(video, cw, ch, f"max(0,min(iw-ow,iw*({x})))", f"max(0,min(ih-oh,ih*({y})))"))
        filters += [f"scale={sw}:{sh}:flags=lanczos", "setsar=1"]
    else:
        # The crop filter evaluates width/height only at initialization. Mapping
        # a bounded rectangle to the input corners allows per-frame resizing;
        # the following scale restores the rectangle's actual display aspect.
        rate = spec.frame_rate.fraction()
        def frame_clock(variable):
            # These filters count the first frame as 1. Keep the saved
            # one-frame phase while spacing subsequent samples on the source clock.
            index = variable if speed == 1 else f"({variable}*{speed.numerator}-{speed.numerator - speed.denominator})"
            return f"({index}*{rate.denominator}/{rate.numerator * speed.denominator}+{phase.numerator}/{phase.denominator})"
        x, y, w, h = (_linear(crop, field, frame_clock("in")) for field in ("x", "y", "width", "height"))
        x, y = f"max(0,min(1-({w}),({x})))", f"max(0,min(1-({h}),({y})))"
        filters += [f"perspective=x0='W*({x})':y0='H*({y})':x1='W*(({x})+({w}))':y1='H*({y})':"
                    f"x2='W*({x})':y2='H*(({y})+({h}))':x3='W*(({x})+({w}))':y3='H*(({y})+({h}))':"
                    "sense=source:eval=frame:interpolation=cubic"]
        w, h = (_linear(crop, field, frame_clock("n")) for field in ("width", "height"))
        ratio = f"({aspect.numerator}/{aspect.denominator}*({w})/({h}))"
        sw = f"if(gte({ratio},{spec.width}/{spec.height}),{spec.width},max(2,2*floor({spec.height}*{ratio}/2)))"
        sh = f"if(gte({ratio},{spec.width}/{spec.height}),max(2,2*floor({spec.width}/{ratio}/2)),{spec.height})"
        filters += [f"scale=w='{sw}':h='{sh}':flags=lanczos:eval=frame", "setsar=1"]
    return filters + [f"pad={spec.width}:{spec.height}:x='2*floor((ow-iw)/4)':y='2*floor((oh-ih)/4)':color=black:eval=frame"]
