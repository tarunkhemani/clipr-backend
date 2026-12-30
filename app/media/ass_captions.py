"""ASS/libass captions painted on the final canvas; no intermediate overlay video."""
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import re
import shutil
import unicodedata

from PIL import ImageFont

from app.core.settings import get_settings
from app.domain.captions import CaptionGroup, CaptionTrack
from app.domain.timeline import BIG_LOOK
from app.media.assets import AssetStore
from app.media.big_captions import HOLD_US, big_events, layout_big, shown
from app.media.errors import MediaError
from app.media.probe import probe_media
from app.media.render import render_media
from app.media.versions import BIG_FONT, FALLBACK_FONT, caption_fallback_enabled

RENDERER_VERSION = "ass-export-v2"


def caption_font(size: int, path=None):
    try:
        return ImageFont.truetype(str(path or get_settings().font_path), size)
    except OSError as exc:
        raise MediaError("caption_font_unavailable", "The configured caption font is unavailable.", stage="captions") from exc


def _supports_text(font, text):
    missing = font.getmask("\U0010ffff")
    sentinel = (missing.size, bytes(missing))
    for char in set(text):
        if char.isspace():
            continue
        mask = font.getmask(char)
        if ord(char) < 32 or (mask.size, bytes(mask)) == sentinel:
            return False
    return True


def font_for_text(size, text):
    font = caption_font(size)
    if _supports_text(font, text):
        return font
    if caption_fallback_enabled.get():
        fallback = caption_font(size, FALLBACK_FONT)
        if _supports_text(fallback, text):
            return fallback
    raise MediaError("caption_glyph_unavailable", "The caption fonts do not support some characters. Choose a supported font or correct the text.", stage="captions")


# A sentence still reads well without these: notes, emoji, the invisible characters that join them, and punctuation.
# Letters, their marks, digits, money and arithmetic signs carry meaning.
_SIGNS = {"So", "Sk", "Cc", "Cf", "Cn", "Co", "Cs", "Pc", "Pd", "Ps", "Pe", "Pi", "Pf", "Po"}


def _is_sign(char):
    return unicodedata.category(char) in _SIGNS or "\ufe00" <= char <= "\ufe0f"


def _missing_signs(group, big):
    # The big look draws capitals, which can need other letters, and drops the last full stop.
    words = [word.text for word in group.words] or group.text.split()
    return _undrawable_signs(" ".join(shown(word) for word in words) if big else group.text, caption_font_paths(big))


@lru_cache(maxsize=4096)
def _undrawable_signs(text, paths):
    """The signs to leave out so that one font can draw the rest. None when a letter is missing from every font."""
    best = None
    for path in paths:
        font = caption_font(24, path)
        missing = {char for char in set(text) if not char.isspace() and not _supports_text(font, char)}
        if all(map(_is_sign, missing)) and (best is None or len(missing) < len(best)):
            best = missing
    return None if best is None else frozenset(best)


def drawable_groups(track):
    """The cues as they are drawn: without signs the fonts lack, and without cues whose letters they lack.

    A clip is never lost over a letter. The saved track keeps every word, for editing and for the SRT file.
    """
    big = track.style.look == BIG_LOOK
    groups = []
    for group in track.groups:
        missing = _missing_signs(group, big)
        if missing is None:
            continue
        if missing:
            def clean(text):
                return "".join(char for char in text if char not in missing).strip()
            if group.words:
                words = [word.model_copy(update={"text": text}) for word in group.words if (text := clean(word.text))]
                if not words:
                    continue
                group = CaptionGroup(id=group.id, text=" ".join(word.text for word in words), word_ids=[word.id for word in words], words=words,
                    timeline={"start_us": words[0].timeline.start_us, "end_us": max(word.timeline.end_us for word in words)})
            elif text := " ".join(clean(group.text).split()):
                group = group.model_copy(update={"text": text})
            else:
                continue
        groups.append(group)
    return groups


def left_out_captions(track):
    """How many cues are not drawn because no caption font has their letters."""
    if track is None:
        return 0
    big = track.style.look == BIG_LOOK
    return sum(_missing_signs(group, big) is None for group in track.groups)


def left_out_note(track):
    count = left_out_captions(track)
    if not count:
        return None
    return (f"{count} caption{'s are' if count > 1 else ' is'} missing from the video, because the caption fonts do not have "
            f"{'their' if count > 1 else 'its'} letters.")


def caption_font_paths(big):
    primary = get_settings().font_path
    if big:
        return BIG_FONT, primary, FALLBACK_FONT
    return (primary, FALLBACK_FONT) if caption_fallback_enabled.get() else (primary,)


def caption_fonts_directory(attempt, *, big=False):
    primary = get_settings().font_path
    if primary.parent == FALLBACK_FONT.parent or not (big or caption_fallback_enabled.get()):
        return primary.parent
    directory = attempt.owned(attempt.directory / "caption-fonts")
    directory.mkdir()
    shutil.copyfile(primary, directory / ("primary" + primary.suffix))
    shutil.copyfile(FALLBACK_FONT, directory / FALLBACK_FONT.name)
    if big:
        shutil.copyfile(BIG_FONT, directory / BIG_FONT.name)
    return directory


def _color(rgb):
    return f"&H{rgb[5:7]}{rgb[3:5]}{rgb[1:3]}&"


def _text(text):
    # A zero-width word-joiner prevents literal backslashes becoming ASS commands.
    return text.replace("\\", "\\\u2060").replace("{", "\\{").replace("}", "\\}")


def _stamp(ticks: int):
    seconds, fraction = divmod(ticks, 100)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}.{fraction:02d}"


def _ticks(us):
    # Absolute ceil, never cumulative rounding: no caption starts before its time.
    return (us + 9_999) // 10_000


@dataclass(frozen=True)
class Layout:
    lines: tuple[tuple[int, ...], ...]
    x: int
    y: int
    width: int
    height: int
    font_size: int
    stroke: float
    font_family: str


def layout_group(group: CaptionGroup, track: CaptionTrack, width: int, height: int, *, timed_areas=(), canvas_height=None) -> Layout:
    if track.style.look == BIG_LOOK:
        return layout_big(group, track, width, height, canvas_height=canvas_height, timed_areas=timed_areas)
    style, scale = track.style, width / 1080
    size = max(1, round(style.size * scale))
    font = font_for_text(size, group.text)
    padding = math.ceil((style.padding + style.stroke_width) * scale)
    margin = math.ceil(style.margin_x * scale)
    available = width - 2 * (margin + padding)
    tokens = [w.text for w in group.words] if group.words else group.text.split()
    lines, line = [], []
    for index, token in enumerate(tokens):
        candidate = " ".join(tokens[i] for i in [*line, index])
        if line and (len(candidate) > style.chars_per_line or font.getlength(candidate) > available):
            lines.append(tuple(line))
            line = []
        if font.getlength(token) > available:
            raise MediaError("caption_layout_overflow", "A caption word is too wide for the safe area. Reduce the font size or adjust the text.", stage="captions")
        line.append(index)
    if line:
        lines.append(tuple(line))
    if len(lines) > style.max_lines or not lines:
        raise MediaError("caption_layout_overflow", "The caption needs more lines than allowed. Reduce the font size or revise the grouping.", stage="captions")
    ascent, descent = font.getmetrics()
    box_h = (ascent + descent) * len(lines) + 2 * padding
    box_w = math.ceil(max(font.getlength(" ".join(tokens[i] for i in row)) for row in lines)) + 2 * padding
    x = (width - box_w) // 2
    top, bottom = math.ceil(style.margin_top * scale), height - math.ceil(style.margin_bottom * scale)
    preferred = {"top": top, "center": (height - box_h) // 2, "bottom": bottom - box_h}[style.position]
    rectangles = [(r.x * width, r.y * height, (r.x + r.width) * width, (r.y + r.height) * height)
                  for r in (*track.protected_areas, *timed_areas)]
    candidates = [preferred, top, bottom - box_h]
    for left, upper, right, lower in rectangles:
        candidates.extend([math.floor(upper - box_h), math.ceil(lower)])

    def fits(y):
        return top <= y and y + box_h <= bottom and all(
            x + box_w <= left or x >= right or y + box_h <= upper or y >= lower
            for left, upper, right, lower in rectangles)

    choices = sorted((y for y in candidates if fits(y)), key=lambda y: (abs(y - preferred), y))
    if not choices or available <= 0:
        if timed_areas:
            raise MediaError("caption_safe_area_unavailable", "No safe caption band fits across this cue and the protected regions. Review the shot framing or caption position.", stage="captions")
        raise MediaError("caption_safe_area_unavailable", "No caption position fits outside the protected areas.", stage="captions")
    return Layout(tuple(lines), x, choices[0], box_w, box_h, size, style.stroke_width * scale, font.getname()[0])


def render_ass(track: CaptionTrack, width: int, height: int, *, exclusions=(), layout_height=None) -> str:
    if type(width) is not int or type(height) is not int or not 16 <= width <= 8192 or not 16 <= height <= 8192:
        raise MediaError("invalid_caption_canvas", "Caption canvas dimensions are unsupported.", stage="captions")
    track = CaptionTrack.model_validate(track.model_dump())
    family = caption_font(24).getname()[0]
    if re.search(r"[,\r\n{}\\]", family):
        raise MediaError("caption_font_unavailable", "The configured font name is unsupported.", stage="captions")
    style = track.style
    lines = ["[Script Info]", "ScriptType: v4.00+", f"; Clipr {RENDERER_VERSION}; timestamps quantized upward to 10 ms",
        f"PlayResX: {width}", f"PlayResY: {height}", "ScaledBorderAndShadow: yes", "WrapStyle: 2",
        "", "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{family},72,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,3,0,5,0,0,0,1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]

    def event(layer, start, end, text):
        if end > start:
            lines.append(f"Dialogue: {layer},{_stamp(start)},{_stamp(end)},Default,,0,0,0,,{text}")

    big = style.look == BIG_LOOK
    groups = drawable_groups(track)
    for number, group in enumerate(groups):
        start, end = _ticks(group.timeline.start_us), _ticks(group.timeline.end_us)
        if big and start < end:
            following = groups[number + 1].timeline.start_us if number + 1 < len(groups) else track.duration_us
            held = max(end, _ticks(min(following, group.timeline.end_us + HOLD_US)))
            # Hold a cue only for as long as the reserved areas near it were measured, and not into the next one.
            held = max(end, min([held, *(area.timeline.end_us // 10_000 for area in exclusions
                                         if area.timeline.start_us < end * 10_000 and start * 10_000 < area.timeline.end_us)]))
            if not any(end * 10_000 <= area.timeline.start_us < held * 10_000 for area in exclusions):
                end = held
        # Keep one position through the whole cue, including across shot cuts.
        areas = [exclusion.area for exclusion in exclusions
                 if exclusion.timeline.start_us < end * 10_000 and start * 10_000 < exclusion.timeline.end_us]
        layout = layout_group(group, track, width, layout_height or height, timed_areas=areas, canvas_height=height)
        if any(_ticks(w.timeline.start_us) == _ticks(w.timeline.end_us) for w in group.words):
            raise MediaError("caption_timing_too_short", "A word is shorter than the ASS timing precision. Review its timing.", stage="captions")
        if start == end:
            raise MediaError("caption_timing_too_short", "A caption is shorter than the ASS timing precision. Review its timing.", stage="captions")
        x, y, w, h = layout.x, layout.y, layout.width, layout.height
        if style.background_opacity:
            alpha = round((1 - style.background_opacity) * 255)
            box = (f"{{\\an7\\pos({x},{y})\\bord0\\shad0\\1c{_color(style.background_color)}"
                   f"\\1a&H{alpha:02X}&\\p1}}m 0 0 l {w} 0 l {w} {h} l 0 {h}{{\\p0}}")
            event(0, start, end, box)
        if big:
            for layer, left, right, text in big_events(group, layout, style, end, _ticks, _color, _text):
                event(layer, left, right, text)
            continue
        tokens = [word.text for word in group.words] if group.words else group.text.split()
        boundaries = sorted({start, end, *(_ticks(t) for word in group.words for t in (word.timeline.start_us, word.timeline.end_us))})
        for left, right in zip(boundaries, boundaries[1:]):
            rows = []
            for row in layout.lines:
                pieces = []
                for index in row:
                    active = bool(group.words) and _ticks(group.words[index].timeline.start_us) <= left < _ticks(group.words[index].timeline.end_us)
                    color = style.highlight_color if active else style.color
                    pieces.append(f"{{\\1c{_color(color)}}}" + _text(tokens[index]))
                rows.append(" ".join(pieces))
            face = f"\\fn{layout.font_family}" if layout.font_family != family else ""
            text = (f"{{\\an5\\pos({x + w / 2:g},{y + h / 2:g}){face}\\fs{layout.font_size}"
                    f"\\bord{layout.stroke:g}\\3c{_color(style.stroke_color)}\\shad0\\q2}}" + r"\N".join(rows))
            event(1, left, right, text)
    return "\n".join(lines) + "\n"


def render_srt(track: CaptionTrack) -> str:
    def stamp(us):
        milliseconds = (us + 999) // 1000
        seconds, ms = divmod(milliseconds, 1000)
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"
    return "\n\n".join(f"{i}\n{stamp(g.timeline.start_us)} --> {stamp(g.timeline.end_us)}\n{g.text}"
                       for i, g in enumerate(track.groups, 1)) + "\n"


def export_sidecar(track: CaptionTrack, output_path: str, *, width=1080, height=1920) -> str:
    suffix = Path(output_path).suffix.lower()
    if suffix not in {".ass", ".srt"}:
        raise MediaError("invalid_caption_format", "Choose ASS or SRT captions.", stage="captions")
    data = (render_ass(track, width, height) if suffix == ".ass" else render_srt(track)).encode("utf-8")
    store = AssetStore()
    store.output(output_path)
    with store.attempt() as attempt:
        temporary = attempt.path(suffix)
        Path(temporary).write_bytes(data)
        def validate(path):
            if Path(path).read_bytes() != data:
                raise MediaError("caption_write_failed", "The caption sidecar could not be validated.", stage="captions")
        return store.publish(attempt, temporary, output_path, validate=validate)


def _filter_value(path):
    # Escape both levels: filter-option parsing, then the filtergraph parser.
    value = Path(path).resolve().as_posix()
    value = re.sub(r"([\\':])", r"\\\1", value)
    return re.sub(r"([\\'\[\],;])", r"\\\1", value)


def burn_captions(video_path: str, track: CaptionTrack, output_path: str, *, cancel=None) -> str:
    metadata = probe_media(video_path, required=("video",))
    video = metadata.video
    if video.rotation or video.sample_aspect_ratio not in (None, 1):
        raise MediaError("caption_source_not_normalized", "Normalize the video rotation and pixel aspect before adding captions.", stage="captions")
    tolerance = 1_000_000 / float(video.frame_rate or 30)
    if track.duration_us > metadata.duration_us + tolerance:
        raise MediaError("caption_duration_mismatch", "The caption timeline exceeds the video duration.", stage="captions")
    from app.domain.export import ExportSpec
    from app.media.export import render_source
    from app.media.normalization import rational
    spec = ExportSpec(width=video.width, height=video.height, duration_us=track.duration_us,
                      frame_rate=rational(video.frame_rate or 30))
    return render_source(video_path, output_path, spec, captions=track, cancel=cancel)
