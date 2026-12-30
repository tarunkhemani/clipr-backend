"""The "big-yellow" caption look: a few large words, the spoken one lit, clear of app buttons.

Grouping never changes a measured word time. Layout shrinks a cue until it fits, so an edited or
phrase-timed cue still draws. Positions come from the saved style, so every render of a clip agrees.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import re
import struct

from PIL import ImageFont

from app.domain.timeline import BIG_LOOK, caption_style_for
from app.media.errors import MediaError
from app.media.versions import BIG_FONT, FALLBACK_FONT

HOLD_US = 250_000       # The last word stays a moment when nobody speaks next.
POP = 1.08              # Size of the spoken word.
MIN_SIZE = 32           # Pixels on a 1080-wide canvas.
LINE = 1.24             # Distance between lines, in em. Marks above and below Hindi letters need more.
HINDI_LINE = 1.45
REFERENCE = 200         # Words are measured once at this size and scaled.
COMFORTABLE_SIZE = 88   # Smallest size worth using to stay off a letterboxed picture.
COVERED = .15           # Part of a face behind the text that counts as covered.
SENTENCE_END = re.compile(r"[.!?…।]+[\"'”’)\]]*$")


def group_big_words(words, style):
    """Two to four words, never across a sentence end or pause, and rarely one word alone.

    Returns lists of words. Overlapping observations stay together, so a group can exceed the limit.
    """
    phrases, phrase, end = [], [], 0
    for word in words:
        pause = word.timeline.start_us - end
        if phrase and pause >= 0 and (pause >= style.pause_break_us or SENTENCE_END.search(phrase[-1].text)):
            phrases.append(phrase)
            phrase = []
        phrase.append(word)
        end = max(end, word.timeline.end_us)
    if phrase:
        phrases.append(phrase)
    groups = []
    for phrase in phrases:
        separable, end = [], 0
        for word in phrase:
            separable.append(word.timeline.start_us >= end)
            end = max(end, word.timeline.end_us)
        separable[0] = True
        # best[n] is the cheapest split of the first n words: (cost, start of its last group).
        best = [(0, 0)]
        for last in range(1, len(phrase) + 1):
            options = []
            for size in range(1, last + 1):
                if size > style.words_per_cue and options:
                    break
                first = last - size
                if separable[first]:
                    options.append((best[first][0] + _group_cost(phrase[first:last], style), first))
            best.append(min(options, key=lambda option: option[0]))  # A tie keeps the later group short.
        cuts, last = [], len(phrase)
        while last:
            first = best[last][1]
            cuts.append(phrase[first:last])
            last = first
        groups.extend(reversed(cuts))
    return groups


def _group_cost(part, style):
    letters = len(" ".join(word.text for word in part))
    if len(part) == 1:
        cost = 6 if letters >= 8 else 30
    else:
        cost = {2: 3, 3: 0}.get(len(part), 4 * (len(part) - 3))
    return cost + max(0, letters - style.chars_per_line) ** 2 + 12 * sum(word.text.endswith(",") for word in part[:-1])


def shown(text):
    """Capitals without the punctuation that only adds clutter. Question and exclamation marks stay."""
    return (re.sub(r"[,.;:…।]+([\"”’)\]]*)$", r"\1", text) or text).upper()


@lru_cache(maxsize=16)
def _windows_height(path, modified_ns):
    """libass sizes type by the font's Windows line height. Return that height in em."""
    with open(path, "rb") as stream:
        data = stream.read()
    tables = {}
    for index in range(struct.unpack_from(">H", data, 4)[0]):
        tag, _, offset, _ = struct.unpack_from(">4sIII", data, 12 + 16 * index)
        tables[tag] = offset
    units, = struct.unpack_from(">H", data, tables[b"head"] + 18)
    ascent, descent = struct.unpack_from(">HH", data, tables[b"OS/2"] + 74)
    return (ascent + descent) / units


@dataclass(frozen=True)
class Face:
    path: object
    font: ImageFont.FreeTypeFont
    family: str
    line: float
    ass_scale: float
    bold: bool


@lru_cache(maxsize=4096)
def _drawable(path, modified_ns, text):
    """Whether a font has every letter. Placing captions asks this for the same words many times."""
    from app.media.ass_captions import _supports_text, caption_font
    return _supports_text(caption_font(REFERENCE, path), text)


def _face(text):
    from app.core.settings import get_settings
    from app.media.ass_captions import caption_font
    for path in (BIG_FONT, get_settings().font_path, FALLBACK_FONT):
        font = caption_font(REFERENCE, path)
        if _drawable(path, path.stat().st_mtime_ns, text):
            try:
                scale = _windows_height(str(path), path.stat().st_mtime_ns)
            except (KeyError, struct.error):
                scale = sum(font.getmetrics()) / REFERENCE
            hindi = path == FALLBACK_FONT
            return Face(path, font, font.getname()[0], HINDI_LINE if hindi else LINE, scale, hindi)
    raise MediaError("caption_glyph_unavailable", "The caption fonts do not support some characters. Choose a supported font or correct the text.", stage="captions")


@dataclass(frozen=True)
class BigLayout:
    lines: tuple[tuple[int, ...], ...]
    x: int
    y: int
    width: int
    height: int
    font_size: float
    stroke: float
    font_family: str
    tokens: tuple[str, ...]
    places: tuple[tuple[float, float], ...]  # The middle of each word.
    ass_size: float
    bold: bool


def _rows(widths, gap, room, limit):
    """The fewest lines that fit, with the longest as short as possible. None when they need more than `limit`."""
    grow = POP - 1

    def wrap(bound):
        rows, row, length = [], [], 0
        for index, width in enumerate(widths):
            longer = length + gap + width if row else width
            if longer + max(widths[i] for i in [*row, index]) * grow > bound:
                if not row:
                    return None
                rows.append(tuple(row))
                row, longer = [], width
                if width * POP > bound:
                    return None
            row.append(index)
            length = longer
        return [*rows, tuple(row)]

    rows = wrap(room)
    if rows is None or len(rows) > limit:
        return None
    low, high = 0, room
    for _ in range(12 if len(rows) > 1 else 0):
        middle = (low + high) / 2
        tighter = wrap(middle)
        if tighter and len(tighter) == len(rows):
            rows, high = tighter, middle
        else:
            low = middle
    return rows


def safe_band(style, width, height, canvas_height):
    """The rows a caption may use: inside the picture and clear of what the apps draw over a post."""
    scale = width / 1080
    top, bottom = style.margin_top * scale, min(height, canvas_height - style.margin_bottom * scale)
    if bottom - top < height * .15:  # A canvas that is not a tall phone picture has no such band.
        top, bottom = height * .06, height * .94
    return math.ceil(top), math.floor(bottom)


def layout_big(group, track, width, height, *, canvas_height=None, timed_areas=()):
    style, scale, canvas_height = track.style, width / 1080, canvas_height or height
    tokens = tuple(shown(w.text) for w in group.words) if group.words else tuple(shown(t) for t in group.text.split())
    face = _face(" ".join(tokens))
    stroke = style.stroke_width * scale
    reference = [face.font.getlength(token) / REFERENCE for token in tokens]
    space = face.font.getlength(" ") / REFERENCE
    room = width - 2 * (style.margin_x * scale + stroke)
    few = bool(group.words) and len(tokens) <= 4
    largest, smallest = style.size * scale, min(style.size, MIN_SIZE) * scale
    sizes = [largest * (1 - step / 40) for step in range(40) if largest * (1 - step / 40) > smallest] + [smallest]
    band = safe_band(style, width, height, canvas_height)
    areas = [(r.x * width, r.y * height, (r.x + r.width) * width, (r.y + r.height) * height)
             for r in (*track.protected_areas, *timed_areas)]
    bands = [band]
    if areas:
        # A protected picture matters more than the space the apps may cover.
        bands.append((min(band[0], math.ceil(height * .06)), max(band[1], math.floor(height * .94))))
    fitted = False
    for top, bottom in bands:
        for size in sizes:
            widths = [value * size for value in reference]
            # The spoken word grows, so the gap leaves room for that.
            gap = space * size * 1.15 + stroke * .6 + max(widths) * (POP - 1) / 2
            step = size * face.line
            limit = 2 if few else 4
            if size == smallest:
                limit = max(limit, int((bottom - top - 2 * stroke) / step))
            rows = _rows(widths, gap, room, limit) if room > 0 else None
            box_h = math.ceil(len(rows) * step + 2 * stroke) if rows else 0
            if rows is None or box_h > bottom - top:
                continue
            fitted = True
            lengths = [sum(widths[i] for i in row) + gap * (len(row) - 1) for row in rows]
            box_w = math.ceil(max(length + max(widths[i] for i in row) * (POP - 1)
                                  for length, row in zip(lengths, rows)) + 2 * stroke)
            x = (width - box_w) // 2
            preferred = {"top": top, "center": (top + bottom - box_h) // 2, "bottom": bottom - box_h}[style.position]
            candidates = [preferred, top, bottom - box_h]
            for _, upper, _, lower in areas:
                candidates.extend([math.floor(upper - box_h), math.ceil(lower)])
            free = [y for y in candidates if top <= y and y + box_h <= bottom and all(
                x + box_w <= left or x >= right or y + box_h <= upper or y >= lower for left, upper, right, lower in areas)]
            if not free:
                continue
            y = min(free, key=lambda value: (abs(value - preferred), value))
            places = [None] * len(tokens)
            for number, (row, length) in enumerate(zip(rows, lengths)):
                left = width / 2 - length / 2
                for index in row:
                    places[index] = (left + widths[index] / 2, y + stroke + step * (number + .5))
                    left += widths[index] + gap
            return BigLayout(tuple(rows), x, y, box_w, box_h, size, stroke, face.family, tokens, tuple(places),
                             size * face.ass_scale, face.bold)
    if fitted:
        raise MediaError("caption_safe_area_unavailable", "No safe caption band fits across this cue and the protected regions. Review the shot framing or caption position.", stage="captions")
    raise MediaError("caption_layout_overflow", "A caption is too long for the safe area. Shorten the text.", stage="captions")


def big_events(group, layout, style, finish, ticks, color, text):
    """Yield (layer, start, end, text) with times in ASS ticks. Each word is drawn on its own, so nothing shifts."""
    start = ticks(group.timeline.start_us)
    for index, (token, (x, y)) in enumerate(zip(layout.tokens, layout.places)):
        base = (f"\\an5\\pos({x:.1f},{y:.1f})\\fn{layout.font_family}\\b{int(layout.bold)}\\fs{layout.ass_size:.1f}"
                f"\\bord{layout.stroke:g}\\shad0\\3c{color(style.stroke_color)}\\q2")
        plain = f"{{{base}\\1c{color(style.color)}}}{text(token)}"
        if not group.words:
            yield 1, start, finish, plain
            continue
        # A word stays lit until the next one starts, so the highlight never blinks off mid-line.
        lit = ticks(group.words[index].timeline.start_us)
        until = ticks(group.words[index + 1].timeline.start_us) if index + 1 < len(group.words) else finish
        yield 1, start, lit, plain
        yield 2, lit, until, (f"{{{base}\\1c{color(style.highlight_color)}\\fscx92\\fscy92"
                              f"\\t(0,90,\\fscx{POP * 100:g}\\fscy{POP * 100:g})}}{text(token)}")
        yield 1, until, finish, plain


def beside_picture(track, width, height, canvas_height, picture_top, picture_bottom):
    """Move captions onto the black bar above or below a letterboxed picture when large type fits there."""
    style, scale = caption_style_for(BIG_LOOK), width / 1080
    top, bottom = safe_band(style, width, height, canvas_height)
    above, below = min(bottom, picture_top) - top, bottom - max(top, picture_bottom)
    size = min(style.size, int((max(above, below) / scale - 2 * style.stroke_width) / (2 * LINE)))
    if size < COMFORTABLE_SIZE:
        return track
    if below >= above:
        changes = {"size": size}  # The bottom of the safe band is already below the picture.
    else:
        block = 2 * size * LINE + 2 * style.stroke_width
        changes = {"size": size, "position": "top", "margin_top": int(picture_top / scale - block)}
    return track.model_copy(update={"style": track.style.model_copy(update=changes)})


def clear_of_faces(track, width, height, canvas_height, samples):
    """Move the captions of a whole clip to the top when that uncovers faces for much of it.

    `samples` holds (time_us, [(left, top, right, bottom), ...]) in output pixels. One steady position
    per clip is saved in the style, so later edits and exports keep it.
    """
    default = caption_style_for(BIG_LOOK)
    if track.style != default:
        return track
    from app.media.ass_captions import drawable_groups
    raised = track.model_copy(update={"style": default.model_copy(update={"position": "top"})})

    def covered(option):
        seen = hidden = 0
        for time_us, faces in samples:
            cues = [g for g in drawable_groups(option) if g.timeline.start_us < time_us + 1_000_000 and g.timeline.end_us > time_us - 1_000_000]
            if not cues:
                continue
            seen += 1
            boxes = [layout_big(cue, option, width, height, canvas_height=canvas_height) for cue in cues]
            hidden += any(overlap_part(face, box) >= COVERED for face in faces for box in boxes)
        return seen, hidden

    try:
        seen, now = covered(track)
        # One sampled frame is weak evidence, because the detector also finds faces in shirts and scenery.
        if now < 2 or now * 3 < seen:
            return track
        return raised if covered(raised)[1] * 2 <= now else track
    except MediaError:
        return track  # The renderer reports a cue that cannot be drawn.


def overlap_part(face, box):
    """How much of a face is behind the text."""
    left, top, right, bottom = face
    wide = min(right, box.x + box.width) - max(left, box.x)
    tall = min(bottom, box.y + box.height) - max(top, box.y)
    return max(0, wide) * max(0, tall) / ((right - left) * (bottom - top))
