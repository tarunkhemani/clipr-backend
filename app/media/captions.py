"""Shared caption grouping. No provider calls, timing guesses or text-based identity."""
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re
from uuid import NAMESPACE_URL, uuid5

from pydantic import ValidationError

from app.domain.captions import CaptionGroup, CaptionToken, CaptionTrack
from app.domain.timeline import BIG_LOOK, CaptionStyle, Interval, Transcript, caption_style_for
from app.media.big_captions import beside_picture, group_big_words
from app.media.errors import MediaError

CAPTION_VERSION = "captions-v1"
# The renderer works in steps of 10 ms, so a cut through a word can leave a piece too short to draw.
SHORTEST_PIECE_US = 20_000
MAX_OCCURRENCES = 20_000


def seconds_us(value) -> int:
    try:
        number = Decimal(str(value))
        if not number.is_finite() or number < 0:
            raise ValueError()
        return int((number * 1_000_000).to_integral_value(rounding=ROUND_HALF_UP))
    except (ValueError, InvalidOperation, OverflowError) as exc:
        raise MediaError("invalid_caption_timing", "Caption times must be finite and nonnegative.", stage="captions") from exc


def _id(value: str) -> str:
    return uuid5(NAMESPACE_URL, CAPTION_VERSION + ":" + value).hex


def group_words(words: list[CaptionToken], style: CaptionStyle) -> list[CaptionGroup]:
    groups, pending = [], []

    def flush():
        if pending:
            groups.append(CaptionGroup(id=_id("|".join(w.id for w in pending)),
                text=" ".join(w.text for w in pending),
                timeline=Interval(start_us=pending[0].timeline.start_us, end_us=max(w.timeline.end_us for w in pending)),
                word_ids=[w.id for w in pending], words=list(pending)))
            pending.clear()

    if style.look == BIG_LOOK:
        for group in group_big_words(words, style):
            pending.extend(group)
            flush()
        return groups
    for word in words:
        if pending:
            end = max(w.timeline.end_us for w in pending)
            pause = word.timeline.start_us - end
            punctuation = re.search(r'[.!?;:][\"\u201d\u2019)]*$', pending[-1].text)
            # Overlapping observations stay in the same cue with their actual times.
            if pause >= 0 and (len(pending) >= style.words_per_cue or pause >= style.pause_break_us or punctuation):
                flush()
        pending.append(word)
    flush()
    return groups


def track_from_entries(entries: list[dict], duration_us: int, *, style=None,
                       source_start_us=0, protected_areas=()) -> CaptionTrack:
    """Compatibility dictionaries: explicit words or unsplit coarse phrases.

    New callers retain `id`, `start_us`, `end_us` and `timing_granularity`.
    Old `word/start/end` inputs get deterministic occurrence IDs at this boundary.
    A text-only entry is ALWAYS coarse, even when it contains just one word.
    """
    style = style or CaptionStyle()
    if type(source_start_us) is not int or source_start_us < 0 or type(duration_us) is not int or duration_us <= 0:
        raise MediaError("invalid_caption_timing", "Caption intervals require positive integer microsecond duration and a nonnegative origin.", stage="captions")
    if not entries or not any(str(e.get("text", e.get("word", ""))).strip() for e in entries):
        raise MediaError("missing_captions", "Caption text and timing are unavailable.", stage="captions")
    groups, words, seen = [], [], set()
    previous_start, covered = -1, 0
    try:
        for index, entry in enumerate(entries):
            start = entry["start_us"] if "start_us" in entry else seconds_us(entry["start"])
            end = entry["end_us"] if "end_us" in entry else seconds_us(entry["end"])
            Interval(start_us=start, end_us=end)
            if start < previous_start:
                raise ValueError("Caption input is out of order")
            previous_start = start
            text = entry.get("word", entry.get("text", ""))
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Empty caption occurrence")
            text = text.strip()
            identifier = entry.get("id") or _id(f"input:{index}:{start}:{end}:{text}")
            if identifier in seen:
                raise ValueError("Duplicate occurrence ID")
            seen.add(identifier)
            left, right = max(source_start_us, start), min(source_start_us + duration_us, end)
            if left >= right:
                continue
            # Callers pass the whole recording's words, so only those inside the clip count.
            covered += 1
            if covered > MAX_OCCURRENCES:
                raise MediaError("caption_track_too_large", "This caption request exceeds the supported occurrence limit.", stage="captions")
            mapped = Interval(start_us=left - source_start_us, end_us=right - source_start_us)
            granularity = entry.get("timing_granularity", "word" if "word" in entry else "segment")
            if granularity not in {"word", "segment"}:
                raise ValueError("Unknown caption timing granularity")
            precise = granularity == "word"
            if precise and right - left < SHORTEST_PIECE_US <= end - start:
                continue
            if precise:
                if len(text.split()) != 1:
                    raise ValueError("A timed word cannot contain a phrase")
                words.append(CaptionToken(id=identifier, text=text, timeline=mapped))
            else:
                if words:
                    groups.extend(group_words(words, style))
                    words = []
                groups.append(CaptionGroup(id=identifier, text=text, timeline=mapped,
                    word_ids=entry.get("word_ids", [])))
        groups.extend(group_words(words, style))
        if not groups:
            raise MediaError("missing_captions", "No captions cover this interval.", stage="captions")
        return CaptionTrack(duration_us=duration_us, groups=groups, style=style, protected_areas=list(protected_areas))
    except (ValidationError, ValueError, KeyError, TypeError) as exc:
        raise MediaError("invalid_caption_track", "Caption text, occurrence IDs or ordered timing need review.", stage="captions") from exc


def entries_from_transcript(transcript: Transcript) -> list[dict]:
    if transcript.timing_granularity == "word":
        return [{"id": w.id, "text": w.text, "start_us": w.source.start_us,
                 "end_us": w.source.end_us, "timing_granularity": "word"} for w in transcript.words]
    if transcript.timing_granularity == "segment" and transcript.segment_texts:
        return [{"id": _id(f"{transcript.id}:phrase:{i}"), "text": text,
                 "start_us": span.start_us, "end_us": span.end_us, "timing_granularity": "segment"}
                for i, (span, text) in enumerate(zip(transcript.segments, transcript.segment_texts))]
    raise MediaError("missing_captions", "No validated caption timing is available.", stage="captions")


def track_from_transcript(transcript: Transcript, duration_us: int, **options) -> CaptionTrack:
    return track_from_entries(entries_from_transcript(transcript), duration_us, **options)


def fit_clip_phrases(track, width=1080, height=1920):
    """Shrink the type until every cue fits, keeping its measured intervals."""
    if track.style.look == BIG_LOOK:
        return track  # Each cue shrinks on its own when it is drawn.
    from app.media.ass_captions import drawable_groups, layout_group
    styles = [track.style, *(track.style.model_copy(update={"size": size, "max_lines": 4, "chars_per_line": 100})
                             for size in (64, 54, 46, 38, 32))]
    for style in styles:
        candidate = track.model_copy(update={"style": style})
        try:
            for group in drawable_groups(candidate):
                layout_group(group, candidate, width, height)
            return candidate
        except MediaError as error:
            if error.code != "caption_layout_overflow" or style is styles[-1]:
                raise


def captions_below_picture(track, width, height, picture_bottom):
    """Use the lower matte when every cue fits there at phone-readable size."""
    from app.media.ass_captions import drawable_groups, layout_group

    groups = drawable_groups(track)
    if not groups:
        return track
    style = track.style.model_copy(update={"size": max(track.style.size, 88), "chars_per_line": 40, "max_lines": 4})
    candidate = track.model_copy(update={"style": style})
    scale = width / 1080
    try:
        block_height = max(layout_group(group, candidate, width, height).height for group in groups)
        margin = min(1000, int((height - picture_bottom - block_height) / scale) - 8)
        if margin >= track.style.margin_bottom:
            style = style.model_copy(update={"position": "bottom", "margin_bottom": margin})
            candidate = track.model_copy(update={"style": style})
            if all(layout_group(group, candidate, width, height).y >= picture_bottom for group in groups):
                return candidate
    except MediaError as error:
        if error.code not in {"caption_layout_overflow", "caption_safe_area_unavailable"}:
            raise
    return fit_clip_phrases(track, width, height)


def captions_for_fit_clip(track, video, canvas, *, canvas_height=None):
    """`canvas` is the picture area. `canvas_height` includes gameplay below it."""
    from app.media.framing import framing_geometry
    picture = framing_geometry(video, canvas, "fit")
    if track.style.look == BIG_LOOK:
        return beside_picture(track, canvas.width, canvas.height, canvas_height or canvas.height,
                              picture.offset_y, picture.offset_y + picture.scaled_height)
    return captions_below_picture(track, canvas.width, canvas.height, picture.offset_y + picture.scaled_height)


def reflow_fit_captions(track, video, previous_canvas, canvas, *, canvas_height=None):
    # Refit automatically placed captions, retaining any custom typography or position.
    automatic = track.model_copy(update={"style": caption_style_for(track.style.look)})
    try:
        previous = captions_for_fit_clip(automatic, video, previous_canvas, canvas_height=canvas_height)
    except MediaError as error:
        if error.code not in {"caption_layout_overflow", "caption_safe_area_unavailable"}:
            raise
        return track
    return captions_for_fit_clip(automatic, video, canvas, canvas_height=canvas_height) if previous.style == track.style else track


def track_from_sequence(sequence, transcripts, *, include_hidden=False):
    """Render saved display text; retain measured words only when it still maps.

    A corrected word keeps its occurrence timing. Changes to the word count or
    unavailable/ambiguous alignment remain explicit phrase cues, never guessed
    word timing. Repeated source occurrences get stable output-occurrence IDs.
    """
    from collections import Counter
    if not sequence.captions or (not include_hidden and sequence.reviewed_cut and not sequence.reviewed_cut.captions_enabled):
        return None, []
    occurrences = {w.id: (t, w) for t in transcripts for w in t.words}
    counts = Counter(w for cue in sequence.captions for w in cue.word_ids)
    review = sequence.reviewed_cut
    groups, coarse = [], False
    for cue in sequence.captions:
        texts = cue.text.split()
        words, ids = [], []
        precise = bool(cue.word_ids) and len(texts) == len(cue.word_ids)
        for index, word_id in enumerate(cue.word_ids):
            identifier = (word_id if counts[word_id] == 1 else
                          _id(f"sequence:{sequence.id}:cue:{cue.id}:word:{word_id}"))
            ids.append(identifier)
            occurrence = occurrences.get(word_id)
            mapped = []
            if occurrence:
                transcript, word = occurrence
                if transcript.timing_granularity == "word" and word.source is not None:
                    if review and transcript.asset_id == review.source_asset_id:
                        # Picture splits in a reviewed cut share one continuous source clock.
                        left = max(word.source.start_us, review.source.start_us) - review.source.start_us
                        right = min(word.source.end_us, review.source.end_us) - review.source.start_us
                        if left < right:
                            mapped.append((left, right))
                    else:
                        spoken_until = None
                        for item in sequence.items:
                            if item.asset_id != transcript.asset_id or item.source is None:
                                continue
                            left, right = max(word.source.start_us, item.source.start_us), min(word.source.end_us, item.source.end_us)
                            if left < right:
                                goes_on, spoken_until = left == spoken_until, right
                                left, right = item.source_to_sequence_us(left), item.source_to_sequence_us(right)
                                if left < cue.timeline.end_us and right > cue.timeline.start_us:
                                    if mapped and goes_on and mapped[-1][1] == left:
                                        mapped[-1] = mapped[-1][0], right  # The picture cuts while the word is spoken.
                                    else:
                                        mapped.append((left, right))
                    # Narration transcripts map through the audio track, which
                    # can accompany still images rather than the spoken source.
                    if not mapped:
                        for item in sequence.audio:
                            if item.asset_id != transcript.asset_id or item.role != "narration":
                                continue
                            left, right = max(word.source.start_us, item.source.start_us), min(word.source.end_us, item.source.end_us)
                            if left < right:
                                left += item.timeline.start_us - item.source.start_us
                                right += item.timeline.start_us - item.source.start_us
                                if left < cue.timeline.end_us and right > cue.timeline.start_us:
                                    mapped.append((left, right))
            if precise and len(mapped) == 1:
                words.append(CaptionToken(id=identifier, text=texts[index],
                                         timeline=Interval(start_us=mapped[0][0], end_us=mapped[0][1])))
            else:
                precise = False
        if (precise and words and words[0].timeline.start_us == cue.timeline.start_us
                and max(w.timeline.end_us for w in words) == cue.timeline.end_us
                and all(b.timeline.start_us >= a.timeline.start_us for a, b in zip(words, words[1:]))):
            group = CaptionGroup(id=cue.id, text=" ".join(texts), timeline=cue.timeline, word_ids=ids, words=words)
        else:
            coarse = True
            group = CaptionGroup(id=cue.id, text=cue.text, timeline=cue.timeline, word_ids=ids)
        groups.append(group)
    track = CaptionTrack(duration_us=sequence.duration_us, groups=groups, style=sequence.caption_style,
                         protected_areas=sequence.protected_areas)
    warnings = ["Some captions use phrase timing because their saved text or alignment has no exact word mapping."] if coarse else []
    return track, warnings
