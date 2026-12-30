"""The big-yellow look: grouping, layout, drawing, and unchanged saved data for the classic look."""
import hashlib
import re
from fractions import Fraction
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.domain.captions import TimedCaptionArea
from app.domain.clip_review import ClipReviewEdit
from app.domain.export import ExportSpec
from app.domain.timeline import CaptionStyle, Interval, ProtectedArea, caption_style_for
from app.media.ass_captions import layout_group, left_out_captions, render_ass, render_srt
from app.media.big_captions import HOLD_US, clear_of_faces, shown
from app.media.captions import captions_for_fit_clip, fit_clip_phrases, reflow_fit_captions, track_from_entries
from app.media.arcade_split import STOCK_ID, picture_spec
from app.media.errors import MediaError
from app.media.probe import MediaStream
from app.media.versions import BIG_FONT, CAPTION_LOOK_VERSION

BIG = caption_style_for("big-yellow")
WIDE = MediaStream(index=0, kind="video", codec="h264", start_us=0, duration_us=9_000_000, width=1920, height=1080,
                   rotation=0, sample_aspect_ratio=Fraction(1))


def words(text, start=0, each=300_000, length=250_000):
    return [{"id": f"{start + i:032x}", "text": token, "start_us": start + i * each, "end_us": start + i * each + length,
             "timing_granularity": "word"} for i, token in enumerate(text.split())]


def big_track(entries, duration=10_000_000, **options):
    return track_from_entries(entries, duration, style=options.pop("style", BIG), **options)


def dialogue(ass):
    return [re.match(r"Dialogue: (\d),([\d:.]+),([\d:.]+),Default,,0,0,0,,\{(.*?)\}(.*)", line).groups()
            for line in ass.splitlines() if line.startswith("Dialogue")]


def test_classic_style_keeps_its_saved_bytes_and_the_look_is_pinned_to_its_font():
    assert "look" not in CaptionStyle().model_dump() and "look" not in CaptionStyle().model_dump_json()
    assert CaptionStyle.model_validate(BIG.model_dump()) == BIG and BIG.model_dump()["look"] == "big-yellow"
    assert caption_style_for("classic") == CaptionStyle()
    assert CAPTION_LOOK_VERSION == "big-yellow-v1"
    assert hashlib.sha256(BIG_FONT.read_bytes()).hexdigest() == "a4ba3a92350ebb031da0cb47630ac49eb265082ca1bc0450442f4a83ab947cab"


def test_groups_hold_two_to_four_words_and_break_at_sentences_and_pauses():
    entries = words("The worst behavior award goes to Bilzo. Your laptop got stolen, didn't it?")
    entries += words("Wait what", start=9_000_000)
    track = big_track(entries)
    texts = [group.text for group in track.groups]
    assert " ".join(texts) == " ".join(entry["text"] for entry in entries)
    assert all(2 <= len(group.words) <= 4 for group in track.groups)
    assert any(text.endswith("Bilzo.") for text in texts) and texts[-1] == "Wait what"
    assert any(text.endswith("stolen,") for text in texts)
    for group in track.groups:
        assert [(w.timeline.start_us, w.timeline.end_us) for w in group.words] == [
            (e["start_us"], e["end_us"]) for e in entries if e["id"] in group.word_ids]


def test_overlapping_words_stay_together_and_equal_starts_still_draw():
    entries = words("one two three four five six", each=100_000, length=350_000)
    group, = big_track(entries).groups
    assert len(group.words) == 6
    together = words("Go now", each=0)
    together[1]["id"] = "f" * 32
    assert {text for *_, text in dialogue(render_ass(big_track(together), 1080, 1920))} == {"GO", "NOW"}


def test_shown_text_drops_only_trailing_clutter():
    assert [shown(t) for t in ("Hey,", "what?", "no!", "$3.50.", "...", "wait...”", "है।")] == [
        "HEY", "WHAT?", "NO!", "$3.50", "...", "WAIT”", "है"]


def test_each_word_lights_at_its_time_and_the_cue_never_blinks():
    track = big_track(words("Got stolen though", start=1_000_000))
    lines = dialogue(render_ass(track, 1080, 1920))
    lit = [(start, end, text) for layer, start, end, tags, text in lines if layer == "2"]
    assert lit == [("0:00:01.00", "0:00:01.30", "GOT"), ("0:00:01.30", "0:00:01.60", "STOLEN"),
                   ("0:00:01.60", "0:00:02.10", "THOUGH")]
    for name in ("GOT", "STOLEN", "THOUGH"):
        spans = sorted((start, end) for *_, start, end, _, text in lines if text == name)
        assert spans[0][0] == "0:00:01.00" and spans[-1][1] == "0:00:02.10"
        assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
        assert len({re.search(r"\\pos\([^)]*\)", tags)[0] for *_, tags, text in lines if text == name}) == 1
    assert HOLD_US == 250_000 and "Got stolen though" in render_srt(track)


def test_the_hold_stops_at_the_next_cue_and_at_the_end():
    entries = words("Hey you.") + words("Go on", start=600_000)
    lines = dialogue(render_ass(big_track(entries, 1_200_000), 1080, 1920))
    assert max(end for *_, end, _, text in lines if text == "YOU") == "0:00:00.60"
    assert max(end for *_, end, _, text in lines if text == "ON") == "0:00:01.20"


def test_only_cues_near_a_reserved_area_lose_their_hold():
    entries = words("Hey you.") + words("Go on.", start=2_000_000)
    face = TimedCaptionArea(timeline=Interval(start_us=0, end_us=1_000_000), area=ProtectedArea(x=.3, y=.7, width=.4, height=.2))
    ends = [{text: max(end for *_, end, _, word in dialogue(render_ass(big_track(entries, 4_000_000), 1080, 1920, exclusions=areas)) if word == text)
             for text in ("YOU", "ON")} for areas in ((), (face,))]
    assert ends[0]["ON"] == ends[1]["ON"] and ends[1]["YOU"] < ends[0]["YOU"]


@pytest.mark.parametrize("text", ["Go", "The worst behavior award", "Supercalifragilisticexpialidocious okay",
                                  "WWWWWWWWWWWW MMMMMMMMMMMM"])
def test_words_stay_inside_the_area_apps_leave_clear(text):
    for scale in (1, .5):
        width, height = int(1080 * scale), int(1920 * scale)
        track = big_track(words(text))
        for group in track.groups:
            layout = layout_group(group, track, width, height)
            assert layout.x >= 192 * scale - 1 and layout.x + layout.width <= 888 * scale + 1
            assert layout.y >= 288 * scale - 1 and layout.y + layout.height <= 1248 * scale + 1
            assert len(layout.lines) <= 2


def test_long_edited_phrase_shrinks_without_a_guessed_highlight():
    phrase = "An edited line that is much longer than the four words this look normally shows at once on the screen."
    track = big_track([{"text": phrase, "start": 0, "end": 2}])
    layout = layout_group(track.groups[0], track, 1080, 1920)
    assert len(layout.lines) <= 4 and layout.font_size < BIG.size
    assert {layer for layer, *_ in dialogue(render_ass(track, 1080, 1920))} == {"1"}
    with pytest.raises(MediaError) as error:
        render_ass(big_track([{"text": "W" * 1000, "start": 0, "end": 2}]), 1080, 1920)
    assert error.value.code == "caption_layout_overflow"


def test_hindi_uses_the_bundled_fallback():
    track = big_track(words("यह बहुत मज़ेदार clip है।"))
    ass = render_ass(track, 1080, 1920)
    assert "\\fnNoto Sans Devanagari" in ass and "मज़ेदार" in ass and "।" not in ass


@pytest.mark.parametrize("look", ["big-yellow", "classic"])
@pytest.mark.parametrize("letters", ["یہ بہت اچھا", "இது நல்ல", "ইহা ভাল", "ਇਹ ਚੰਗਾ", "это хорошо", "これはいい"])
def test_a_missing_letter_costs_one_caption_and_never_the_clip(look, letters):
    entries = [*words("hello there friend."), *words(f"{letters}.", 2_000_000), *words("good morning friend.", 4_000_000)]
    track = track_from_entries(entries, 10_000_000, style=caption_style_for(look))
    ass = render_ass(track, 1080, 1920)
    assert "hello" in ass.lower() and "morning" in ass.lower() and not any(letter in ass for letter in letters.split())
    assert left_out_captions(track) == sum(any(word.text.strip(".") in letters for word in group.words) for group in track.groups) > 0
    # The saved words stay complete, for editing and for the subtitle file.
    assert all(letter in render_srt(track) for letter in letters.split())
    assert fit_clip_phrases(track).groups == track.groups


@pytest.mark.parametrize("look", ["big-yellow", "classic"])
def test_signs_without_a_font_are_left_out_of_their_caption(look):
    track = track_from_entries(words("♪ hello♪ 😀 world 👍🏽"), 10_000_000, style=caption_style_for(look))
    ass = render_ass(track, 1080, 1920)
    assert "hello" in ass.lower() and "world" in ass.lower() and not set("♪😀👍🏽") & set(ass)
    assert left_out_captions(track) == 0
    only = track_from_entries(words("♪ ♪"), 10_000_000, style=caption_style_for(look))
    assert "Dialogue" not in render_ass(only, 1080, 1920) and left_out_captions(only) == 0


def test_hindi_keeps_its_letters_when_a_sign_is_left_out():
    track = big_track(words("यह ♪ मज़ेदार ₹500"))
    ass = render_ass(track, 1080, 1920)
    assert "मज़ेदार" in ass and "₹500" in ass and "♪" not in ass
    # Leaving out the sign for money would change the meaning, so such a caption is left out completely.
    assert "500" not in render_ass(big_track(words("only ⨋500")), 1080, 1920)


def test_literal_ass_commands_are_text():
    line = [text for *_, text in dialogue(render_ass(big_track(words(r"a\nb no")), 1080, 1920))][0]
    assert line == "A\\\u2060NB"


def test_gameplay_keeps_captions_in_the_source_panel():
    track = big_track(words("The worst behavior award"))
    for group in track.groups:
        layout = layout_group(group, track, 1080, 1152, canvas_height=1920)
        assert 288 <= layout.y and layout.y + layout.height <= 1152


def test_letterboxed_captions_use_the_clear_bar_beside_the_picture():
    spec = ExportSpec(duration_us=10_000_000)
    track = big_track(words("The worst behavior award"))
    full = captions_for_fit_clip(track, WIDE, spec, canvas_height=1920)
    panel = picture_spec(spec, STOCK_ID)
    split = captions_for_fit_clip(track, WIDE, panel, canvas_height=1920)
    for group in full.groups:
        layout = layout_group(group, full, 1080, 1920)
        assert 288 <= layout.y and layout.y + layout.height <= 657
    for group in split.groups:
        layout = layout_group(group, split, 1080, panel.height, canvas_height=1920)
        assert 879 <= layout.y and layout.y + layout.height <= 1152
    assert full.groups == split.groups == track.groups and split.style.size >= 88
    # Adding or removing gameplay moves automatic captions and keeps chosen ones.
    assert reflow_fit_captions(full, WIDE, spec, panel, canvas_height=1920) == split
    chosen = full.model_copy(update={"style": full.style.model_copy(update={"color": "#FF0000"})})
    assert reflow_fit_captions(chosen, WIDE, spec, panel, canvas_height=1920) == chosen
    assert fit_clip_phrases(track) == track


def test_protected_areas_move_or_shrink_a_cue_and_an_impossible_one_is_reported():
    panels = [ProtectedArea(x=0, y=0, width=1, height=.4), ProtectedArea(x=0, y=.6, width=1, height=.4)]
    track = big_track(words("The worst behavior award"), protected_areas=panels)
    for group in track.groups:
        layout = layout_group(group, track, 1080, 1920)
        assert 768 <= layout.y and layout.y + layout.height <= 1152
    blocked = track.model_copy(update={"protected_areas": [ProtectedArea(x=0, y=0, width=1, height=1)]})
    with pytest.raises(MediaError) as error:
        layout_group(blocked.groups[0], blocked, 1080, 1920)
    assert error.value.code == "caption_safe_area_unavailable"


def test_captions_move_up_only_when_that_uncovers_large_faces():
    track = big_track(words("word " * 30))
    mouth, forehead = (300, 700, 800, 1200), (300, 250, 800, 640)
    samples = [(second * 1_000_000, [mouth]) for second in (1, 3, 5, 7)]
    moved = clear_of_faces(track, 1080, 1920, 1920, samples)
    assert moved.style.position == "top" and moved.groups == track.groups
    assert layout_group(moved.groups[0], moved, 1080, 1920).y == 288
    for unchanged in ([], samples[:1], [(t, []) for t, _ in samples], [(t, [mouth, forehead]) for t, _ in samples],
                      [*samples[:2], *[(t * 1_000_000, []) for t in (2, 4, 5, 6, 7, 8)]]):
        assert clear_of_faces(track, 1080, 1920, 1920, unchanged) == track
    chosen = track.model_copy(update={"style": BIG.model_copy(update={"size": 90})})
    assert clear_of_faces(chosen, 1080, 1920, 1920, samples) == chosen


def test_faces_follow_the_portrait_crop():
    from face_crop import crop_left, output_faces
    geometry, picture = SimpleNamespace(scaled_width=3414), SimpleNamespace(width=1080, height=1920)
    data = {"mode": "dynamic", "detections": [{"time": 1., "cx_fraction": .3}, {"time": 5., "cx_fraction": .7}],
            "faces": [(1., [(.27, .3, .33, .5), (.68, .3, .74, .5), (.3, .3, .31, .32)]), (5., [(.68, .3, .74, .5)])]}
    first, second = output_faces(data, geometry, picture)
    assert first[0] == 1_000_000 and len(first[1]) == len(second[1]) == 1
    assert first[1][0][0] == pytest.approx(.27 * 3414 - crop_left(data, geometry, picture, 1.))
    assert crop_left({}, geometry, picture, 0) == 1167


def test_turned_face_detector_loads_and_ignores_a_blank_picture(tmp_path):
    import cv2
    import numpy as np
    from app.media.clear_faces import MODEL, face_boxes
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
    path = tmp_path / "blank.png"
    cv2.imwrite(str(path), np.full((360, 640, 3), 90, np.uint8))
    assert face_boxes(path) == [] and face_boxes(tmp_path / "missing.png") == []


def test_review_edit_takes_a_look_or_a_style():
    edit = {"revision": 1, "expected_revision": 1, "interval": Interval(start_us=0, end_us=1), "caption_look": "big-yellow"}
    assert ClipReviewEdit(**edit).caption_look == "big-yellow"
    with pytest.raises(ValidationError, match="not both"):
        ClipReviewEdit(**edit, caption_style=CaptionStyle())
    with pytest.raises(ValidationError):
        ClipReviewEdit(**{**edit, "caption_look": "other"})
