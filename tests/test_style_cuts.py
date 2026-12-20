"""S06 cuts preserve source occurrences and explain every rejected edge."""
import pytest

from app.domain.base import new_id
from app.domain.dialogue import DialogueOptions, dialogue_boundaries
from app.domain.dialogue_discovery import build_style_cuts
from app.domain.speech import CoverageGap, SpeechCoverage
from app.domain.timeline import Word
from test_dialogue import span, transcript_fixture


OPTIONS = DialogueOptions(min_duration_us=1_000_000, max_duration_us=88_000_000)
SOURCE_HASH = "a" * 64


def timed_dialogue(lines, *, gap=None):
    texts = [text for _, _, text in lines]
    analysis = transcript_fixture(timing="segment", text=" ".join(texts), segment_texts=texts,
                                  segments=[span(start, end) for start, end, _ in lines])
    duration = max(end for _, end, _ in lines) + 1_000_000
    analysis.source_interval = span(0, duration)
    if gap:
        analysis.coverage = SpeechCoverage(covered_intervals=[span(0, gap.start_us), span(gap.end_us, duration)],
            gaps=[CoverageGap(interval=gap, reason="boundary_conflict")])
    return dialogue_boundaries(analysis, phrase_edges=True), duration


def proposed(dialogue, setup, anchor, payoff, *, needs_media=False):
    rows = dict(setup=setup, anchor=anchor, payoff=payoff)
    return {**rows, "section": dialogue.coverage_sections[anchor - 1],
            "quote": dialogue.units[anchor - 1].text, "reason": "A scripted moment.", "needs_media": needs_media,
            "occurrences": {role: dialogue.units[row - 1].occurrence_ids for role, row in rows.items()}}


def construct(dialogue, duration, proposals):
    return build_style_cuts(dialogue, OPTIONS, duration, SOURCE_HASH, proposals)


def test_comeback_keeps_the_boast_reply_and_pause_on_the_original_clock():
    dialogue, duration = timed_dialogue([
        (720_000_000, 721_000_000, "How was your weekend?"),
        (722_000_000, 724_000_000, "I've never lost a debate."),
        (725_000_000, 726_400_000, "Does the other person know?"),
        (729_000_000, 730_000_000, "On to the next topic."),
    ])
    result = construct(dialogue, duration, [proposed(dialogue, 2, 3, 3)])
    cut, = result["cuts"]
    moment, = result["moments"]
    receipt, = result["proposals"]
    assert (cut["start_us"], cut["end_us"]) == (722_000_000, 726_400_000)
    assert cut["text"] == "I've never lost a debate. Does the other person know?"
    assert cut["occurrence_ids"] == dialogue.units[1].occurrence_ids + dialogue.units[2].occurrence_ids
    assert cut["before"]["occurrence_ids"] == dialogue.units[0].occurrence_ids
    assert cut["after"]["text"] == "On to the next topic."
    assert cut["cut_id"] == receipt["cut_id"] and moment["cut_ids"] == [cut["cut_id"]]
    assert cut["moment_id"] == moment["moment_id"] == receipt["moment_id"]
    assert receipt["requested_edges"] == receipt["resolved_edges"] == {
        "start_us": 722_000_000, "end_us": 726_400_000,
        "start_ref": dialogue.units[1].occurrence_ids[0], "end_ref": dialogue.units[2].occurrence_ids[0]}


@pytest.mark.parametrize(("length", "reason"), [
    (999_999, "below_min_duration"), (1_000_000, None), (88_000_000, None), (88_000_001, "above_max_duration"),
])
def test_one_line_joke_uses_inclusive_exact_limits_without_borrowing_a_neighbor(length, reason):
    start, end = 2_000_007, 2_000_007 + length
    dialogue, duration = timed_dialogue([
        (0, 1_600_000, "Did we send the notes?"),
        (start, end, "My calendar and I are no longer on speaking terms."),
        (end + 200_000, end + 1_500_000, "The meeting is at ten."),
    ])
    result = construct(dialogue, duration, [proposed(dialogue, 2, 2, 2)])
    receipt, = result["proposals"]
    assert (receipt["resolved_edges"]["start_us"], receipt["resolved_edges"]["end_us"]) == (start, end)
    assert receipt.get("reason") == reason
    if reason:
        assert result["cuts"] == [] and "cut_id" not in receipt
    else:
        cut, = result["cuts"]
        assert (cut["start_us"], cut["end_us"], cut["text"]) == (start, end, dialogue.units[1].text)


def test_late_qualification_stays_in_both_supported_openings():
    dialogue, duration = timed_dialogue([
        (1_000_000, 3_000_000, "Last winter we ran a library trial."),
        (5_000_000, 8_000_000, "We asked where everyone wanted to work."),
        (9_000_000, 12_000_000, "Ninety percent picked the warm room."),
        (14_000_000, 16_000_000, "Only when the heating was broken elsewhere."),
        (18_000_000, 20_000_000, "Can we talk about the new budget?"),
    ])
    proposals = [proposed(dialogue, 1, 3, 3), proposed(dialogue, 1, 3, 4, needs_media=True),
                 proposed(dialogue, 2, 3, 3)]
    result = construct(dialogue, duration, proposals)
    full, shorter = result["cuts"]
    assert [item["start_us"] for item in result["cuts"]] == [1_000_000, 5_000_000]
    assert {item["end_us"] for item in result["cuts"]} == {16_000_000}
    assert all(item["payoff_ref"] == dialogue.units[3].occurrence_ids[0] and item["needs_media"] for item in result["cuts"])
    assert full["text"].endswith(dialogue.units[3].text) and shorter["text"].endswith(dialogue.units[3].text)
    assert shorter["before"]["text"] == dialogue.units[0].text and full["after"]["text"] == dialogue.units[4].text
    assert "review_question" not in full and shorter["review_question"]
    assert full["moment_id"] == shorter["moment_id"] and full["cut_id"] != shorter["cut_id"]
    early, qualified, alternative = result["proposals"]
    assert early["requested_edges"]["end_us"] == 12_000_000 and early["resolved_edges"]["end_us"] == 16_000_000
    assert early["reason"] == "duplicate_interval"
    assert early["cut_id"] == qualified["cut_id"] == full["cut_id"] and alternative["cut_id"] == shorter["cut_id"]
    assert construct(dialogue, duration, list(reversed(proposals)))["cuts"] == result["cuts"]
    repeated_proposal = construct(dialogue, duration, [*proposals, proposals[1]])
    assert repeated_proposal["proposals"] == [*result["proposals"], {**early, "proposal_index": 3,
        "requested_edges": qualified["requested_edges"]}]
    only_shorter = build_style_cuts(dialogue, DialogueOptions(min_duration_us=1_000_000, max_duration_us=14_999_999),
                                   duration, SOURCE_HASH, proposals)
    assert only_shorter["cuts"] == [shorter]
    assert [item.get("reason") for item in only_shorter["proposals"]] == ["above_max_duration", "above_max_duration", None]
    none_fit = build_style_cuts(dialogue, DialogueOptions(min_duration_us=1_000_000, max_duration_us=10_999_999),
                               duration, SOURCE_HASH, proposals)
    assert none_fit["cuts"] == [] and {item["reason"] for item in none_fit["proposals"]} == {"above_max_duration"}


def test_retelling_requires_corroborating_setup_and_outcome():
    setup = "The courier promised that the lunch would arrive before noon."
    exchange = [setup, "Really?", "It came out of the office printer."]
    texts = (exchange + exchange + [setup, "Really?", "One sandwich arrived on a trolley."]
             + ["We parked.", "Really?", "On Mars."] * 2)
    dialogue, duration = timed_dialogue([(index * 2_000_000, index * 2_000_000 + 1_000_000, text)
                                         for index, text in enumerate(texts)])
    result = construct(dialogue, duration, [proposed(dialogue, row, row + 1, row + 2) for row in (1, 4, 7, 10, 13)])
    assert [item["proposal_indexes"] for item in result["moments"]] == [[0, 1], [2], [3], [4]]
    assert [item["start_us"] for item in result["cuts"]] == [0, 12_000_000, 18_000_000, 24_000_000]
    assert result["proposals"][1]["reason"] == "repeated_telling"
    assert len({item["moment_id"] for item in result["cuts"]}) == len({item["cut_id"] for item in result["cuts"]}) == 4


def test_callback_requires_the_cited_setup_and_cannot_bridge_a_timing_gap():
    dialogue, duration = timed_dialogue([
        (1_000_000, 4_000_000, "If the deal fails, say the kettle won."),
        (80_000_000, 82_000_000, "The contract fell through again."),
        (84_000_000, 86_000_000, "The kettle won."),
    ])
    complete = proposed(dialogue, 1, 3, 3)
    changed = {**complete, "occurrences": {**complete["occurrences"], "setup": dialogue.units[1].occurrence_ids}}
    result = construct(dialogue, duration, [complete, {**complete, "setup": 0}, changed])
    cut, = result["cuts"]
    kept, missing, changed_receipt = result["proposals"]
    assert kept["cut_id"] == cut["cut_id"] and (cut["start_us"], cut["end_us"]) == (1_000_000, 86_000_000)
    assert (missing["reason"], missing["role"]) == ("unresolved_reference", "setup")
    assert (changed_receipt["reason"], changed_receipt["role"]) == ("occurrence_mismatch", "setup")

    gapped, duration = timed_dialogue([
        (1_000_000, 4_000_000, "If the deal fails, say the kettle won."),
        (84_000_000, 86_000_000, "The kettle won."),
    ], gap=span(60_000_000, 61_000_000))
    result = construct(gapped, duration, [proposed(gapped, 1, 2, 2)])
    assert result["cuts"] == [] and result["proposals"][0]["reason"] == "timing_gap"
    assert result["proposals"][0]["requested_edges"]["end_us"] == 86_000_000


def test_overlapping_speaker_edges_expand_together_without_crossing_coverage():
    words = [Word(id=new_id(), text=text, source=span(start, end), speaker_id=speaker) for text, start, end, speaker in (
        ("Got", 2_000_000, 2_300_000, "host"), ("proof?", 2_320_000, 3_400_000, "host"),
        ("Receipts.", 3_200_000, 3_700_000, "guest"), ("Next?", 5_000_000, 6_000_000, "host"),
    )]
    analysis = transcript_fixture(timing="word", words=words, text=" ".join(word.text for word in words))
    dialogue = dialogue_boundaries(analysis, phrase_edges=True)
    result = construct(dialogue, analysis.source_interval.end_us, [proposed(dialogue, 1, 1, 1), proposed(dialogue, 2, 2, 2)])
    cut, = result["cuts"]
    host, guest = result["proposals"]
    assert cut["occurrence_ids"] == [word.id for word in words[:3]]
    assert (cut["start_us"], cut["end_us"]) == (2_000_000, 3_700_000)
    assert host["requested_edges"]["end_us"] == 3_400_000 and guest["requested_edges"]["start_us"] == 3_200_000
    assert host["resolved_edges"] == guest["resolved_edges"]
    assert guest["reason"] == "duplicate_interval" and guest["cut_id"] == cut["cut_id"]

    gap = span(2_350_000, 2_400_000)
    analysis.coverage = SpeechCoverage(covered_intervals=[span(0, gap.start_us), span(gap.end_us, analysis.source_interval.end_us)],
                                       gaps=[CoverageGap(interval=gap, reason="boundary_conflict")])
    dialogue = dialogue_boundaries(analysis, phrase_edges=True)
    result = construct(dialogue, analysis.source_interval.end_us, [proposed(dialogue, 2, 2, 2)])
    assert result["cuts"] == [] and result["proposals"][0]["reason"] == "unclear_phrase_edge"
    assert result["proposals"][0]["resolved_edges"]["start_us"] == 3_200_000


def test_same_section_endpoints_cannot_span_an_excluded_overlapping_line():
    dialogue, duration = timed_dialogue([
        (0, 1_000_000, "Before."), (2_000_000, 8_000_000, "Disputed long turn."),
        (3_000_000, 3_500_000, "Short reply."), (9_000_000, 10_000_000, "After."),
    ], gap=span(4_000_000, 5_000_000))
    assert dialogue.coverage_sections == [0, None, 0, 1]
    result = construct(dialogue, duration, [proposed(dialogue, 1, 3, 3)])
    assert result["cuts"] == [] and result["proposals"][0]["reason"] == "timing_gap"
