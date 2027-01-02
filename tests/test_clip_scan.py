"""Exercise full-coverage style discovery on real source-timed dialogue boundaries."""
import json
from types import SimpleNamespace

import pytest

from app.domain.clip_scan import ClipScanLimits, pack_clip_scan
from app.domain.dialogue import DialogueOptions, dialogue_boundaries
from app.domain.dialogue_discovery import wire
from app.domain.speech import CoverageGap, SpeechCoverage
from app.domain.timeline import Interval, Transcript
from app.worker.clip_prompts import StylePrompts, style_proposals


def span(start, end):
    return Interval(start_us=start, end_us=end)


def boundaries(texts, *, segments=None, coverage=None):
    if segments is None:
        segments = [span(i * 1_000_000, i * 1_000_000 + 900_000) for i in range(len(texts))]
    transcript = Transcript(id="1" * 32, asset_id="2" * 32, timing_granularity="segment",
                            text=" ".join(texts), segment_texts=texts, segments=segments)
    source = span(0, max(item.end_us for item in segments) + 1_000_000)
    return dialogue_boundaries(SimpleNamespace(transcript=transcript, source_interval=source, coverage=coverage),
                               phrase_edges=True)


@pytest.fixture
def prompts():
    return StylePrompts("funny", "New viewers following the conversation", DialogueOptions(
        min_duration_us=1_000_000, max_duration_us=5_000_000))


def scan_dialogue(dialogue, prompts, limits=ClipScanLimits()):
    return pack_clip_scan(dialogue, prompts.discovery, context_us=prompts.options.max_duration_us, limits=limits)


def assert_scan(scan, prompts):
    owners = [ref for batch in scan.batches for ref in batch.focus]
    omitted = {item.row for item in scan.omitted}
    assert owners == [ref for ref in scan.eligible if ref not in omitted]
    assert sorted((*scan.eligible, *scan.excluded_timing)) == list(range(1, len(scan.rows) + 1))
    for batch in scan.batches:
        first, last = (scan.rows[ref - 1] for ref in batch.focus_bounds)
        assert batch.context_before == tuple(range(first.number - len(batch.context_before), first.number))
        assert batch.context_after == tuple(range(last.number + 1, last.number + len(batch.context_after) + 1))
        for ref in batch.context_before:
            row = scan.rows[ref - 1]
            assert row.section == first.section
            assert first.unit.source.start_us - row.unit.source.start_us <= scan.context_us
        for ref in batch.context_after:
            row = scan.rows[ref - 1]
            assert row.section == last.section
            assert row.unit.source.end_us - last.unit.source.end_us <= scan.context_us
        lines = scan.prompt_rows(batch)
        request = prompts.discovery(lines=lines, focus=batch.focus_bounds)
        payload = json.loads(request.rsplit("\n", 1)[1])
        assert payload["focus"] == list(batch.focus_bounds)
        assert payload["lines"] == [list(line) for line in lines]
        assert not (set(scan.excluded_timing) | omitted) & {line[0] for line in lines}
        focus_rows = tuple(scan.rows[ref - 1].prompt_row() for ref in batch.focus)
        assert batch.focus_bytes == len(wire(focus_rows).encode("utf-8"))
        assert len(batch.focus) == 1 or batch.focus_bytes <= scan.limits.focus_bytes
        assert batch.request_bytes == len(request.encode("utf-8"))
        assert batch.budgeted_bytes == len(wire(request).encode("utf-8")) + scan.limits.repair_reserve_bytes
        assert batch.request_bytes < batch.budgeted_bytes <= scan.limits.request_bytes


@pytest.mark.parametrize("anchor", [1, 41, 80], ids=["first", "middle", "last"])
def test_short_punchline_owns_focus_at_every_position(anchor, prompts):
    punchline = "हाँ, sure."
    texts = ["The clerk copied a figure into the ledger. " * 24] * 80
    texts[anchor - 1] = punchline
    dialogue = boundaries([line.strip() for line in texts])
    narrow = scan_dialogue(dialogue, prompts)
    wide = scan_dialogue(dialogue, prompts, ClipScanLimits(focus_bytes=48 * 1024))
    assert len(narrow.batches) >= 3 and len(wide.batches) >= 2
    for scan in (narrow, wide):
        assert scan.eligible == tuple(range(1, 81)) and not scan.omitted
        assert_scan(scan, prompts)
        owner, = [batch for batch in scan.batches if anchor in batch.focus]
        assert (anchor, 0, punchline) in scan.prompt_rows(owner)
        assert scan.rows[anchor - 1].unit.occurrence_ids == dialogue.units[anchor - 1].occurrence_ids
    assert scan_dialogue(dialogue, prompts) == narrow


def test_setup_and_reply_remain_visible_across_focus_boundary(prompts):
    texts = ["The crowd quietened.", "My doorbell knows my voice.", "Now it pretends it's out when I sing.",
             "On to the next topic."]
    dialogue = boundaries(texts)
    focus_cap = len(wire([[1, 0, texts[0]], [2, 0, texts[1]]]).encode("utf-8"))
    scan = scan_dialogue(dialogue, prompts, ClipScanLimits(focus_bytes=focus_cap))
    assert_scan(scan, prompts)
    before, after = scan.batches[:2]
    assert before.focus == (1, 2) and 3 in after.focus
    assert 3 in before.context_after and 2 in after.context_before
    reply = [{"setup": 2, "anchor": 3, "payoff": 3, "quote": texts[2],
              "reason": "The doorbell treats singing as a reason to avoid answering.", "needs_media": False}]
    assert style_proposals(wire(reply), scan.prompt_rows(after), after.focus_bounds) == reply
    rejected = []  # The part before it must not take the moment as well, and has still been read.
    assert style_proposals(wire(reply), scan.prompt_rows(before), before.focus_bounds, rejected=rejected) == []
    assert rejected == ["Place the anchor inside the focus rows."]


def test_coverage_gap_overlap_repetitions_and_long_silence(prompts):
    segments = [span(0, 1_000_000), span(900_000, 1_700_000), span(5_000_000, 7_000_000),
                span(12_000_000, 13_000_000), span(13_000_000, 14_000_000), span(130_000_000, 131_000_000)]
    coverage = SpeechCoverage(covered_intervals=[span(0, 6_000_000), span(12_000_000, 132_000_000)],
        gaps=[CoverageGap(interval=span(6_000_000, 12_000_000), reason="boundary_conflict")])
    dialogue = boundaries(["Yes."] * len(segments), segments=segments, coverage=coverage)
    packed = scan_dialogue(dialogue, prompts)
    assert packed.batches[0].focus == (1, 2, 4, 5, 6)
    assert [row[1] for row in packed.prompt_rows(packed.batches[0])] == [0, 0, 1, 1, 1]
    assert packed.excluded_timing == (3,) and not packed.omitted
    assert len({row.unit.occurrence_ids[0] for row in packed.rows}) == len(segments)
    assert packed.rows[1].unit.overlapping_timing and not packed.rows[1].unit.start_clear
    assert packed.rows[1].unit.source == segments[1]
    assert_scan(packed, prompts)

    split = scan_dialogue(dialogue, prompts, ClipScanLimits(focus_bytes=15))
    assert_scan(split, prompts)
    assert split.batches[1].context_after == ()
    assert split.batches[2].context_before == ()
    assert split.batches[-1].context_before == ()


def test_nested_timed_row_does_not_join_across_an_excluded_line(prompts):
    segments = [span(0, 1_000_000), span(1_000_000, 4_000_000), span(1_500_000, 2_000_000)]
    coverage = SpeechCoverage(covered_intervals=[span(0, 3_000_000), span(4_000_000, 5_000_000)],
        gaps=[CoverageGap(interval=span(3_000_000, 4_000_000), reason="boundary_conflict")])
    scan = scan_dialogue(boundaries(["First.", "Disputed.", "Nested."], segments=segments, coverage=coverage), prompts)
    assert scan.excluded_timing == (2,)
    assert [batch.focus for batch in scan.batches] == [(1,), (3,)]
    assert_scan(scan, prompts)


def test_oversized_unicode_row_is_reported_and_a_smaller_long_row_stays_whole(prompts):
    texts = ["Before.", "界" * 50_000, "接" * 1_000, "After."]
    dialogue = boundaries(texts)
    limits = ClipScanLimits(focus_bytes=500, request_bytes=12_000, repair_reserve_bytes=2048)
    scan = scan_dialogue(dialogue, prompts, limits)
    assert_scan(scan, prompts)
    omitted, = scan.omitted
    assert omitted.row == 2 and omitted.reason == "request_too_large"
    assert omitted.budgeted_bytes > limits.request_bytes
    assert scan.eligible == (1, 2, 3, 4) and scan.excluded_timing == ()
    assert scan.batches[0].context_after == ()
    long_row, = [batch for batch in scan.batches if 3 in batch.focus]
    assert long_row.focus == (3,) and long_row.focus_bytes > limits.focus_bytes
    assert (3, 0, texts[2]) in scan.prompt_rows(long_row)


def test_dense_escaped_rows_shrink_focus_and_trim_context_to_fit(prompts):
    phrase = 'Quiet, "yes". \\ चाहिये? ' * 10
    segments = [span(i * 100_000, i * 100_000 + 95_000) for i in range(60)]
    dialogue = boundaries([phrase.strip()] * len(segments), segments=segments)
    limits = ClipScanLimits(focus_bytes=12_000, request_bytes=6500, repair_reserve_bytes=1024)
    scan = scan_dialogue(dialogue, prompts, limits)
    assert_scan(scan, prompts)
    assert not scan.omitted
    assert all(batch.focus_bytes < 6500 for batch in scan.batches)
    assert any(batch.context_before or batch.context_after for batch in scan.batches)
    assert all(len(scan.prompt_rows(batch)) < 60 for batch in scan.batches)


def test_all_disputed_timing_requires_no_requests(prompts):
    coverage = SpeechCoverage(gaps=[CoverageGap(interval=span(0, 4_000_000), reason="untranscribed")])
    scan = scan_dialogue(boundaries(["One.", "Two.", "Three."], coverage=coverage), prompts)
    assert scan.excluded_timing == (1, 2, 3)
    assert scan.eligible == scan.omitted == scan.batches == ()
