"""Bounded source scans and contiguous cuts from cited dialogue units."""
from dataclasses import dataclass
import json
from typing import Annotated

from pydantic import ConfigDict, Field, StringConstraints, TypeAdapter

from app.domain.base import Contract, Id
from app.domain.dialogue import DialogueBoundaries, DialogueOptions
from app.domain.hashing import digest
from app.domain.speech import text_key
from app.domain.timeline import Interval

SCAN_VERSION = "dialogue-discovery-v1"
SCAN_PROMPT_VERSION = "dialogue-discovery-prompts-v1"
REVIEW_VERSION = "dialogue-reviewed-v1"
REVIEW_PROMPT_VERSION = "dialogue-review-prompts-v1"
RANK_VERSION = "dialogue-ranked-v1"
RANK_PROMPT_VERSION = "dialogue-ranking-prompts-v1"
STYLE_CUT_VERSION = "dialogue-style-cuts-v1"
LENGTHENED_CUT_VERSION = "dialogue-style-cuts-v2"  # Lines beside a cut that is slightly too short complete it.
MOST_ADDED_US = 5_000_000
COMFORTABLE_US = 8_000_000  # Without a wish of the owner, a shorter clip gets the lines beside it, or stays as it is.
ANY_LENGTH_US = 1_000_000  # The saved minimum when the owner named none.
REVIEW_VERSIONS = {REVIEW_VERSION, RANK_VERSION}
SOURCE_SCAN_VERSIONS = {SCAN_VERSION, *REVIEW_VERSIONS}
CORE_US = 120_000_000
CONTEXT_US = 45_000_000
CORE_BYTES = 8_000
SCAN_BYTES = 16_000
FINALIST_BYTES = 18_000
MAX_SCAN_PROPOSALS = 8
MAX_BATCH_CUTS = 3
MAX_OUTPUT_TOKENS = 3500


def wire(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class ScanBlock:
    start: int
    stop: int
    focus_start: int
    focus_stop: int


class Proposal(Contract):
    model_config = ConfigDict(frozen=True)

    setup: Id
    anchor: Id
    payoff: Id
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
    alternate_opening: Id | None = None


PROPOSALS = TypeAdapter(Annotated[list[Proposal], Field(max_length=MAX_SCAN_PROPOSALS)])


def scan_line(unit):
    return {"ref": unit.occurrence_ids[0], "source_us": [unit.source.start_us, unit.source.end_us],
            "speakers": unit.speaker_ids, "text": unit.text}


def scan_blocks(dialogue, lines):
    """Cover every eligible unit in a core, with context on both sides where it fits."""
    units, sections = dialogue.units, dialogue.coverage_sections
    sizes = [len(wire(line).encode("utf-8")) + 1 for line in lines]
    blocks, omitted = [], []
    cursor = 0
    while cursor < len(units):
        section = sections[cursor]
        source = units[cursor].source
        if section is None or sizes[cursor] > SCAN_BYTES or source.end_us - source.start_us > CORE_US + 2 * CONTEXT_US:
            omitted.append(cursor)
            cursor += 1
            continue
        focus_start = cursor
        size = sizes[cursor]
        cursor += 1
        while (cursor < len(units) and sections[cursor] == section and size + sizes[cursor] <= CORE_BYTES
               and units[cursor].source.end_us - units[focus_start].source.start_us <= CORE_US):
            size += sizes[cursor]
            cursor += 1
        start, stop = focus_start, cursor
        while (start > 0 and sections[start - 1] == section and size + sizes[start - 1] <= SCAN_BYTES
               and units[focus_start].source.start_us - units[start - 1].source.start_us <= CONTEXT_US):
            start -= 1
            size += sizes[start]
        while (stop < len(units) and sections[stop] == section and size + sizes[stop] <= SCAN_BYTES
               and units[stop].source.end_us - units[cursor - 1].source.end_us <= CONTEXT_US):
            size += sizes[stop]
            stop += 1
        blocks.append(ScanBlock(start, stop, focus_start, cursor))
    return blocks, omitted


def proposal_positions(proposal, positions):
    try:
        start, anchor, end = [positions[ref] for ref in (proposal.setup, proposal.anchor, proposal.payoff)]
        alternate = positions[proposal.alternate_opening] if proposal.alternate_opening else None
    except KeyError as error:
        raise ValueError("A proposal cited a line outside this scan") from error
    if not start <= anchor <= end or (alternate is not None and not start < alternate <= anchor):
        raise ValueError("Proposal references must follow source order")
    return start, anchor, end, alternate


def distinct_moments(proposals, dialogue, positions, *, signature_for=None):
    """Join shared source anchors and retellings with matching identifying lines and outcomes."""
    ordered = sorted(dict.fromkeys(proposals), key=lambda p: (
        positions[p.anchor], positions[p.setup], -positions[p.payoff], p.alternate_opening is None,
        p.alternate_opening or "", p.summary))
    parents, by_anchor, by_lines = list(range(len(ordered))), {}, {}

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, proposal in enumerate(ordered):
        start, anchor, end, _ = proposal_positions(proposal, positions)
        if signature_for is None:
            identifying_line = text_key(dialogue.units[anchor].text)
            # Short generic answers and reactions do not identify an event on their own.
            signature = (identifying_line, text_key(dialogue.units[end].text)) if len(identifying_line) >= 32 else None
        else:
            signature = signature_for(dialogue.units, start, anchor, end)
        related = [by_anchor.get(anchor)]
        if signature is not None:
            related.append(by_lines.setdefault(signature, index))
        for earlier in related:
            if earlier is not None:
                left, right = sorted([root(earlier), root(index)])
                parents[right] = left
        by_anchor.setdefault(anchor, index)
    moments = {}
    for index, proposal in enumerate(ordered):
        moments.setdefault(root(index), []).append(proposal)
    return list(moments.values())


def cuts_for_moment(dialogue, options, moment_id, proposals, positions, duration_us):
    for proposal in proposals:
        start, _, end, alternate = proposal_positions(proposal, positions)
        # Honor the furthest qualification or response cited for this telling.
        end = max(positions[item.payoff] for item in proposals if item.anchor == proposal.anchor)
        cuts = []
        for opening in dict.fromkeys([start, alternate]):
            if opening is None:
                continue
            first, last = clear_cut_edges(dialogue, opening, end)
            cut = contiguous_cut(dialogue, options, moment_id, first, last, duration_us)
            if cut and all(previous["cut_id"] != cut["cut_id"] for previous in cuts):
                cuts.append(cut)
        if cuts:
            return cuts
    return []


def clear_cut_edges(dialogue, first, last):
    units, sections = dialogue.units, dialogue.coverage_sections
    section = sections[first]
    while first > 0 and not units[first].start_clear and sections[first - 1] == section:
        first -= 1
    while last + 1 < len(units) and not units[last].end_clear and sections[last + 1] == section:
        last += 1
    return first, last


def valid_cut_edges(dialogue, options, first, last, duration_us):
    units, sections = dialogue.units, dialogue.coverage_sections
    if not 0 <= first <= last < len(units):
        return False
    left, right = units[first], units[last]
    length = right.source.end_us - left.source.start_us
    return (sections[first] is not None and sections[first] == sections[last] and left.start_clear and right.end_clear
            and right.source.end_us <= duration_us and options.min_duration_us <= length <= options.max_duration_us)


def contiguous_cut(dialogue, options, moment_id, first, last, duration_us):
    if not valid_cut_edges(dialogue, options, first, last, duration_us):
        return None
    units = dialogue.units
    left, right = units[first], units[last]
    start_us, end_us = left.source.start_us, right.source.end_us
    interval = Interval(start_us=start_us, end_us=end_us)
    cut_id = digest({"moment": moment_id, "interval": interval.model_dump()})[:32]
    return {"cut_id": cut_id, "moment_id": moment_id, "start_us": start_us, "end_us": end_us,
            "first": first, "last": last, "opening": left.occurrence_ids[0],
            "text": " ".join(unit.text for unit in units[first:last + 1])}


@dataclass(frozen=True)
class _StyleCutProposal:
    index: int
    setup: str
    anchor: str
    payoff: str
    summary: str
    alternate_opening: None = None


def _style_signature(units, start, anchor, end):
    # A repeated reply needs corroboration from the setup and outcome. A
    # single repeated line has no separate source evidence for either edge.
    signature = tuple(" ".join(units[index].text.casefold().split()) for index in (start, anchor, end))
    if start < end and all(signature) and max(len(text_key(line)) for line in signature) >= 32:
        return signature
    return None


def _source_edges(units, first, last):
    return {"start_us": units[first].source.start_us, "end_us": units[last].source.end_us,
            "start_ref": units[first].occurrence_ids[0], "end_ref": units[last].occurrence_ids[0]}


def _resolve_style_proposal(dialogue, proposal, positions, receipt):
    refs = {}
    for role in ("setup", "anchor", "payoff"):
        row = proposal.get(role)
        if type(row) is not int or not 1 <= row <= len(dialogue.units):
            receipt.update(reason="unresolved_reference", role=role)
            return None
        unit = dialogue.units[row - 1]
        if unit.occurrence_ids != proposal.get("occurrences", {}).get(role):
            receipt.update(reason="occurrence_mismatch", role=role)
            return None
        refs[role] = unit.occurrence_ids[0]

    resolved = _StyleCutProposal(receipt["proposal_index"], **refs, summary=proposal["reason"])
    try:
        start, _, end, _ = proposal_positions(resolved, positions)
    except ValueError:
        receipt["reason"] = "reference_order"
        return None
    receipt["requested_edges"] = _source_edges(dialogue.units, start, end)
    section = proposal.get("section")
    if section is None or any(value != section for value in dialogue.coverage_sections[start:end + 1]):
        receipt["reason"] = "timing_gap"
        return None
    return resolved


def _style_edge_rejection(dialogue, options, first, last, duration_us):
    left, right = dialogue.units[first], dialogue.units[last]
    if not left.start_clear or not right.end_clear:
        return "unclear_phrase_edge"
    if right.source.end_us > duration_us:
        return "outside_source"
    if right.source.end_us - left.source.start_us < options.min_duration_us:
        return "below_min_duration"
    return "above_max_duration"


def lengthened_edges(dialogue, options, first, last, duration_us):
    """Add whole neighbouring lines to a cut that is a few seconds too short, or return None.

    Lines before it come first, because a clip should end on the line that lands. The added stretch,
    with its pauses, stays short, so a lone remark is not padded with another subject.
    """
    units, sections = dialogue.units, dialogue.coverage_sections
    wanted = min(options.max_duration_us, max(options.min_duration_us,
                                              COMFORTABLE_US if options.min_duration_us == ANY_LENGTH_US else 0))
    if sections[first] is None or sections[first] != sections[last]:
        return None

    def length(start, stop):
        return units[stop].source.end_us - units[start].source.start_us

    original = length(first, last)
    # A length that the owner asked for is worth more lines: without them the moment is lost.
    most = MOST_ADDED_US if options.min_duration_us == ANY_LENGTH_US else max(MOST_ADDED_US, wanted // 2)
    if not wanted - most <= original < wanted:
        return None
    for step in (-1, 1):
        start, stop = first, last
        while length(start, stop) < wanted:
            start, stop = (start - 1, stop) if step < 0 else (start, stop + 1)
            if not (0 <= start and stop < len(units)) or sections[start] != sections[first] or sections[stop] != sections[first]:
                break
        else:
            start, stop = clear_cut_edges(dialogue, start, stop)
            if (length(start, stop) - original <= most + 2_000_000
                    and valid_cut_edges(dialogue, options, start, stop, duration_us)):
                return start, stop
    return None


def _style_cut_context(dialogue, cut):
    units, sections = dialogue.units, dialogue.coverage_sections
    first, last = cut["first"], cut["last"]
    section = sections[first]

    def neighbor(index):
        if 0 <= index < len(units) and sections[index] == section:
            unit = units[index]
            return {**scan_line(unit), "occurrence_ids": unit.occurrence_ids, "speaker_uncertain": unit.speaker_uncertain}
        return None

    return {"occurrence_ids": [ref for unit in units[first:last + 1] for ref in unit.occurrence_ids],
            "before": neighbor(first - 1), "after": neighbor(last + 1)}


def revise_style_cut(dialogue, options, duration_us, cut, *, first, last):
    """Extend a cut on its source clock while keeping its moment and required lines."""
    sections = dialogue.coverage_sections
    section = sections[cut["first"]]
    if (not 0 <= first <= cut["first"] <= cut["last"] <= last < len(sections)
            or any(value != section for value in sections[first:last + 1])):
        return None
    first, last = clear_cut_edges(dialogue, first, last)
    revised = contiguous_cut(dialogue, options, cut["moment_id"], first, last, duration_us)
    if revised is None or revised["cut_id"] == cut["cut_id"]:
        return None
    return {**revised, **_style_cut_context(dialogue, revised),
            **{field: cut[field] for field in ("anchor_ref", "payoff_ref", "needs_media")}}


def build_style_cuts(dialogue: DialogueBoundaries, options: DialogueOptions, duration_us: int,
                     source_hash: str, proposals: list[dict], *, version: str = STYLE_CUT_VERSION):
    """Resolve S05 occurrences into unreviewed exact cuts and per-proposal receipts."""
    units = dialogue.units
    positions = {unit.occurrence_ids[0]: index for index, unit in enumerate(units)}
    receipts = [{"proposal_index": index} for index in range(len(proposals))]
    resolved = [_resolve_style_proposal(dialogue, proposal, positions, receipt)
                for proposal, receipt in zip(proposals, receipts, strict=True)]
    groups = distinct_moments([proposal for proposal in resolved if proposal is not None], dialogue, positions,
                              signature_for=_style_signature)
    moments, cuts_by_interval = [], {}
    for group in groups:
        moment_id = digest({"version": version, "source": source_hash, "anchor": group[0].anchor})[:32]
        moment = {"moment_id": moment_id, "proposal_indexes": sorted(item.index for item in group), "cut_ids": []}
        moments.append(moment)
        # Keep every cited qualification for this occurrence, including when
        # another proposal calls the earlier line the payoff.
        openings, payoffs, media_anchors = {}, {}, set()
        for item in group:
            start, _, end, _ = proposal_positions(item, positions)
            openings[item.anchor] = min(openings.get(item.anchor, start), start)
            payoffs[item.anchor] = max(payoffs.get(item.anchor, end), end)
            if proposals[item.index]["needs_media"]:
                media_anchors.add(item.anchor)

        kept_anchor = None
        for item in group:
            receipt = receipts[item.index]
            end = payoffs[item.anchor]
            first, last = clear_cut_edges(dialogue, positions[item.setup], end)
            if version == LENGTHENED_CUT_VERSION and (longer := lengthened_edges(dialogue, options, first, last, duration_us)):
                receipt["cited_edges"] = _source_edges(units, first, last)
                first, last = longer
            receipt.update(moment_id=moment_id, resolved_edges=_source_edges(units, first, last))
            cut = contiguous_cut(dialogue, options, moment_id, first, last, duration_us)
            if cut is None:
                receipt["reason"] = _style_edge_rejection(dialogue, options, first, last, duration_us)
                continue
            bounds = cut["start_us"], cut["end_us"]
            needs_media = item.anchor in media_anchors
            if bounds in cuts_by_interval:
                existing = cuts_by_interval[bounds]
                existing["needs_media"] |= needs_media
                receipt.update(reason="duplicate_interval", cut_id=existing["cut_id"])
            elif kept_anchor is not None and item.anchor != kept_anchor:
                receipt["reason"] = "repeated_telling"
            elif len(moment["cut_ids"]) == 2:
                receipt["reason"] = "opening_variant_limit"
            else:
                cut.update(_style_cut_context(dialogue, cut), anchor_ref=item.anchor,
                           payoff_ref=units[end].occurrence_ids[0], needs_media=needs_media)
                if first > openings[item.anchor]:
                    cut["review_question"] = "Does the later cited setup still explain the payoff?"
                cuts_by_interval[bounds] = cut
                kept_anchor = item.anchor
                moment["cut_ids"].append(cut["cut_id"])
                receipt["cut_id"] = cut["cut_id"]

    return {"version": version, "moments": moments, "cuts": list(cuts_by_interval.values()), "proposals": receipts}
