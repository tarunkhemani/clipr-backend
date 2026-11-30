"""Bounded source scans and contiguous cuts from cited dialogue units."""
from dataclasses import dataclass
import json
from typing import Annotated

from pydantic import ConfigDict, Field, StringConstraints, TypeAdapter

from app.domain.base import Contract, Id
from app.domain.hashing import digest
from app.domain.speech import text_key
from app.domain.timeline import Interval

SCAN_VERSION = "dialogue-discovery-v1"
SCAN_PROMPT_VERSION = "dialogue-discovery-prompts-v1"
REVIEW_VERSION = "dialogue-reviewed-v1"
REVIEW_PROMPT_VERSION = "dialogue-review-prompts-v1"
RANK_VERSION = "dialogue-ranked-v1"
RANK_PROMPT_VERSION = "dialogue-ranking-prompts-v1"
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


def distinct_moments(proposals, dialogue, positions):
    """Join shared source anchors and retellings with matching identifying lines and outcomes."""
    ordered = sorted(set(proposals), key=lambda p: (
        positions[p.anchor], positions[p.setup], -positions[p.payoff], p.alternate_opening is None,
        p.alternate_opening or "", p.summary))
    parents, by_anchor, by_lines = list(range(len(ordered))), {}, {}

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, proposal in enumerate(ordered):
        _, anchor, end, _ = proposal_positions(proposal, positions)
        identifying_line = text_key(dialogue.units[anchor].text)
        signature = (identifying_line, text_key(dialogue.units[end].text))
        # Short generic answers and reactions do not identify an event on their own.
        related = [by_anchor.get(anchor)]
        if len(identifying_line) >= 32:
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
    units, sections = dialogue.units, dialogue.coverage_sections
    for proposal in proposals:
        start, _, end, alternate = proposal_positions(proposal, positions)
        # Honor the furthest qualification or response cited for this telling.
        end = max(positions[item.payoff] for item in proposals if item.anchor == proposal.anchor)
        cuts = []
        for opening in dict.fromkeys([start, alternate]):
            if opening is None:
                continue
            first, last = opening, end
            section = sections[first]
            while first > 0 and not units[first].start_clear and sections[first - 1] == section:
                first -= 1
            while last + 1 < len(units) and not units[last].end_clear and sections[last + 1] == section:
                last += 1
            cut = contiguous_cut(dialogue, options, moment_id, first, last, duration_us)
            if cut and all(previous["cut_id"] != cut["cut_id"] for previous in cuts):
                cuts.append(cut)
        if cuts:
            return cuts
    return []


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
