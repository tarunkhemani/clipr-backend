"""Pack source-timed dialogue into bounded style discovery requests."""
from dataclasses import dataclass

from app.domain.dialogue import DialogueBoundaries, DialogueUnit
from app.domain.dialogue_discovery import wire


CLIP_SCAN_VERSION = "dialogue-style-scan-v1"
TIMED_SCAN_VERSION = "dialogue-style-scan-v2"  # Every line also names the second it starts at.


@dataclass(frozen=True)
class ClipScanLimits:
    focus_bytes: int = 32 * 1024
    request_bytes: int = 80 * 1024
    repair_reserve_bytes: int = 8 * 1024

    def __post_init__(self):
        if self.focus_bytes < 1 or not 0 <= self.repair_reserve_bytes < self.request_bytes:
            raise ValueError("Clip scan byte limits must leave room for a request")


@dataclass(frozen=True)
class ClipScanRow:
    number: int
    section: int | None
    unit: DialogueUnit
    timed: bool = False

    def prompt_row(self):
        start = (self.unit.source.start_us // 1_000_000,) if self.timed else ()
        return self.number, self.section, *start, self.unit.text


@dataclass(frozen=True)
class ClipScanOmission:
    row: int
    reason: str
    budgeted_bytes: int


@dataclass(frozen=True)
class ClipScanBatch:
    focus: tuple[int, ...]
    context_before: tuple[int, ...]
    context_after: tuple[int, ...]
    focus_bytes: int
    request_bytes: int
    budgeted_bytes: int

    @property
    def focus_bounds(self):
        return self.focus[0], self.focus[-1]


@dataclass(frozen=True)
class ClipScan:
    rows: tuple[ClipScanRow, ...]
    eligible: tuple[int, ...]
    excluded_timing: tuple[int, ...]
    omitted: tuple[ClipScanOmission, ...]
    batches: tuple[ClipScanBatch, ...]
    limits: ClipScanLimits
    context_us: int
    version: str = CLIP_SCAN_VERSION

    def prompt_rows(self, batch):
        refs = batch.context_before + batch.focus + batch.context_after
        return tuple(self.rows[ref - 1].prompt_row() for ref in refs)


def _request_size(build_request, lines, focus, limits):
    request = build_request(lines=lines, focus=focus)
    # A repair request wraps the original prompt in JSON. Count its escaping as
    # well as headroom for repair instructions and the invalid reply.
    return len(request.encode("utf-8")), len(wire(request).encode("utf-8")) + limits.repair_reserve_bytes


def _context_bounds(rows, start, stop, context_us):
    left, right = start, stop
    if context_us == 0:
        return left, right
    first, last = rows[start], rows[stop - 1]
    while (left > 0 and rows[left - 1].section == first.section and rows[left - 1].number + 1 == rows[left].number
           and first.unit.source.start_us - rows[left - 1].unit.source.start_us <= context_us):
        left -= 1
    while (right < len(rows) and rows[right].section == last.section and rows[right - 1].number + 1 == rows[right].number
           and rows[right].unit.source.end_us - last.unit.source.end_us <= context_us):
        right += 1
    return left, right


def _pack_group(rows, build_request, limits, context_us):
    refs = tuple(row.number for row in rows)
    lines = tuple(row.prompt_row() for row in rows)
    # The compact JSON array uses one delimiter per row plus one byte.
    row_sizes = [len(wire(line).encode("utf-8")) + 1 for line in lines]

    def batch(start, stop, radius):
        left, right = _context_bounds(rows, start, stop, radius)
        request_size, budgeted = _request_size(build_request, lines[left:right], (refs[start], refs[stop - 1]), limits)
        return ClipScanBatch(refs[start:stop], refs[left:start], refs[stop:right],
                             1 + sum(row_sizes[start:stop]), request_size, budgeted)

    start = 0
    while start < len(rows):
        # A line larger than the focus target can still be sent intact by itself.
        stop = start + 1
        size = 1 + row_sizes[start]
        while stop < len(rows) and size + row_sizes[stop] <= limits.focus_bytes:
            size += row_sizes[stop]
            stop += 1

        focus_only = batch(start, stop, 0)
        while focus_only.budgeted_bytes > limits.request_bytes:
            stop = start + (stop - start) // 2
            focus_only = batch(start, stop, 0)

        chosen = batch(start, stop, context_us)
        if chosen.budgeted_bytes > limits.request_bytes:
            if stop - start > 1:
                smaller = batch(start, start + (stop - start) // 2, context_us)
                if smaller.budgeted_bytes <= limits.request_bytes:
                    yield smaller
                    start += len(smaller.focus)
                    continue
            # Keep the largest shared context radius that leaves the focus intact.
            low, high = 0, context_us
            chosen = focus_only
            while low + 1 < high:
                radius = (low + high) // 2
                attempt = batch(start, stop, radius)
                if attempt.budgeted_bytes <= limits.request_bytes:
                    low, chosen = radius, attempt
                else:
                    high = radius
        yield chosen
        start = stop


def pack_clip_scan(dialogue: DialogueBoundaries, build_request, *, context_us: int,
                   limits: ClipScanLimits = ClipScanLimits(), version: str = CLIP_SCAN_VERSION) -> ClipScan:
    """Assign each covered row one focus owner or an explicit byte-limit omission.

    Build requests with a pure callback accepting lines and inclusive focus bounds.
    Batches can contain several coverage sections. Context stays contiguous and
    inside the focus edge's section.
    """
    if context_us < 0:
        raise ValueError("Clip scan context duration must be nonnegative")
    rows = tuple(ClipScanRow(number, section, unit, version == TIMED_SCAN_VERSION) for number, (section, unit) in
                 enumerate(zip(dialogue.coverage_sections, dialogue.units, strict=True), 1))
    eligible, excluded, omitted, batches, group = [], [], [], [], []
    for row in rows:
        if row.section is None:
            excluded.append(row.number)
            continue
        eligible.append(row.number)
        _, budgeted = _request_size(build_request, (row.prompt_row(),), (row.number, row.number), limits)
        if budgeted > limits.request_bytes:
            batches.extend(_pack_group(group, build_request, limits, context_us))
            group = []
            omitted.append(ClipScanOmission(row.number, "request_too_large", budgeted))
            continue
        # A timed row nested behind an excluded longer row can still be in the
        # same coverage section. Do not offer an exchange across the missing row.
        if group and group[-1].section == row.section and group[-1].number + 1 != row.number:
            batches.extend(_pack_group(group, build_request, limits, context_us))
            group = []
        group.append(row)
    batches.extend(_pack_group(group, build_request, limits, context_us))
    return ClipScan(rows, tuple(eligible), tuple(excluded), tuple(omitted), tuple(batches), limits, context_us, version)
