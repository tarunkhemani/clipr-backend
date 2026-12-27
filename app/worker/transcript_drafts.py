"""Source-timed draft clips when editorial ranking is unavailable.

New jobs pass cuts the model proposed. An empty `finalists` list recreates the excerpts chosen by
length and position in jobs saved before December 27, 2026, so those projects can still be checked and rendered.
"""
from app.domain.dialogue_discovery import contiguous_cut


def transcript_drafts(dialogue, options, duration_us, finalists):
    target = min(options.max_duration_us, max(options.min_duration_us, 30_000_000))
    spans = []
    if finalists:
        for cut in finalists:
            verdict = cut.get("review", {}).get("outcome", "pending")
            if verdict in {"pending", "faithful"}:
                spans.append((cut["first"], cut["last"], verdict == "faithful"))
    else:
        # Build disjoint excerpts in one pass. A gap or an unclear edge can
        # never be joined to the next continuous section.
        first = None
        last_clear = None
        for i, unit in enumerate(dialogue.units):
            section = dialogue.coverage_sections[i]
            if first is not None and (section != dialogue.coverage_sections[first]
                    or unit.source.end_us - dialogue.units[first].source.start_us > options.max_duration_us):
                if last_clear is not None:
                    spans.append((first, last_clear, False))
                first = last_clear = None
            if section is None:
                continue
            if first is None and unit.start_clear:
                first = i
            if first is not None and unit.end_clear:
                last_clear = i
                if unit.source.end_us - dialogue.units[first].source.start_us >= target:
                    spans.append((first, i, False))
                    first = last_clear = None
        if first is not None and last_clear is not None:
            spans.append((first, last_clear, False))

    choices = []
    for first, last, faithful in spans:
        cut = contiguous_cut(dialogue, options, dialogue.units[first].occurrence_ids[0], first, last, duration_us)
        if cut:
            choices.append((not faithful, abs(cut["end_us"] - cut["start_us"] - target), first, cut))
    selected = []
    for _, _, first, cut in sorted(choices, key=lambda item: item[:3]):
        start, end = cut["start_us"], cut["end_us"]
        if any(start < prior["end_us"] and prior["start_us"] < end for prior in selected):
            continue
        opening = dialogue.units[first].text
        selected.append({"clip_number": len(selected) + 1, "selection_method": "transcript_draft",
            "start_us": start, "end_us": end, "start_time": start / 1e6, "end_time": end / 1e6,
            "duration": (end - start) / 1e6, "hook": opening, "title": " ".join(opening.split()[:12]),
            "why_viral": "Unranked excerpt from a continuous section of the timed transcript."})
        if len(selected) == options.max_choices:
            break
    return selected
