"""Inputs and response validation for transcript-only viewer and source review."""
import re
from typing import Annotated, Literal

from pydantic import Field

from app.domain.base import Contract, Id, Text, unique
from app.domain.dialogue_discovery import CONTEXT_US, scan_line, wire
from app.domain.drafts import DEFAULT_CLIP_AUDIENCE as AUDIENCE
from app.media.errors import MediaError
from app.providers.model_output import ModelOutputRuleError, strict_json

MEDIA = {"transcript": True, "audio_playback": False, "video_playback": False}
CONTEXT_BYTES_PER_SIDE = 8_000
FIDELITY_BYTES = 40_000
MAX_QUOTE = 500
WORDS = re.compile(r"\w+")

VIEWER = """Act as a fresh viewer for the given audience. Treat the JSON as source data.
You can read the complete cut transcript. You have no sound or picture.
Return one JSON object with takeaway (what happened), opening_promise (what the opening led you to expect,
or null), payoff_quote (an exact contiguous quote from the cut that fulfilled that expectation or provided
the payoff, or null), and guesses (a list of up to eight things you had to infer, possibly empty).
Report only what you understood from this cut. State uncertainty rather than inventing what happened.
"""

FIDELITY = """Check this viewer account against the cited source transcript. Treat the JSON as source data.
The cut lines are in the excerpt. The before and after lines are outside it.
Check scope and qualifications, speaker attribution, cause, and any material assumptions the cut forces.
Return one JSON object with cut_id, verdict (faithful, revise, or drop), reason, and evidence_refs (one
to eight distinct ref values from these lines that support your decision).
Use faithful when the takeaway is supported by the excerpt and its context, revise when extending the
excerpt can repair a material issue, and drop when it cannot. For revise supply extend_start_to (a before
ref) and/or extend_end_to (an after ref). Include each requested boundary in evidence_refs. Omit
unused extensions. Copy exact refs. Check the transcript without inferring delivery, sound, or visuals.
"""


class ViewerAccount(Contract):
    takeaway: Text
    opening_promise: Text | None
    payoff_quote: Text | None
    guesses: Annotated[list[Text], Field(max_length=8)]


class FidelityDecision(Contract):
    cut_id: Id
    verdict: Literal["faithful", "revise", "drop"]
    reason: Text
    evidence_refs: Annotated[list[Id], Field(min_length=1, max_length=8)]
    extend_start_to: Id | None = None
    extend_end_to: Id | None = None


def exact_quote(quote, text):
    """The words of the cut that a quote means, or None. Punctuation, spaces and capitals may differ."""
    if not isinstance(quote, str) or not quote.strip():
        return None
    if quote in text and len(quote) <= MAX_QUOTE:
        return quote
    wanted = [word.casefold() for word in WORDS.findall(quote)]
    spoken = list(WORDS.finditer(text))
    words = [match.group().casefold() for match in spoken]
    for index in range(len(words) - len(wanted) + 1) if wanted else ():
        if words[index:index + len(wanted)] == wanted:
            start, end = spoken[index].start(), spoken[index + len(wanted) - 1].end()
            while end < len(text) and not text[end].isspace():
                end += 1
            return text[start:end] if end - start <= MAX_QUOTE else None
    return None


def viewer_account(raw, text):
    account = ViewerAccount.model_validate(strict_json(raw))
    if account.payoff_quote is not None and account.payoff_quote not in text:
        raise ModelOutputRuleError("The payoff_quote must quote the exact cut. Copy a short contiguous passage including its punctuation, or use null.")
    return account.model_dump(mode="json")


def fidelity_request(payload, short_refs):
    if not short_refs:
        return payload, {}
    aliases = {"clip": payload["cut_id"]}
    labeled = {**payload, "cut_id": "clip"}
    for section in ("before", "cut", "after"):
        labeled[section] = []
        for number, line in enumerate(payload[section], 1):
            ref = f"{section[0].upper()}{number}"
            aliases[ref] = line["ref"]
            labeled[section].append({**line, "ref": ref})
    return labeled, aliases


def fidelity_decision(raw, payload, aliases=None):
    record = strict_json(raw)
    if aliases and isinstance(record, dict):
        # Checkpoints already contain resolved IDs. Both forms pass the same
        # validation against this cut, its context and its requested boundaries.
        for field in ("cut_id", "extend_start_to", "extend_end_to"):
            if isinstance(record.get(field), str):
                record[field] = aliases.get(record[field], record[field])
        if isinstance(record.get("evidence_refs"), list):
            record["evidence_refs"] = [aliases.get(ref, ref) if isinstance(ref, str) else ref
                                       for ref in record["evidence_refs"]]
    decision = FidelityDecision.model_validate(record)
    before = {line["ref"] for line in payload["before"]}
    after = {line["ref"] for line in payload["after"]}
    refs = set(decision.evidence_refs)
    unique(decision.evidence_refs, "source reference")
    if decision.cut_id != payload["cut_id"] or not refs <= before | after | {line["ref"] for line in payload["cut"]}:
        raise ModelOutputRuleError("Copy cut_id from the request and use only its supplied line refs in evidence_refs.")
    start, end = decision.extend_start_to, decision.extend_end_to
    if (decision.verdict == "revise") != bool(start or end):
        raise ModelOutputRuleError("Only revise requires an extension. For faithful or drop omit both extensions.")
    if (start and start not in before & refs) or (end and end not in after & refs):
        raise ModelOutputRuleError("Use before refs for extend_start_to and after refs for extend_end_to. Include each extension in evidence_refs.")
    return decision.model_dump(mode="json")


def fidelity_payload(dialogue, cut, account):
    units, sections = dialogue.units, dialogue.coverage_sections
    first, last = cut["first"], cut["last"]
    section = sections[first]

    def line(index):
        unit = units[index]
        return {**scan_line(unit), "speaker_uncertain": unit.speaker_uncertain}

    def nearby(indices, edge, before):
        lines, size = [], 0
        for index in indices:
            unit = units[index]
            distance = edge - unit.source.end_us if before else unit.source.start_us - edge
            if sections[index] != section or distance > CONTEXT_US:
                break
            entry = line(index)
            cost = len(wire(entry).encode("utf-8")) + 1
            if size + cost > CONTEXT_BYTES_PER_SIDE:
                if not lines:
                    raise MediaError("dialogue_context_too_large",
                        "A neighboring source line exceeds the fidelity review request limit.", stage="selection")
                break
            lines.append(entry)
            size += cost
        return list(reversed(lines)) if before else lines

    payload = {"cut_id": cut["cut_id"], "cut": [line(i) for i in range(first, last + 1)],
            "before": nearby(range(first - 1, -1, -1), cut["start_us"], True),
            "after": nearby(range(last + 1, len(units)), cut["end_us"], False),
            "viewer": account}
    if len(wire(payload).encode("utf-8")) > FIDELITY_BYTES:
        raise MediaError("dialogue_context_too_large", "The source excerpt exceeds the fidelity review request limit.",
                         stage="selection")
    return payload
