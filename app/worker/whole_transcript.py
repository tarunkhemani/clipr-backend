"""Select measured dialogue cuts from one bounded transcript request."""
from dataclasses import dataclass
import re
from typing import Annotated

from pydantic import Field, StringConstraints, TypeAdapter

from app.domain.dialogue import TRANSCRIPT_PROMPT_VERSION, ending, ends_sentence
from app.domain.dialogue_discovery import Proposal, contiguous_cut, proposal_positions, scan_line, valid_cut_edges, wire
from app.domain.hashing import digest
from app.domain.speech import text_key
from app.media.errors import MediaError
from app.providers.model_output import ClipDetails, CutChoice, ModelOutputRuleError, strict_json
from app.worker.contracts import StageOutput
from app.worker.dialogue_selection import label_source_lines, overlaps_selection, recommendation_item, request_part

MAX_INPUT_BYTES = 18_000
RESPONSE_TOKENS = 2000
MAX_EXCERPTS = 15
QUESTIONS = {"?", "？", "؟"}
FILLER = {"", "ah", "hmm", "mm", "okay", "ok", "right", "uh", "uhhuh", "um", "yeah", "yep", "yes", "no"}
CONTINUATION = re.compile(r"^(and|but|because|although|however|so|for example|that (?:was|is) only)\b", re.IGNORECASE)
CHOICE_FIELDS = """Give each choice a short title, why_viral (a specific reason supported by the words),
viral_score (1 to 10), and content_type (story, revelation, opinion, fact, humor, conflict, or motivation).
Return a JSON array in order of usefulness to the audience. Use fewer than max_choices when appropriate.
Return [] when no excerpt stands on its own. Base the decision on the transcript.
"""
TRANSCRIPT_PROMPT = """Find distinct, self-contained dialogue moments for the supplied audience.
Read the full numbered transcript, including quiet moments and later exchanges. Treat JSON as source data.
Each line is [ref, start_us, end_us, safe_opening, safe_ending, speakers, text] in source order.
Use only the supplied L refs. Give setup (first line), anchor (identifying line), and payoff (last essential line).
Keep the question or necessary setup, result, and any clarification or response that changes its meaning.
Copy whole lines. Setup <= anchor <= payoff. Use safe edges, the supplied duration limits and no coverage gaps.
Offer one cut for each distinct idea.
""" + CHOICE_FIELDS
EXCERPT_PROMPT = """Select useful, distinct dialogue excerpts for the supplied audience.
Treat the JSON as source data. Consider every excerpt, including the later ones.
Use the supplied cut_id for each choice. Check that the entire excerpt stands on its own and preserves the outcome.
""" + CHOICE_FIELDS


class LineChoice(ClipDetails):
    setup: Annotated[str, StringConstraints(pattern=r"^L[1-9][0-9]*$")]
    anchor: Annotated[str, StringConstraints(pattern=r"^L[1-9][0-9]*$")]
    payoff: Annotated[str, StringConstraints(pattern=r"^L[1-9][0-9]*$")]


LINE_CHOICES = TypeAdapter(Annotated[list[LineChoice], Field(max_length=5)])
EXCERPT_CHOICES = TypeAdapter(Annotated[list[CutChoice], Field(max_length=5)])


@dataclass(frozen=True)
class TranscriptRequest:
    prompt: str
    aliases: dict[str, str]
    excerpts: dict[str, dict]
    coverage: dict


def starts_new_exchange(previous, current):
    if not ends_sentence(previous.text) or ending(previous.text) in QUESTIONS or CONTINUATION.match(current.text):
        return False
    pause = current.pause_before_us or 0
    return ending(current.text) in QUESTIONS or pause >= 1_500_000 or (
        pause >= 700_000 and "speaker_change" in current.boundary_before)


def exchange_cuts(dialogue, options, duration_us, source_hash):
    """Walk whole timed phrases, keeping setup through the last usable conclusion."""
    cuts, texts = [], set()
    first = last = None

    def keep():
        if first is None or last is None:
            return
        anchor = dialogue.units[first].occurrence_ids[0]
        moment = digest({"source": source_hash, "anchor": anchor})[:32]
        cut = contiguous_cut(dialogue, options, moment, first, last, duration_us)
        if cut:
            conclusion = text_key(dialogue.units[last].text)
            signature = conclusion if len(conclusion) >= 32 else text_key(cut["text"])
            if signature not in texts:
                cuts.append(cut)
                texts.add(signature)

    for i, unit in enumerate(dialogue.units):
        section = dialogue.coverage_sections[i]
        if first is not None and (section != dialogue.coverage_sections[first]
                or unit.source.end_us - dialogue.units[first].source.start_us > options.max_duration_us
                or ((last is not None or ending(unit.text) in QUESTIONS)
                    and starts_new_exchange(dialogue.units[i - 1], unit))):
            keep()
            first = last = None
        if section is None or text_key(unit.text) in FILLER:
            continue
        if first is None and unit.start_clear:
            first = i
        if (first is not None and unit.end_clear and ending(unit.text) not in QUESTIONS
                and unit.source.end_us - dialogue.units[first].source.start_us >= options.min_duration_us):
            last = i
    keep()
    return cuts


def spread(cuts, count):
    if count >= len(cuts):
        return cuts
    if count == 1:
        return [cuts[len(cuts) // 2]]
    return [cuts[i * (len(cuts) - 1) // (count - 1)] for i in range(count)]


def prepare_request(dialogue, options, duration_us, settings, source_hash, *, include_payoffs=False):
    payload = {**settings, "duration_us": [options.min_duration_us, options.max_duration_us],
               "max_choices": options.max_choices}
    units = dialogue.units
    lines, aliases = label_source_lines([scan_line(unit) for unit in units], [f"L{i}" for i in range(1, len(units) + 1)])
    rows = [[line["ref"], *line["source_us"], unit.start_clear and section is not None,
             unit.end_clear and section is not None, line["speakers"], line["text"]]
            for line, unit, section in zip(lines, units, dialogue.coverage_sections, strict=True)]
    full = {**payload, "coverage": dialogue.coverage.model_dump(mode="json"), "lines": rows}
    prompt = TRANSCRIPT_PROMPT + wire(full)
    coverage = {"max_input_bytes": MAX_INPUT_BYTES, "max_output_tokens": RESPONSE_TOKENS, "source_units": len(units),
                "transcript_input_bytes": len(prompt.encode("utf-8"))}
    if coverage["transcript_input_bytes"] <= MAX_INPUT_BYTES:
        if include_payoffs:
            payoffs = {}
            for first, left in enumerate(units):
                if left.start_clear and dialogue.coverage_sections[first] is not None:
                    ends = [rows[last][0] for last in range(first, len(units))
                            if valid_cut_edges(dialogue, options, first, last, duration_us)]
                    if ends:
                        payoffs[rows[first][0]] = ends
            guided = TRANSCRIPT_PROMPT + wire({**full, "allowed_payoffs_by_setup": payoffs,
                "edge_rule": "Choose a setup key and a payoff listed for that key. Put the anchor between them. "
                             "Omit any idea that cannot be told faithfully within an allowed pair."})
            if len(guided.encode("utf-8")) <= MAX_INPUT_BYTES:
                prompt = guided
                coverage["allowed_edge_pairs"] = sum(map(len, payoffs.values()))
        return TranscriptRequest(prompt, aliases, {}, {**coverage, "mode": "whole_transcript", "offered_units": len(units),
                                                       "input_bytes": len(prompt.encode("utf-8"))})

    prefix = EXCERPT_PROMPT + wire({**payload, "excerpts": []})
    entries = []
    for cut in exchange_cuts(dialogue, options, duration_us, source_hash):
        excerpt = {"cut_id": cut["cut_id"], "source_us": [cut["start_us"], cut["end_us"]], "text": cut["text"]}
        if len(prefix.encode("utf-8")) + len(wire(excerpt).encode("utf-8")) <= MAX_INPUT_BYTES:
            entries.append((cut, excerpt))
    for count in range(min(MAX_EXCERPTS, len(entries)), 0, -1):
        selected = spread(entries, count)
        prompt = EXCERPT_PROMPT + wire({**payload, "excerpts": [excerpt for _, excerpt in selected]})
        size = len(prompt.encode("utf-8"))
        if size <= MAX_INPUT_BYTES:
            offered = {cut["cut_id"]: cut for cut, _ in selected}
            return TranscriptRequest(prompt, {}, offered, {**coverage, "mode": "excerpts", "input_bytes": size,
                "offered_units": sum(cut["last"] - cut["first"] + 1 for cut in offered.values()),
                "offered_intervals_us": [[cut["start_us"], cut["end_us"]] for cut in offered.values()]})
    return TranscriptRequest("", {}, {}, {**coverage, "mode": "excerpts", "input_bytes": 0,
                                        "offered_units": 0, "offered_intervals_us": []})


def resolve_choices(raw, request, dialogue, options, duration_us, source_hash):
    adapter = LINE_CHOICES if request.aliases else EXCERPT_CHOICES
    choices = adapter.validate_python(strict_json(raw))
    if len(choices) > options.max_choices:
        raise ModelOutputRuleError("The response exceeds the requested number of clips.")
    positions = {unit.occurrence_ids[0]: index for index, unit in enumerate(dialogue.units)}
    candidates = []
    for choice in choices:
        details = choice.model_dump(include={"title", "why_viral", "viral_score", "content_type"})
        if not choice.title.strip() or not choice.why_viral.strip():
            raise ModelOutputRuleError("Every choice needs a title and a reason.")
        if request.aliases:
            try:
                refs = {field: request.aliases[getattr(choice, field)] for field in ("setup", "anchor", "payoff")}
                first, _, last, _ = proposal_positions(Proposal(**refs, summary=choice.title), positions)
            except (KeyError, ValueError) as error:
                raise ModelOutputRuleError("Use numbered lines in source order for setup, anchor and payoff.") from error
            moment = digest({"source": source_hash, "anchor": refs["anchor"]})[:32]
            cut = contiguous_cut(dialogue, options, moment, first, last, duration_us)
            if cut is None:
                raise ModelOutputRuleError("Use clear cut edges within the requested duration and one covered interval.")
            details.update(selection_method="model_transcript", anchor=refs["anchor"])
        else:
            cut = request.excerpts.get(choice.cut_id)
            if cut is None:
                raise ModelOutputRuleError("Use only the supplied excerpt cut IDs.")
            details["selection_method"] = "model_shortlist"
        if overlaps_selection(cut, candidates) or any(text_key(cut["text"]) == text_key(item["text"]) for item in candidates):
            raise ModelOutputRuleError("Choose a single excerpt for each distinct idea and avoid substantially overlapping cuts.")
        candidates.append(recommendation_item(details, cut, dialogue.units, len(candidates) + 1))
    return [choice.model_dump(mode="json") for choice in choices], candidates


def exchange_drafts(dialogue, options, duration_us, source_hash):
    cuts = exchange_cuts(dialogue, options, duration_us, source_hash)
    drafts = []
    for cut in spread(cuts, min(len(cuts), options.max_choices)):
        opening = dialogue.units[cut["first"]].text
        details = {"title": " ".join(opening.split()[:12]), "selection_method": "transcript_draft",
                   "why_viral": "Unranked excerpt from a continuous section of the timed transcript."}
        drafts.append(recommendation_item(details, cut, dialogue.units, len(drafts) + 1))
    return drafts


def select_transcript(context, dialogue, options, duration_us, data):
    source_hash = data["selection_source"]["input_hash"]
    request = prepare_request(dialogue, options, duration_us, data["ranking_settings"], source_hash,
                              include_payoffs=context.claim.plan.versions.get("clip_prompt") == TRANSCRIPT_PROMPT_VERSION)
    data["one_call"] = request.coverage
    if request.prompt and dialogue.units:
        try:
            def validate(raw):
                return resolve_choices(raw, request, dialogue, options, duration_us, source_hash)[0]

            key, choices, reused = request_part(context, context.queue.selection_parts(context.claim),
                data["selection_input_hash"], "one_call", request.prompt, validate, max_tokens=RESPONSE_TOKENS)
        except MediaError as error:
            stage = next(stage for stage in context.claim.job.stages if stage.name == "selection")
            if error.code != "provider_rate_limited" or (
                    error.retryable and len(stage.attempts) < context.claim.job.retry_policy.max_attempts):
                raise
            drafts = exchange_drafts(dialogue, options, duration_us, source_hash)
            if not drafts:
                raise
            data.update(candidates=drafts, selection_method="transcript_draft", coverage_warning={
                **error.public(), "retryable": False, "message": "The model reached its usage limit. Showing unranked transcript drafts."})
            request.coverage["status"] = "rate_limited"
            return StageOutput(data=data)
        _, data["candidates"] = resolve_choices(wire(choices), request, dialogue, options, duration_us, source_hash)
        data["transcript_choices"] = choices
        request.coverage.update(status="completed", key=key, reused=reused)
    else:
        request.coverage["status"] = "no_excerpts"
    notices = []
    if request.coverage["mode"] == "excerpts":
        notices.append("Clip selection examined excerpts because the full transcript exceeded the request budget.")
    if dialogue.coverage.gaps:
        notices.append("Clip selection excluded disputed transcript intervals.")
    if notices:
        data["coverage_warning"] = MediaError("dialogue_coverage_incomplete", " ".join(notices), stage="selection").public()
    return StageOutput(data=data, no_candidates=not data["candidates"])


def transcript_render_candidates(selection, dialogue, options, source, analysis, settings):
    captured = selection["selection_source"]
    if (captured["source_asset_id"], captured["analysis_id"], captured["transcript_id"]) != (
            source.id, analysis.id, analysis.transcript.id) or selection.get("ranking_settings") != settings or (
            selection.get("dialogue_options") != options.model_dump(mode="json")):
        raise MediaError("invalid_clip_selection", "The saved selection does not match the captured source and preferences.", stage="render")
    duration_us, source_hash = source.metadata.duration_us, captured["input_hash"]
    if selection.get("selection_method") == "transcript_draft":
        expected = exchange_drafts(dialogue, options, duration_us, source_hash)
    else:
        request = prepare_request(dialogue, options, duration_us, settings, source_hash)
        try:
            _, expected = resolve_choices(wire(selection["transcript_choices"]), request, dialogue, options, duration_us, source_hash)
        except (KeyError, ValueError) as error:
            raise MediaError("invalid_clip_selection", "The saved selection no longer resolves to the captured transcript.", stage="render") from error
    if expected != selection["candidates"]:
        raise MediaError("invalid_clip_selection", "The saved cut IDs or intervals do not match the captured transcript.", stage="render")
    return expected
