"""Compare every cut that was found, rank the best with a few stills, and check only the winners.

The earlier review in `style_review` checked up to 12 cuts, taken in turns from each part of the recording, and ranked
those. In a long recording most cuts were dropped without being compared. Here one request reads all of them.
The model gets short labels instead of long ids, and an unusable choice costs only itself.
"""
from collections import Counter
import re
import unicodedata

from app.domain.records import ErrorDetail
from app.media.errors import JobCancelled, MediaError
from app.providers.model_output import ModelOutputRuleError, model_json
from app.worker.contracts import StageOutput
from app.worker.dialogue_review import MAX_QUOTE, MEDIA, WORDS, exact_quote
from app.worker.dialogue_selection import cut_labels
from app.worker.style_review import (
    MANIFEST_KEY, MAX_MOMENTS, batch_reviews, depends_on_media, prompt_batches, review_round,
    revise_finalists, round_robin, select_finalists,
)

SPARES = 3  # Ranked behind the wanted clips, for winners that the check rejects.
MAX_TITLE = 80
UNWANTED_TITLE = re.compile(r"[#@<>{}\[\]\n]|https?:|www\.", re.I)


def clean_title(title):
    """A title that can stand above a clip, or None. A clip without one is named after its quote."""
    if not isinstance(title, str) or UNWANTED_TITLE.search(title.strip()):
        return None
    title = " ".join(title.split()).strip("\"“”„«»*_ ")
    title = title[:-1] if title.endswith(".") and not title.endswith("..") else title
    return title if WORDS.search(title) and len(title) <= MAX_TITLE else None


def scripts(text):
    """The writing systems of a text, such as LATIN and DEVANAGARI, with the most used one first."""
    return [name for name, _ in Counter(unicodedata.name(char, "?").split()[0] for char in text if char.isalpha()).most_common()]


def fitting_titles(choices, cuts):
    """Drop a title in letters that its clip never uses, such as a Hindi title above English talk."""
    return [{key: value for key, value in choice.items() if key != "title"}
            if "title" in choice and scripts(choice["title"])[:1] and scripts(choice["title"])[0] not in scripts(cuts[choice["cut_id"]]["text"])
            else choice for choice in choices]


def labels_in_order(raw, aliases, moments, count):
    """Keep every usable label. The answer fails only when none of it can be used."""
    answer = model_json(raw)
    kept, taken = [], set()
    for item in answer if isinstance(answer, list) else ():
        item = item.get("cut_id") if isinstance(item, dict) else item
        cut_id = aliases.get(item, item) if isinstance(item, str) else None
        if cut_id in moments and moments[cut_id] not in taken:
            taken.add(moments[cut_id])
            kept.append(cut_id)
    if not kept:
        raise ModelOutputRuleError('Return a JSON array of the supplied cut_id values, such as ["K3","K1"].')
    return kept[:count]


def ranked_choices(raw, aliases, cuts, limit, *, dropped=None):
    """Read the ranking. A choice with an unknown label, invented words or an overlap is left out."""
    answer = model_json(raw)
    if not isinstance(answer, list):
        raise ModelOutputRuleError("Return a JSON array of ranked cuts.")
    problems, choices, selected = [], [], []
    for item in answer:
        cut_id = item.get("cut_id") if isinstance(item, dict) else None
        cut_id = aliases.get(cut_id, cut_id) if isinstance(cut_id, str) else None
        cut = cuts.get(cut_id)
        if cut is None:
            problems.append("A choice does not name a supplied cut_id.")
            continue
        if any(cut["moment_id"] == other["moment_id"]
               or cut["start_us"] < other["end_us"] and other["start_us"] < cut["end_us"] for other in selected):
            problems.append("A choice overlaps a better one.")
            continue
        quote, reason = exact_quote(item.get("evidence_quote"), cut["text"]), item.get("reason")
        if quote is None or not isinstance(reason, str) or not reason.strip():
            problems.append("A choice needs a reason and an evidence_quote copied exactly from its cut.")
            continue
        title = clean_title(item.get("title"))
        selected.append(cut)
        choices.append({"cut_id": cut_id, **({"title": title} if title else {}), "evidence_quote": quote,
                        "reason": reason.strip()[:MAX_QUOTE], "needs_media": item.get("needs_media") is True})
    if problems and not choices:
        raise ModelOutputRuleError(problems[0])
    if dropped is not None:
        dropped[:] = problems
    return choices[:limit]


def compare_all(construction, proposals, prompts, limits, request, report, failures):
    """Put the best cuts of the whole recording first. Without an answer each part gets its turn, as before."""
    turns = {cut["cut_id"]: cut for cut in select_finalists(construction, proposals)}
    primary = {}
    for cut in construction["cuts"]:
        primary.setdefault(cut["moment_id"], cut)
    offered = sorted(primary.values(), key=lambda cut: (cut["start_us"], cut["end_us"]))
    in_turns = [cut for cut in turns.values() if primary[cut["moment_id"]] is cut]
    if len(offered) <= MAX_MOMENTS:
        return in_turns
    cuts = {cut["cut_id"]: cut for cut in offered}
    moments = {cut["cut_id"]: cut["moment_id"] for cut in offered}
    items, aliases = cut_labels([{"cut_id": cut["cut_id"], "seconds": round((cut["end_us"] - cut["start_us"]) / 1e6),
                                  "text": cut["text"], **({"needs_media": True} if cut["needs_media"] else {}),
                                  **({"doubtful": True} if prompts.unsure_of(cut) else {})}
                                 for cut in offered], True)
    groups = []
    for batch, prompt in prompt_batches(items, lambda part: prompts.shortlist(part, min(MAX_MOMENTS, len(part))), limits):
        entry = {"kind": "shortlist", "cut_ids": [aliases[item["cut_id"]] for item in batch]}
        report["batches"].append(entry)
        own = {item["cut_id"]: aliases[item["cut_id"]] for item in batch}
        allowed = {cut_id: moments[cut_id] for cut_id in own.values()}
        try:
            if prompt is None:
                raise MediaError("style_review_request_too_large", "A complete cut exceeds the ranking request limit.",
                                 stage="selection")
            key, order, reused = request("shortlist", prompt, lambda raw: labels_in_order(raw, own, allowed, MAX_MOMENTS))
        except JobCancelled:
            raise
        except MediaError as failure:
            entry.update(status="incomplete", error=failure.public())
            failures.append(failure)
            order = [cut["cut_id"] for cut in in_turns if cut["cut_id"] in allowed]
        else:
            entry.update(status="completed", key=key, reused=reused, order=order)
        groups.append(order)
    order = list(dict.fromkeys([*round_robin(groups), *(cut["cut_id"] for cut in in_turns)]))[:MAX_MOMENTS]
    report["compared"] = sum(len(entry["cut_ids"]) for entry in report["batches"] if entry["status"] == "completed")
    return [cuts[cut_id] for cut_id in order]


def rank_best(finalists, prompts, limits, request, report, failures):
    """Rank the finalists with what their stills show. Returns no more than the wanted clips and a few spares."""
    seen, limit = report.get("look", {}).get("seen", {}), prompts.options.max_choices + SPARES
    cuts = {cut["cut_id"]: cut for cut in finalists}

    def described(some):
        """The prompt of each part of these cuts, and the cut that each label stands for."""
        items, aliases = cut_labels([{
            "cut_id": cut["cut_id"], "at": [round(cut[edge] / 1e6, 1) for edge in ("start_us", "end_us")], "text": cut["text"],
            **({"needs_media": True} if cut["needs_media"] else {}),
            **({"doubtful": True} if prompts.unsure_of(cut) else {}),
            **({"seen": seen[cut["cut_id"]]} if cut["cut_id"] in seen else {}),
        } for cut in some], True)
        return list(prompt_batches(items, lambda part: prompts.compared_ranking(part, limit), limits)), aliases

    def compare(kind, some):
        batches, aliases = described(some)
        if len(batches) > 1:
            # Very long cuts do not fit one request together. Each part names its best, and those are compared.
            best = [compare("rank_group", [cuts[aliases[item["cut_id"]]] for item in batch]) for batch, _ in batches]
            left = [cuts[choice["cut_id"]] for choice in round_robin(best)][:limit]
            while len(left) > 1 and len(described(left)[0]) > 1:
                report["unreviewed"].append({"cut_id": left.pop()["cut_id"], "reason": "final_comparison_limit"})
            return compare("rank", left) if left else []
        entry = {"kind": kind, "cut_ids": [cut["cut_id"] for cut in some]}
        report["batches"].append(entry)
        dropped = []
        try:
            if batches[0][1] is None:
                raise MediaError("style_review_request_too_large", "A complete cut exceeds the ranking request limit.",
                                 stage="selection")
            key, choices, reused = request(kind, batches[0][1],
                                           lambda raw: fitting_titles(ranked_choices(raw, aliases, cuts, limit, dropped=dropped), cuts))
        except JobCancelled:
            raise
        except MediaError as failure:
            failures.append(failure)
            entry.update(status="incomplete", error=failure.public())
            return []
        entry.update(status="completed", key=key, reused=reused, choices=choices, **({"dropped": dropped} if dropped else {}))
        return choices

    return compare("rank", finalists) if finalists else []


def deliverable(choices, cuts, reviews, max_choices):
    """The ranked choices that passed the check, in order. A lengthened cut takes the place of the one it completes."""
    kept, ranked = [], []
    for choice in choices:
        review = reviews.get(choice["cut_id"], {})
        cut_id = review["repair_cut_id"] if review.get("outcome") == "repair_requested" else choice["cut_id"]
        cut = cuts.get(cut_id)
        if (cut is None or reviews.get(cut_id, {}).get("outcome") != "faithful"
                or any(cut["start_us"] < other["end_us"] and other["start_us"] < cut["end_us"] for other in kept)):
            continue
        kept.append(cut)
        ranked.append({"rank": len(ranked) + 1, **{key: value for key, value in choice.items() if key != "needs_media"},
                       "cut_id": cut_id})
        if len(ranked) == max_choices:
            break
    return ranked


def labelled_media(ranked, choices, cuts, reviews):
    """The delivered cuts that depend on sound or picture, as the finder, the ranking or the check said."""
    said = {choice["cut_id"] for choice in choices if choice["needs_media"]}
    said |= {reviews[cut_id]["repair_cut_id"] for cut_id in list(said) if "repair_cut_id" in reviews.get(cut_id, {})}
    return [item["cut_id"] for item in ranked
            if item["cut_id"] in said or depends_on_media(cuts[item["cut_id"]], reviews[item["cut_id"]])]


def review_compared(context, dialogue, duration_us, data, prompts, limits, request, *, scan_error, look=None):
    construction, options = data["cut_construction"], prompts.options
    manifest = {
        "selection": data["selection_input_hash"], "version": context.claim.plan.versions["clip_style_review"], "media": MEDIA,
        "limits": {"moments": MAX_MOMENTS, "spares": SPARES}, "minimum_requests_to_rank": 3,
        "discovery_call_ids": sorted(call["id"] for call in data["discovery"]["provider_calls"]),
        "cut_ids": [cut["cut_id"] for cut in construction["cuts"]],
    }
    context.queue.save_selection_part(context.claim, MANIFEST_KEY, manifest)
    report = data["style_review"] = {**manifest, "unreviewed": [], "batches": [], "reviews": {}, "needs_media": [],
                                     "revised_cuts": [], "finalist_cut_ids": [], "verified_cut_ids": []}
    failures = []
    finalists = compare_all(construction, data["discovery"]["proposals"], prompts, limits, request, report, failures)
    report["finalist_cut_ids"] = [cut["cut_id"] for cut in finalists]
    context.report_progress(.7)
    if look is not None:
        report["look"] = look(request, finalists, [cut["cut_id"] for cut in finalists if cut["needs_media"]], reactions=True)
    context.report_progress(.8)
    choices = rank_best(finalists, prompts, limits, request, report, failures)
    context.report_progress(.85)

    cuts = {cut["cut_id"]: cut for cut in finalists}
    winners = [cuts[choice["cut_id"]] for choice in choices]
    reviews = report["reviews"]
    review_round(winners, dialogue, prompts, limits, request, report, failures, short_labels=True)
    revised = revise_finalists(winners, dialogue, options, duration_us, reviews)
    report["revised_cuts"] = revised
    context.report_progress(.9)
    review_round(revised, dialogue, prompts, limits, request, report, failures, short_labels=True)
    for cut in revised:
        cuts[cut["cut_id"]] = cut
        if reviews[cut["cut_id"]]["outcome"] == "revise":
            reviews[cut["cut_id"]]["outcome"] = "repair_limit"
    seen = report.get("look", {}).get("seen", {})
    for cut in winners:
        if (longer := reviews[cut["cut_id"]].get("repair_cut_id")) and cut["cut_id"] in seen:
            seen.setdefault(longer, seen[cut["cut_id"]])

    report["verified_cut_ids"] = [cut["cut_id"] for cut in [*winners, *revised] if reviews[cut["cut_id"]]["outcome"] == "faithful"]
    ranked = report["ranked"] = deliverable(choices, cuts, reviews, options.max_choices)
    report["needs_media"] = labelled_media(ranked, choices, cuts, reviews)
    report["outcomes"] = dict(Counter(review["outcome"] for review in reviews.values()))
    return finished(data, report, scan_error, failures, ranked, choices)


def incomplete_warning(data, scan_error, failures):
    """Say what did not finish. A cut that lost the comparison is not unfinished work."""
    if not scan_error and not failures:
        return None
    parts, codes = [], {failure.code for failure in failures} | ({scan_error.code} if scan_error else set())
    if scan_error:
        scan = data["discovery"]
        parts.append(f"Examined {len(scan['examined_focus'])} of {scan['eligible_lines']} eligible dialogue lines.")
    if failures:
        parts.append("Some moments could not be compared or checked, because a request failed.")
    for code, text in (("style_token_budget", "The style selection token allowance was reached."),
                       ("provider_quota_exhausted", "AgentRouter reported insufficient account quota."),
                       ("provider_content_blocked", "The model declined part of the source content.")):
        if code in codes:
            parts.append(text)
    return MediaError("style_review_incomplete", " ".join(parts), stage="selection")


def finished(data, report, scan_error, failures, ranked, choices):
    warning = incomplete_warning(data, scan_error, failures)
    report["complete"] = warning is None
    if warning:
        data["selection_warning"] = warning.public()
    if ranked:
        return StageOutput(data=data)
    if warning:
        problems = [*([scan_error] if scan_error else []), *failures]
        failure = next((problem for problem in problems if problem.retryable), problems[0])
        return StageOutput(data=data, errors=[ErrorDetail(**failure.public())])
    data["no_candidates_reason"] = "no_faithful_style_cuts" if choices else "no_matching_style_cuts"
    return StageOutput(data=data, no_candidates=True)
