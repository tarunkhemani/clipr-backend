"""Batch independent transcript reviews and rank only faithful style cuts."""
from collections import Counter
from itertools import zip_longest

from app.domain.dialogue_discovery import revise_style_cut, wire
from app.domain.records import ErrorDetail
from app.media.errors import JobCancelled, MediaError
from app.providers.model_output import ModelOutputRuleError, model_json
from app.worker.clip_prompts import ranked_style_cuts
from app.worker.contracts import StageOutput
from app.worker.dialogue_review import MEDIA, exact_quote, fidelity_decision, fidelity_payload, fidelity_request, viewer_account
from app.worker.dialogue_selection import cut_labels, resolve_cut_label
from app.worker.whole_transcript import spread


MAX_MOMENTS = 12
MAX_VARIANTS = 16
MANIFEST_KEY = "style-review-v1:manifest"


def round_robin(groups):
    return [item for row in zip_longest(*groups) for item in row if item is not None]


def select_finalists(construction, proposals):
    """Give each discovery batch a place before considering its second choice."""
    cuts = {cut["cut_id"]: cut for cut in construction["cuts"]}
    by_batch = {}
    for proposal, receipt in zip(proposals, construction["proposals"], strict=True):
        cut = cuts.get(receipt.get("cut_id"))
        if cut is not None:
            by_batch.setdefault(proposal["batch_key"], {}).setdefault(cut["moment_id"], cut["cut_id"])
    buckets = spread(list(by_batch.values()), MAX_MOMENTS)
    primary = {}
    for moment, cut_id in round_robin([list(bucket.items()) for bucket in buckets]):
        primary.setdefault(moment, cut_id)
        if len(primary) == MAX_MOMENTS:
            break
    selected = list(primary.values())
    alternatives = [cut["cut_id"] for cut in cuts.values() if cut["moment_id"] in primary
                    and cut["cut_id"] != primary[cut["moment_id"]]]
    return [cuts[cut_id] for cut_id in (selected + alternatives)[:MAX_VARIANTS]]


def fits(prompt, limits):
    return len(wire(prompt).encode("utf-8")) + limits.repair_reserve_bytes <= limits.request_bytes


def prompt_batches(items, build_prompt, limits):
    """Split requests at item boundaries, keeping each complete cut or source check."""
    if not items:
        return
    prompt = build_prompt(items)
    if fits(prompt, limits):
        yield items, prompt
    elif len(items) == 1:
        yield items, None
    else:
        middle = (len(items) + 1) // 2
        yield from prompt_batches(items[:middle], build_prompt, limits)
        yield from prompt_batches(items[middle:], build_prompt, limits)


def review_records(raw, validators, accepted, aliases=None):
    records = model_json(raw)
    if aliases and isinstance(records, list):
        # Saved answers already hold the full ids, and both forms pass the same checks.
        records = [resolve_cut_label(item, aliases) for item in records]
    labels = {cut_id: label for label, cut_id in (aliases or {}).items()}
    if not isinstance(records, list):
        raise ModelOutputRuleError("Return one JSON array of review objects with the supplied cut IDs.")
    current, seen, invalid = {}, set(), False
    hint = ""
    for item in records:
        cut_id = item.get("cut_id") if isinstance(item, dict) else None
        if not isinstance(cut_id, str) or cut_id not in validators:
            invalid = True
        elif cut_id in seen:
            current.pop(cut_id, None)
            invalid = True
        else:
            seen.add(cut_id)
            try:
                current[cut_id] = validators[cut_id](item)
            except ModelOutputRuleError as error:
                invalid = True
                if not hint:
                    hint = f" For cut {labels.get(cut_id, cut_id)} fix this issue. {error}"
            except (ValueError, TypeError, UnicodeError):
                invalid = True
    # A repair can recover the missing siblings. It cannot replace an account
    # or source decision that already passed validation on the same input.
    for cut_id, item in current.items():
        accepted.setdefault(cut_id, item)
    if invalid or accepted.keys() != validators.keys():
        raise ModelOutputRuleError("Return one valid review for every supplied cut, with exact quotes and references for that cut." + hint)
    return [accepted[cut_id] for cut_id in validators]


def batch_reviews(kind, inputs, build_prompt, limits, request, report, failures, *, short_labels=False):
    offered = {payload["cut_id"]: validate for payload, validate in inputs}
    results = {}
    items, aliases = cut_labels([payload for payload, _ in inputs], short_labels)
    for batch, prompt in prompt_batches(items, build_prompt, limits):
        ids = [aliases.get(item["cut_id"], item["cut_id"]) for item in batch]
        validators = {cut_id: offered[cut_id] for cut_id in ids}
        entry = {"kind": kind, "cut_ids": list(validators)}
        report["batches"].append(entry)
        accepted = {}
        try:
            if prompt is None:
                raise MediaError("style_review_request_too_large", "A complete style review exceeds the request limit.",
                                 stage="selection")
            key, records, reused = request(kind, prompt, lambda raw: review_records(raw, validators, accepted, aliases))
            entry.update(key=key, reused=reused, status="completed")
        except JobCancelled:
            raise
        except MediaError as failure:
            entry.update(status="incomplete", error=failure.public())
            failures.append(failure)
            records = list(accepted.values())
        results.update((item["cut_id"], item) for item in records)
        entry["unverified_cut_ids"] = [cut_id for cut_id in validators if cut_id not in results]
    return results


def plain_guess(guess):
    """A guess as one text. The model sometimes sends an object such as {"item": ..., "reason": ...} instead."""
    if isinstance(guess, dict) and guess and all(isinstance(value, str) for value in guess.values()):
        return ": ".join(value.strip() for value in guess.values() if value.strip())
    return guess


def validate_viewer(item, cut):
    fields = {key: value for key, value in item.items() if key != "cut_id"}
    if isinstance(fields.get("guesses"), list):
        fields["guesses"] = [plain_guess(guess) for guess in fields["guesses"]]
    account = viewer_account(wire(fields), cut["text"])
    return {"cut_id": cut["cut_id"], **account}


def validate_fidelity(item, payload, aliases):
    needs_media = media_dependency(item)
    refs = item.get("evidence_refs")
    if isinstance(refs, list) and len(refs) > 8:
        raise ModelOutputRuleError("Use at most eight evidence_refs, including any extension boundaries.")
    for field, prefix in (("extend_start_to", "B"), ("extend_end_to", "A")):
        ref = item.get(field)
        if isinstance(ref, str) and ref in aliases and not ref.startswith(prefix):
            raise ModelOutputRuleError(f"Use only a supplied {prefix} reference for {field}. "
                                       "C lines are already inside the cut. Drop the cut if it cannot be repaired.")
    fields = {key: value for key, value in item.items() if key != "needs_media"}
    decision = fidelity_decision(wire(fields), payload, aliases)
    if decision["verdict"] == "faithful" and not {line["ref"] for line in payload["cut"]}.intersection(decision["evidence_refs"]):
        raise ModelOutputRuleError("Support a faithful verdict with at least one reference from the excerpt itself.")
    return {**decision, "needs_media": needs_media}


def depends_on_media(cut, review):
    """Whether the finder or the source check said the moment needs sound or picture."""
    return bool(cut["needs_media"] or (review.get("fidelity") or {}).get("needs_media"))


def review_round(cuts, dialogue, prompts, limits, request, report, failures, *, short_labels=False):
    reviews = report["reviews"]

    def check_viewer(item, cut):
        if short_labels and prompts.fan and item.get("payoff_quote") is not None:
            # A quote that is not in the cut proves nothing, and for a fan a missing one is no reason to reject the cut.
            item = {**item, "payoff_quote": exact_quote(item["payoff_quote"], cut["text"])}
        return validate_viewer(item, cut)

    viewers = [({"cut_id": cut["cut_id"], "text": cut["text"]},
                lambda item, cut=cut: check_viewer(item, cut)) for cut in cuts]
    accounts = batch_reviews("viewer", viewers, prompts.viewer_batch, limits, request, report, failures, short_labels=short_labels)
    source_checks = []
    for cut in cuts:
        cut_id = cut["cut_id"]
        review = reviews[cut_id] = {"outcome": "viewer_unverified"}
        account = accounts.get(cut_id)
        if not account:
            continue
        review.update(viewer={key: value for key, value in account.items() if key != "cut_id"}, outcome="source_unverified")
        try:
            payload = fidelity_payload(dialogue, cut, review["viewer"])
        except MediaError as failure:
            failures.append(failure)
            review["error"] = failure.public()
            continue
        labeled, aliases = fidelity_request(payload, short_refs=True)
        labeled["cut_id"] = cut_id
        review.update(before_refs=[line["ref"] for line in payload["before"]],
                      after_refs=[line["ref"] for line in payload["after"]])
        source_checks.append((labeled, lambda item, payload=payload, aliases=aliases: validate_fidelity(item, payload, aliases)))
    decisions = batch_reviews("fidelity", source_checks, prompts.fidelity_batch, limits, request, report, failures,
                              short_labels=short_labels)
    for cut in cuts:
        cut_id = cut["cut_id"]
        if decision := decisions.get(cut_id):
            review = reviews[cut_id]
            outcome = decision["verdict"]
            # For the fan viewer only a changed meaning rejects a cut. Sound and picture become a label,
            # and ranking weighs the payoff.
            if not prompts.fan:
                if decision["needs_media"] or cut["needs_media"]:
                    outcome = "needs_media"
                elif outcome == "faithful" and not review["viewer"]["payoff_quote"]:
                    outcome = "no_payoff"
            review.update(fidelity=decision, outcome=outcome)


def revise_finalists(cuts, dialogue, options, duration_us, reviews):
    positions = {unit.occurrence_ids[0]: index for index, unit in enumerate(dialogue.units)}
    revised, moments = [], set()
    for cut in cuts:
        review, moment = reviews[cut["cut_id"]], cut["moment_id"]
        if review["outcome"] != "revise":
            continue
        if moment in moments:
            review["outcome"] = "repair_limit"
            continue
        decision = review["fidelity"]
        first = positions.get(decision["extend_start_to"], cut["first"])
        last = positions.get(decision["extend_end_to"], cut["last"])
        replacement = revise_style_cut(dialogue, options, duration_us, cut, first=first, last=last)
        if replacement is None:
            review["outcome"] = "repair_unavailable"
            continue
        cut_id = replacement["cut_id"]
        review["repair_cut_id"] = cut_id
        # If the revised interval was already offered, its two independent
        # checks apply to the identical cut and source context.
        if cut_id not in reviews:
            if len(cuts) + len(revised) == MAX_VARIANTS:
                review["outcome"] = "repair_variant_limit"
                continue
            revised.append(replacement)
        moments.add(moment)
        review["outcome"] = "repair_requested"
    return revised


def media_dependency(item):
    needs_media = item.get("needs_media", False)
    if type(needs_media) is not bool:
        raise ModelOutputRuleError("Use a boolean needs_media for claims requiring audio or picture.")
    return needs_media


def validate_ranking(raw, batch, limit):
    records = model_json(raw)
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise ModelOutputRuleError("Return a JSON array of ranked cuts.")
    cuts = {cut["cut_id"]: cut for cut in batch}
    media = [media_dependency(item) for item in records]
    choices = ranked_style_cuts(wire([{key: value for key, value in item.items() if key != "needs_media"}
                                      for item in records]), {key: cut["text"] for key, cut in cuts.items()}, limit)
    selected = []
    for choice, needs_media in zip(choices, media, strict=True):
        cut = cuts[choice["cut_id"]]
        start, end = cut["source_us"]
        if any(cut["moment_id"] == prior["moment_id"] or start < prior["source_us"][1] and prior["source_us"][0] < end
               for prior in selected):
            raise ModelOutputRuleError("Choose one cut per moment and use intervals that do not overlap.")
        selected.append(cut)
        choice["needs_media"] = needs_media
    return choices


def ranking_entries(cuts, media=(), seen=None):
    return [{**{field: cut[field] for field in ("cut_id", "moment_id", "text")},
             "source_us": [cut["start_us"], cut["end_us"]],
             **({"needs_media": True} if cut["cut_id"] in media else {}),
             **({"seen": seen[cut["cut_id"]]} if seen and cut["cut_id"] in seen else {})} for cut in cuts]


def rank_survivors(cuts, prompts, limits, request, report, failures, *, reserve_ranking=None):
    entries = ranking_entries(cuts, report["needs_media"] if prompts.fan else (), report.get("look", {}).get("seen"))
    limit = prompts.options.max_choices

    def build_prompt(items):
        return prompts.reviewed_ranking(items, limit)

    if reserve_ranking is not None and entries:
        reserve_ranking(len(build_prompt(entries).encode("utf-8")), limits.request_bytes)

    def compare(kind, items, prompt):
        entry = {"kind": kind, "cut_ids": [item["cut_id"] for item in items]}
        report["batches"].append(entry)
        if prompt is None:
            failures.append(MediaError("style_review_request_too_large", "A complete cut exceeds the ranking request limit.",
                                       stage="selection"))
            entry.update(status="incomplete", error=failures[-1].public())
            return []
        try:
            key, choices, reused = request(kind, prompt, lambda raw: validate_ranking(raw, items, limit))
        except JobCancelled:
            raise
        except MediaError as failure:
            failures.append(failure)
            entry.update(status="incomplete", error=failure.public())
            return []
        entry.update(status="completed", key=key, reused=reused, choices=choices)
        report["needs_media"].extend(choice["cut_id"] for choice in choices
                                     if choice["needs_media"] and choice["cut_id"] not in report["needs_media"])
        return choices if prompts.fan else [choice for choice in choices if not choice["needs_media"]]

    batches = list(prompt_batches(entries, build_prompt, limits))
    if not batches:
        return []
    if len(batches) == 1:
        return compare("rank", *batches[0])

    by_id = {cut["cut_id"]: cut for cut in entries}
    groups = [compare("rank_group", batch, prompt) for batch, prompt in batches]
    groups = [group for group in groups if group]
    if len(groups) <= 1:
        return groups[0] if groups else []
    final = []
    for choice in round_robin(groups):
        candidate = by_id[choice["cut_id"]]
        if fits(build_prompt([*final, candidate]), limits):
            final.append(candidate)
        else:
            report["unreviewed"].append({"cut_id": candidate["cut_id"], "reason": "final_comparison_limit"})
    return compare("rank", final, build_prompt(final))


def review_style(context, dialogue, duration_us, data, prompts, limits, request, *, scan_error, reserve_ranking=None,
                 look=None):
    construction = data["cut_construction"]
    finalists = select_finalists(construction, data["discovery"]["proposals"])
    finalist_ids = {cut["cut_id"] for cut in finalists}
    manifest = {
        "selection": data["selection_input_hash"],
        "version": context.claim.plan.versions["clip_style_review"], "media": MEDIA,
        "limits": {"moments": MAX_MOMENTS, "variants": MAX_VARIANTS},
        "minimum_requests_to_rank": 3,
        "discovery_call_ids": sorted(call["id"] for call in data["discovery"]["provider_calls"]),
        "finalist_cut_ids": [cut["cut_id"] for cut in finalists],
        "unreviewed": [{"cut_id": cut["cut_id"], "moment_id": cut["moment_id"], "reason": "finalist_limit"}
                       for cut in construction["cuts"] if cut["cut_id"] not in finalist_ids],
    }
    context.queue.save_selection_part(context.claim, MANIFEST_KEY, manifest)
    report = data["style_review"] = {**manifest, "unreviewed": list(manifest["unreviewed"]),
                                      "batches": [], "reviews": {}, "needs_media": []}
    failures = []
    review_round(finalists, dialogue, prompts, limits, request, report, failures)
    context.report_progress(.75)
    revised = revise_finalists(finalists, dialogue, prompts.options, duration_us, report["reviews"])
    if reserve_ranking is not None and revised:
        faithful = [cut for cut in finalists if report["reviews"][cut["cut_id"]]["outcome"] == "faithful"]
        if faithful:
            media = [cut["cut_id"] for cut in faithful if prompts.fan and depends_on_media(cut, report["reviews"][cut["cut_id"]])]
            prompt = prompts.reviewed_ranking(ranking_entries(faithful, media), prompts.options.max_choices)
            reserve_ranking(len(prompt.encode("utf-8")), limits.request_bytes)
    report["revised_cuts"] = revised
    review_round(revised, dialogue, prompts, limits, request, report, failures)
    for cut in revised:
        review = report["reviews"][cut["cut_id"]]
        if review["outcome"] == "revise":
            review["outcome"] = "repair_limit"
    context.report_progress(.9)

    survivors = [cut for cut in finalists + revised if report["reviews"][cut["cut_id"]]["outcome"] == "faithful"]
    report["verified_cut_ids"] = [cut["cut_id"] for cut in survivors]
    report["needs_media"] = ([cut["cut_id"] for cut in survivors if depends_on_media(cut, report["reviews"][cut["cut_id"]])]
                             if prompts.fan else
                             [key for key, review in report["reviews"].items() if review["outcome"] == "needs_media"])
    if look is not None:
        report["look"] = look(request, survivors, report["needs_media"])
    ranked = rank_survivors(survivors, prompts, limits, request, report, failures, reserve_ranking=reserve_ranking)
    report["ranked"] = [{"rank": rank, **{key: value for key, value in choice.items() if key != "needs_media"}}
                        for rank, choice in enumerate(ranked, 1)]
    report["outcomes"] = dict(Counter(review["outcome"] for review in report["reviews"].values()))
    exhausted_repairs = {"repair_limit", "repair_variant_limit"} & report["outcomes"].keys()
    # Cuts beyond the limit of 12 were never meant to be reviewed, so they are not unfinished work.
    unfinished = [item for item in report["unreviewed"] if item["reason"] != "finalist_limit"]
    review_incomplete = bool(failures or unfinished or exhausted_repairs
                             or (report["needs_media"] and not prompts.fan))
    report["complete"] = not (scan_error or review_incomplete)
    warning = None
    if not report["complete"]:
        limits = []
        if scan_error:
            scan = data["discovery"]
            limits.append(f"Examined {len(scan['examined_focus'])} of {scan['eligible_lines']} eligible dialogue lines.")
        if review_incomplete:
            limits.append("Some style cuts could not complete transcript review or ranking.")
        codes = {failure.code for failure in failures} | ({scan_error.code} if scan_error else set())
        if "style_token_budget" in codes:
            limits.append("The style selection token allowance was reached.")
        if "provider_quota_exhausted" in codes:
            limits.append("AgentRouter reported insufficient account quota.")
        if "provider_content_blocked" in codes:
            limits.append("AgentRouter declined part of the source content.")
        warning = MediaError("style_review_incomplete", " ".join(limits), stage="selection")
        data["selection_warning"] = warning.public()
    if ranked:
        return StageOutput(data=data)
    if not report["complete"]:
        # Saved replies make a retry cheap. A scan that failed for good must not
        # stop another attempt at a review that only timed out.
        problems = [*([scan_error] if scan_error else []), *failures]
        failure = next((problem for problem in problems if problem.retryable), problems[0] if problems else warning)
        return StageOutput(data=data, errors=[ErrorDetail(**failure.public())])
    data["no_candidates_reason"] = "no_matching_style_cuts" if survivors else "no_faithful_style_cuts"
    return StageOutput(data=data, no_candidates=True)
