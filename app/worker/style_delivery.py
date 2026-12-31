"""Resolve the saved style ranking into source-bound render candidates."""

from app.domain.dialogue_discovery import build_style_cuts, revise_style_cut, wire
from app.media.errors import MediaError
from app.worker.dialogue_review import MEDIA, fidelity_payload
from app.worker.dialogue_selection import recommendation_item
from app.worker.moment_ranking import SPARES, deliverable, labelled_media, ranked_choices
from app.worker.style_review import depends_on_media, validate_fidelity, validate_ranking, validate_viewer
from app.worker.versions import COMPARED_REVIEW_VERSION


PICKED_DRAFTS_VERSION = "picked-drafts-v1"
UNFINISHED_REVIEWS = {"viewer_unverified", "source_unverified"}


def seen_in_stills(report, cut_id):
    seen = report.get("look", {}).get("seen", {}).get(cut_id)
    return {"seen": seen} if seen else {}


def check_review(dialogue, cut, record, verdict, *, fan=False):
    viewer = validate_viewer({"cut_id": cut["cut_id"], **record["viewer"]}, cut)
    viewer.pop("cut_id")
    payload = fidelity_payload(dialogue, cut, viewer)
    decision = validate_fidelity(record["fidelity"], payload, {})
    if (decision != record["fidelity"] or decision["verdict"] != verdict
            or not fan and (decision["needs_media"] or cut["needs_media"] or verdict == "faithful" and not viewer["payoff_quote"])
            or any(record[f"{side}_refs"] != [line["ref"] for line in payload[side]] for side in ("before", "after"))):
        raise ValueError("The saved source review no longer fits the cut.")
    return viewer, decision


def resolve_style_candidates(selection, dialogue, options, duration_us, versions):
    resolve = _resolve_compared if versions.get("clip_style_review") == COMPARED_REVIEW_VERSION else _resolve
    try:
        return resolve(selection, dialogue, options, duration_us, versions)
    except (KeyError, TypeError, ValueError, IndexError, MediaError) as error:
        raise MediaError("invalid_clip_selection", "The saved style ranking no longer matches the reviewed source cuts.",
                         stage="render") from error


def _reviewed_cuts(selection, dialogue, options, duration_us, versions):
    report = selection["style_review"]
    construction = build_style_cuts(dialogue, options, duration_us, selection["selection_source"]["input_hash"],
                                    selection["discovery"]["proposals"], version=versions["clip_cuts"])
    if (construction != selection["cut_construction"] or construction["version"] != versions["clip_cuts"]
            or report["version"] != versions["clip_style_review"] or report["media"] != MEDIA
            or report["selection"] != selection["selection_input_hash"]):
        raise ValueError("Style selection versions or cuts changed.")

    originals = {cut["cut_id"]: cut for cut in construction["cuts"]}
    cuts = dict(originals)
    reviews = report["reviews"]
    parents = {review["repair_cut_id"]: originals[cut_id] for cut_id, review in reviews.items()
               if review["outcome"] == "repair_requested" and cut_id in originals}
    positions = {unit.occurrence_ids[0]: index for index, unit in enumerate(dialogue.units)}
    for revised in report["revised_cuts"]:
        cut_id = revised["cut_id"]
        original = parents[cut_id]
        _, decision = check_review(dialogue, original, reviews[original["cut_id"]], "revise", fan="clip_viewer" in versions)
        expected = revise_style_cut(dialogue, options, duration_us, original,
            first=positions[decision["extend_start_to"]] if decision["extend_start_to"] else original["first"],
            last=positions[decision["extend_end_to"]] if decision["extend_end_to"] else original["last"])
        if revised != expected or cut_id in cuts:
            raise ValueError("The revised cut does not match its original and source review.")
        cuts[cut_id] = expected
    return cuts


def ranked_before_checks(report):
    """The cuts in the order of a finished ranking, each with its title if it has one."""
    finished = [entry for entry in report["batches"] if entry["kind"] == "rank" and entry["status"] == "completed"]
    return {choice["cut_id"]: choice.get("title") for choice in finished[-1]["choices"]} if finished else {}


def picked_drafts(selection, dialogue, options, duration_us, versions):
    """Offer the model's own cuts when review or ranking could not finish.

    Cuts that passed both transcript checks come first. Cuts whose review never finished follow in the
    model's order, with those it said depend on sound or picture last. A cut the review judged and did
    not pass stays out, so an empty list means there is nothing the model stands behind. The fan viewer
    also keeps checked cuts that depend on sound or picture, and labels them.
    """
    fan = "clip_viewer" in versions
    try:
        cuts = _reviewed_cuts(selection, dialogue, options, duration_us, versions)
        report, construction = selection["style_review"], selection["cut_construction"]
        reviews, proposals = report["reviews"], {}
        for proposal, receipt in zip(selection["discovery"]["proposals"], construction["proposals"], strict=True):
            proposals.setdefault(receipt.get("cut_id"), proposal)

        choices, seen = [], set()
        ranking = ranked_before_checks(report) if versions["clip_style_review"] == COMPARED_REVIEW_VERSION else {}
        for original in dict.fromkeys([*ranking, *report["finalist_cut_ids"], *(cut["cut_id"] for cut in construction["cuts"])]):
            review = reviews.get(original, {})
            # The review asked for this longer version, so offer it in place of the original.
            cut_id = review["repair_cut_id"] if review.get("outcome") == "repair_requested" else original
            if cut_id in seen:
                continue
            seen.add(cut_id)
            cut, record = cuts[cut_id], reviews.get(cut_id, {})
            outcome = record.get("outcome", "viewer_unverified")
            checked = outcome == "faithful" and (fan or cut_id not in report["needs_media"])
            if checked:
                check_review(dialogue, cut, record, "faithful", fan=fan)
            elif outcome not in UNFINISHED_REVIEWS:
                continue
            choices.append((not checked, not checked and cut["needs_media"], len(choices), cut, proposals[original],
                            ranking.get(original)))
    except (KeyError, TypeError, ValueError, IndexError, MediaError) as error:
        raise MediaError("invalid_clip_selection", "The draft clips no longer match the reviewed source cuts.",
                         stage="render") from error

    selected, kept = [], []
    for unchecked, _, _, cut, proposal, title in sorted(choices, key=lambda item: item[:3]):
        start, end = cut["start_us"], cut["end_us"]
        if any(cut["moment_id"] == prior["moment_id"] or start < prior["end_us"] and prior["start_us"] < end for prior in kept):
            continue
        kept.append(cut)
        selected.append({"clip_number": len(selected) + 1, "selection_method": "transcript_draft",
            "draft_review": "unfinished" if unchecked else "checked",
            "start_us": start, "end_us": end, "start_time": start / 1e6, "end_time": end / 1e6,
            "duration": (end - start) / 1e6, "hook": dialogue.units[cut["first"]].text,
            "title": title or " ".join(proposal["quote"].split()[:12]), "why_viral": proposal["reason"],
            **({"needs_media": True} if fan and (depends_on_media(cut, reviews.get(cut["cut_id"], {}))
                                                 or cut["cut_id"] in report["needs_media"]) else {}),
            **seen_in_stills(report, cut["cut_id"])})
        if len(selected) == options.max_choices:
            break
    return selected


def reviewed_drafts(selection, dialogue, options, duration_us, versions):
    """Rebuild the drafts of jobs saved before `picked_drafts`, only from cuts that passed both checks."""
    from app.worker.transcript_drafts import transcript_drafts

    try:
        cuts = _reviewed_cuts(selection, dialogue, options, duration_us, versions)
        report = selection["style_review"]
        finalists = []
        for cut_id in report["verified_cut_ids"]:
            if cut_id in report["needs_media"]:
                continue
            cut, record = cuts[cut_id], report["reviews"][cut_id]
            if record["outcome"] != "faithful":
                raise ValueError("Missing transcript review.")
            check_review(dialogue, cut, record, "faithful")
            finalists.append({**cut, "review": record})
        return transcript_drafts(dialogue, options, duration_us, finalists) if finalists else []
    except (KeyError, TypeError, ValueError, IndexError, MediaError) as error:
        raise MediaError("invalid_clip_selection", "The draft clips no longer match the reviewed source cuts.",
                         stage="render") from error


def _candidate(choice, cut, record, selection, dialogue, media, *, fan):
    """One ranked cut as the render step and the page need it, after its saved check passed again."""
    cut_id, rank = choice["cut_id"], choice["rank"]
    cut = {key: value for key, value in cut.items() if key != "source_us"}
    report = selection["style_review"]
    viewer, decision = check_review(dialogue, cut, record, "faithful", fan=fan)
    decision = {key: value for key, value in decision.items() if key != "needs_media"}
    review = {"cut_id": cut_id, "outcome": "faithful", "media": MEDIA,
              "viewer": {"account": viewer}, "fidelity": {"decision": decision}}
    item = recommendation_item({"title": choice.get("title") or " ".join(choice["evidence_quote"].split()[:12]),
                                "why_viral": choice["reason"], "selection_method": "reviewed"},
                               {**cut, "review": review}, dialogue.units, rank)
    item["recommendation"] = {**choice, **selection["ranking_settings"],
        "source": {"start_us": cut["start_us"], "end_us": cut["end_us"]},
        "opening": {key: item["units"][0][key] for key in ("text", "source", "occurrence_ids")},
        "uncertainty": viewer["guesses"], "review_media": MEDIA}
    if media:
        item["needs_media"] = True
    item.update(seen_in_stills(report, cut_id))
    return item


def _resolve(selection, dialogue, options, duration_us, versions):
    cuts = _reviewed_cuts(selection, dialogue, options, duration_us, versions)
    report = selection["style_review"]
    reviews = report["reviews"]
    fan = "clip_viewer" in versions

    # A group ranking can supply the result when it is the only group with a
    # survivor. Otherwise the final comparison determines the published order.
    comparisons = [entry for entry in report["batches"] if entry["status"] == "completed"
                   and entry["kind"] in {"rank", "rank_group"}]
    final = next((entry for entry in comparisons if entry["kind"] == "rank"), None)
    if final is None:
        final, = [entry for entry in comparisons if any(fan or not item["needs_media"] for item in entry["choices"])]
    choices = [item for item in final["choices"] if fan or not item["needs_media"]]
    ranked = [{"rank": rank, **{key: value for key, value in choice.items() if key != "needs_media"}}
              for rank, choice in enumerate(choices, 1)]
    if not ranked or ranked != report["ranked"] or any(item["cut_id"] not in final["cut_ids"] for item in ranked):
        raise ValueError("The saved order does not match the ranking decision.")

    entries = [{**cuts[item["cut_id"]], "source_us": [cuts[item["cut_id"]]["start_us"], cuts[item["cut_id"]]["end_us"]]}
               for item in choices]
    validate_ranking(wire(choices), entries, options.max_choices)
    candidates = []
    flagged = {item["cut_id"] for entry in comparisons for item in entry["choices"] if item["needs_media"]}
    for choice, cut in zip(ranked, entries, strict=True):
        cut_id, rank = choice["cut_id"], choice["rank"]
        record = reviews[cut_id]
        if record["outcome"] != "faithful" or cut_id not in report["verified_cut_ids"] or (not fan and cut_id in report["needs_media"]):
            raise ValueError("The ranked cut lacks completed transcript review.")
        media = fan and (cut_id in flagged or depends_on_media(cut, record))
        if fan and media != (cut_id in report["needs_media"]):
            raise ValueError("The sound or picture label changed.")
        item = _candidate(choice, cut, record, selection, dialogue, media, fan=fan)
        candidates.append(item)
    return candidates


def _resolve_compared(selection, dialogue, options, duration_us, versions):
    """Work out the order again from the saved ranking and checks, and refuse a result that differs."""
    cuts = _reviewed_cuts(selection, dialogue, options, duration_us, versions)
    report = selection["style_review"]
    final = next(entry for entry in reversed(report["batches"]) if entry["kind"] == "rank" and entry["status"] == "completed")
    offered = {cut_id: cuts[cut_id] for cut_id in final["cut_ids"]}
    if not set(offered) <= set(report["finalist_cut_ids"]):
        raise ValueError("The ranking names other cuts.")
    choices = ranked_choices(wire(final["choices"]), {}, offered, options.max_choices + SPARES)
    ranked = deliverable(choices, cuts, report["reviews"], options.max_choices)
    if (not ranked or choices != final["choices"] or ranked != report["ranked"]
            or labelled_media(ranked, choices, cuts, report["reviews"]) != report["needs_media"]):
        raise ValueError("The saved order does not match the ranking and the checks.")
    return [_candidate(choice, cuts[choice["cut_id"]], report["reviews"][choice["cut_id"]], selection, dialogue,
                       choice["cut_id"] in report["needs_media"], fan=True) for choice in ranked]
