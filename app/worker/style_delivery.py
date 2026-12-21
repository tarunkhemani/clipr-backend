"""Resolve the saved style ranking into source-bound render candidates."""

from app.domain.dialogue_discovery import build_style_cuts, revise_style_cut, wire
from app.media.errors import MediaError
from app.worker.dialogue_review import MEDIA, fidelity_payload
from app.worker.dialogue_selection import recommendation_item
from app.worker.style_review import validate_fidelity, validate_ranking, validate_viewer


def check_review(dialogue, cut, record, verdict):
    viewer = validate_viewer({"cut_id": cut["cut_id"], **record["viewer"]}, cut)
    viewer.pop("cut_id")
    payload = fidelity_payload(dialogue, cut, viewer)
    decision = validate_fidelity(record["fidelity"], payload, {})
    if (decision != record["fidelity"] or decision["verdict"] != verdict or decision["needs_media"]
            or cut["needs_media"] or (verdict == "faithful" and not viewer["payoff_quote"])
            or any(record[f"{side}_refs"] != [line["ref"] for line in payload[side]] for side in ("before", "after"))):
        raise ValueError("The saved source review no longer fits the cut.")
    return viewer, decision


def resolve_style_candidates(selection, dialogue, options, duration_us, versions):
    try:
        return _resolve(selection, dialogue, options, duration_us, versions)
    except (KeyError, TypeError, ValueError, IndexError, MediaError) as error:
        raise MediaError("invalid_clip_selection", "The saved style ranking no longer matches the reviewed source cuts.",
                         stage="render") from error


def _reviewed_cuts(selection, dialogue, options, duration_us, versions):
    report = selection["style_review"]
    construction = build_style_cuts(dialogue, options, duration_us, selection["selection_source"]["input_hash"],
                                    selection["discovery"]["proposals"])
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
        _, decision = check_review(dialogue, original, reviews[original["cut_id"]], "revise")
        expected = revise_style_cut(dialogue, options, duration_us, original,
            first=positions[decision["extend_start_to"]] if decision["extend_start_to"] else original["first"],
            last=positions[decision["extend_end_to"]] if decision["extend_end_to"] else original["last"])
        if revised != expected or cut_id in cuts:
            raise ValueError("The revised cut does not match its original and source review.")
        cuts[cut_id] = expected
    return cuts


def reviewed_drafts(selection, dialogue, options, duration_us, versions):
    """Rebuild unranked drafts only from cuts that passed both transcript checks."""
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


def _resolve(selection, dialogue, options, duration_us, versions):
    cuts = _reviewed_cuts(selection, dialogue, options, duration_us, versions)
    report = selection["style_review"]
    reviews = report["reviews"]

    # A group ranking can supply the result when it is the only group with a
    # survivor. Otherwise the final comparison determines the published order.
    comparisons = [entry for entry in report["batches"] if entry["status"] == "completed"
                   and entry["kind"] in {"rank", "rank_group"}]
    final = next((entry for entry in comparisons if entry["kind"] == "rank"), None)
    if final is None:
        final, = [entry for entry in comparisons if any(not item["needs_media"] for item in entry["choices"])]
    choices = [item for item in final["choices"] if not item["needs_media"]]
    ranked = [{"rank": rank, **{key: value for key, value in choice.items() if key != "needs_media"}}
              for rank, choice in enumerate(choices, 1)]
    if not ranked or ranked != report["ranked"] or any(item["cut_id"] not in final["cut_ids"] for item in ranked):
        raise ValueError("The saved order does not match the ranking decision.")

    entries = [{**cuts[item["cut_id"]], "source_us": [cuts[item["cut_id"]]["start_us"], cuts[item["cut_id"]]["end_us"]]}
               for item in choices]
    validate_ranking(wire(choices), entries, options.max_choices)
    candidates = []
    for choice, cut in zip(ranked, entries, strict=True):
        cut_id, rank = choice["cut_id"], choice["rank"]
        record = reviews[cut_id]
        if record["outcome"] != "faithful" or cut_id not in report["verified_cut_ids"] or cut_id in report["needs_media"]:
            raise ValueError("The ranked cut lacks completed transcript review.")
        viewer, decision = check_review(dialogue, cut, record, "faithful")
        decision = {key: value for key, value in decision.items() if key != "needs_media"}
        review = {"cut_id": cut_id, "outcome": "faithful", "media": MEDIA,
                  "viewer": {"account": viewer}, "fidelity": {"decision": decision}}
        item = recommendation_item({"title": " ".join(choice["evidence_quote"].split()[:12]),
                                    "why_viral": choice["reason"], "selection_method": "reviewed"},
                                   {**cuts[cut_id], "review": review}, dialogue.units, rank)
        item["recommendation"] = {**choice, **selection["ranking_settings"],
            "source": {"start_us": cut["start_us"], "end_us": cut["end_us"]},
            "opening": {key: item["units"][0][key] for key in ("text", "source", "occurrence_ids")},
            "uncertainty": viewer["guesses"], "review_media": MEDIA}
        candidates.append(item)
    return candidates
