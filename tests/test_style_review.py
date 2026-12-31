"""S07 exercises source checks, repair, ranking and recovery with scripted replies."""
from contextlib import closing

import pytest

from app.domain.clip_scan import ClipScanLimits
from app.domain.dialogue import DialogueOptions
from app.domain.dialogue_discovery import wire
from app.domain.hashing import digest
from app.providers.model_output import ModelOutputRuleError
from app.storage.database import Database
from app.storage.repository import Repository
from app.worker import style_selection
from app.worker.clip_prompts import STYLE_RULES_V1, STYLE_RULES_V2, StylePrompts
from app.worker.runtime import Worker
from app.worker.style_review import fits, prompt_batches, rank_survivors, revise_finalists, select_finalists, validate_ranking
from app.worker.versions import STYLE_REVIEW_VERSION
from test_dialogue_discovery import long_source, wired
from test_style_cuts import OPTIONS, construct, proposed, timed_dialogue
from test_style_selection import WorkerStopped, payload, scan_job, stored_parts
from test_worker import finish, repo


pytestmark = pytest.mark.usefixtures("earlier_selection")

FILLER = "Everybody cheer for the next number!"
BOAST = "I've never lost a debate."
REPLY = "Does the other person know?"
CLAIM = "Attendance doubled."
QUALIFICATION = "Only on Tuesdays when the bus ran."
UNCLEAR = "That was our most complicated project."
VISUAL = "You can tell from his face."
LATE_SETUP = "I taught the doorbell to recognize my voice."
LATE_PAYOFF = "Now it pretends nobody is home when I sing."
LINES = [(4, 7, FILLER), (20, 22, BOAST), (23, 25, REPLY), (30, 32, "Next slide."),
         (49, 52, "We asked whether everyone came back."), (54, 57, CLAIM), (58, 61, QUALIFICATION),
         (100, 104, "Did anyone measure the number of parts?"), (105, 108, UNCLEAR),
         (120, 122, VISUAL), (370, 373, LATE_SETUP), (374, 378, LATE_PAYOFF)]


def kind_of(request):
    if "original_request" in request:
        return "repair"
    if "lines" in request:
        return "discovery"
    if "max_choices" in request:
        return "rank"
    if any("picture" in cut for cut in request["cuts"]):
        return "look"
    return "viewer" if "audience" in request else "fidelity"


def scripted_reviews(contents, manifest, *, invalid_sibling=False, abstain=False, style="funny"):
    offered = payload(contents)
    kind = kind_of(offered)
    if kind == "repair":
        assert invalid_sibling and kind_of(payload(offered["original_request"])) == "fidelity"
        return "[]"  # the response repair still omits the invalid sibling
    if kind == "discovery":
        rows = {text: row for row, _, text in offered["lines"]}
        focus = set(next(batch["focus"] for batch in manifest["batches"] if batch["focus"][0] == offered["focus"][0]))
        return wire([{"setup": rows[setup], "anchor": rows[anchor], "payoff": rows[anchor],
                      "quote": anchor, "reason": "The private discovery pitch.", "needs_media": False}
                     for setup, anchor in [(FILLER, FILLER), (BOAST, REPLY), (REPLY, REPLY), (CLAIM, CLAIM),
                                           (UNCLEAR, UNCLEAR), (VISUAL, VISUAL), (LATE_SETUP, LATE_PAYOFF)]
                     if setup in rows and rows.get(anchor) in focus])
    if kind == "look":
        return wire([{"cut_id": cut["cut_id"], "seen": f"Picture {cut['picture']} shows an empty room."} for cut in offered["cuts"]])
    if kind == "viewer":
        assert set(offered) - {"background"} == {"audience", "cuts"}
        assert all(set(cut) == {"cut_id", "text"} for cut in offered["cuts"])
        assert all(rule not in contents.split("\n{")[0] for styles in (STYLE_RULES_V1, STYLE_RULES_V2)
                   for rules in styles.values() for rule in rules)
        assert "private discovery pitch" not in contents
        return wire([{"cut_id": cut["cut_id"], "takeaway": cut["text"], "opening_promise": None,
                      "payoff_quote": next(text for text in (REPLY, QUALIFICATION, CLAIM, LATE_PAYOFF, FILLER, UNCLEAR, VISUAL)
                                           if text in cut["text"]), "guesses": []}
                     for cut in offered["cuts"]])
    if kind == "fidelity":
        assert set(offered) - {"background"} == {"cuts"}
        assert "target of sarcasm" in contents and "later qualifications" in contents
        decisions = []
        for cut in offered["cuts"]:
            assert cut["viewer"]["takeaway"] == " ".join(line["text"] for line in cut["cut"])
            text = cut["viewer"]["takeaway"]
            decision = {"cut_id": cut["cut_id"], "verdict": "faithful", "reason": "The excerpt preserves the spoken meaning.",
                        "evidence_refs": [cut["cut"][-1]["ref"]]}
            if text in {REPLY, CLAIM}:
                side, needed = ("before", BOAST) if text == REPLY else ("after", QUALIFICATION)
                ref = next(line["ref"] for line in cut[side] if line["text"] == needed)
                decision.update(verdict="revise", evidence_refs=[ref], reason="The excerpt leaves out an essential line.")
                decision["extend_start_to" if side == "before" else "extend_end_to"] = ref
            if text == UNCLEAR:
                decision.update(verdict="drop", reason="The recording never identifies the project in context.")
                if invalid_sibling:
                    decision["evidence_refs"] = ["Z900"]
            if text == VISUAL and invalid_sibling:
                decision["needs_media"] = True
            decisions.append(decision)
        return wire(decisions)
    assert any(rules[style][1] in contents for rules in (STYLE_RULES_V1, STYLE_RULES_V2))
    by_text = {cut["text"]: cut for cut in offered["cuts"]}
    assert REPLY not in by_text and CLAIM not in by_text and UNCLEAR not in by_text
    ordered = [(f"{BOAST} {REPLY}", REPLY, "The reply punctures the boast by questioning who declared the win."),
               (f"{LATE_SETUP} {LATE_PAYOFF}", LATE_PAYOFF, "The doorbell supposedly learns the voice and then avoids it."),
               (f"{CLAIM} {QUALIFICATION}", QUALIFICATION, "The last line narrows the broad attendance claim to Tuesdays.")]
    if style == "motivational":
        ordered = ordered[-1:]
    return wire([{"cut_id": by_text[text]["cut_id"], "evidence_quote": quote, "reason": reason}
                 for text, quote, reason in ordered if text in by_text][:offered["max_choices"]] if not abstain else [])


def test_style_review_keeps_the_quiet_comeback_exact_qualification_and_late_payoff(scan_job):
    worker, job_id, calls = scan_job(scripted_reviews, max_clips=3, style_review=True, speech_lines=LINES)
    job = finish(worker, job_id)
    assert job.state == "completed", job.errors
    data = worker.queue.results(job_id)["selection"].data
    report = data["style_review"]
    manifest = stored_parts(worker, job_id)[style_selection.MANIFEST_KEY]["data"]
    cut_version = worker.queue.plan_for(job_id).versions["clip_cuts"]
    assert data["selection_input_hash"] == digest({"construction": digest({"discovery": manifest["selection"], "cuts": cut_version}),
                                                   "review": STYLE_REVIEW_VERSION})
    assert report["version"] == STYLE_REVIEW_VERSION and report["complete"] and data["discovery"]["complete"]
    revised, = report["revised_cuts"]
    cuts = {cut["cut_id"]: cut for cut in data["cut_construction"]["cuts"] + report["revised_cuts"]}
    ranking = report["ranked"]
    assert [cut["evidence_quote"] for cut in ranking] == [REPLY, LATE_PAYOFF, QUALIFICATION]
    assert [(cuts[item["cut_id"]]["start_us"], cuts[item["cut_id"]]["end_us"]) for item in ranking] == [
        (20_000_000, 25_000_000), (370_000_000, 378_000_000), (54_000_000, 61_000_000)]
    assert [item["rank"] for item in ranking] == [1, 2, 3] and all("viral_score" not in item for item in ranking)
    short = next(cut for cut in cuts.values() if cut["text"] == REPLY)
    claim = next(cut for cut in cuts.values() if cut["text"] == CLAIM)
    assert report["reviews"][short["cut_id"]]["repair_cut_id"] == ranking[0]["cut_id"]
    assert report["reviews"][claim["cut_id"]]["repair_cut_id"] == revised["cut_id"] != claim["cut_id"]
    assert revised["occurrence_ids"][:len(claim["occurrence_ids"])] == claim["occurrence_ids"]
    assert [len(entry["cut_ids"]) for entry in report["batches"] if entry["kind"] == "viewer"] == [7, 1]
    spoken_calls = [kind_of(payload(call)) for call in calls]
    assert spoken_calls == ["discovery"] * manifest["minimum_discovery_requests"] + ["viewer", "fidelity", "viewer", "fidelity", "rank"]
    assert len(calls) == report["selection_attempt_count"] <= manifest["limits"]["planned_requests"]
    assert len(report["provider_calls"]) == 5
    assert [cut["cut_id"] for cut in data["candidates"]] == [item["cut_id"] for item in ranking]
    assert len(job.artifact_ids) == 3


def test_invalid_sibling_failed_repair_and_worker_restart_keep_other_verified_cuts(scan_job, repo, monkeypatch):
    worker, job_id, calls = scan_job(lambda contents, manifest: scripted_reviews(contents, manifest, invalid_sibling=True),
                                   max_clips=3, style_review=True, speech_lines=LINES)
    generate = style_selection.generate_text

    def interrupt(*args, **kwargs):
        reply = generate(*args, **kwargs)
        if kind_of(payload(calls[-1])) == "fidelity" and len(payload(calls[-1])["cuts"]) > 1:
            raise WorkerStopped()
        return reply

    monkeypatch.setattr(style_selection, "generate_text", interrupt)
    with pytest.raises(WorkerStopped):
        worker.run_once()
    checked = calls.copy()
    worker.queue.clock.advance(worker.queue.settings.worker_lease_seconds + 1)
    with closing(Database(repo.store.root)) as database:
        restarted = Worker(Repository(database))
        restarted.queue.clock = worker.queue.clock
        finished = finish(restarted, job_id)
        data = restarted.queue.results(job_id)["selection"].data
    assert finished.state == "partial" and len(finished.artifact_ids) == 3
    assert [error.code for error in finished.errors] == ["style_review_incomplete"]
    assert [kind_of(payload(call)) for call in calls[len(checked):]] == ["repair", "viewer", "fidelity", "rank"]
    assert len(calls) == len(set(calls))
    report = data["style_review"]
    rejected = next(cut["cut_id"] for cut in data["cut_construction"]["cuts"] if cut["text"] == UNCLEAR)
    media = next(cut["cut_id"] for cut in data["cut_construction"]["cuts"] if cut["text"] == VISUAL)
    assert report["reviews"][rejected]["outcome"] == "source_unverified"
    assert report["needs_media"] == [media]
    assert report["batches"][0]["reused"]
    assert report["batches"][1]["unverified_cut_ids"] == [rejected]
    assert report["batches"][1]["error"]["code"] == "invalid_model_output"
    assert len(report["provider_calls"]) == 6
    assert set(report["discovery_call_ids"]).isdisjoint(call["id"] for call in report["provider_calls"])
    assert report["selection_attempt_count"] == len(calls)
    assert finished.stages[2].model_repair_count == 1
    assert not report["complete"] and [cut["evidence_quote"] for cut in report["ranked"]] == [REPLY, LATE_PAYOFF, QUALIFICATION]


@pytest.mark.parametrize("limited", [False, True], ids=["valid-abstention", "insufficient-budget"])
def test_only_a_complete_review_can_report_no_candidates(scan_job, wired, limited):
    settings = {"job_max_provider_calls": 4} if limited else {}
    worker, job_id, calls = scan_job(lambda contents, manifest: scripted_reviews(contents, manifest, abstain=True),
        focus_bytes=32 * 1024, style_review=True, speech_lines=LINES, **settings)
    job = finish(worker, job_id)
    selection = worker.queue.results(job_id)["selection"]
    report = selection.data["style_review"]
    client, _, _ = wired
    status = client.get(f"/status/{job_id}").json()
    assert not report["ranked"]
    if limited:
        assert not report["complete"] and not selection.no_candidates
        assert len(calls) == 1  # the remaining two requests cannot cover all three review passes
        assert job.errors[0].code == "provider_request_budget"
        # The moments it did find are delivered as unreviewed picks.
        assert {draft["draft_review"] for draft in selection.data["candidates"]} == {"unfinished"}
        assert status["status"] == "partial" and status["selection_summary"]["review_status"] == "incomplete"
    else:
        assert report["complete"] and selection.no_candidates and job.outcome == "no_candidates"
        assert selection.data["no_candidates_reason"] == "no_matching_style_cuts"
        assert status["selection_summary"]["review_status"] == "complete"
        assert "choose a manual interval" in status["message"]
        manual = client.get(f"/api/v1/jobs/{job_id}/clip-review", params={"revision": job.revision})
        assert manual.status_code == 200 and manual.json()["selection_method"] == "manual"


def test_finalist_budget_keeps_batch_leads_and_caps_alternate_openings():
    cuts, receipts, proposals = [], [], []
    for index in range(15):
        moment = f"moment-{index}"
        for variant in range(2):
            cut_id = f"cut-{index}-{variant}"
            cuts.append({"cut_id": cut_id, "moment_id": moment})
            receipts.append({"cut_id": cut_id})
            proposals.append({"batch_key": f"batch-{index // 3}"})
    finalists = select_finalists({"cuts": cuts, "proposals": receipts}, proposals)
    assert len(finalists) == 16 and len({cut["moment_id"] for cut in finalists}) == 12
    assert [cut["cut_id"] for cut in finalists[:5]] == [f"cut-{index}-0" for index in range(0, 15, 3)]


def test_large_review_only_splits_at_complete_items():
    contents = [{"cut_id": str(index), "text": "इतना पूरा वाक्य " * 10} for index in range(5)]
    limits = ClipScanLimits(focus_bytes=1, request_bytes=1400, repair_reserve_bytes=300)
    batches = list(prompt_batches(contents, wire, limits))
    assert 1 < len(batches) < len(contents)
    assert [item for batch, _ in batches for item in batch] == contents
    assert all(fits(prompt, limits) for _, prompt in batches)
    assert list(prompt_batches([{"text": "अ" * 500}], wire, limits))[0][1] is None


def test_split_comparison_carries_the_best_from_each_group_into_one_final_request():
    cuts = [{"cut_id": f"{index:032x}", "moment_id": f"{index:032x}", "text": f"Clip {index}. " + "Words. " * 100,
             "start_us": index, "end_us": index + 1} for index in range(6)]
    prompts = StylePrompts("funny", "A new viewer", DialogueOptions(max_choices=2))
    sample = [{"cut_id": cut["cut_id"], "moment_id": cut["moment_id"], "text": cut["text"],
               "source_us": [cut["start_us"], cut["end_us"]]} for cut in cuts[:3]]
    request_bytes = len(wire(prompts.reviewed_ranking(sample, 2)).encode("utf-8")) + 300
    limits = ClipScanLimits(request_bytes=request_bytes, repair_reserve_bytes=300)
    report, failures, compared = {"batches": [], "needs_media": [], "unreviewed": []}, [], []

    def request(kind, prompt, validate):
        items = payload(prompt)["cuts"]
        indexes = [int(item["cut_id"], 16) for item in items]
        compared.append((kind, indexes))
        indexes = (2, 1) if indexes == [0, 1, 2] else (5, 4) if indexes == [3, 4, 5] else (5, 2)
        raw = [{"cut_id": cuts[index]["cut_id"], "evidence_quote": f"Clip {index}.", "reason": "The textual payoff."}
               for index in indexes]
        return "fixture", validate(wire(raw)), False

    ranked = rank_survivors(cuts, prompts, limits, request, report, failures)
    assert compared == [("rank_group", [0, 1, 2]), ("rank_group", [3, 4, 5]), ("rank", [2, 5, 1])]
    assert [item["evidence_quote"] for item in ranked] == ["Clip 5.", "Clip 2."]
    assert report["unreviewed"] == [{"cut_id": cuts[4]["cut_id"], "reason": "final_comparison_limit"}]
    assert not failures


def test_two_variants_share_one_boundary_revision_allowance():
    dialogue, duration = timed_dialogue([(1_000_000, 2_000_000, "We ran a library trial."),
        (3_000_000, 4_000_000, "We checked attendance."), (5_000_000, 6_000_000, CLAIM), (7_000_000, 8_000_000, QUALIFICATION)])
    cuts = construct(dialogue, duration, [proposed(dialogue, 1, 3, 3), proposed(dialogue, 2, 3, 3)])["cuts"]
    extension = dialogue.units[-1].occurrence_ids[0]
    reviews = {cut["cut_id"]: {"outcome": "revise", "fidelity": {"extend_start_to": None, "extend_end_to": extension}}
               for cut in cuts}
    [revised] = revise_finalists(cuts, dialogue, OPTIONS, duration, reviews)
    assert revised["cut_id"] != cuts[0]["cut_id"] and revised["moment_id"] == cuts[0]["moment_id"]
    assert revised["end_us"] == 8_000_000 and revised["text"].endswith(QUALIFICATION)
    assert [reviews[cut["cut_id"]]["outcome"] for cut in cuts] == ["repair_requested", "repair_limit"]


def test_rank_quotes_distinct_moments_and_half_open_intervals():
    batch = [{"cut_id": f"{index:032x}", "text": f"Clip {index}", "moment_id": moment, "source_us": interval}
             for index, (moment, interval) in enumerate([("a", [1, 3]), ("a", [3, 5]), ("b", [2, 3]), ("c", [3, 7])])]
    ranked = [{"cut_id": cut["cut_id"], "evidence_quote": cut["text"], "reason": "A supported choice."} for cut in batch]
    assert [choice["cut_id"] for choice in validate_ranking(wire([ranked[3], ranked[0]]), batch, 2)] == [
        ranked[3]["cut_id"], ranked[0]["cut_id"]]
    for repeated in (ranked[0], ranked[1], ranked[2]):
        with pytest.raises(ModelOutputRuleError):
            validate_ranking(wire([ranked[0], repeated]), batch, 2)
    with pytest.raises(ModelOutputRuleError, match="exact in-cut quote"):
        validate_ranking(wire([{**ranked[0], "evidence_quote": "an invented laugh"}]), batch, 2)
    [flagged] = validate_ranking(wire([{**ranked[0], "needs_media": True}]), batch, 2)
    assert flagged["needs_media"] is True


@pytest.mark.parametrize("drops", [1, 2])
def test_dropped_connection_is_asked_again_before_its_cuts_go_unreviewed(scan_job, drops):
    dropped = []

    def respond(contents, manifest):
        if kind_of(payload(contents)) == "fidelity" and len(dropped) < drops:
            dropped.append(contents)
            raise ConnectionError("offline")
        return scripted_reviews(contents, manifest)

    worker, job_id, calls = scan_job(respond, focus_bytes=32 * 1024, max_clips=3, style_review=True, speech_lines=LINES)
    assert worker.run_once()
    stage = worker.queue.repository.get_job(job_id).stages[2]
    assert dropped == [dropped[0]] * drops and calls.count(dropped[0]) == (2 if drops == 1 else drops)
    if drops == 2:  # A second drop in a row waits for the scheduled stage retry, as before.
        assert stage.state == "waiting_retry" and stage.attempts[-1].error.code == "provider_connection"
        return
    data = worker.queue.results(job_id)["selection"].data
    assert stage.state == "completed" and data["style_review"]["ranked"]
    assert all(batch["status"] == "completed" for batch in data["style_review"]["batches"])


def test_invalid_extensions_give_specific_repair_then_render_drafts(scan_job):
    def respond(contents, manifest):
        request = payload(contents)
        kind = kind_of(request)
        if kind == "repair":
            assert "only a supplied A" in request["validation_issue"]
            request = payload(request["original_request"])
            return wire([{"cut_id": cut["cut_id"], "verdict": "revise", "reason": "Extend",
                          "extend_end_to": "A1", "evidence_refs": [f"C{i}" for i in range(1, 10)]}
                         for cut in request["cuts"]])
        if kind == "fidelity":
            return wire([{"cut_id": cut["cut_id"], "verdict": "revise", "reason": "Extend",
                          "extend_end_to": "C1", "evidence_refs": ["C1"]} for cut in request["cuts"]])
        return scripted_reviews(contents, manifest)

    worker, job_id, calls = scan_job(respond, style_review=True, speech_lines=LINES)
    job = finish(worker, job_id)
    assert job.state == "partial" and job.artifact_ids, job.errors
    results = worker.queue.results(job_id)
    data = results["selection"].data
    assert "at most eight" in data["style_review"]["batches"][-1]["error"]["message"]
    assert not data["style_review"]["ranked"]
    assert data["selection_warning"]["code"] == "invalid_model_output"
    assert all(clip["selection_method"] == "transcript_draft" for clip in results["render"].data["clips"])
