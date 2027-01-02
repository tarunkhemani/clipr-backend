"""Find source-timed style proposals and run their captured review strategy."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import asdict, replace
from functools import partial
import threading

from app.domain.clip_evidence import SUPPLIED_EVIDENCE_VERSION
from app.domain.clip_scan import ClipScanLimits, pack_clip_scan
from app.domain.dialogue_discovery import MAX_OUTPUT_TOKENS, MAX_SCAN_PROPOSALS, build_style_cuts
from app.domain.hashing import digest
from app.domain.records import ErrorDetail
from app.domain.style_budget import REQUEST_ENVELOPE_TOKENS, StyleBudget, StyleTokenProfile, StyleTokens, token_envelope
from app.media.errors import JobCancelled, MediaError
from app.media.language_retry import UNSURE
from app.providers.model_output import MAX_RESPONSE_BYTES
from app.providers.retry import ProviderError
from app.providers.text_generation import TextResponse, generate_text
from app.providers.usage import selection_response_scope
from app.storage.repository import StoreError
from app.storage.resource_service import current_execution
from app.worker.clip_evidence import (
    LOOK_KEY, MAX_NEIGHBORHOODS, SNAPSHOT_KEY, captured_adapters, collect_evidence, evidence_selection_hash,
    find_neighborhoods, load_observations, look_proposals,
)
from app.worker.clip_prompts import StylePrompts, style_proposals
from app.worker.contracts import StageOutput
from app.worker.dialogue_selection import request_part, selection_request_key
from app.worker.moment_look import look_at_moments
from app.worker.moment_ranking import review_compared
from app.worker.queue import LeaseLost, OWNER_PAUSES, USAGE_LIMIT
from app.worker.style_review import MANIFEST_KEY as REVIEW_MANIFEST_KEY, fits, review_style, select_finalists
from app.worker.versions import planned_selection, style_discovery_versions
from app.worker.web_notes import pause
from app.worker.whole_transcript import spread


MANIFEST_KEY = "style-scan-v1:manifest"
PASSAGE_INPUTS_KEY = "style-scan-v1:passages"
REQUEST_PREFIX = "style-scan-v1:validated:"
REPLY_PREFIX = "style-scan-v1:reply:"
REPAIR_PREFIX = "style-scan-v1:repair:"
REVIEW_PREFIX = "style-review-v1:"
REVIEW_PLAN_PREFIX = REVIEW_PREFIX + "plan:"
MAX_PLANNED_REQUESTS = 12
MAX_ACTUAL_ATTEMPTS = 16
BATCH_FAILURES = {"invalid_model_output", "model_response_too_large", "style_scan_request_too_large", "style_token_budget"}
EVIDENCE_REQUEST_SECONDS = 8
BUSY_SECONDS, BUSY_SECONDS_MOST = 5, 30  # Before a busy ChatGPT is asked once more.
LOOK_SECONDS = 180
RANK_SECONDS = 180  # Keep time to rank after the optional look.
SHEET_TOKENS = 2200  # A sheet of nine stills, rounded up. Earlier jobs send six.
MIN_REVIEW_REQUESTS = 3  # viewer, source and final ranking
REVIEW_REQUEST_RESERVE = 5  # viewer, source and ranking, plus one viewer/source revision round
# When every cut is compared, the plan grows with the recording. Reading it takes one request for each part. Comparing,
# looking, ranking and checking take five to seven, and the rest is room for doing one of them again.
COMPARED_REVIEW_REQUESTS = 12
SPARE_ATTEMPTS = 4
MOST_PARTS = 24
# What each kind of request has to leave for those that must still follow it.
COMPARED_RESERVE = {"shortlist": 4, "look": 3, "rank_group": 3, "rank": 2, "viewer": 1}


def saved_part(parts, key):
    if key not in parts:
        return None
    entry = parts[key]
    if not isinstance(entry, dict) or "data" not in entry or entry.get("hash") != digest({"input": key, "data": entry["data"]}):
        raise StoreError("checkpoint_mismatch", "A saved style selection checkpoint has changed.", 409)
    return entry["data"]


def request_limits(plan, parts):
    """The planned requests and the attempts of a job that reads its transcript in `parts` parts."""
    if not planned_selection(plan)["compare_all"]:
        return MAX_PLANNED_REQUESTS, MAX_ACTUAL_ATTEMPTS
    planned = max(MAX_PLANNED_REQUESTS, min(parts, MOST_PARTS) + COMPARED_REVIEW_REQUESTS)
    return planned, planned + SPARE_ATTEMPTS


def scan_manifest(scan, data, plan, batches, planned, *, scan_hash):
    planned_requests, attempts = request_limits(plan, len(batches))
    return {
        "scan_version": scan.version,
        "selection": scan_hash,
        "source": data["selection_source"],
        "ranking_settings": data["ranking_settings"],
        "dialogue_options": data["dialogue_options"],
        "versions": style_discovery_versions(plan.versions),
        "provider": plan.parameters["text_provider"],
        "model": plan.parameters["text_model"],
        "output_version": plan.parameters["model_output_version"],
        "limits": {**asdict(scan.limits), "output_tokens": MAX_OUTPUT_TOKENS,
                   "provider_context_tokens": plan.parameters["clip_scan_context_tokens"],
                   "request_envelope_tokens": REQUEST_ENVELOPE_TOKENS,
                   "planned_requests": planned_requests, "actual_attempts": attempts},
        "context_us": scan.context_us,
        "minimum_discovery_requests": len(batches),
        "planned_batch_keys": [batches[index]["key"] for index in planned],
        "rows": [{"row": row.number, "section": row.section, **row.unit.model_dump(mode="json")} for row in scan.rows],
        "eligible": list(scan.eligible),
        "excluded_timing": list(scan.excluded_timing),
        "omitted": [asdict(item) for item in scan.omitted],
        "batches": batches,
    }


def reply_key(batch_key, contents, *, prefix=REPLY_PREFIX):
    return prefix + digest({"batch": batch_key, "contents": contents})


def checkpoint_reply(key, response, request_bytes):
    raw = getattr(response, "text", None)
    status = "received"
    if raw is not None:
        try:
            if not isinstance(raw, str) or len(raw) > MAX_RESPONSE_BYTES or len(raw.encode("utf-8")) > MAX_RESPONSE_BYTES:
                status = "too_large"
        except UnicodeError:
            status = "invalid_unicode"
    return key, {"status": status, "text": raw if status == "received" else None, "request_bytes": request_bytes}


def selection_calls(context):
    # A request refused for a used-up limit did no work, so it takes nothing from the job's own budgets.
    return [call for call in context.queue.usage(context.claim.job.id).calls
            if call.stage == "selection" and call.error_code != USAGE_LIMIT]


def attempts_remaining(context, calls=None):
    calls = selection_calls(context) if calls is None else calls
    return min(getattr(context, "selection_attempts", MAX_ACTUAL_ATTEMPTS) - len(calls),
               context.queue.resources.remaining_provider_requests(context.claim.job.id))


def charged_tokens(calls):
    charged = StyleTokens()
    for call in calls:
        # Use the requested length only when the provider did not report output usage.
        estimate = StyleTokens(call.requested_input_units, MAX_OUTPUT_TOKENS)
        usage = call.usage
        charged += (estimate.reconcile(usage.input_units, usage.output_units)
                    if usage is not None and usage.unit == "tokens" else estimate)
    return charged


def rendering_reserve(plan, execution):
    options = plan.parameters["dialogue_options"]
    seconds = options["max_choices"] * options["max_duration_us"] / 1_000_000
    # Rounded-up render rates from the five frozen controls. Bound the
    # reservation so a high clip limit still leaves time to find any cuts.
    rate = 11 if plan.parameters.get("arcade_loop") else 4
    return min(execution.record.timeout_seconds / 2, 20 + rate * seconds)


def style_request_timeout(plan, execution, policy):
    if execution is None or "clip_style_review" not in plan.versions:
        return None
    available = execution.remaining() - rendering_reserve(plan, execution)
    if available <= 0:
        raise MediaError("style_selection_time_limit",
            "Style selection reached the time reserved for rendering. Some dialogue or cuts remain unreviewed.",
            stage="selection")
    return min(available, policy.synchronous_timeout_us / 1_000_000)


def generate_style_text(context, *args, **options):
    """Send one style request, and send it once more after a short fault.

    The stage retries only when nothing was ranked, so without this a dropped connection leaves
    its lines unread or its cuts unreviewed whenever the other cuts are good enough to deliver.
    """
    try:
        return send_style_text(context, *args, **options)
    except MediaError as failure:
        if failure.code in OWNER_PAUSES and context.queue.settings.text_provider == "codex":
            context.chatgpt_stopped = failure  # Every further request would be refused as well.
        busy = failure.code in {"provider_unavailable", "provider_rate_limited"} and context.queue.settings.text_provider == "codex"
        if failure.code != "provider_connection" and not busy:
            raise
        if busy:
            pause(context, min(BUSY_SECONDS_MOST, max(BUSY_SECONDS, (getattr(failure, "retry_after_us", None) or 0) / 1_000_000)))
    return send_style_text(context, *args, **options)


def send_style_text(context, batch_key, contents, limits, *, max_tokens, review_send=None, timeout_cap=None,
                        budget=None, reserve_attempts=0, final_ranking=False, images=()):
    context.check()
    request_bytes = len(contents.encode("utf-8"))
    if request_bytes > limits.request_bytes:
        if review_send is not None:
            raise MediaError("style_review_request_too_large", "A complete style review request exceeds the byte limit.",
                             stage="selection")
        raise MediaError("style_scan_request_too_large",
            "A style discovery request exceeded the byte limit. Some dialogue remains unexamined.", stage="selection")
    prefix = REVIEW_PREFIX + "reply:" if review_send is not None else REPLY_PREFIX
    key = reply_key(batch_key, contents, prefix=prefix)
    parts = context.queue.selection_parts(context.claim)
    if key in parts:
        prior = saved_part(parts, key)
        if not isinstance(prior, dict) or prior.get("request_bytes") != request_bytes or "text" not in prior:
            raise StoreError("checkpoint_mismatch", "A saved style reply does not match its request.", 409)
        status = prior.get("status")
        if status == "received" and (prior["text"] is None or isinstance(prior["text"], str)):
            return TextResponse(prior["text"])
        if status == "too_large":
            raise MediaError("model_response_too_large", "The model response exceeds the local byte limit.", stage="selection")
        if status == "invalid_unicode":
            raise MediaError("invalid_model_output", "The model returned text with invalid Unicode encoding.", stage="selection")
        raise StoreError("checkpoint_mismatch", "A saved style reply has an invalid status.", 409)
    if stopped := getattr(context, "chatgpt_stopped", None):
        raise ProviderError(stopped.code, str(stopped), stage="model", retryable=stopped.retryable,
                            retry_after_us=getattr(stopped, "retry_after_us", None))
    calls = selection_calls(context)
    if attempts_remaining(context, calls) <= reserve_attempts:
        raise MediaError("provider_request_budget", "Style selection reached its provider-request limit.", stage="selection")
    estimated_input_tokens = None
    if budget is not None:
        estimate = budget.estimate(request_bytes + SHEET_TOKENS * len(images), max_tokens)
        keep_ranking = not final_ranking and "clip_style_review" in context.claim.plan.versions
        budget.admit(charged_tokens(calls), estimate, keep_ranking=keep_ranking)
        estimated_input_tokens = estimate.input_tokens
    timeout = style_request_timeout(context.claim.plan, current_execution(), context.claim.job.retry_policy)
    if timeout_cap is not None:
        timeout = timeout_cap if timeout is None else min(timeout, timeout_cap)
    if review_send is not None:
        review_send(parts, contents)
    with selection_response_scope(lambda response: checkpoint_reply(key, response, request_bytes),
                                  estimated_input_tokens=estimated_input_tokens):
        return generate_text(contents, temperature=.15, max_tokens=max_tokens, json_output=True, settings=context.queue.settings,
                             timeout_seconds=timeout, **({"images": images, "effort": "low"} if images else {}))


def scan_batch(context, parts, scan_hash, scan, batch, prompt, entry, *, budget=None, reserve_attempts=0):
    key = entry["key"]
    lines, focus = scan.prompt_rows(batch), batch.focus_bounds
    rejected = []

    def validate(raw):
        rejected.clear()  # Describe the accepted reply, never an earlier one that needed repair.
        return style_proposals(raw, lines, focus, focus_rows=batch.focus, rejected=rejected)

    _, choices, reused = request_part(context, parts, scan_hash, "discovery", prompt, validate, prefix=REQUEST_PREFIX,
        generate_request=partial(generate_style_text, context, key, limits=scan.limits,
                                 budget=budget, reserve_attempts=reserve_attempts),
        reserve_repair=lambda number: context.queue.reserve_model_repair(context.claim,
            selection_key=REPAIR_PREFIX + digest({"batch": key, "number": number})))
    entry.update(status="completed", proposal_count=len(choices), saturated=len(choices) == MAX_SCAN_PROPOSALS, reused=reused)
    if rejected:
        entry["rejected_proposals"] = rejected
    return source_proposals(scan, key, choices)


def source_proposals(scan, key, choices):
    return [{**choice, "section": scan.rows[choice["anchor"] - 1].section, "batch_key": key,
             "occurrences": {role: scan.rows[choice[role] - 1].unit.occurrence_ids for role in ("setup", "anchor", "payoff")}}
            for choice in choices]


def request_style_review(context, selection_hash, limits, planned_discovery, kind, prompt, validate, *, budget=None, images=(),
                         most_planned=None, compared=False):
    prefix = REVIEW_PREFIX + "validated:"
    key = selection_request_key(selection_hash, kind, prompt, prefix=prefix)
    plan_key = REVIEW_PLAN_PREFIX + key.removeprefix(prefix)
    plan_entry = {"kind": kind, "request": key}
    # Keep space for at least one source check and one ranking after a fresh viewer batch.
    reserve = (COMPARED_RESERVE if compared else {"viewer": 2, "fidelity": 1, "rank_group": 1, "look": 3}).get(kind, 0)
    most_planned = MAX_PLANNED_REQUESTS if most_planned is None else most_planned

    def before_send(parts, contents):
        if attempts_remaining(context) <= reserve:
            raise MediaError("provider_request_budget", "Style review reached its provider-request limit.", stage="selection")
        if plan_key in parts:
            if saved_part(parts, plan_key) != plan_entry:
                raise StoreError("checkpoint_mismatch", "The saved style review request has changed.", 409)
        elif contents == prompt:
            planned = planned_discovery + sum(part.startswith(REVIEW_PLAN_PREFIX) for part in parts)
            if planned + reserve >= most_planned:
                raise MediaError("provider_request_budget", "Style review reached its planned request limit.", stage="selection")
            context.queue.save_selection_part(context.claim, plan_key, plan_entry)
        else:
            raise StoreError("checkpoint_mismatch", "The saved style review request plan is missing.", 409)

    parts = context.queue.selection_parts(context.claim)
    has_result = key in parts or reply_key(key, prompt, prefix=REVIEW_PREFIX + "reply:") in parts
    if kind == "look" and not has_result:
        execution = current_execution()
        if style_request_timeout(context.claim.plan, execution, context.claim.job.retry_policy) is not None:
            left = execution.remaining() - rendering_reserve(context.claim.plan, execution)
            if left < LOOK_SECONDS + RANK_SECONDS * (2 if compared else 1):  # The winners are checked after the ranking.
                raise MediaError("style_selection_time_limit", "Too little time is left to look at the moments.", stage="selection")
    if (has_result or plan_key in parts) and saved_part(parts, plan_key) != plan_entry:
        raise StoreError("checkpoint_mismatch", "The saved style review request plan is missing or changed.", 409)
    return request_part(context, parts, selection_hash, kind, prompt, validate, prefix=prefix,
        generate_request=partial(generate_style_text, context, key, limits=limits, review_send=before_send,
                                 budget=budget, final_ranking=kind == "rank" or compared,
                                 **({"images": images, "timeout_cap": LOOK_SECONDS} if images else {})),
        reserve_repair=lambda number: context.queue.reserve_model_repair(context.claim,
            selection_key=REVIEW_PREFIX + "repair:" + digest({"request": key, "number": number}),
            spare=int(compared and kind in {"rank", "viewer"})))


def review_candidates(plan, construction, proposals):
    """The cuts that will be looked at: all of them, or the 12 that the earlier review takes."""
    cuts = construction["cuts"] if planned_selection(plan)["compare_all"] else select_finalists(construction, proposals)
    return {cut["cut_id"] for cut in cuts}


def keeps_cuts(plan, combined, construction):
    """Whether a lead only adds a cut. The cuts are in source order, so the earlier review took none but the last."""
    if not planned_selection(plan)["compare_all"]:
        return combined["cuts"][:len(construction["cuts"])] == construction["cuts"]
    found = {cut["cut_id"]: cut for cut in combined["cuts"]}
    return all(found.get(cut["cut_id"]) == cut for cut in construction["cuts"])


def try_evidence_look(context, source, dialogue, data, prompts, scan, planned_count, construction, *, budget=None,
                      most_planned=None):
    """Give a few timed leads one request without displacing the original cuts."""
    plan = context.claim.plan
    adapters = captured_adapters(plan.versions)
    supplied = plan.versions["clip_evidence"] == SUPPLIED_EVIDENCE_VERSION
    parts = context.queue.selection_parts(context.claim)
    collection = saved_part(parts, SNAPSHOT_KEY)
    if collection is None:
        collection = collect_evidence(context, source, adapters, prefer_humor=prompts.style == "funny", supplied=supplied)
        context.queue.save_selection_part(context.claim, SNAPSHOT_KEY, collection)
    statuses, observations, snapshot_hash, counts = load_observations(collection, source, adapters, supplied=supplied)
    report = data["clip_evidence"] = {"adapters": statuses, "snapshot_hash": snapshot_hash, "neighborhoods": [],
                                      "status": "no_neighborhoods", "applied": False}
    if supplied:
        report.update(observation_counts={adapter: counts.get(adapter, 0) for adapter in adapters},
                      reviewed_neighborhoods=0, accepted_cut_ids=[])
    groups = []
    for window in find_neighborhoods(scan, dialogue.coverage, observations):
        context.check()
        lines = window.lines(scan)
        if not fits(prompts.evidence_discovery([*groups, lines]), scan.limits):
            continue
        groups.append(lines)
        report["neighborhoods"].append({"line_ids": [line[0] for line in lines], "kinds": sorted(window.kinds)})
        if len(groups) == MAX_NEIGHBORHOODS:
            break
    if not groups:
        return construction, 0

    prompt = prompts.evidence_discovery(groups)
    policy_hash = digest({"selection": data["selection_input_hash"], "policy": plan.versions["clip_evidence"],
                          "snapshot": snapshot_hash})
    key = selection_request_key(policy_hash, "evidence_discovery", prompt, prefix=REQUEST_PREFIX)
    planned = saved_part(parts, LOOK_KEY)
    if planned is None:
        if (REVIEW_MANIFEST_KEY in parts or planned_count + REVIEW_REQUEST_RESERVE >= (most_planned or MAX_PLANNED_REQUESTS)
                or attempts_remaining(context) <= REVIEW_REQUEST_RESERVE):
            report["status"] = "request_budget"
            return construction, 0
        try:
            timeout = style_request_timeout(plan, current_execution(), context.claim.job.retry_policy)
        except MediaError as error:
            if error.code != "style_selection_time_limit":
                raise
            timeout = 0
        if timeout is not None and timeout < 2 * EVIDENCE_REQUEST_SECONDS:
            report["status"] = "time_budget"
            return construction, 0
        if budget is not None:
            try:
                budget.admit(charged_tokens(selection_calls(context)), budget.estimate(len(prompt.encode("utf-8")), MAX_OUTPUT_TOKENS),
                             keep_ranking=True)
            except MediaError as error:
                report.update(status="token_budget", error_code=error.code)
                return construction, 0
        context.queue.save_selection_part(context.claim, LOOK_KEY, key)
    elif planned != key:
        raise StoreError("checkpoint_mismatch", "The saved evidence request has changed.", 409)
    elif key not in parts and reply_key(key, prompt) not in parts:
        # This optional request may have reached the provider before a crash.
        report["status"] = "interrupted"
        return construction, 1

    try:
        _, choices, _ = request_part(context, parts, policy_hash, "evidence_discovery", prompt,
            lambda raw: look_proposals(raw, groups), prefix=REQUEST_PREFIX,
            generate_request=partial(generate_style_text, context, key, limits=scan.limits,
                                     timeout_cap=EVIDENCE_REQUEST_SECONDS, budget=budget), reserve_repair=lambda _: False)
    except (JobCancelled, LeaseLost, StoreError):
        raise
    except MediaError as error:
        context.check()
        if error.code == "process_cancelled":
            raise
        report.update(status="request_failed", error_code=error.code)
        return construction, 1

    proposals = data["discovery"]["proposals"]
    original_finalists = review_candidates(plan, construction, proposals)
    report.update(status="no_additional_cut", returned_proposals=len(choices), accepted_proposals=0)
    if supplied:
        report["reviewed_neighborhoods"] = len(groups)
    for proposal in source_proposals(scan, key, choices):
        combined = build_style_cuts(dialogue, prompts.options, source.metadata.duration_us,
                                     data["selection_source"]["input_hash"], [*proposals, proposal], version=plan.versions["clip_cuts"])
        if len(combined["cuts"]) <= len(construction["cuts"]) or not keeps_cuts(plan, combined, construction):
            continue
        finalists = review_candidates(plan, combined, [*proposals, proposal])
        if original_finalists < finalists:
            proposals.append(proposal)
            construction = combined
            if supplied:
                report["accepted_cut_ids"].extend(sorted(finalists - original_finalists))
            original_finalists = finalists
            report["accepted_proposals"] += 1
    if report["accepted_proposals"]:
        report.update(status="applied", applied=True)
        data["selection_input_hash"] = evidence_selection_hash(data["selection_input_hash"], plan.versions, report)
    return construction, 1


def examine_parts(indexes, examine, entries, at_once):
    """Read the given parts, up to `at_once` together. Return the last failure of a part, or None.

    After a failure that would stop every other request too, the parts that have not begun are left out.
    """
    stop, failures = threading.Event(), {}

    def work(index):
        if stop.is_set():
            return
        try:
            examine(index)
        except (JobCancelled, LeaseLost, StoreError):
            stop.set()
            raise
        except MediaError as failure:
            entries[index].update(status="failed", error=failure.public())
            failures[index] = failure
            if failure.code not in BATCH_FAILURES:
                stop.set()
        except BaseException:
            stop.set()
            raise

    if at_once < 2 or len(indexes) < 2:
        for index in indexes:
            work(index)
    else:
        with ThreadPoolExecutor(at_once, thread_name_prefix="clipr-selection") as pool:
            futures = [pool.submit(copy_context().run, work, index) for index in indexes]
        for future in futures:
            future.result()
    lasting = [failure for failure in failures.values() if failure.code not in BATCH_FAILURES]
    return (lasting or list(failures.values()) or [None])[-1]


def discover_style(context, dialogue, duration_us, data, *, scan_hash, source, passages=None, language=None):
    context.check()
    plan = context.claim.plan
    prompts = replace(StylePrompts.from_plan(plan, data.get("background")), language=language)
    if "clip_doubtful" in plan.versions:
        prompts = replace(prompts, doubtful=tuple((row, unit.source.start_us, unit.source.end_us) for row, unit in enumerate(dialogue.units, 1)
                                                  if unit.min_confidence is not None and unit.min_confidence < UNSURE))
    limits = ClipScanLimits()
    profile = plan.parameters.get("clip_token_profile")
    provider = plan.parameters["text_provider"]
    transport = plan.parameters.get("agentrouter_transport", "chat")
    budget = StyleBudget(StyleTokenProfile(**profile).limits_for(duration_us), provider,
                         agentrouter_transport=transport) if profile else None
    reserve_review = (budget is not None or passages is not None) and "clip_style_review" in plan.versions
    compared = planned_selection(plan)["compare_all"]
    review_slots = MIN_REVIEW_REQUESTS + int(compared) if reserve_review else 0
    # Budget with UTF-8 bytes as a conservative estimate of input tokens.
    envelope = token_envelope(provider, transport) if budget or transport == "codex" else REQUEST_ENVELOPE_TOKENS
    input_room = plan.parameters["clip_scan_context_tokens"] - MAX_OUTPUT_TOKENS - envelope
    limits = replace(limits, request_bytes=min(limits.request_bytes, input_room))
    discovery_prompt = partial(prompts.discovery, passages=passages)
    scan = pack_clip_scan(dialogue, discovery_prompt, context_us=prompts.options.max_duration_us, limits=limits,
                          version=plan.versions["clip_scan"])
    requests = [discovery_prompt(lines=scan.prompt_rows(batch), focus=batch.focus_bounds) for batch in scan.batches]
    entries = [{"key": selection_request_key(scan_hash, "discovery", prompt, prefix=REQUEST_PREFIX),
                "focus": list(batch.focus), "context_before": list(batch.context_before), "context_after": list(batch.context_after),
                "focus_bytes": batch.focus_bytes, "request_bytes": batch.request_bytes, "budgeted_bytes": batch.budgeted_bytes}
               for batch, prompt in zip(scan.batches, requests, strict=True)]
    most_planned, context.selection_attempts = request_limits(plan, len(entries))
    if budget is not None and most_planned > MAX_PLANNED_REQUESTS:
        # A longer recording may also use more tokens, in the same proportion.
        budget.limits = StyleTokens(*(value * most_planned // MAX_PLANNED_REQUESTS for value in asdict(budget.limits).values()))
    planned = spread(list(range(len(entries))), min(MOST_PARTS, most_planned - review_slots))
    manifest = scan_manifest(scan, data, plan, entries, planned, scan_hash=scan_hash)
    if passages is not None:
        manifest["passage_inputs_hash"] = data["passage_review"]["input_hash"]
    manifest["limits"]["request_envelope_tokens"] = envelope
    if budget is not None:
        manifest["token_profile"] = {"name": profile["name"], "version": profile["version"], "limits": asdict(budget.limits)}
    parts = context.queue.selection_parts(context.claim)
    if MANIFEST_KEY in parts:
        if saved_part(parts, MANIFEST_KEY) != manifest:
            raise StoreError("checkpoint_mismatch", "The saved style scan no longer matches its captured inputs.", 409)
    else:
        if any(key.startswith((REQUEST_PREFIX, REPLY_PREFIX, REPAIR_PREFIX, REVIEW_PREFIX)) for key in parts):
            raise StoreError("checkpoint_mismatch", "The saved style scan manifest is missing.", 409)
        context.queue.save_selection_part(context.claim, MANIFEST_KEY, manifest)
    entries = [{**entry, "status": "pending"} for entry in entries]
    by_batch, examined, counting = {}, set(), threading.Lock()

    def examine(index):
        batch, entry = scan.batches[index], entries[index]
        by_batch[index] = scan_batch(context, parts, scan_hash, scan, batch, requests[index], entry,
                                     budget=budget, reserve_attempts=review_slots)
        with counting:
            examined.update(batch.focus)
            progress = len(examined) / len(scan.eligible)
            context.report_progress(progress * .6 if "clip_style_review" in plan.versions else progress)

    pending, received = [], []
    for index, entry in enumerate(entries):
        key = entry["key"]
        if key in parts:
            examine(index)
        elif index not in planned:
            continue
        elif reply_key(key, requests[index]) in parts:
            received.append(index)
        else:
            pending.append(index)

    affordable = max(0, attempts_remaining(context) - review_slots)
    # The token allowance is counted before each request, so with one the parts are read in turn.
    at_once = min(context.queue.settings.selection_requests, context.queue.settings.provider_concurrency) if (
        compared and budget is None and current_execution() is not None) else 1
    error = examine_parts(received + spread(pending, affordable), examine, entries, at_once)
    missing = sorted(set(scan.eligible) - examined)
    proposals = [proposal for index in sorted(by_batch) for proposal in by_batch[index]]
    gaps = dialogue.coverage.gaps
    data["discovery"] = {
        "manifest_key": MANIFEST_KEY, "manifest_hash": digest(manifest), "batches": entries,
        "total_lines": len(scan.rows), "eligible_lines": len(scan.eligible),
        "examined_focus": sorted(examined), "missing_focus": missing, "excluded_timing": list(scan.excluded_timing),
        "excluded_timing_us": sum(gap.interval.end_us - gap.interval.start_us for gap in gaps),
        "omitted": manifest["omitted"], "complete": not missing,
        "coverage": len(examined) / len(scan.eligible) if scan.eligible else None,
        "proposals": proposals,
    }
    if missing and error is None:
        limit = any(entry["status"] == "pending" for entry in entries)
        error = MediaError("provider_request_budget" if limit else "style_scan_incomplete",
            "Style discovery did not examine every eligible dialogue line within its request limits.", stage="selection")
    needs_review = bool(proposals)
    reason = "no_eligible_interval" if not scan.eligible else "no_style_proposals"
    evidence_requests = 0
    if "clip_cuts" in plan.versions:
        context.check()
        construction = build_style_cuts(dialogue, prompts.options, duration_us, data["selection_source"]["input_hash"], proposals,
                                        version=plan.versions["clip_cuts"])
        if "clip_evidence" in plan.versions and not error and scan.eligible:
            construction, evidence_requests = try_evidence_look(context, source, dialogue, data, prompts, scan, len(planned), construction,
                                                                budget=budget, most_planned=most_planned)
        data["cut_construction"] = construction
        needs_review = bool(construction["cuts"])
        if proposals and not needs_review:
            reason = "no_feasible_style_cut"
    review_manifest = saved_part(parts, REVIEW_MANIFEST_KEY)
    discovery_call_ids = set(review_manifest["discovery_call_ids"]) if review_manifest else None
    discovery_calls = [call for call in selection_calls(context) if discovery_call_ids is None or call.id in discovery_call_ids]
    data["discovery"]["provider_calls"] = [call.model_dump(mode="json") for call in discovery_calls]
    stage = next(s for s in context.claim.job.stages if s.name == "selection")
    discovery_can_retry = error and context.queue.runs_again(context.claim.job, stage, error)
    if budget is not None:
        data["style_token_budget"] = {**manifest["token_profile"], "charged": asdict(charged_tokens(selection_calls(context))),
                                      "rank_reserve": asdict(budget.rank_reserve)}
    if needs_review and "clip_style_review" in plan.versions and not discovery_can_retry:
        request = partial(request_style_review, context, data["selection_input_hash"], limits, len(planned) + evidence_requests, budget=budget,
                          most_planned=most_planned, compared=compared)
        look = partial(look_at_moments, context, source, prompts) if "clip_look" in plan.versions else None
        if compared:
            result = review_compared(context, dialogue, duration_us, data, prompts, limits, request, scan_error=error, look=look)
        else:
            result = review_style(context, dialogue, duration_us, data, prompts, limits, request, scan_error=error,
                                  reserve_ranking=budget.reserve_ranking if budget is not None else None, look=look)
        discovery_call_ids = {call.id for call in discovery_calls}
        calls = selection_calls(context)
        result.data["style_review"]["provider_calls"] = [call.model_dump(mode="json") for call in calls if call.id not in discovery_call_ids]
        result.data["style_review"]["selection_attempt_count"] = len(calls)
        if budget is not None:
            data["style_token_budget"].update(charged=asdict(charged_tokens(calls)), rank_reserve=asdict(budget.rank_reserve))
        return result
    if not error and needs_review:
        message = ("Style discovery found complete cuts. Review is required before they can be exported."
                   if "clip_cuts" in plan.versions else
                   "Style discovery found proposals. Cut construction and review are required before they can be exported.")
        error = MediaError("clip_style_review_unavailable",
            message, stage="selection")
    if error:
        return StageOutput(data=data, errors=[ErrorDetail(**error.public())])
    data["no_candidates_reason"] = reason
    return StageOutput(data=data, no_candidates=True)
