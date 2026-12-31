"""Collect local observations and resolve neutral transcript neighborhoods."""
from dataclasses import dataclass
import sys

from app.core.settings import BACKEND_ROOT
from app.domain.clip_evidence import ADAPTER_VERSIONS, EvidenceFixture, EvidenceSource, MAX_FIXTURE_BYTES, YOUTUBE_REPLAY_SAMPLE_VERSION
from app.domain.hashing import digest
from app.domain.strict_json import strict_json
from app.domain.timeline import Interval
from app.domain.youtube import linked_part, youtube_video_id
from app.media.errors import JobCancelled, MediaError
from app.media.process import run_supervised
from app.providers.model_output import ModelOutputRuleError
from app.storage.repository import StoreError
from app.worker.clip_prompts import style_proposals
from app.worker.queue import LeaseLost


SNAPSHOT_KEY = "clip-evidence-v1:snapshot"
LOOK_KEY = "clip-evidence-v1:look"
MAX_NEIGHBORHOODS = 4
FIXTURE_TIMEOUT_SECONDS = 2
NEARBY_US = 2_000_000
CHAT_TRIGGER_LOOKBACK_US = 15_000_000


def captured_adapters(versions):
    return tuple(adapter for adapter in ADAPTER_VERSIONS if f"clip_evidence_{adapter}" in versions)


def source_binding(source, adapter):
    video_id = None
    if adapter in {"youtube_replay", "youtube_comments", "youtube_chat"}:
        provenance = source.provenance
        if provenance.origin != "provider" or provenance.provider != "youtube":
            return None
        try:
            video_id = youtube_video_id(provenance.source_identity)
        except (AttributeError, TypeError, ValueError):
            return None
    return EvidenceSource.for_asset(source, video_id=video_id)


def match_fixture(fixture, binding, adapter, *, supplied=False):
    versions = {ADAPTER_VERSIONS[adapter]}
    if supplied and adapter == "youtube_replay":
        versions.add(YOUTUBE_REPLAY_SAMPLE_VERSION)
    if fixture.adapter_version not in versions:
        return "unsupported_version"
    actual = fixture.source
    if (actual.source_asset_id, actual.source_sha256, actual.video_id) != (
            binding.source_asset_id, binding.source_sha256, binding.video_id):
        return "source_mismatch"
    if actual != binding:
        return "clock_mismatch"
    if fixture.availability != "available":
        return fixture.availability
    if fixture.observations:
        return "available"
    if supplied and adapter == "youtube_comments":
        return "no_usable_timestamp"
    if supplied and adapter == "youtube_replay":
        return "no_replay_peak"
    return "unavailable"


def collect_adapter(context, source, adapter, *, prefer_humor=False, supplied=False):
    context.check()
    binding = source_binding(source, adapter)
    if binding is None:
        return {"status": "unsupported_source"}
    part = None
    if adapter in {"youtube_comments", "youtube_replay"} and linked_part(source.provenance.source_identity):
        part = context.repository.source_part(source.id)
        if part is None:  # Its real start is not known, so times of the whole video cannot be placed.
            return {"status": "unavailable"}
    command = [sys.executable, "-B", "-m", "tools.read_clip_evidence",
               str(context.repository.store.root), adapter, source.id]
    mode = "funny" if adapter == "youtube_comments" and prefer_humor else "supplied" if adapter == "youtube_replay" and supplied else ""
    if mode or part:
        command.append(mode)
    if part:
        command.extend((str(part["start_us"]), str(part["video_duration_us"])))
    try:
        result = run_supervised(command, cwd=BACKEND_ROOT,
            timeout=FIXTURE_TIMEOUT_SECONDS, capture_limit=MAX_FIXTURE_BYTES + 1, monitor=context.check, check=False)
    except (JobCancelled, LeaseLost, StoreError):
        raise
    except MediaError as error:
        context.check()
        if error.code == "process_cancelled":
            raise
        return {"status": "timeout" if error.code == "process_timeout" else "unavailable"}
    context.check()
    if result.returncode == 2 and adapter == "youtube_replay" and supplied:
        return {"status": "no_graph"}
    if result.returncode:
        return {"status": "invalid_fixture" if result.returncode == 3 else "unavailable"}
    try:
        fixture = EvidenceFixture.model_validate(strict_json(result.stdout))
    except (ValueError, TypeError, RecursionError, OverflowError):
        return {"status": "invalid_fixture"}
    status = match_fixture(fixture, binding, adapter, supplied=supplied)
    return {"status": status, **({"fixture": fixture.model_dump(mode="json")} if status == "available" else {})}


def collect_evidence(context, source, adapters, *, prefer_humor=False, supplied=False):
    return {adapter: collect_adapter(context, source, adapter, prefer_humor=prefer_humor, supplied=supplied) for adapter in adapters}


def load_observations(collection, source, adapters, *, supplied=False):
    # Read only normalized, job-retainable observations. Check their source and
    # adapter again before deriving a request from a reopened checkpoint.
    statuses, observations, hashes, counts = {}, [], {}, {}
    for adapter in adapters:
        saved = collection[adapter]
        status = saved["status"]
        if status == "available":
            fixture = EvidenceFixture.model_validate(saved["fixture"])
            binding = source_binding(source, adapter)
            status = match_fixture(fixture, binding, adapter, supplied=supplied) if binding else "unsupported_source"
            if status == "available":
                observations.extend(fixture.observations)
                hashes[adapter] = digest(fixture)
                counts[adapter] = len(fixture.observations)
        statuses[adapter] = status
    return statuses, observations, digest(hashes) if hashes else None, counts


@dataclass(frozen=True)
class Neighborhood:
    first: int
    last: int
    kinds: frozenset[str]

    def lines(self, scan):
        return [scan.rows[index - 1].prompt_row() for index in range(self.first, self.last + 1)]


def find_neighborhoods(scan, coverage, observations):
    if not observations:
        return []
    eligible = set(scan.eligible) - {omission.row for omission in scan.omitted}
    rows = [scan.rows[number - 1] for number in sorted(eligible)]
    windows = []
    for signal in observations:
        span = signal.interval
        if signal.kind == "chat_reaction":
            span = Interval(start_us=max(0, span.start_us - CHAT_TRIGGER_LOOKBACK_US), end_us=span.end_us)
        covered = [interval for interval in coverage.covered_intervals
                   if interval.start_us <= span.start_us < span.end_us <= interval.end_us]
        if not covered or any(gap.interval.start_us < span.end_us and span.start_us < gap.interval.end_us
                              for gap in coverage.gaps):
            continue

        def distance(row):
            # Negative values favor the largest intersection. A nearby line is
            # usable only when the path between it and the observation is timed.
            line = row.unit.source
            return max(span.start_us, line.start_us) - min(span.end_us, line.end_us)

        candidates = (row for row in rows if distance(row) <= NEARBY_US
                      and any(interval.start_us <= row.unit.source.start_us
                              and row.unit.source.end_us <= interval.end_us for interval in covered))
        anchor = min(candidates, key=distance, default=None)
        if anchor is None:
            continue

        def edge(step):
            index = anchor.number
            while index + step in eligible:
                row = scan.rows[index + step - 1]
                gap = distance(row)
                if row.section != anchor.section or gap > scan.context_us:
                    break
                index += step
                if signal.kind not in {"comment_cluster", "chat_reaction"} or gap >= 0:
                    break
            return index

        windows.append(Neighborhood(edge(-1), edge(1), frozenset({signal.kind})))

    grouped = []
    for window in sorted(windows, key=lambda item: (item.first, item.last)):
        if grouped and window.first <= grouped[-1].last:
            prior = grouped.pop()
            window = Neighborhood(prior.first, max(prior.last, window.last), prior.kinds | window.kinds)
        grouped.append(window)
    return grouped


def look_proposals(raw, groups):
    lines = [line for group in groups for line in group]
    owners = {line[0]: index for index, group in enumerate(groups) for line in group}
    choices = style_proposals(raw, lines, (lines[0][0], lines[-1][0]))
    reviewed = set()
    for choice in choices:
        group = owners[choice["anchor"]]
        if group in reviewed or any(owners[choice[role]] != group for role in ("setup", "payoff")):
            raise ModelOutputRuleError("Use at most one proposal per supplied neighborhood and keep its references together.")
        reviewed.add(group)
    return choices


def evidence_selection_hash(base_hash, versions, report):
    if "clip_evidence" not in versions or not report or not report.get("applied"):
        return base_hash
    policy = {key: value for key, value in versions.items() if key.startswith("clip_evidence")}
    return digest({"selection": base_hash, "evidence_policy": policy, "snapshot": report["snapshot_hash"]})
