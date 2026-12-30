"""Archived chat supplies earlier transcript context on the bound original clock."""

from contextlib import closing
from io import BytesIO
import json
import sys
import time
from types import SimpleNamespace

import pytest

from app.core.settings import get_settings
from app.domain.clip_evidence import ADAPTER_VERSIONS, TimedObservation
from app.domain.clip_scan import pack_clip_scan
from app.domain.dialogue_discovery import wire
from app.media.chat_evidence import MAX_ARCHIVE_BYTES, read_chat_evidence, reaction_marks
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.repository import Repository
from app.worker import clip_evidence, style_selection
from app.worker.clip_prompts import StylePrompts
from app.worker.runtime import Worker
from test_clip_evidence import fixture_path, local_source, ranked_intervals
from test_comment_evidence import comment, fixture_data, source
from test_dialogue_discovery import URL, long_source, wired
from test_replay_metadata import frozen_youtube, heatmap, import_youtube
from test_style_cuts import OPTIONS, span, timed_dialogue
from test_style_delivery import compare_download, review_link
from test_style_review import LATE_PAYOFF, LATE_SETUP, LINES, scripted_reviews
from test_style_selection import WorkerStopped, payload, scan_job, stored_parts
from test_worker import finish, repo


pytestmark = pytest.mark.usefixtures("earlier_selection")


ADAPTER = "youtube_chat"
PRIVATE = "PRIVATE_CHAT_OVERRIDE"
US = 1_000_000


def event(seconds, participant, text="😂", *, kind="message", sender="participant"):
    return {"offset_us": round(seconds * US), "participant_key": participant, "text": text,
            "kind": kind, "sender": sender}


def header(source, **changes):
    binding = clip_evidence.source_binding(source, ADAPTER)
    return {"source": binding.model_dump(mode="json"), "adapter_version": ADAPTER_VERSIONS[ADAPTER],
            "recording": "completed", "access": "synthetic", "retention": "job", "availability": "available",
            "archive_span_us": {"start_us": 0, "end_us": binding.duration_us}, **changes}


def archive(first, events=()):
    return ("\n".join([wire(first), *(wire(row) for row in events)]) + "\n").encode("utf-8")


def chat_path(repo, source):
    return fixture_path(repo, source, ADAPTER).with_suffix(".jsonl")


def test_stream_excludes_repeats_bots_irrelevant_posts_and_raid_bins(source):
    rows = [event(6, "one")] * 10 + [event(7, "two"), event(7, "bot", sender="bot"),
                                    event(7, "new", kind="join"), event(7, "sub", kind="subscription")]
    rows += [event(350, f"viewer-{n}", "hello all") for n in range(9)]
    rows += [event(355, f"before-announcement-{n}") for n in range(3)]
    rows += [event(356, None, "raid", kind="raid", sender="system")]
    rows += [event(361, f"raider-{n}") for n in range(8)]
    rows += [event(371, "alpha-private", f"😂 {PRIVATE}"), event(372, "beta-private", "me dio risa"),
             event(374, "gamma-private", "笑死")]
    result = read_chat_evidence(BytesIO(archive(header(source), rows)))
    observation, = result.observations
    assert observation.interval == span(370 * US, 375 * US)
    assert observation.kind == "chat_reaction" and observation.precision_us == 5 * US
    assert all(text not in result.model_dump_json() for text in (PRIVATE, "-private", "me dio risa"))


def test_local_median_and_deviation_keep_low_volume_bursts_and_ignore_flat_activity():
    flat = {number: 3 for number in range(12)}
    assert span(60 * US, 65 * US) not in [r.interval for r in reaction_marks({**flat, 12: 3}, 100 * US)]
    assert span(60 * US, 65 * US) in [r.interval for r in reaction_marks({**flat, 12: 4}, 100 * US)]
    populated = {number: 2 if number % 2 else 4 for number in range(12)}
    assert span(60 * US, 65 * US) not in [r.interval for r in reaction_marks({**populated, 12: 6}, 100 * US)]
    assert span(60 * US, 65 * US) in [r.interval for r in reaction_marks({**populated, 12: 7}, 100 * US)]
    assert [r.interval for r in reaction_marks({3: 2, 20: 3}, 102 * US)] == [span(100 * US, 102 * US)]


@pytest.mark.parametrize("seconds", [-1, 4_000.25, 4_051])
def test_invalid_offsets_reject_the_archive(source, seconds):
    with pytest.raises(ValueError):
        read_chat_evidence(BytesIO(archive(header(source), [event(seconds, "user")])))


def test_invalid_clock_order_incomplete_recording_and_unknown_sender_are_rejected(source):
    valid = header(source)
    cases = [archive(valid, [event(5, "reader"), event(4, "reader")]),
             archive({**valid, "recording": "live"}),
             archive({**valid, "archive_span_us": {"start_us": 2, "end_us": source.metadata.duration_us}}),
             archive({**valid, "archive_span_us": {"start_us": 0, "end_us": source.metadata.duration_us - 2}}),
             archive(valid, [event(4, "unknown", sender="unknown")]),
             archive(valid) + b'{"offset_us":4000000,"offset_us":5000000}\n']
    for data in cases:
        with pytest.raises(ValueError):
            read_chat_evidence(BytesIO(data))


def test_record_size_and_growth_during_stream_are_bounded(source):
    first = archive(header(source))
    valid_row = (wire(event(5, "viewer")) + "\n").encode("utf-8")
    for contents in (first + b" " * 5_000, first + valid_row * (MAX_ARCHIVE_BYTES // len(valid_row) + 1)):
        with pytest.raises(ValueError, match="fixture limits"):
            read_chat_evidence(BytesIO(contents))


@pytest.mark.parametrize(("case", "expected"), [("missing", "unavailable"), ("unavailable", "unavailable"),
                                                  ("clock", "clock_mismatch"), ("source", "source_mismatch"),
                                                  ("huge", "invalid_fixture"), ("malformed", "invalid_fixture")])
def test_worker_rejects_unavailable_or_unbound_archive(repo, source, case, expected):
    path = chat_path(repo, source)
    first = header(source)
    rows = [event(371, "one"), event(372, "two"), event(374, "three")]
    if case == "unavailable":
        first["availability"] = "unavailable"
        rows = []
    if case == "clock":
        first["source"]["start_pts_us"] = -90_000
    if case == "source":
        first["source"]["video_id"] = "Different_1"
    if case != "missing":
        data = {"huge": b"x" * (MAX_ARCHIVE_BYTES + 1), "malformed": b"{" + PRIVATE.encode()}
        path.write_bytes(data.get(case, archive(first, rows)))
    context = SimpleNamespace(repository=repo, check=lambda: None)
    assert clip_evidence.collect_adapter(context, source, ADAPTER) == {"status": expected}


def test_chat_lookback_merges_with_comments_replay_and_adjacent_bins():
    def windows(dialogue, observations):
        scan = pack_clip_scan(dialogue, StylePrompts("funny", "", OPTIONS).discovery, context_us=10 * US)
        return clip_evidence.find_neighborhoods(scan, dialogue.coverage, observations)

    rows = [(98 * US, 100 * US, "The setup."), (102 * US, 104 * US, "The reply."),
            (109 * US, 111 * US, "The response."), (140 * US, 141 * US, "After the exchange.")]
    dialogue, _ = timed_dialogue(rows)
    chat_marks = [TimedObservation(interval=span(start * US, (start + 5) * US), kind="chat_reaction", unit="mark",
                                   value=1, precision_us=5 * US) for start in (110, 115)]
    comment_mark = TimedObservation(interval=span(102 * US, 106 * US), kind="comment_cluster", unit="mark",
                                    value=1, precision_us=US)
    replay_mark = TimedObservation(interval=span(103 * US, 105 * US), kind="replay_peak", unit="normalized_intensity",
                                   value=.8, precision_us=2 * US)
    assert windows(dialogue, [*chat_marks, comment_mark, replay_mark]) == [
        clip_evidence.Neighborhood(1, 3, frozenset({"chat_reaction", "comment_cluster", "replay_peak"}))]
    with_gap, _ = timed_dialogue(rows, gap=span(105 * US, 107 * US))
    assert windows(with_gap, chat_marks) == []


def test_chat_reader_is_cancelled_after_a_partial_read(repo, source, monkeypatch, tmp_path):
    path = chat_path(repo, source)
    path.write_bytes(archive(header(source), [event(3, "reader", PRIVATE)]))
    progress = tmp_path / "started"
    child = ('import pathlib, sys, time; '
             'p = pathlib.Path(sys.argv[1]).open("rb"); p.readline(); p.readline(); '
             'pathlib.Path(sys.argv[2]).touch(); time.sleep(30)')
    supervise = clip_evidence.run_supervised

    def checked(*args, **kwargs):
        return supervise([sys.executable, "-B", "-c", child, str(path), str(progress)], **kwargs)

    def stop():
        if progress.exists():
            raise clip_evidence.JobCancelled()

    monkeypatch.setattr(clip_evidence, "run_supervised", checked)
    with pytest.raises(clip_evidence.JobCancelled):
        clip_evidence.collect_adapter(SimpleNamespace(repository=repo, check=stop), source, ADAPTER)


def test_chat_recovers_an_earlier_cut_after_restart_and_keeps_the_controls(repo, wired, scan_job, long_source,
                                                                        monkeypatch, tmp_path):
    client, _, _ = wired
    monkeypatch.setenv("CLIPR_SINGLE_PASS_CLIPS", "true")
    monkeypatch.setenv("CLIPR_CLIP_EVIDENCE_YOUTUBE_REPLAY", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(AssetService, "import_youtube", import_youtube)
    peaks = heatmap([(0, 16, .1), (16, 19, .95), (19, 24, .1)])
    with frozen_youtube(monkeypatch, long_source, peaks, duration=380) as trace:
        original = AssetService(repo).import_youtube(URL)
    monkeypatch.setattr(AssetService, "import_youtube", lambda self, url: original)
    fixture_path(repo, original, "youtube_comments").write_text(
        wire(fixture_data(original, [[comment("0:22", "one"), comment("0:24 lol", "two")]])), encoding="utf-8")
    path = chat_path(repo, original)
    raw = archive(header(original), [event(371, "one-private", f"😂 {PRIVATE}"), event(372, "two-private"),
                                     event(374, "three-private")])
    path.write_bytes(raw)

    def reply(contents, manifest):
        request = payload(contents)
        if "neighborhoods" in request:
            lines = {row[2]: row[0] for group in request["neighborhoods"] for row in group}
            if LATE_PAYOFF not in lines:
                return "[]"
            return wire([{"setup": lines[LATE_SETUP], "anchor": lines[LATE_PAYOFF], "payoff": lines[LATE_PAYOFF],
                          "quote": LATE_PAYOFF, "reason": "The exchange delivers the comeback.", "needs_media": False}])
        result = scripted_reviews(contents, manifest)
        if "lines" in request:
            return wire([row for row in json.loads(result) if row["quote"] != LATE_PAYOFF])
        return result

    speech = [*LINES[:-2], *((start - 15, end - 15, line) for start, end, line in LINES[-2:])]
    options = {"max_clips": 3, "style_review": True, "speech_lines": speech, "focus_bytes": 32 * 1024,
               "clip_evidence_youtube_comments": True, "clip_evidence_youtube_replay": True}
    worker, baseline, calls = scan_job(reply, **options)
    assert worker.run_once()
    baseline_data = worker.queue.results(baseline)["selection"].data
    baseline_calls = calls[:]
    baseline_candidates = ranked_intervals(baseline_data)
    assert [cut[1:] for cut in baseline_candidates] == [(20 * US, 25 * US), (54 * US, 61 * US)]
    assert ADAPTER not in baseline_data["clip_evidence"]["adapters"]
    worker.queue.cancel(baseline)

    path.unlink()
    control, trial, _ = scan_job(reply, **options, clip_evidence_youtube_chat=True)
    assert control.run_once()
    unavailable = control.queue.results(trial)["selection"].data
    assert calls[len(baseline_calls):] == baseline_calls
    assert ranked_intervals(unavailable) == baseline_candidates
    assert unavailable["selection_input_hash"] == baseline_data["selection_input_hash"]
    assert unavailable["clip_evidence"]["adapters"][ADAPTER] == "unavailable"
    control.queue.cancel(trial)

    path.write_bytes(raw)
    readings = []
    supervise = clip_evidence.run_supervised

    def capture(command, **kwargs):
        start = time.perf_counter()
        result = supervise(command, **kwargs)
        if ADAPTER in command:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
            assert PRIVATE not in result.stdout and "-private" not in result.stdout
            readings.append({"elapsed_ms": elapsed_ms, "normalized_bytes": len(result.stdout.encode("utf-8"))})
        return result

    monkeypatch.setattr(clip_evidence, "run_supervised", capture)
    start = len(calls)
    worker, job_id, _ = scan_job(reply, **options, clip_evidence_youtube_chat=True)
    generate = style_selection.generate_text

    def stop_after_reply(contents, **kwargs):
        result = generate(contents, **kwargs)
        if "neighborhoods" in payload(contents):
            raise WorkerStopped()
        return result

    with monkeypatch.context() as stopped:
        stopped.setattr(style_selection, "generate_text", stop_after_reply)
        with pytest.raises(WorkerStopped):
            worker.run_once()
    before = stored_parts(worker, job_id)[clip_evidence.SNAPSHOT_KEY]
    fixture = before["data"][ADAPTER]["fixture"]
    assert fixture["source"] == clip_evidence.source_binding(original, ADAPTER).model_dump(mode="json")
    assert fixture["observations"][0]["interval"] == {"start_us": 370 * US, "end_us": 375 * US}
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("CLIPR_CLIP_EVIDENCE_YOUTUBE_CHAT", "false")
    get_settings.cache_clear()
    worker.queue.clock.advance(worker.queue.settings.worker_lease_seconds + 1)
    with closing(Database(repo.store.root)) as database:
        reopened = Worker(Repository(database))
        reopened.queue.clock = worker.queue.clock
        job = finish(reopened, job_id)
        assert job.state == "completed", job.errors
        data = reopened.queue.results(job_id)["selection"].data
        parts = stored_parts(reopened, job_id)
    assert len(readings) == 1 and parts[clip_evidence.SNAPSHOT_KEY] == before
    assert trace.transfers == [f"/{long_source.name}"]
    trial_calls = calls[start:]
    assert sum("neighborhoods" in payload(call) for call in trial_calls) == 1
    assert all(PRIVATE not in call and "-private" not in call for call in trial_calls)
    assert PRIVATE not in wire(parts) and "-private" not in wire(parts)
    report = data["clip_evidence"]
    assert report["accepted_proposals"] == 1 and report["applied"]
    assert {tuple(group["kinds"]) for group in report["neighborhoods"]} == {
        ("comment_cluster", "replay_peak"), ("chat_reaction",)}
    ranked = ranked_intervals(data)
    assert [cut for cut in ranked if cut in baseline_candidates] == baseline_candidates
    recovered, = [i for i, cut in enumerate(ranked) if cut[1:] == (355 * US, 363 * US)]
    status = client.get(f"/status/{job_id}").json()
    assert "clip_evidence" not in status and PRIVATE not in wire(status)
    media = [compare_download(client, repo, card) for card in status["clips"]]
    link, params = review_link(job, status["clips"][recovered])
    review = client.get(link, params=params)
    assert review.status_code == 200, review.text
    interval = {"start_us": 355 * US, "end_us": 363 * US}
    assert review.json()["proposed"] == interval
    (tmp_path / "s15-chat.json").write_text(json.dumps({
        "source": fixture["source"], "fixture_observations": fixture["observations"], "archive_bytes": len(raw),
        "fixture_reads": readings, "local_video_transfers": len(trace.transfers), "live_provider_calls": 0,
        "baseline_calls": len(baseline_calls), "trial_calls": len(trial_calls), "optional_selection_calls": 1,
        "baseline_cuts_us": [list(cut[1:]) for cut in baseline_candidates], "neighborhoods": report["neighborhoods"],
        "review_cut": interval, "downloads": media,
    }, indent=2) + "\n", encoding="utf-8")
