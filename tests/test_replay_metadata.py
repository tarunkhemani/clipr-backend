"""Frozen YouTube metadata follows the ordinary import and review paths."""
from contextlib import closing, contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread
import time
from types import SimpleNamespace

import pytest

from app.core.settings import get_settings
from app.domain.clip_evidence import EvidenceFixture
from app.domain.dialogue_discovery import wire
from app.domain.replay import MAX_REPLAY_BINS, ReplaySeries, replay_peaks
from app.media import youtube
from app.media.probe import probe_media
from app.media.process import run_process
from app.storage.asset_service import AssetService, sha256_file
from app.storage.database import Database
from app.storage.repository import Repository
from app.worker import clip_evidence
from app.worker.runtime import Worker
from test_dialogue_discovery import URL, long_source, wired
from test_imports import media as import_media
from test_style_delivery import compare_download, review_link
from test_style_review import FILLER, LATE_PAYOFF, LATE_SETUP, LINES, REPLY, scripted_reviews
from test_style_selection import payload, scan_job
from test_worker import finish, repo


pytestmark = pytest.mark.usefixtures("earlier_selection")


VIDEO_ID = URL.rsplit("=", 1)[1]
import_youtube = AssetService.import_youtube


def heatmap(spans):
    return [{"start_time": start, "end_time": end, "value": value} for start, end, value in spans]


@pytest.mark.parametrize(("spans", "expected"), [
    ([(8, 10, .1), (4, 6, .73), (6, 8, .91), (0, 2, .1), (2, 4, .85)], [(2, 8, 2, .91)]),
    ([(0, 15, .1), (15, 34, .72), (34, 45, .12)], [(15, 34, 19, .72)]),
    ([(0, 1, .1), (1, 3, .8), (3, 7, .8), (7, 9, .8), (9, 12, .2)], [(1, 9, 4, .8)]),
    ([(38, 40, .1), (40, 43, .13), (43, 45, .8)], [(43, 45, 2, .8)]),
    ([(0, 1, .8), (1, 2, .8), (2, 3, .8)], []),
    ([(0, 2, .12), (3, 5, .9), (6, 10, .1)], []),
    ([(index, index + 1, value) for index, value in enumerate([.1, .4, .1, .9, .1, .8, .1, .7, .1])],
     [(3, 4, 1, .9), (5, 6, 1, .8), (7, 8, 1, .7)]),
], ids=["adjacent", "coarse", "plateau", "end-of-file", "flat", "gaps", "three-separated"])
def test_peak_regions_keep_the_original_bin_precision(spans, expected):
    series = ReplaySeries.from_heatmap(heatmap(spans), video_id=VIDEO_ID, duration_us=45_000_000)
    assert series is not None
    assert [(peak.interval.start_us, peak.interval.end_us, peak.precision_us, peak.value) for peak in replay_peaks(series)] == [
        (start * 1_000_000, end * 1_000_000, width * 1_000_000, value) for start, end, width, value in expected]


@pytest.mark.parametrize("invalid", [None, [], heatmap([(2, 1, .9)]), heatmap([(0, 3, .2), (2, 4, .9)]),
    heatmap([(0, 1, float("nan"))]), heatmap([(0, float("inf"), .9)]), heatmap([(0, 45.1, .9)]),
    heatmap([(0, 1, True)]), heatmap([(0, 1, 1.1)]), heatmap([(False, 1, .8)]),
    heatmap([(0, .0000001, .8)]), [{"start_time": 0, "end_time": 1}],
    heatmap([(0, 1, .8)]) * (MAX_REPLAY_BINS + 1)])
def test_bad_replay_bins_discard_the_whole_series(invalid):
    assert ReplaySeries.from_heatmap(invalid, video_id=VIDEO_ID, duration_us=45_000_000) is None


FROZEN_CHILD = """
import json, sys
from pathlib import Path
from yt_dlp import YoutubeDL
sys.path.insert(0, str(Path(sys.argv[1]).resolve().parents[1]))
from tools.download_source import main, perform

request, info, capture = sys.argv[2:]

def extract(self, url, download):
    frozen = json.loads(info)
    assert url == frozen['webpage_url'] and download is False
    return frozen

YoutubeDL.extract_info = extract
if capture == 'fixture':
    payload = json.loads(Path(request).read_text(encoding='utf-8'))
    result = perform(payload, factory=YoutubeDL, synthetic_replay=True)
    Path(payload['result_path']).write_text(json.dumps(result), encoding='utf-8')
else:
    sys.argv[1:] = [request]
    sys.exit(main())
"""


@contextmanager
def frozen_youtube(monkeypatch, original, bins=None, *, capture=True, duration=None, alter=None):
    transfers, results, child_seconds = [], [], []

    class LocalMedia(SimpleHTTPRequestHandler):
        def do_GET(self):
            transfers.append(self.path)
            super().do_GET()

        def log_message(self, *args):
            pass

    handler = partial(LocalMedia, directory=str(original.parent))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, monkeypatch.context() as patch:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        info = {"id": VIDEO_ID, "title": "Frozen replay source", "duration": duration or probe_media(original).duration_us / 1_000_000,
                "extractor": "youtube", "webpage_url": URL, "formats": [
                    {"format_id": "local", "url": f"http://127.0.0.1:{server.server_port}/{original.name}",
                     "ext": "mp4", "height": 90, "width": 160, "vcodec": "avc1", "acodec": "mp4a"}],
                "unused": "DROP_THIS_FIELD"}
        if bins is not None:
            info["heatmap"] = bins

        def run_child(args, **kwargs):
            started = time.perf_counter()
            reply = run_process([*args[:2], "-c", FROZEN_CHILD, *args[2:], json.dumps(info),
                                 "fixture" if capture else "default"], **kwargs)
            child_seconds.append(time.perf_counter() - started)
            request = json.loads(Path(args[-1]).read_text(encoding="utf-8"))
            result_path = Path(request["result_path"])
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if alter:
                alter(result["metadata"])
                result_path.write_text(json.dumps(result), encoding="utf-8")
            results.append(result["metadata"])
            return reply

        patch.setattr(youtube, "run_process", run_child)
        try:
            yield SimpleNamespace(transfers=transfers, results=results, seconds=child_seconds)
        finally:
            server.shutdown()
            thread.join(5)


@pytest.mark.parametrize("case", ["flat", "absent", "malformed", "disabled", "default-child", "different-video", "unknown-version",
                                 "duration-drift", "sidecar-unavailable"])
def test_import_keeps_valid_media_when_replay_is_unavailable(repo, import_media, monkeypatch, case):
    monkeypatch.setenv("CLIPR_CLIP_EVIDENCE_YOUTUBE_REPLAY", str(case != "disabled"))
    get_settings.cache_clear()
    original = import_media / "landscape_audio.mp4"
    bins = heatmap([(0, .4, .1), (.4, .8, .9), (.8, 1.2, .1)])
    if case == "flat":
        bins = heatmap([(0, .6, .4), (.6, 1.2, .4)])
    elif case == "absent":
        bins = None
    elif case == "malformed":
        bins.append({"start_time": .9, "end_time": 1.2, "value": .7})  # The final bin overlaps.
    if case == "sidecar-unavailable":
        (repo.store.root / "clip-evidence").write_text("not a directory", encoding="utf-8")

    def alter(metadata):
        if case == "different-video":
            metadata["synthetic_replay"]["video_id"] = "Different_1"
        elif case == "unknown-version":
            metadata["synthetic_replay"]["version"] = "unexpected"

    duration = 1.24 if case == "duration-drift" else None
    with frozen_youtube(monkeypatch, original, bins, capture=case != "default-child", duration=duration, alter=alter) as trace:
        assets = AssetService(repo)
        asset = assets.import_youtube("https://youtu.be/AbCdEfGhI_1?t=1")
        _, stored = assets.resolve(asset.id)
        assert asset.sha256 == sha256_file(stored) == sha256_file(original)
        assert asset.provenance.source_identity == URL
        assert trace.transfers == [f"/{original.name}"]
        assert len(trace.results) == 1
        assert "heatmap" not in trace.results[0] and "unused" not in trace.results[0]
        assert ("synthetic_replay" in trace.results[0]) == (case not in {"absent", "malformed", "default-child"})
        assert not (repo.store.root / "clip-evidence" / "youtube_replay" / f"{asset.id}.json").is_file()


def test_frozen_replay_guides_one_review_and_keeps_the_quieter_joke(scan_job, wired, repo, long_source, monkeypatch, tmp_path):
    client, _, _ = wired
    monkeypatch.setattr(AssetService, "import_youtube", import_youtube)
    monkeypatch.setenv("CLIPR_SINGLE_PASS_CLIPS", "true")  # Keep shot analysis out of this selection fixture.
    bins = heatmap([(0, 4, .1), (4, 7, .99), (7, 10, .08), (363, 370, .09), (370, 374, .12), (374, 378, .59), (378, 380, .1)])
    bins[1]["extra"] = "DROP_THIS_FIELD"

    def reply(contents, manifest):
        request = payload(contents)
        if "neighborhoods" in request:
            assert set(request) == {"background", "audience", "duration_us", "neighborhoods"}
            assert request["background"] == {"title": "Frozen replay source"}
            text = {line[2]: line[0] for group in request["neighborhoods"] for line in group}
            return wire([{"setup": text[setup], "anchor": text[payoff], "payoff": text[payoff],
                          "quote": payoff, "reason": "A timed lead for independent review.", "needs_media": False}
                         for setup, payoff in [(FILLER, FILLER), (LATE_SETUP, LATE_PAYOFF)]])
        result = scripted_reviews(contents, manifest)
        if "lines" in request:
            return wire([item for item in json.loads(result) if item["quote"] not in {FILLER, LATE_PAYOFF}])
        return result

    with frozen_youtube(monkeypatch, long_source, bins, duration=380) as trace:
        worker, job_id, calls = scan_job(reply, max_clips=2, style_review=True, speech_lines=LINES,
            clip_evidence_youtube_replay=True, focus_bytes=32 * 1024)
        source = repo.get_asset(worker.queue.results(job_id)["import"].data["source_asset_id"])
        assert source.sha256 == sha256_file(long_source)
        sidecar = repo.store.root / "clip-evidence" / "youtube_replay" / f"{source.id}.json"
        fixture = EvidenceFixture.model_validate_json(sidecar.read_bytes())
        assert fixture.source == clip_evidence.source_binding(source, "youtube_replay")
        assert fixture.source.video_id == VIDEO_ID
        assert fixture.source.time_base and fixture.source.start_pts_us == 0
        assert [(peak.interval.start_us, peak.interval.end_us, peak.precision_us) for peak in fixture.observations] == [
            (4_000_000, 7_000_000, 3_000_000), (374_000_000, 378_000_000, 4_000_000)]
        exported, = trace.results
        assert set(exported["synthetic_replay"]["bins"][0]) == {"start_us", "end_us", "value"}
        assert "DROP_THIS_FIELD" not in str(exported)
        normalization_started = time.perf_counter()
        series = ReplaySeries.from_heatmap(bins, video_id=VIDEO_ID, duration_us=380_000_000)
        assert replay_peaks(series) == fixture.observations
        normalization_ms = (time.perf_counter() - normalization_started) * 1_000
        assert trace.transfers == [f"/{long_source.name}"]

        with closing(Database(repo.store.root)) as database:
            reopened = Worker(Repository(database))
            reopened.queue.clock = worker.queue.clock
            assert reopened.run_once()
            data = reopened.queue.results(job_id)["selection"].data
            report = data["clip_evidence"]
            assert report["adapters"] == {"youtube_replay": "available"}
            assert report["neighborhoods"] == [{"line_ids": [1, 2], "kinds": ["replay_peak"]},
                                                {"line_ids": [11, 12], "kinds": ["replay_peak"]}]
            assert report["returned_proposals"] == 2 and report["accepted_proposals"] == 1
            job = finish(reopened, job_id)
            assert job.state == "completed", job.errors
        assert trace.transfers == [f"/{long_source.name}"] and len(trace.results) == 1

    assert sum("neighborhoods" in payload(call) for call in calls) == 1
    assert data["discovery"]["examined_focus"] == list(range(1, 13))
    assert [item["evidence_quote"] for item in data["style_review"]["ranked"]] == [REPLY, LATE_PAYOFF]
    assert [(item["start_us"], item["end_us"]) for item in data["candidates"]] == [(20_000_000, 25_000_000), (370_000_000, 378_000_000)]
    status = client.get(f"/status/{job_id}").json()
    assert "clip_evidence" not in status and len(status["clips"]) == 2
    downloads = status["clips"]
    media = [compare_download(client, repo, card) for card in downloads]
    path, params = review_link(job, downloads[1])
    review = client.get(path, params=params)
    assert review.status_code == 200, review.text
    assert review.json()["proposed"] == {"start_us": 370_000_000, "end_us": 378_000_000}
    (tmp_path / "s12-replay.json").write_text(json.dumps({
        "source": fixture.source.model_dump(mode="json"), "fixture_peaks": [item.model_dump(mode="json") for item in fixture.observations],
        "local_media_transfers": len(trace.transfers), "live_provider_calls": 0, "downloader_ms": round(trace.seconds[0] * 1_000, 3),
        "transport_replay_bytes": len(json.dumps(exported["synthetic_replay"])), "peak_processing_ms": round(normalization_ms, 3),
        "selection_calls": len(calls), "optional_selection_calls": 1, "optional_proposals": report["returned_proposals"],
        "accepted_optional_proposals": report["accepted_proposals"], "neighborhoods": report["neighborhoods"],
        "replay_false_leads": 1, "recovered_fixture_cut_us": [370_000_000, 378_000_000], "downloads": media,
    }, indent=2) + "\n", encoding="utf-8")
