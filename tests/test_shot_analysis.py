"""Encoded reaction and timing variants through the retained source and shot cache."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.settings import get_settings
from app.domain.base import Rational
from app.domain.dialogue_discovery import wire
from app.domain.export import ExportSpec
from app.domain.proxy import ProxyGeometry, ProxySpec
from app.domain.shots import ShotMap
from app.domain.timeline import CropKeyframe, Interval
from app.media.errors import MediaError
from app.media.export import render_source
from app.media.probe import binary, validate_media
from app.media.process import run_process
from app.media.shot_detection import HARD_CHANGE, decoded_pictures, distance
from app.media.shot_framing import plan_clip
from app.media.subject_tracking import SubjectTracker, observe_cuts
from app.storage.asset_service import AssetService, sha256_file
from app.storage.database import Database
from app.storage.repository import Repository
from app.storage.shot_service import ShotService
from app.worker import dialogue_selection as selection
from app.worker.dialogue_review import FIDELITY, VIEWER
from app.worker.runtime import Worker
from app.worker.versions import workflow_versions
from test_dialogue import URL
from test_dialogue_discovery import long_payload
from test_dialogue_ranking import saved_job
from test_speech import FakeProvider
from test_worker import finish, repo
from tools.generate_shot_fixture import reaction_source, screen_source

REACTION = "The staff opened the new reading room to visitors."
FOLLOW_UP = "They stayed past closing time."
SCREEN_LINE = "The number on the display changes from one to eight."


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    path = tmp_path_factory.mktemp("shot-original") / "reaction.mp4"
    reaction_source(path)
    return path


def model(*, overlap=False, anchor=REACTION):
    def respond(*, model, contents, config):
        prompt = next(prefix for prefix in (selection.AUDIENCE_DISCOVERY, VIEWER, FIDELITY,
                      selection.AUDIENCE_SHORTLIST, selection.COMPARE) if contents.startswith(prefix))
        payload = json.loads(contents[len(prompt):])
        if prompt == selection.AUDIENCE_DISCOVERY:
            refs = {line["text"]: line["ref"] for line in payload["lines"]}
            result = [{"setup": refs[anchor], "anchor": refs[anchor],
                       "payoff": refs[FOLLOW_UP if overlap else anchor], "summary": anchor}]
        elif prompt == VIEWER:
            result = {"takeaway": payload["cut"], "opening_promise": anchor, "payoff_quote": payload["cut"], "guesses": []}
        elif prompt == FIDELITY:
            result = {"cut_id": payload["cut_id"], "verdict": "faithful", "reason": "The transcript supports the account.",
                      "evidence_refs": [line["ref"] for line in [*payload["cut"], *payload["after"][:1]]]}
        elif prompt == selection.AUDIENCE_SHORTLIST:
            result = [{"cut_id": item["cut_id"], "title": "New reading room", "why_viral": "Shows why it mattered.",
                       "viral_score": 8, "content_type": "fact"} for item in payload["cuts"]]
        else:
            item, = payload["contenders"]
            result = {"cut_id": item["cut_id"], "reason": "Shows why it mattered.", "evidence_quote": item["text"]}
        return SimpleNamespace(text=wire(result), usage_metadata=None)
    return lambda: SimpleNamespace(models=SimpleNamespace(generate_content=respond))


def subjects(image):
    blue, green, red = cv2.split(image)
    for mask in ((red > 170) & (green < 100) & (blue < 100), (green > 170) & (red < 100) & (blue < 100)):
        y, x = mask.nonzero()
        if len(x):
            h, w = mask.shape
            return [CropKeyframe(time_us=0, x=float(x.min()) / w, y=float(y.min()) / h,
                                 width=float(x.max() - x.min() + 1) / w, height=float(y.max() - y.min() + 1) / h)]
    return []


def simple_differences(path, proxy, frame_map):
    previous, cuts = None, []
    for picture in decoded_pictures(path, proxy, frame_map):
        if previous is not None and distance(previous.colors, picture.colors) >= HARD_CHANGE:
            cuts.append(picture.time_us)
        previous = picture
    return cuts


@pytest.mark.parametrize("method", ["transcript_draft", "model_shortlist", "model_transcript"])
def test_transcript_clips_render_the_opted_in_layout_after_restart(repo, original, monkeypatch, method):
    import main

    monkeypatch.setenv("CLIPR_SINGLE_PASS_CLIPS", "true")
    monkeypatch.setenv("CLIPR_WHOLE_TRANSCRIPT_CLIPS", str(method == "model_transcript").lower())
    monkeypatch.setenv("CLIPR_SHOT_FRAMING_ENABLED", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(main, "settings", get_settings())
    asset = AssetService(repo).import_source_path(original)
    monkeypatch.setattr(AssetService, "import_youtube", lambda self, url: asset)
    speech = FakeProvider(long_payload([(1.2, 4.8, REACTION)]))
    monkeypatch.setattr("app.storage.speech_service.GroqTranscriptionProvider", lambda: speech)
    monkeypatch.setattr("app.media.subject_tracking.haar_boxes", subjects)

    def choose(contents, **kwargs):
        if method == "transcript_draft":
            raise MediaError("provider_rate_limited", "Account quota reached.", stage="model")
        choice = {"title": "Reading room", "why_viral": "The room opened.", "viral_score": 8, "content_type": "fact"}
        if method == "model_transcript":
            choice.update(setup="L1", anchor="L1", payoff="L1")
        else:
            assert "Choose start_line and end_line by number" in contents
            choice.update(start_line=1, end_line=1)
        return SimpleNamespace(text=wire([choice]))

    monkeypatch.setattr("analyzer.generate_text", choose)
    monkeypatch.setattr("app.worker.dialogue_selection.generate_text", choose)
    with TestClient(main.app) as client:
        job = saved_job(client, max_clips=1, min_duration_seconds=1, max_duration_seconds=5)
        monkeypatch.setenv("CLIPR_SHOT_FRAMING_ENABLED", "false")
        get_settings.cache_clear()
        worker = Worker(repo)
        finished = finish(worker, job["id"])
        assert finished.state == ("partial" if method == "transcript_draft" else "completed"), finished.errors
        clip, = client.get(f"/status/{finished.id}").json()["clips"]
        assert clip["selection_method"] == method
        evidence, = worker.queue.results(finished.id)["render"].data["shot_analysis"]["clips"]
        params = {"revision": job["revision"], "output_asset_id": clip["asset_id"]}
        review = client.get(f"/api/v1/jobs/{finished.id}/clip-review", params=params).json()
        assert evidence["cut_id"] == review["cut_id"] and evidence["citations"] == []
        playback = client.get(f"/api/v1/jobs/{finished.id}/outputs/{clip['asset_id']}/playback",
                              params={"revision": job["revision"]}).json()["sequence"]
        assert [item["source"] for item in playback["items"]] == [layout["source"] for layout in evidence["layouts"]]
        assert [item["framing"] for item in playback["items"]] == ["manual"] * 3
        assert [item["source"]["start_us"] for item in playback["items"]] == [1_200_000, 2_240_000, 2_640_000]
        assert playback["audio"][0]["source"] == review["proposed"]


def test_saved_project_and_compatibility_reuse_validated_shot_map(repo, original, tmp_path, monkeypatch):
    import main

    monkeypatch.setenv("CLIPR_SHOT_FRAMING_ENABLED", "true")
    get_settings.cache_clear()
    asset = AssetService(repo).import_source_path(original)
    monkeypatch.setattr(AssetService, "import_youtube", lambda self, url: asset)
    speech = FakeProvider(long_payload([(1.2, 4.8, REACTION), (4.9, 5.8, FOLLOW_UP)]))
    monkeypatch.setattr("app.storage.speech_service.GroqTranscriptionProvider", lambda: speech)
    monkeypatch.setattr(main, "settings", get_settings())
    monkeypatch.setattr("app.media.subject_tracking.haar_boxes", subjects)
    monkeypatch.setattr("app.providers.text_generation.get_genai_client", model())

    def check(worker, client, job_id, end, *, legacy=False):
        job = finish(worker, job_id)
        assert job.state == "completed", worker.queue.results(job_id)
        evidence = worker.queue.results(job_id)["render"].data["shot_analysis"]
        assert len(job.artifact_ids) == 1
        shots = evidence["clips"][0]["shots"]
        assert [shot["source"] for shot in shots] == [
            {"start_us": 1_200_000, "end_us": 2_240_000}, {"start_us": 2_240_000, "end_us": 2_640_000},
            {"start_us": 2_640_000, "end_us": end}]
        assert [shot["item_start_us"] for shot in shots] == [0, 1_040_000, 1_440_000]
        assert [shot["reset"] for shot in shots] == [False, True, True]
        first_subjects = [shot["samples"][0]["subjects"][0] for shot in shots]
        assert [subject["id"] for subject in first_subjects] == ["0:0", "1:0", "2:0"]
        assert [subject["box"]["x"] > .5 for subject in first_subjects] == [False, True, False]
        clip_evidence, = evidence["clips"]
        selection_data = worker.queue.results(job_id)["selection"].data
        candidate, = selection_data["candidates"]
        if legacy:
            assert "citations" not in clip_evidence and "role" not in first_subjects[0]
        else:
            assert clip_evidence["cut_id"] == candidate["cut_id"]
            assert clip_evidence["citations"] == [
                {"ref": unit["occurrence_ids"][0], "source": unit["source"]} for unit in candidate["units"]]
            if end == 4_800_000:
                adjacent_ref = candidate["context_after"]["occurrence_ids"][0]
                assert adjacent_ref in candidate["review"]["fidelity"]["decision"]["evidence_refs"]
            citation = next(sample for sample in shots[0]["samples"] if sample["source_us"] == 1_320_000)
            assert citation["citation_refs"] == [clip_evidence["citations"][0]["ref"]]
            for shot in shots:
                assert any(sample.get("citation_refs") for sample in shot["samples"])
                for sample in shot["samples"]:
                    for subject in sample["subjects"]:
                        frame_time = sample["source_frame"] * 40_000
                        assert subject["source"] == {"start_us": max(shot["source"]["start_us"], frame_time),
                            "end_us": min(shot["source"]["end_us"], frame_time + 40_000)}
                        assert (subject["role"], subject["origin"], subject["confidence"]) == ("face", "haar", "unscored")
        clip, = client.get(f"/status/{job_id}").json()["clips"]
        assert clip["recommendation"]["source"] == {"start_us": 1_200_000, "end_us": end}
        _, path = AssetService(worker.queue.repository).resolve(clip["asset_id"])
        media = validate_media(path, required=("video", "audio"))
        assert (media.video.width, media.video.height, media.video.frame_rate) == (1080, 1920, 30)
        assert [layout["reason"] for layout in evidence["clips"][0]["layouts"]] == ["steady_subjects"] * 3
        playback = client.get(f"/api/v1/jobs/{job_id}/outputs/{clip['asset_id']}/playback?revision={job.revision}")
        assert playback.status_code == 200
        recipe = playback.json()["sequence"]
        assert [item["source"] for item in recipe["items"]] == [shot["source"] for shot in shots]
        assert len(recipe["audio"]) == 1 and recipe["audio"][0]["source"] == clip["recommendation"]["source"]
        capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        markers = []
        try:
            while (frame := capture.read())[0]:
                # Classify the central third of the source panel, above the game.
                b, g, r = cv2.split(frame[1][384:768:8, ::8])
                red = np.count_nonzero((r > 170) & (g < 100) & (b < 100))
                green = np.count_nonzero((g > 170) & (r < 100) & (b < 100))
                markers.append("reaction" if green > 1800 else "speaker" if red > 1800 else "flash")
        finally:
            capture.release()
        spec = ExportSpec(duration_us=end - 1_200_000)
        assert len(markers) == spec.frame_count
        assert markers[:32] == ["speaker"] * 32 and markers[32:44] == ["reaction"] * 12
        assert markers[44:].count("speaker") >= len(markers[44:]) - 2 and markers[-1] == "speaker"
        name = "captured-v1-portrait.mp4" if legacy else "shot-portrait.mp4" if end == 4_800_000 else "overlap-portrait.mp4"
        output = tmp_path / name
        output.write_bytes(path.read_bytes())
        return {"evidence": evidence, "clip_sha256": sha256_file(path), "job_id": job_id,
                "versions": worker.queue.plan_for(job_id).versions, "selection_input_hash": selection_data["selection_input_hash"],
                "output": output.name, "portrait_markers": markers}

    with TestClient(main.app) as client:
        saved = saved_job(client, max_clips=1)["id"]
        first = check(Worker(repo), client, saved, 4_800_000)
        shot_asset_id = first["evidence"]["shot_map_asset_id"]
        map_asset, path = AssetService(repo).resolve(shot_asset_id)
        record = ShotMap.model_validate_json(path.read_bytes())
        assert [(cut.proxy_frame, cut.source_frame, cut.source_us) for cut in record.cuts] == [
            (68, 56, 2_240_000), (80, 66, 2_640_000)]
        assert not record.uncertain
        _, _, proxy, proxy_path, frame_map = ShotService(repo).create(asset)
        direct_cuts = simple_differences(proxy_path, proxy, frame_map)
        assert direct_cuts == [2_240_000, 2_640_000, 4_000_000, 4_040_000]

        def rescan(*args):
            pytest.fail("A restarted worker rescanned a validated shot map")

        monkeypatch.setattr(ShotService, "_create", rescan)
        monkeypatch.setattr("app.providers.text_generation.get_genai_client", model(overlap=True))
        reopened = Database(repo.store.root)
        try:
            response = client.post("/process", json={"youtube_url": URL, "max_clips": 1})
            assert response.status_code == 200
            second = check(Worker(Repository(reopened)), client, response.json()["job_id"], 5_800_000)
            assert second["evidence"]["shot_map_asset_id"] == shot_asset_id
        finally:
            reopened.close()
        monkeypatch.setattr("app.storage.job_service.workflow_versions",
                            lambda workflow, settings: workflow_versions(workflow, settings, shot_regions=False))
        legacy = client.post("/process", json={"youtube_url": URL, "max_clips": 1})
        assert legacy.status_code == 200
        legacy_worker = Worker(repo)
        legacy_id = legacy.json()["job_id"]
        legacy_result = check(legacy_worker, client, legacy_id, 5_800_000, legacy=True)
        assert legacy_result["clip_sha256"] == second["clip_sha256"]
        assert legacy_result["selection_input_hash"] == second["selection_input_hash"]
        assert len(speech.calls) == 1
    (tmp_path / "shot-evidence.json").write_text(json.dumps({"source_sha256": asset.sha256, "map_sha256": map_asset.sha256,
        "map": record.model_dump(mode="json"), "simple_difference_cuts_us": direct_cuts,
        "jobs": [first, second, legacy_result], "restart_reused_map": True}, indent=2), encoding="utf-8")


@pytest.mark.parametrize("variant", ["padded", "rotated", "offset", "vfr", "skipped"])
def test_boundary_times_in_proxy_variants(repo, original, tmp_path, variant):
    path = original
    if variant in {"rotated", "offset", "vfr"}:
        path = tmp_path / f"{variant}.mp4"
        prefix, flags = [], ["-c", "copy"]
        if variant == "rotated":
            prefix = ["-display_rotation:v:0", "90"]
        elif variant == "offset":
            prefix = ["-copyts", "-itsoffset", "5"]
        else:
            flags = ["-vf", "setpts='PTS+(gte(N,55)+gte(N,65))*512'", "-fps_mode", "vfr",
                     "-c:v", "libx264", "-threads", "2", "-bf", "0", "-c:a", "copy"]
        run_process([binary("ffmpeg"), "-v", "error", *prefix, "-i", str(original), *flags, str(path)])
    asset = AssetService(repo).import_source_path(path)
    fps = 10 if variant == "skipped" else 30
    _, record, proxy, _, frame_map = ShotService(repo).create(asset, ProxySpec(width=160, height=160,
        frame_rate=Rational(numerator=fps, denominator=1)))
    if variant == "skipped":
        assert not record.cuts
        assert any(change.reason == "unmapped_frames" and change.source.start_us <= 2_240_000 <= change.source.end_us
                   for change in record.uncertain)
        return
    expected = {"vfr": [2_280_000, 2_720_000], "offset": [2_304_000, 2_704_000]}.get(variant, [2_240_000, 2_640_000])
    assert [cut.source_us for cut in record.cuts] == expected
    assert [cut.source_frame for cut in record.cuts] == [56, 66]
    assert not record.uncertain
    if variant == "offset":
        assert frame_map.source_origin_us != 0
        assert frame_map.source_frame_time_us(0) == 64_000  # AAC starts the remux's media clock.
    if variant == "rotated":
        assert proxy.geometry.rotation_degrees == 90 and proxy.geometry.offset_x > 0
    else:
        assert proxy.geometry.offset_y > 0


def test_track_matching_keeps_stacked_faces_and_short_occlusion():
    tracker = SubjectTracker(1)
    top = CropKeyframe(time_us=0, x=.45, y=.10, width=.12, height=.12)
    bottom = CropKeyframe(time_us=0, x=.46, y=.70, width=.12, height=.12)
    moved = bottom.model_copy(update={"x": .51})
    assert [subject["id"] for subject in tracker.update(0, [top, bottom])] == ["1:0", "1:1"]
    assert tracker.update(200_000, [moved])[0]["id"] == "1:1"
    assert [subject["id"] for subject in tracker.update(400_000, [moved, top])] == ["1:1", "1:0"]
    assert SubjectTracker(2).update(600_000, [moved])[0]["id"] == "2:0"


def test_decoded_pan_stays_in_one_shot_and_dissolve_is_uncertain(repo, tmp_path):
    # Broad, shared texture lets motion matching separate a fast pan from a cut.
    rng = np.random.default_rng(12)
    texture = cv2.resize(rng.integers(0, 256, (24, 72, 3), dtype=np.uint8), (576, 192), interpolation=cv2.INTER_NEAREST)
    pan_end = texture[:, 224:544]
    incoming = np.full_like(pan_end, (25, 32, 190))
    for i in range(42):
        x = min(i, 14) * 16
        alpha = min(1., max(0., (i - 23) / 10))
        pixels = cv2.addWeighted(texture[:, x:x + 320], 1 - alpha, incoming, alpha, 0)
        assert cv2.imwrite(str(tmp_path / f"frame{i:03}.png"), pixels)
    path = tmp_path / "pan-dissolve.mp4"
    run_process([binary("ffmpeg"), "-v", "error", "-framerate", "25", "-i", str(tmp_path / "frame%03d.png"),
                 "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", str(path)])
    asset = AssetService(repo).import_source_path(path)
    _, record, proxy, proxy_path, frame_map = ShotService(repo).create(asset)
    assert not record.cuts
    transition, = record.uncertain
    assert transition.reason == "gradual_change"
    assert 880_000 <= transition.source.start_us <= 960_000
    assert 1_240_000 <= transition.source.end_us <= 1_360_000
    comparison = {"simple_difference_cuts_us": simple_differences(proxy_path, proxy, frame_map),
                  "motion_compensated_map": record.model_dump(mode="json")}
    (tmp_path / "pan-dissolve.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")


@pytest.mark.parametrize("positions,reason", [([.2, .22, .21, .22, .22], "steady_subjects"),
    ([.20, .24, .40, .55, .60], "sustained_subject_motion"), ([.30, .31, None, None, None], "insufficient_subject_coverage")])
def test_camera_holds_small_motion_follows_slow_move_or_fits_lost_face(positions, reason):
    start, end = 1_200_000, 5_300_000
    values = [{"source_us": start + i * 1_000_000, "subjects": [] if x is None else
        [{"id": "1:0", "box": {"x": x, "y": .2, "width": .10, "height": .25}}]} for i, x in enumerate(positions)]
    geometry = ProxyGeometry(source_width=320, source_height=180, source_sar=Rational(numerator=1, denominator=1),
        rotation_degrees=0, scaled_width=320, scaled_height=180, offset_x=0, offset_y=70)
    spec = ExportSpec(duration_us=end - start)
    shot, = plan_clip([{"source": {"start_us": start, "end_us": end}, "samples": values}], geometry, spec, [], legacy=True)
    assert shot["reason"] == reason
    if reason == "steady_subjects":
        assert len(shot["crop"]) == 1 and shot["crop"][0]["time_us"] == 0
    elif reason == "sustained_subject_motion":
        assert 2 < len(shot["crop"]) <= 64 and shot["crop"][-1]["x"] > shot["crop"][0]["x"]
    else:
        assert shot["framing"] == "fit" and not shot["crop"]


def test_slow_camera_motion_keeps_subject_inside_every_encoded_frame(repo, tmp_path, monkeypatch):
    path = tmp_path / "moving-subject.mp4"
    phase = "clip((t-1.2)/4.4,0,1)"
    x = f"64+128*pow({phase},2)*(3-2*{phase})"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=0x203060:s=320x180:r=25:d=6",
        "-f", "lavfi", "-i", "color=lime:s=32x96:r=25:d=6", "-filter_complex", f"overlay=x='{x}':y=40",
        "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", str(path)], timeout=30)
    asset = AssetService(repo).import_source_path(path)
    _, record, proxy, proxy_path, frame_map = ShotService(repo).create(asset)
    assert not record.cuts and not record.uncertain
    monkeypatch.setattr("app.media.subject_tracking.haar_boxes", subjects)
    cut = Interval(start_us=1_200_000, end_us=5_600_000)
    observations, = observe_cuts(proxy_path, proxy, frame_map, record, [cut])
    spec = ExportSpec(width=270, height=480, duration_us=cut.end_us - cut.start_us)
    layouts = plan_clip(observations, proxy.geometry, spec, record.uncertain)
    assert layouts[0]["reason"] == "sustained_subject_motion"
    _, retained = AssetService(repo).resolve(asset.id)
    output = repo.store.root / "clips" / "moving-portrait.mp4"
    render_source(str(retained), str(output), spec, source_start_us=cut.start_us, shot_layouts=layouts)
    validate_media(output, required=("video",))
    capture = cv2.VideoCapture(str(output), cv2.CAP_FFMPEG)
    count = 0
    try:
        while (frame := capture.read())[0]:
            box, = subjects(frame[1])
            assert box.x > .015 and box.x + box.width < .985 and box.width > .29
            count += 1
    finally:
        capture.release()
    assert count == spec.frame_count


def test_decoded_aperture_holds_brief_occlusion_then_widens_and_recovers(repo, tmp_path, monkeypatch):
    path = tmp_path / "occlusion-source.mp4"
    picture = ("drawbox=x=66:y=18:w=6:h=14:color=white:t=fill,"
               "drawbox=x=250:y=30:w=48:h=60:color=yellow:t=fill,"
               "drawbox=x=52:y=44:w=34:h=86:color=red:t=fill:enable='lt(t,1.2)+between(t,1.6,2.56)+gte(t,4.4)'")
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=0x203060:s=320x180:r=25:d=6",
        "-vf", picture, "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", str(path)], timeout=30)
    assets = AssetService(repo)
    asset = assets.import_source_path(path)
    _, record, proxy, proxy_path, frame_map = ShotService(repo).create(asset)
    assert not record.cuts and not record.uncertain
    monkeypatch.setattr("app.media.subject_tracking.haar_boxes", subjects)
    cut = Interval(start_us=400_000, end_us=5_600_000)
    observations, = observe_cuts(proxy_path, proxy, frame_map, record, [cut])
    spec = ExportSpec(width=270, height=480, duration_us=cut.end_us - cut.start_us)
    layouts = plan_clip(observations, proxy.geometry, spec, record.uncertain)
    assert [(layout["source"], layout["reason"]) for layout in layouts] == [
        ({"start_us": 400_000, "end_us": 3_150_000}, "steady_subjects"),
        ({"start_us": 3_150_000, "end_us": 4_400_000}, "insufficient_subject_coverage"),
        ({"start_us": 4_400_000, "end_us": 5_600_000}, "steady_subjects"),
    ]
    samples = {item["source_us"]: item["subjects"] for item in observations[0]["samples"]}
    assert samples[1_400_000] == [] and samples[3_400_000] == []
    assert samples[1_120_000][0]["id"] == samples[1_640_000][0]["id"]
    assert samples[4_400_000][0]["id"] != samples[2_400_000][0]["id"]
    _, retained = assets.resolve(asset.id)
    output = repo.store.root / "clips" / "occlusion-portrait.mp4"
    render_source(str(retained), str(output), spec, source_start_us=cut.start_us, shot_layouts=layouts)
    capture = cv2.VideoCapture(str(output), cv2.CAP_FFMPEG)
    frames = []
    try:
        while (decoded := capture.read())[0]:
            frame = decoded[1]
            blue, green, red = cv2.split(frame)
            wide = np.any((red > 170) & (green > 170) & (blue < 100))
            marker = (red > 220) & (green > 220) & (blue > 220)
            _, xs = marker.nonzero()
            frames.append({"wide": bool(wide), "subject": bool(subjects(frame)), "marker_x": int(np.median(xs))})
    finally:
        capture.release()
    assert len(frames) == spec.frame_count
    wide_frames = range(spec.frame_boundary(2_750_000), spec.frame_boundary(4_000_000))
    assert [i for i, frame in enumerate(frames) if frame["wide"]] == list(wide_frames)
    short_gap = range(spec.frame_boundary(800_000), spec.frame_boundary(1_200_000))
    assert not any(frames[i]["subject"] for i in short_gap)
    assert max(abs(frames[i]["marker_x"] - frames[0]["marker_x"]) for i in short_gap) <= 1
    assert frames[0]["subject"] and frames[wide_frames.stop]["subject"] and frames[-1]["subject"]
    (tmp_path / "occlusion.json").write_text(json.dumps({"source_sha256": asset.sha256,
        "portrait_sha256": sha256_file(output), "layouts": layouts, "observations": observations, "frames": frames},
        indent=2), encoding="utf-8")


def test_moving_aperture_pauses_through_a_short_gap():
    samples = []
    for time_us in range(0, 4_000_001, 250_000):
        time = time_us / 1_000_000
        progress = time / 1.5 if time <= 1.5 else max(0., (time - 2.) / 2.)
        smooth = progress ** 2 * (3 - 2 * progress)
        x = .2 + .15 * smooth if time <= 1.5 else .35 + .17 * smooth
        found = [{"id": "0:0", "box": {"x": x, "y": .2, "width": .10, "height": .25}}]
        samples.append({"source_us": time_us, "subjects": [] if time == 1.75 else found})
    geometry = ProxyGeometry(source_width=320, source_height=180, source_sar=Rational(numerator=1, denominator=1),
        rotation_degrees=0, scaled_width=320, scaled_height=180, offset_x=0, offset_y=70)
    spec = ExportSpec(duration_us=4_100_000)
    layout, = plan_clip([{"source": {"start_us": 0, "end_us": 4_100_000}, "samples": samples}], geometry, spec, [])
    assert layout["reason"] == "sustained_subject_motion"
    points = {key["time_us"]: key["x"] for key in layout["crop"]}
    assert [time for time in points if 1_500_000 <= time <= 2_000_000] == [1_500_000, 2_000_000]
    assert points[0] < points[1_500_000] == points[2_000_000] < points[4_000_000]


@pytest.mark.parametrize("mode", ["localized", "ambiguous", "gesture", "flash", "uncited"])
def test_cited_screen_change_in_decoded_portrait(repo, tmp_path, monkeypatch, mode):
    path = tmp_path / "screen-source.mp4"
    screen_source(path, mode)
    assets = AssetService(repo)
    asset = assets.import_source_path(path)
    _, record, proxy, proxy_path, frame_map = ShotService(repo).create(asset)
    assert not record.cuts and not record.uncertain
    monkeypatch.setattr("app.media.subject_tracking.haar_boxes", subjects)
    cut = Interval(start_us=400_000, end_us=3_600_000)
    line = {"ref": "reading", "source": {"start_us": 1_740_000, "end_us": 2_200_000}}
    if mode == "uncited":
        line["source"] = {"start_us": 800_000, "end_us": 1_100_000}
    observations, = observe_cuts(proxy_path, proxy, frame_map, record, [cut], citations=[[line]])
    shot, = observations
    spec = ExportSpec(width=270, height=480, duration_us=cut.end_us - cut.start_us)
    layout, = plan_clip(observations, proxy.geometry, spec, record.uncertain)
    reason = {
        "localized": "steady_screen_result", "ambiguous": "unresolved_visual_change",
        "gesture": "unresolved_visual_change", "flash": "steady_subjects", "uncited": "steady_subjects",
    }[mode]
    assert layout["reason"] == reason and layout["source"] == cut.model_dump()
    if mode == "localized":
        region, = shot["regions"]
        assert (region["role"], region["origin"], region["confidence"]) == (
            "screen_result", "persistent_panel_change", "supported")
        assert region["citation_refs"] == ["reading"]
        assert region["transition"]["earliest_us"] <= 2_000_000 <= region["transition"]["latest_us"]
        assert 2_000_000 <= region["source"]["start_us"] < region["source"]["end_us"] <= cut.end_us
        box, panel = region["box"], region["panel"]
        assert panel["x"] == pytest.approx(130 / 320, abs=.02)
        assert panel["y"] == pytest.approx(18 / 180, abs=.02)
        assert box["x"] <= 259 / 320 and box["x"] + box["width"] >= 284 / 320
        assert box["y"] <= 64 / 180 and box["y"] + box["height"] >= 113 / 180
        key, = layout["crop"]
        assert key["x"] <= box["x"] and box["x"] + box["width"] <= key["x"] + key["width"]
    else:
        assert "regions" not in shot
        assert layout["framing"] == ("fit" if mode in {"ambiguous", "gesture"} else "manual")
    if mode in {"flash", "uncited"}:
        return
    _, retained = assets.resolve(asset.id)
    output = repo.store.root / "clips" / "screen-portrait.mp4"
    render_source(str(retained), str(output), spec, source_start_us=cut.start_us, shot_layouts=[layout])
    validate_media(output, required=("video", "audio"))
    capture = cv2.VideoCapture(str(output), cv2.CAP_FFMPEG)
    frames = []
    try:
        while (decoded := capture.read())[0]:
            b, g, r = cv2.split(decoded[1])
            green = cv2.countNonZero(((g > 170) & (r < 100) & (b < 100)).astype(np.uint8))
            red = cv2.countNonZero(((r > 170) & (g < 100) & (b < 100)).astype(np.uint8))
            yellow = cv2.countNonZero(((r > 170) & (g > 170) & (b < 100)).astype(np.uint8))
            frames.append({"green_pixels": green, "presenter": red > 100, "other_change": yellow > 100})
    finally:
        capture.release()
    assert len(frames) == spec.frame_count
    assert frames[0]["green_pixels"] > 75
    assert frames[-1]["green_pixels"] > frames[0]["green_pixels"] * 3
    assert all(frame["presenter"] == (mode != "localized") for frame in frames)
    if mode == "ambiguous":
        assert not frames[0]["other_change"] and frames[-1]["other_change"]
    (tmp_path / output.name).write_bytes(output.read_bytes())
    (tmp_path / "screen-evidence.json").write_text(json.dumps({"mode": mode, "source_sha256": asset.sha256,
        "portrait_sha256": sha256_file(output), "layouts": [layout], "observations": observations, "frames": frames},
        indent=2), encoding="utf-8")


def test_screen_result_is_captured_by_worker_with_older_composition_supported(repo, tmp_path, monkeypatch):
    import main
    from app.storage.playback_service import PlaybackService
    from test_playback import decoded

    path = tmp_path / "screen-worker-source.mp4"
    screen_source(path, "localized", digit_offset=51)
    monkeypatch.setenv("CLIPR_SHOT_FRAMING_ENABLED", "true")
    get_settings.cache_clear()
    asset = AssetService(repo).import_source_path(path)
    monkeypatch.setattr(AssetService, "import_youtube", lambda self, url: asset)
    speech = FakeProvider(long_payload([(.4, 3.6, SCREEN_LINE)]))
    monkeypatch.setattr("app.storage.speech_service.GroqTranscriptionProvider", lambda: speech)
    monkeypatch.setattr(main, "settings", get_settings())
    monkeypatch.setattr("app.media.subject_tracking.haar_boxes", subjects)
    monkeypatch.setattr("app.providers.text_generation.get_genai_client", model(anchor=SCREEN_LINE))

    def check(repository, job_id, *, old, clearance=False):
        worker = Worker(repository)
        job = finish(worker, job_id)
        results = worker.queue.results(job_id)
        assert job.state == "completed", results
        evidence = results["render"].data["shot_analysis"]
        clip, = evidence["clips"]
        shot, = clip["shots"]
        layout, = clip["layouts"]
        versions = worker.queue.plan_for(job_id).versions
        if old:
            assert (versions["shot_regions"], versions["shot_composition"]) == ("shot-regions-v1", "shot-portrait-v2")
            assert "regions" not in shot and layout["reason"] == "steady_subjects"
        else:
            assert (versions["shot_regions"], versions["shot_composition"]) == ("shot-regions-v2", "shot-portrait-v3")
            region, = shot["regions"]
            assert region["citation_refs"] == [citation["ref"] for citation in clip["citations"]]
            assert layout["reason"] == "steady_screen_result"
        asset_id, = job.artifact_ids
        playback_path = f"/api/v1/jobs/{job.id}/outputs/{asset_id}/playback"
        playback = client.get(f"{playback_path}?revision={job.revision}")
        assert playback.status_code == 200
        recipe = playback.json()["sequence"]
        item, = recipe["items"]
        assert item["crop"] == layout["crop"]
        audio, = recipe["audio"]
        assert audio["source"] == item["source"] == {"start_us": 400_000, "end_us": 3_600_000}
        _, output = AssetService(repository).resolve(asset_id)
        validate_media(output, required=("video", "audio"))
        saved = None
        if clearance:
            assert versions["shot_caption_clearance"] == "shot-caption-clearance-v1"
            assert layout["caption_regions"][0]["box"] == region["box"]
            draft = client.post(playback_path, json={"revision": job.revision})
            assert draft.status_code == 200, draft.json()
            manifest = draft.json()
            assert manifest["recipe_hash"] == playback.json()["recipe_hash"]
            clean, captioned = (manifest[key] for key in ("clean_asset_id", "captioned_asset_id"))
            assert len({clean, captioned, asset_id}) == 3
            assert np.array_equal(decoded(repo, clean, audio=True), decoded(repo, captioned, audio=True))
            assert np.array_equal(decoded(repo, asset_id, audio=True), decoded(repo, captioned, audio=True))
            content_path = f"/api/v1/assets/{asset_id}/content"
            preview, download = client.get(f"{content_path}?inline=true"), client.get(content_path)
            assert preview.content == download.content == output.read_bytes()
            assert preview.headers["content-disposition"].startswith("inline")
            assert download.headers["content-disposition"].startswith("attachment")
            reopened = Database(repo.store.root)
            try:
                ready = PlaybackService(Repository(reopened)).prepare(job.id, asset_id, job.revision)
                assert ready.model_dump(mode="json") == manifest
                with reopened.engine.connect() as connection:
                    assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0019"
            finally:
                reopened.close()
            saved = {"manifest": manifest, "preview_assets": {key: sha256_file(AssetService(repo).resolve(aid)[1])
                        for key, aid in [("clean", clean), ("captioned", captioned), ("exact", asset_id)]}}
        else:
            assert "caption_regions" not in layout and "shot_caption_clearance" not in versions
        return {"versions": versions, "evidence": evidence, "sha256": sha256_file(output),
                "selection_input_hash": results["selection"].data["selection_input_hash"], "playback": saved}

    with TestClient(main.app) as client:
        saved = saved_job(client, max_clips=1)["id"]
        current = check(repo, saved, old=False, clearance=True)
        monkeypatch.setattr("app.storage.job_service.workflow_versions",
                            lambda workflow, settings: workflow_versions(workflow, settings, shot_caption_clearance=False))
        previous = client.post("/process", json={"youtube_url": URL, "max_clips": 1})
        assert previous.status_code == 200
        prior = check(repo, previous.json()["job_id"], old=False)
        monkeypatch.setattr("app.storage.job_service.workflow_versions",
                            lambda workflow, settings: workflow_versions(workflow, settings, screen_regions=False))
        legacy = client.post("/process", json={"youtube_url": URL, "max_clips": 1},
                             headers={"X-Clipr-Client-ID": "phase8-legacy"})
        assert legacy.status_code == 200
        reopened = Database(repo.store.root)
        try:
            old = check(Repository(reopened), legacy.json()["job_id"], old=True)
        finally:
            reopened.close()
    assert current["selection_input_hash"] == prior["selection_input_hash"] == old["selection_input_hash"]
    assert current["evidence"]["shot_map_asset_id"] == prior["evidence"]["shot_map_asset_id"] == old["evidence"]["shot_map_asset_id"]
    assert len({current["sha256"], prior["sha256"], old["sha256"]}) == 3
    assert len(speech.calls) == 1
    (tmp_path / "screen-worker-evidence.json").write_text(json.dumps({"current": current, "previous": prior, "old": old},
        indent=2), encoding="utf-8")


def test_rapid_montage_switches_each_decoded_portrait_shot(repo, tmp_path, monkeypatch):
    path = tmp_path / "rapid-montage.mp4"
    cutaway = "between(n,3,5)+between(n,9,11)"
    picture = ",".join([
        "drawbox=x=14:y=20:w=32:h=50:color=red:t=fill",
        f"drawbox=x=0:y=0:w=iw:h=ih:color=0x9c6430:t=fill:enable='{cutaway}'",
        f"drawbox=x=114:y=20:w=32:h=50:color=lime:t=fill:enable='{cutaway}'",
    ])
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=0x203060:s=160x90:r=25:d=0.6",
        "-vf", picture, "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", str(path)], timeout=30)
    asset = AssetService(repo).import_source_path(path)
    _, record, proxy, proxy_path, frame_map = ShotService(repo).create(asset)
    assert [cut.source_us for cut in record.cuts] == [120_000, 240_000, 360_000, 480_000]
    monkeypatch.setattr("app.media.subject_tracking.haar_boxes", subjects)
    cut = Interval(start_us=0, end_us=600_000)
    observations, = observe_cuts(proxy_path, proxy, frame_map, record, [cut])
    spec = ExportSpec(width=144, height=256, duration_us=cut.end_us)
    layouts = plan_clip(observations, proxy.geometry, spec, record.uncertain)
    _, retained = AssetService(repo).resolve(asset.id)
    output = repo.store.root / "clips" / "montage-portrait.mp4"
    render_source(str(retained), str(output), spec, shot_layouts=layouts)
    capture = cv2.VideoCapture(str(output), cv2.CAP_FFMPEG)
    frames = []
    try:
        while (frame := capture.read())[0]:
            box, = subjects(frame[1])
            assert box.width > .5
            b, g, r = cv2.split(frame[1])
            frames.append(bool(np.any((g > 170) & (r < 100) & (b < 100))))
    finally:
        capture.release()
    assert frames == [False] * 4 + [True] * 4 + [False] * 3 + [True] * 4 + [False] * 3
