"""Two required regions, synchronized pictures and captured caption clearance."""
import json
from contextlib import closing
from fractions import Fraction
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.settings import get_settings
from app.domain.base import Rational, new_id
from app.domain.export import ExportSpec
from app.domain.hashing import dependency_hashes
from app.domain.records import JobRequest, ProjectCreate
from app.domain.timeline import CaptionStyle, CropKeyframe, EditSnapshot, FramingPanel, Interval, ProtectedArea, Sequence, SequenceItem
from app.media.arcade_split import source_panel_height
from app.media.ass_captions import layout_group
from app.media.captions import track_from_entries
from app.media.errors import MediaError
from app.media.export import render_source
from app.media.framing import panel_geometry, project_protected_area
from app.media.preview import preview_spec, render_preview
from app.media.probe import MediaStream, validate_media
from app.media.render_capture import capture_renders, path_key
from app.media.shot_framing import plan_clip
from app.media.subject_tracking import observe_cuts
from app.storage.asset_service import AssetService, sha256_file
from app.storage.database import Database
from app.storage.playback_service import PlaybackService
from app.storage.repository import Repository
from app.storage.shot_service import ShotService
from app.worker.contracts import StageOutput, WorkPlan
from app.worker.queue import JobQueue
from app.worker.runtime import Worker
from app.worker.versions import workflow_versions
from app.worker.workflows import publish_creation
from test_dialogue_discovery import long_payload
from test_dialogue_ranking import saved_job
from test_playback import decoded
from test_shot_analysis import URL, model
from test_speech import FakeProvider
from test_worker import finish, repo
from tools.generate_shot_fixture import two_face_source

LINE = "Watch both reactions happen together."
SOURCE = {"start_us": 400_000, "end_us": 3_600_000}


def marker_bounds(mask):
    # Compression near another marker can create scattered pixels of this
    # color. Keep the connected rectangle, rather than unioning that noise.
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.boundingRect(max(contours, key=cv2.contourArea)) if contours else (0, 0, 0, 0)


def supplied_faces(image):
    blue, green, red = cv2.split(image)
    height, width = image.shape[:2]
    result = []
    for mask in ((red > 170) & (green < 100) & (blue < 100), (green > 170) & (red < 100) & (blue < 100)):
        x, y, w, h = marker_bounds(mask)
        if w and h:
            result.append(CropKeyframe(time_us=0, x=x / width, y=y / height, width=w / width, height=h / height))
    return result


def frame_marks(image):
    blue, green, red = cv2.split(image)
    masks = [(red > 170) & (green < 100) & (blue < 100), (green > 170) & (red < 100) & (blue < 100)]
    faces = [marker_bounds(mask) for mask in masks]
    caption = ((blue > 125) & (red > 125) & (green < 100)) | ((blue > 180) & (red > 180) & (green > 180))
    # The word being spoken is yellow, like the marker inside the first face. The marker's own size tells them apart there.
    spoken = (red > 180) & (green > 150) & (blue < 100)
    for x, y, w, h in faces:
        spoken[y:y + h, x:x + w] = False
    reactions = [(red > 160) & (green > 150) & (blue < 80), (blue > 150) & (green > 150) & (red < 100)]
    return {"faces": faces,
        "face_pixels": [int(np.count_nonzero(mask[y:y + h, x:x + w]))
                        for mask, (x, y, w, h) in zip(masks, faces, strict=True)],
        "reactions": [int(np.count_nonzero(mask[y:y + h, x:x + w]))
                      for mask, (x, y, w, h) in zip(reactions, faces, strict=True)],
        "caption": cv2.boundingRect((caption | spoken).astype(np.uint8))}


def marked_frames(path, *, gameplay=False):
    """Find the faces, reactions and caption. Footage below the video has the same colors, so leave it out."""
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    frames = []
    try:
        while (result := capture.read())[0]:
            image = result[1]
            frames.append(frame_marks(image[:source_panel_height(image.shape[0])] if gameplay else image))
    finally:
        capture.release()
    return frames


def overlaps(left, right):
    x, y, w, h = left
    a, b, c, d = right
    return w > 0 and h > 0 and c > 0 and d > 0 and x < a + c and a < x + w and y < b + d and b < y + h


def test_caption_marks_notice_a_word_over_a_face():
    image = np.full((1152, 1080, 3), (96, 48, 32), np.uint8)
    cv2.rectangle(image, (148, 112), (331, 345), (0, 0, 255), -1)
    cv2.rectangle(image, (766, 810), (939, 1031), (0, 255, 0), -1)
    clear, covered, beside = image.copy(), image.copy(), image.copy()
    cv2.putText(clear, "BOTH", (300, 640), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 230, 255), 20)
    cv2.putText(covered, "BOTH", (150, 260), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 230, 255), 20)
    cv2.putText(beside, "BOTH", (700, 960), cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 20)
    marks = frame_marks(clear)
    assert marks["caption"][2] > 250 and not any(overlaps(face, marks["caption"]) for face in marks["faces"])
    assert marks["reactions"] == [0, 0]
    assert frame_marks(covered)["reactions"][0] > 0
    marks = frame_marks(beside)
    assert any(overlaps(face, marks["caption"]) for face in marks["faces"])


def source_geometry():
    return SimpleNamespace(source_width=640, source_height=360, source_sar=Rational(numerator=1, denominator=1), rotation_degrees=0)


def shot_with_faces(boxes):
    return {"source": SOURCE, "samples": [{"source_us": time_us,
        "subjects": [{"id": f"0:{index}", "box": box} for index, box in enumerate(boxes)]}
        for time_us in [*range(400_000, 3_600_000, 250_000), 3_599_999]]}


@pytest.mark.parametrize("readable_fit", [False, True])
def test_composition_enlarges_distant_faces_only_when_fit_is_small(readable_fit):
    size = .16 if readable_fit else .08
    boxes = [{"x": x, "y": .35, "width": size, "height": .2} for x in (.06, .78)]
    spec = ExportSpec(width=540, height=960, duration_us=3_200_000)
    layout, = plan_clip([shot_with_faces(boxes)], source_geometry(), spec, [], multi_region=True, protect_screen_result=True)
    assert layout["framing"] == ("fit" if readable_fit else "panels")
    assert layout["composition_candidates"]["fit"]["readable"] == readable_fit
    assert len(layout["required_regions"]) == len(layout["caption_regions"]) == 2
    assert "review" not in layout
    older, = plan_clip([shot_with_faces(boxes)], source_geometry(), spec, [])
    assert older["framing"] == "fit" and "panels" not in older and "caption_regions" not in older


@pytest.mark.parametrize("uncertainty", ["crossing", "small_source", "third_face"])
def test_unreadable_fit_and_uncertain_panels_record_review_reason(uncertainty):
    size = .008 if uncertainty == "small_source" else .08
    boxes = [{"x": x, "y": .35, "width": size, "height": .2} for x in (.06, .84)]
    if uncertainty == "third_face":
        boxes.append({"x": .46, "y": .35, "width": .08, "height": .2})
    shot = shot_with_faces(boxes)
    if uncertainty == "crossing":
        shot["samples"][-1]["subjects"][0]["box"] = {**boxes[0], "x": .8}
        shot["samples"][-1]["subjects"][1]["box"] = {**boxes[1], "x": .1}
    spec = ExportSpec(width=540, height=960, duration_us=3_200_000)
    layout, = plan_clip([shot], source_geometry(), spec, [], multi_region=True, protect_screen_result=True)
    assert layout["framing"] == "fit" and "Review this shot" in layout["review"]
    assert not any(candidate["readable"] for candidate in layout["composition_candidates"].values())
    assert len(layout["caption_regions"]) == len(boxes)


def test_panel_contract_rejects_overlapping_destinations_and_preserves_older_serialization():
    span = Interval(start_us=0, end_us=1_000_000)
    crop = ProtectedArea(x=0, y=0, width=.3, height=.5)
    panels = [FramingPanel(crop=crop, destination=ProtectedArea(x=0, y=y, width=1, height=.4)) for y in (0, .6)]
    arguments = dict(id=new_id(), asset_id=new_id(), source=span, timeline=span)
    item = SequenceItem(**arguments, framing="panels", panels=panels)
    assert SequenceItem.model_validate_json(item.model_dump_json()) == item
    with pytest.raises(ValidationError, match="must not overlap"):
        SequenceItem(**arguments, framing="panels", panels=[panels[0], panels[0]])
    with pytest.raises(ValidationError, match="one source interval"):
        SequenceItem(**{**arguments, "source": None}, framing="panels", panels=panels)
    with pytest.raises(ValidationError, match="synchronized framing"):
        SequenceItem(**arguments, framing="fit", panels=panels)
    previous = SequenceItem(**arguments, framing="fit").model_dump(mode="json")
    assert "panels" not in previous and "framing_review" not in previous
    assert "crop" in previous


def test_panel_region_projection_matches_rotated_anamorphic_source_and_rejects_clipping():
    video = MediaStream(index=0, kind="video", codec="h264", start_us=0, duration_us=1_000_000,
        width=320, height=180, rotation=90, sample_aspect_ratio=Fraction(2))
    spec = ExportSpec(width=360, height=640, duration_us=1_000_000)
    destination = ProtectedArea(x=0, y=.6, width=1, height=.4)
    crop = CropKeyframe(time_us=0, x=.2, y=.1, width=.6, height=.5)
    region = ProtectedArea(x=.3, y=.2, width=.1, height=.1)
    projected = project_protected_area(video, spec, "manual", [crop], region, destination=destination)
    target, x, y = panel_geometry(spec, destination)
    local = project_protected_area(video, target, "manual", [crop], region)
    assert projected.x == pytest.approx((x + local.x * target.width) / spec.width)
    assert projected.y == pytest.approx((y + local.y * target.height) / spec.height)
    assert projected.y >= .6 and projected.y + projected.height <= 1
    with pytest.raises(MediaError) as error:
        project_protected_area(video, spec, "manual", [crop], ProtectedArea(x=.7, y=.5, width=.2, height=.2), destination=destination)
    assert error.value.code == "protected_region_outside_crop"


def test_panel_crop_changes_render_dependencies_without_discarding_caption_words_or_selection():
    asset_id, item_id, sequence_id = new_id(), new_id(), new_id()
    span = Interval(start_us=0, end_us=1_000_000)
    panels = [FramingPanel(crop=ProtectedArea(x=x, y=.2, width=.3, height=.5),
        destination=ProtectedArea(x=0, y=y, width=1, height=.4)) for x, y in ((0, 0), (.7, .6))]
    sequence = Sequence(id=sequence_id, duration_us=1_000_000, items=[SequenceItem(id=item_id, asset_id=asset_id,
        source=span, timeline=span, framing="panels", panels=panels)])
    snapshot = EditSnapshot(asset_ids=[asset_id], sequences=[sequence])
    hashes = dependency_hashes(snapshot, {asset_id: "0" * 64}, language="en", profile="dialogue")
    edited = snapshot.model_copy(deep=True)
    edited.sequences[0].items[0].panels[0].crop.x = .05
    updated = dependency_hashes(edited, {asset_id: "0" * 64}, language="en", profile="dialogue")
    assert all(hashes[key] == updated[key] for key in ("transcription", "selection", f"captions:{sequence_id}"))
    assert all(hashes[key] != updated[key] for key in (f"framing:{sequence_id}", f"render:{sequence_id}"))


@pytest.mark.parametrize("cutaway", [False, True])
def test_decoded_panels_keep_both_regions_clear_and_react_on_shared_source_frame(repo, tmp_path, monkeypatch, cutaway):
    source = tmp_path / "two-face-source.mp4"
    two_face_source(source, cutaway=cutaway)
    asset = AssetService(repo).import_source_path(source)
    _, record, proxy, path, frame_map = ShotService(repo).create(asset)
    assert [cut.source_us for cut in record.cuts] == ([2_400_000] if cutaway else []) and not record.uncertain
    monkeypatch.setattr("app.media.subject_tracking.haar_boxes", supplied_faces)
    cut = Interval.model_validate(SOURCE)
    shots, = observe_cuts(path, proxy, frame_map, record, [cut], screen_regions=False)
    spec = ExportSpec(width=540, height=960, duration_us=3_200_000)
    layouts = plan_clip(shots, proxy.geometry, spec, record.uncertain, multi_region=True, protect_screen_result=True)
    assert all(layout["framing"] == "panels" and layout["reason"] == "steady_synchronized_subjects" for layout in layouts)
    track = track_from_entries([{"start": 1.4, "end": 2.2, "text": LINE}], spec.duration_us,
        style=CaptionStyle(background_color="#D000D0", background_opacity=1))
    assert len(layout_group(track.groups[0], track, spec.width, spec.height).lines) == 2
    names = ("fit", "clean", "exact", "exact-preview", "draft", "clean-draft")
    videos = {name: repo.store.root / "clips" / f"two-face-{name}.mp4" for name in names}
    previous = plan_clip(shots, proxy.geometry, spec, record.uncertain)
    render_source(source, videos["fit"], spec, source_start_us=cut.start_us, shot_layouts=previous, captions=track)
    render_source(source, videos["clean"], spec, source_start_us=cut.start_us, shot_layouts=layouts)
    with capture_renders() as records:
        render_source(source, videos["exact"], spec, source_start_us=cut.start_us, shot_layouts=layouts, captions=track)
    recipe = records[path_key(videos["exact"])]
    items = recipe["sequence"].items
    item = items[0]
    audio, = recipe["sequence"].audio
    assert audio.source == cut and audio.role == "original"
    assert [entry.source.model_dump() for entry in items] == [layout["source"] for layout in layouts]
    assert len(item.panels) == 2 and len(recipe["caption_exclusions"]) == 4 * len(items)
    for name, mode in (("exact-preview", "exact"), ("draft", "draft"), ("clean-draft", "draft")):
        render_preview(recipe["sequence"], recipe["paths"], videos[name], mode=mode, export_spec=spec,
            captions=None if name == "clean-draft" else track, caption_canvas=(spec.width, spec.height),
            caption_exclusions=() if name == "clean-draft" else recipe["caption_exclusions"])
    values = {name: marked_frames(video) for name, video in videos.items()}
    assert all(len(frames) == spec.frame_count for frames in values.values())
    reduced = preview_spec(spec, "draft")
    for name in ("exact", "draft", "exact-preview"):
        canvas = reduced if name == "draft" else spec
        frames = values[name]
        assert all(frame["reactions"] == [0, 0] for frame in frames[:48])
        assert all(all(count > 40 for count in frame["reactions"]) for frame in frames[48:])
        for frame in frames:
            for index, face in enumerate(frame["faces"]):
                panel = item.panels[index]
                target, x, y = panel_geometry(canvas, panel.destination)
                fx, fy, fw, fh = face
                assert x <= fx and fx + fw <= x + target.width and y <= fy and fy + fh <= y + target.height
                assert min(fw, fh) * 360 / canvas.width > 80
                assert not overlaps(face, frame["caption"])
        assert all(frame["caption"] == pytest.approx(frames[48]["caption"], abs=2) for frame in frames[42:66])
    for index in range(2):
        fit_width = values["fit"][0]["faces"][index][2] * 360 / spec.width
        assert 25 <= fit_width <= 31
        for frame in range(42, 66):
            assert values["exact"][frame]["face_pixels"][index] == pytest.approx(values["clean"][frame]["face_pixels"][index], rel=.02)
            assert values["draft"][frame]["face_pixels"][index] == pytest.approx(values["clean-draft"][frame]["face_pixels"][index], rel=.02)
        for entry, layout in zip(items, layouts, strict=True):
            region = ProtectedArea.model_validate(layout["required_regions"][index]["box"])
            panel = entry.panels[index]
            assert panel.crop.x <= region.x and region.x + region.width <= panel.crop.x + panel.crop.width
            assert panel.crop.y <= region.y and region.y + region.height <= panel.crop.y + panel.crop.height
            original = ProtectedArea(x=(40 if index == 0 else 550) / 640, y=130 / 360, width=50 / 640, height=64 / 360)
            assert panel.crop.x <= original.x and original.x + original.width <= panel.crop.x + panel.crop.width
            assert panel.crop.y <= original.y and original.y + original.height <= panel.crop.y + panel.crop.height
    assert videos["exact-preview"].read_bytes() == videos["exact"].read_bytes()
    obstructed = track.model_copy(update={"protected_areas": [ProtectedArea(x=0, y=0, width=1, height=1)]})
    with pytest.raises(MediaError) as error:
        render_source(source, repo.store.root / "clips" / "two-face-no-band.mp4", spec,
                      source_start_us=cut.start_us, shot_layouts=layouts, captions=obstructed)
    assert error.value.code == "caption_safe_area_unavailable"
    assert not (repo.store.root / "clips" / "two-face-no-band.mp4").exists()
    for name, video in videos.items():
        (tmp_path / video.name).write_bytes(video.read_bytes())
    report = {"cutaway": cutaway, "source": SOURCE, "source_sha256": asset.sha256, "layouts": layouts,
        "exclusions": [area.model_dump() for area in recipe["caption_exclusions"]], "frames": values,
        "output_sha256": {video.name: sha256_file(video) for video in videos.values()}}
    (tmp_path / "panel-evidence.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def test_framing_review_is_saved_and_shown_after_restart(repo, tmp_path):
    source = tmp_path / "review-source.mp4"
    two_face_source(source)
    asset = AssetService(repo).import_source_path(source)
    boxes = [ProtectedArea(x=x / 640, y=130 / 360, width=50 / 640, height=64 / 360).model_dump() for x in (40, 550)]
    shot = shot_with_faces(boxes)
    # Correct pixel boxes but inconsistent identities prevent a stable split.
    shot["samples"][-1]["subjects"][0]["box"] = boxes[1]
    shot["samples"][-1]["subjects"][1]["box"] = boxes[0]
    spec = ExportSpec(width=270, height=480, duration_us=3_200_000)
    layout, = plan_clip([shot], source_geometry(), spec, [], multi_region=True, protect_screen_result=True)
    assert layout["framing"] == "fit" and "review" in layout
    project = repo.create_project(ProjectCreate(name="Framing review recovery", kind="clips"))
    revision = repo.save(project.id, 1, EditSnapshot(asset_ids=[asset.id]))
    job = JobQueue(repo).submit(JobRequest(project_id=project.id, revision=revision.revision,
        kind="clip_extraction", idempotency_key="framing-review"), WorkPlan(workflow="clip_extraction", stages=["render"]))
    track = track_from_entries([{"start": 1.4, "end": 2.2, "text": LINE}], spec.duration_us)

    def render(context):
        output = repo.store.root / "clips" / f"{new_id()}.mp4"
        with capture_renders() as records:
            context.render_recipes = records
            render_source(AssetService(repo).resolve(asset.id)[1], output, spec,
                          source_start_us=SOURCE["start_us"], shot_layouts=[layout], captions=track)
            published = publish_creation(context, str(output), "clip", 1)
        return StageOutput(artifact_ids=[published.id])

    worker = Worker(repo, handler=render)
    try:
        assert worker.run_once()
    finally:
        worker.queue.forget_worker(worker.worker_id)
    completed = repo.get_job(job.id)
    assert completed.state == "completed"
    output_id, = completed.artifact_ids
    manifest = PlaybackService(repo).read(job.id, output_id, job.revision)
    assert manifest.sequence.items[0].framing_review == layout["review"]
    assert layout["review"] in manifest.warnings
    with closing(Database(repo.store.root)) as reopened:
        recovered = PlaybackService(Repository(reopened)).read(job.id, output_id, job.revision)
        assert recovered.model_dump(mode="json") == manifest.model_dump(mode="json")
    assert sha256_file(source) == asset.sha256
    (tmp_path / "panel-review-evidence.json").write_text(json.dumps({"layout": layout,
        "manifest": manifest.model_dump(mode="json"), "source_sha256": asset.sha256,
        "output_sha256": sha256_file(AssetService(repo).resolve(output_id)[1])}, indent=2), encoding="utf-8")


def test_worker_captures_panels_for_both_routes_and_reuses_older_fit_after_restart(repo, tmp_path, monkeypatch):
    import main

    source = tmp_path / "two-face-worker-source.mp4"
    two_face_source(source)
    monkeypatch.setenv("CLIPR_SHOT_FRAMING_ENABLED", "true")
    monkeypatch.setenv("CLIPR_CLIP_EVEN_LOUDNESS", "false")  # The sound is compared with the source.
    get_settings.cache_clear()
    asset = AssetService(repo).import_source_path(source)
    monkeypatch.setattr(AssetService, "import_youtube", lambda self, url: asset)
    speech = FakeProvider(long_payload([(.4, 3.6, LINE)]))
    monkeypatch.setattr("app.storage.speech_service.GroqTranscriptionProvider", lambda: speech)
    monkeypatch.setattr(main, "settings", get_settings())
    monkeypatch.setattr("app.media.subject_tracking.haar_boxes", supplied_faces)
    monkeypatch.setattr("app.providers.text_generation.get_genai_client", model(anchor=LINE))

    def check(repository, job_id, *, older=False):
        worker = Worker(repository)
        job = finish(worker, job_id)
        results = worker.queue.results(job_id)
        assert job.state == "completed", results
        versions = worker.queue.plan_for(job_id).versions
        assert ("shot_panels" in versions) != older
        evidence = results["render"].data["shot_analysis"]
        layout, = evidence["clips"][0]["layouts"]
        assert layout["framing"] == ("fit" if older else "panels")
        asset_id, = job.artifact_ids
        base = f"/api/v1/jobs/{job.id}/outputs/{asset_id}/playback"
        playback = client.get(f"{base}?revision={job.revision}")
        assert playback.status_code == 200
        manifest = playback.json()
        item, = manifest["sequence"]["items"]
        audio, = manifest["sequence"]["audio"]
        assert item["source"] == audio["source"] == SOURCE and audio["gain"] == 1
        assert ("panels" in item) != older
        _, output = AssetService(repository).resolve(asset_id)
        media = validate_media(output, required=("video", "audio"))
        assert (media.video.width, media.video.height, media.video.frame_rate) == (1080, 1920, 30)
        content = f"/api/v1/assets/{asset_id}/content"
        preview, download = client.get(f"{content}?inline=true"), client.get(content)
        assert preview.content == download.content == output.read_bytes()
        assert download.headers["content-disposition"].startswith("attachment")
        prepared = None
        if not older:
            ready = client.post(base, json={"revision": job.revision})
            assert ready.status_code == 200, ready.json()
            prepared = ready.json()
            clean, captioned = prepared["clean_asset_id"], prepared["captioned_asset_id"]
            assert np.array_equal(decoded(repository, clean, audio=True), decoded(repository, captioned, audio=True))
            sound = decoded(repository, asset_id, audio=True)
            assert np.array_equal(sound, decoded(repository, captioned, audio=True))
            source_sound = decoded(repository, asset.id, audio=True)
            for start, end, frequency in ((1.3, 1.5, 440), (1.7, 1.9, 660)):
                window = sound[round(start * 48_000):round(end * 48_000)]
                frequencies = np.fft.rfftfreq(len(window), 1 / 48_000)
                dominant = frequencies[np.argmax(np.abs(np.fft.rfft(window)))]
                assert dominant == pytest.approx(frequency, abs=5)
                original = source_sound[round((start + .4) * 48_000):round((end + .4) * 48_000)]
                assert np.sqrt(np.mean(window ** 2)) == pytest.approx(np.sqrt(np.mean(original ** 2)), rel=.02)
            frames = {key: marked_frames(AssetService(repository).resolve(aid)[1], gameplay=True)
                      for key, aid in (("draft", captioned), ("exact", asset_id))}
            for name, values in frames.items():
                assert len(values) == 96
                assert all(frame["reactions"] == [0, 0] for frame in values[:48])
                assert all(all(count > 40 for count in frame["reactions"]) for frame in values[48:])
                assert all(not overlaps(face, frame["caption"]) for frame in values for face in frame["faces"])
                # Caption text was really found, and none of it lies on the yellow marker's face.
                assert sum(frame["caption"][2] > frame["faces"][0][2] for frame in values) > 48
                markers = [frame["reactions"][0] for frame in values[48:]]
                assert max(markers) <= 1.1 * min(markers)
            with closing(Database(repository.store.root)) as reopened:
                recovered = PlaybackService(Repository(reopened)).prepare(job.id, asset_id, job.revision)
                assert recovered.model_dump(mode="json") == prepared
        return {"job_id": job.id, "project_id": job.project_id, "revision": job.revision, "output_asset_id": asset_id,
            "versions": versions, "evidence": evidence, "playback": prepared, "output_sha256": sha256_file(output),
            "selection_input_hash": results["selection"].data["selection_input_hash"]}

    with TestClient(main.app) as client:
        first = check(repo, saved_job(client, max_clips=1)["id"])
        def rescan(*args):
            pytest.fail("Restarted jobs must reuse the validated source shot map")
        monkeypatch.setattr(ShotService, "_create", rescan)
        with closing(Database(repo.store.root)) as reopened:
            response = client.post("/process", json={"youtube_url": URL, "max_clips": 1})
            assert response.status_code == 200
            second = check(Repository(reopened), response.json()["job_id"])
        monkeypatch.setattr("app.storage.job_service.workflow_versions",
                            lambda workflow, settings: workflow_versions(workflow, settings, shot_panels=False))
        response = client.post("/process", json={"youtube_url": URL, "max_clips": 1},
                               headers={"X-Clipr-Client-ID": "phase8-previous-panels"})
        assert response.status_code == 200
        with closing(Database(repo.store.root)) as reopened:
            older = check(Repository(reopened), response.json()["job_id"], older=True)
    assert first["selection_input_hash"] == second["selection_input_hash"] == older["selection_input_hash"]
    assert first["evidence"]["shot_map_asset_id"] == second["evidence"]["shot_map_asset_id"] == older["evidence"]["shot_map_asset_id"]
    assert first["output_sha256"] == second["output_sha256"] != older["output_sha256"]
    assert len(speech.calls) == 1 and sha256_file(source) == asset.sha256
    (tmp_path / "panel-worker-evidence.json").write_text(json.dumps({"source_sha256": asset.sha256,
        "jobs": [first, second, older], "restart_reused_map": True}, indent=2), encoding="utf-8")
