"""Captured shot edits, timed words, restart, immutable siblings and decoded exports."""
from contextlib import closing
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.settings import get_settings
from app.domain.base import Rational, new_id
from app.domain.captions import CaptionTrack, TimedCaptionArea
from app.domain.drafts import DraftSave
from app.domain.export import ExportSpec
from app.domain.framing import FramingSave
from app.domain.hashing import dependency_hashes, digest
from app.domain.preview import PreviewRequest
from app.domain.records import JobRequest, ProjectCreate
from app.domain.timeline import CaptionStyle, CropKeyframe, EditSnapshot, FramingOverride, FramingRegion, Interval, ProtectedArea, Sequence, SequenceItem
from app.media.ass_captions import layout_group, render_ass, render_srt
from app.media.arcade_split import LEGACY_ID
from app.media.captions import track_from_entries, track_from_sequence
from app.media.errors import MediaError
from app.media.export import render_sequence, render_source
from app.media.framing_regions import crop_at, project_sequence_regions
from app.media.probe import probe_media
from app.media.render_capture import capture_renders
from app.media.shot_framing import plan_clip
from app.media.subject_tracking import observe_cuts
from app.storage.asset_service import AssetService, sha256_file
from app.storage.database import Database
from app.storage.draft_service import DraftService
from app.storage.framing_service import FramingService
from app.storage.job_service import JobService
from app.storage.playback_service import PlaybackService
from app.storage.preview_service import PreviewService
from app.storage.repository import Repository, StoreError
from app.storage.shot_service import ShotService
from app.worker.contracts import StageOutput, WorkPlan
from app.worker.queue import JobQueue
from app.worker.runtime import Worker
from app.worker.workflows import publish_creation
from test_playback import decoded
from test_shot_analysis import URL
from test_shot_analysis import model
from test_shot_panels import LINE, marked_frames, overlaps, supplied_faces
from test_dialogue_discovery import long_payload
from test_dialogue_ranking import saved_job
from test_speech import FakeProvider
from test_worker import finish, repo
from tools.generate_shot_fixture import two_face_source


@pytest.fixture
def framing_job(repo, tmp_path, monkeypatch, request):
    import main
    monkeypatch.setattr(main, "settings", get_settings())
    source = tmp_path / "manual-source.mp4"
    two_face_source(source, cutaway=True)
    asset = AssetService(repo).import_source_path(source)
    monkeypatch.setattr("app.media.subject_tracking.haar_boxes", supplied_faces)
    project = repo.create_project(ProjectCreate(name="Two clips to correct", kind="clips"))
    DraftService(repo).save(project.id, DraftSave(expected_revision=1, save_id=new_id(), name=project.name,
                                                draft={"kind": "clips", "url": URL}))
    revision = repo.save(project.id, 2, add_asset=asset.id)
    job = JobQueue(repo).submit(JobRequest(project_id=project.id, revision=revision.revision,
        kind="clip_extraction", idempotency_key="manual-two-clips"),
        WorkPlan(workflow="clip_extraction", parameters={"source_asset_id": asset.id}, stages=["render"]))
    spans = [Interval(start_us=400_000, end_us=3_600_000), Interval(start_us=800_000, end_us=3_200_000)]
    map_id, record, proxy, path, frame_map = ShotService(repo).create(asset)
    observations = observe_cuts(path, proxy, frame_map, record, spans)
    clip_data, evidence = [], []
    with_captions = getattr(request, "param", {}).get("captions", True)
    legacy = getattr(request, "param", {}).get("legacy", False)

    def render(context):
        for number, (span, shots) in enumerate(zip(spans, observations, strict=True), 1):
            spec = ExportSpec(width=270 if legacy else 1080, height=480 if legacy else 1920, duration_us=span.end_us - span.start_us)
            layouts = plan_clip(shots, proxy.geometry, spec, record.uncertain, multi_region=True, protect_screen_result=True)
            assert len(layouts) == 2 and all(layout["framing"] == "panels" for layout in layouts), layouts
            words = [{"id": digest({"fixture-word": index})[:32], "word": word,
                      "start_us": 1_600_000 + index * 200_000, "end_us": 1_800_000 + index * 200_000}
                     for index, word in enumerate(LINE.split())]
            track = track_from_entries(words, spec.duration_us, source_start_us=span.start_us,
                style=CaptionStyle(words_per_cue=5, chars_per_line=24, highlight_color="#FF00FF"))
            output = repo.store.root / "clips" / f"{new_id()}.mp4"
            with capture_renders() as records:
                context.render_recipes = records
                render_source(AssetService(repo).resolve(asset.id)[1], output, spec,
                    source_start_us=span.start_us, shot_layouts=[] if legacy else layouts, captions=track if with_captions else None,
                    fit="cover" if legacy else "contain", crop_x="500" if legacy else None)
                published = publish_creation(context, str(output), "clip", number)
            cut_id = digest({"fixture-cut": number, "source": span.model_dump()})[:32]
            recommendation = {"cut_id": cut_id, "rank": number, "source": span.model_dump(),
                "opening": {"text": LINE}, "reason": "Both reactions are visible.", "evidence_quote": LINE, "uncertainty": []}
            clip_data.append({"asset_id": published.id, "clip_number": number, "title": "Shared reaction",
                "duration": spec.duration_us / 1_000_000, "viral_score": 0, "hook": LINE, "why_viral": recommendation["reason"],
                "recommendation": recommendation, "download_url": f"/download/clip/{job.id}/{number}"})
            evidence.append({"clip_number": number, "cut_id": cut_id, "shots": [] if legacy else shots, "layouts": [] if legacy else layouts})
        return StageOutput(artifact_ids=[clip["asset_id"] for clip in clip_data], data={"clips": clip_data,
            "shot_analysis": {"unavailable": "shot_scan_timeout"} if legacy else {"shot_map_asset_id": map_id, "clips": evidence}, "selection_input_hash": "a" * 64})

    failures = []
    def checked_render(context):
        try:
            return render(context)
        except Exception as error:
            failures.append((type(error).__name__, str(error)))
            raise
    worker = Worker(repo, handler=checked_render)
    try:
        assert worker.run_once() and repo.get_job(job.id).state == "completed", failures
    finally:
        worker.queue.forget_worker(worker.worker_id)
    return job, clip_data, asset, source


def save_request(workspace, item, override, **changes):
    return FramingSave(revision=workspace.job_revision, expected_revision=workspace.current_revision,
        recipe_hash=workspace.recipe_hash, cut_id=workspace.cut_id, item_id=item.id,
        override=override, save_id=new_id(), **changes)


def test_corrected_shot_reopens_and_exports_with_sibling_and_earlier_playback_intact(repo, framing_job, tmp_path):
    import main
    job, clips, source_asset, source = framing_job
    first, sibling = clips
    service = FramingService(repo)
    before = repo.get_revision(job.project_id)
    job_before = repo.get_job(job.id)
    results_before = JobQueue(repo).results(job.id)
    original_playback = PlaybackService(repo).read(job.id, first["asset_id"], job.revision)
    original_bytes = AssetService(repo).resolve(first["asset_id"])[1].read_bytes()
    sibling_bytes = AssetService(repo).resolve(sibling["asset_id"])[1].read_bytes()
    workspace = service.read(job.id, first["asset_id"], job.revision, first["recommendation"]["cut_id"])
    assert not workspace.saved and len(workspace.sequence.items) == 2
    first_shot, second_shot = workspace.sequence.items
    required = FramingRegion(timeline=Interval(start_us=1_000_000, end_us=2_000_000),
        box=ProtectedArea(x=.83, y=.32, width=.09, height=.23))
    override = FramingOverride(mode="manual", crop=[CropKeyframe(time_us=0, x=.68, y=.32, width=.32, height=.68)], regions=[required])
    unsafe = override.model_copy(update={"crop": [CropKeyframe(time_us=0, x=.68, y=0, width=.32, height=1)]})
    with pytest.raises(MediaError) as error:
        service.save(job.id, first["asset_id"], save_request(workspace, first_shot, unsafe))
    assert error.value.code == "caption_safe_area_unavailable" and repo.get_project(job.project_id).current_revision == before.revision
    request = save_request(workspace, first_shot, override)
    saved = service.save(job.id, first["asset_id"], request, client_id="manual-fixture")
    assert saved.edit_revision == before.revision + 1 and saved.saved
    assert saved.sequence.items[0].crop == override.crop
    assert saved.sequence.items[1] == second_shot
    assert saved.sequence.audio == original_playback.sequence.audio
    assert repo.get_revision(job.project_id, before.revision) == before
    # Lost acknowledgement recovers the exact saved revision, without another write.
    assert service.save(job.id, first["asset_id"], request, client_id="manual-fixture").edit_revision == saved.edit_revision
    snapshot = repo.get_revision(job.project_id).snapshot
    captions, _ = track_from_sequence(saved.sequence, snapshot.transcripts)
    assert [group.words for group in captions.groups] == [group.words for group in original_playback.captions.groups]
    automatic_snapshot = snapshot.model_copy(deep=True, update={"sequences": [saved.automatic_sequence]})
    asset_hashes = {aid: repo.get_asset(aid).sha256 for aid in snapshot.asset_ids}
    old_hashes = dependency_hashes(automatic_snapshot, asset_hashes, language="en", profile="general")
    new_hashes = dependency_hashes(snapshot, asset_hashes, language="en", profile="general")
    assert old_hashes[f"captions:{saved.sequence.id}"] == new_hashes[f"captions:{saved.sequence.id}"]
    assert old_hashes["transcription"] == new_hashes["transcription"] and old_hashes["selection"] == new_hashes["selection"]
    assert old_hashes[f"render:{saved.sequence.id}"] != new_hashes[f"render:{saved.sequence.id}"]
    previews = PreviewService(repo)
    preview_request = PreviewRequest(revision=saved.edit_revision, sequence_id=saved.sequence.id, mode="draft")
    draft = previews.create(job.project_id, preview_request)
    # Reopen SQLite, then export this exact edit with the durable worker.
    with closing(Database(repo.store.root)) as database:
        reopened = Repository(database)
        recovered = FramingService(reopened).read(job.id, first["asset_id"], job.revision, workspace.cut_id)
        assert recovered.sequence == saved.sequence and recovered.preview.id == draft.id
        assert PreviewService(reopened).create(job.project_id, preview_request).id == draft.id
        with TestClient(main.app) as client:
            path = f"/api/v1/jobs/{job.id}/outputs/{first['asset_id']}/framing"
            assert client.get(f"{path}?revision={job.revision}&cut_id={workspace.cut_id}").json()["sequence"] == saved.sequence.model_dump(mode="json")
            exact_request = preview_request.model_copy(update={"mode": "exact"})
            exact = previews.create(job.project_id, exact_request)
            *_, preset, input_hash = previews.prepare(job.project_id, exact_request, kind="export")
            legacy = repo.record_export(exact.model_copy(update={"id": new_id(), "kind": "export",
                "preview_mode": None, "preview_label": None, "preset_version": preset, "input_hash": input_hash}))
            assert "caption_sidecars" not in legacy.model_dump(mode="json")
            response = client.post(f"/api/v1/projects/{job.project_id}/exports", json={"revision": saved.edit_revision,
                "sequence_id": saved.sequence.id, "idempotency_key": "corrected-export"})
            assert response.status_code == 202, response.json()
            export_job = finish(Worker(reopened), response.json()["id"])
            assert export_job.state == "completed", export_job.errors
            exported = reopened.get_export(export_job.export_ids[0])
            download = client.get(f"/api/v1/exports/{exported.id}/content")
            assert download.status_code == 200 and download.content == AssetService(reopened).resolve(exported.asset_id)[1].read_bytes()
            assert exported.render_spec == exported.export_spec
            spec = exported.export_spec
            video = probe_media(source).require("video").video
            exclusions = [TimedCaptionArea(timeline=item.timeline, area=panel.destination)
                          for item in saved.sequence.items for panel in item.panels]
            exclusions.extend(project_sequence_regions(saved.sequence, spec, {source_asset.id: video}, captions))
            for format_name, expected in (("ass", render_ass(captions, spec.width, spec.height, exclusions=exclusions)),
                                          ("srt", render_srt(captions))):
                sidecar = client.get(f"/api/v1/exports/{exported.id}/captions/{format_name}")
                assert sidecar.status_code == 200 and sidecar.text.replace("\r\n", "\n") == expected
                assert f"clipr-r{saved.edit_revision}-{exported.id}.{format_name}" in sidecar.headers["content-disposition"]
                sidecar_id = getattr(exported.caption_sidecars, format_name)
                assert sidecar.content == AssetService(reopened).resolve(sidecar_id)[1].read_bytes()
            history = client.get(f"/api/v1/projects/{job.project_id}/jobs",
                params={"kind": "export", "sequence_id": saved.sequence.id}).json()
            assert [entry["id"] for entry in history] == [export_job.id]
            assert client.get(sibling["download_url"]).content == sibling_bytes
            assert client.get(first["download_url"]).content == original_bytes
            assert PlaybackService(reopened).read(job.id, first["asset_id"], job.revision) == original_playback
            assert exported.id != legacy.id
            assert client.get(f"/api/v1/exports/{legacy.id}/content").content == download.content
            assert client.get(f"/api/v1/exports/{legacy.id}/captions/srt").status_code == 404
            assert repo.get_asset(exact.asset_id).sha256 == repo.get_asset(exported.asset_id).sha256
    frames = marked_frames(AssetService(repo).resolve(exported.asset_id)[1])
    draft_frames = marked_frames(AssetService(repo).resolve(draft.asset_id)[1])
    assert len(frames) == len(draft_frames) == 96
    for values in (frames, draft_frames):
        assert values[48]["faces"][0][2] == 0 and values[48]["faces"][1][2] > 60
        assert values[60]["faces"][0][2] > 0 and values[60]["faces"][1][2] > 0
        assert all(not overlaps(face, frame["caption"]) for frame in values[42:66] for face in frame["faces"])
        # Highlight colors change the thresholded glyph edge by a pixel; the
        # actual cue band must hold through the cut.
        for coordinate in range(4):
            assert max(frame["caption"][coordinate] for frame in values[36:66]) - min(frame["caption"][coordinate] for frame in values[36:66]) <= 2
    assert np.array_equal(decoded(repo, draft.asset_id, audio=True), decoded(repo, exported.asset_id, audio=True))
    assert sha256_file(source) == source_asset.sha256 and repo.get_job(job.id) == job_before
    assert JobQueue(repo).results(job.id) == results_before
    # The second cut can materialize the same source words independently.
    sibling_workspace = service.read(job.id, sibling["asset_id"], job.revision, sibling["recommendation"]["cut_id"])
    service.save(job.id, sibling["asset_id"], save_request(sibling_workspace, sibling_workspace.sequence.items[0], None))
    assert len(repo.get_revision(job.project_id).snapshot.sequences) == 2
    assert service.read(job.id, first["asset_id"], job.revision, workspace.cut_id).sequence.items == saved.sequence.items
    later = previews.create_export(job.project_id, preview_request.model_copy(update={"revision": repo.get_project(job.project_id).current_revision}))
    assert later.id != exported.id and later.revision > exported.revision
    assert (later.asset_id, later.caption_sidecars) == (exported.asset_id, exported.caption_sidecars)
    report = {"job_id": job.id, "project_id": job.project_id, "revision": job.revision,
        "clips": clips, "source_asset_id": source_asset.id, "source_sha256": source_asset.sha256,
        "workspace": saved.model_dump(mode="json"), "draft": draft.model_dump(mode="json"),
        "export_job": export_job.model_dump(mode="json"), "export": exported.model_dump(mode="json"),
        "original_sha256": repo.get_asset(first["asset_id"]).sha256, "sibling_sha256": repo.get_asset(sibling["asset_id"]).sha256,
        "captions": captions.model_dump(mode="json"), "download_sha256": repo.get_asset(exported.asset_id).sha256,
        "frames": {"draft": draft_frames, "exact": frames}}
    (tmp_path / "manual-worker-evidence.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


@pytest.mark.parametrize("framing_job", [{"captions": False}], indirect=True)
def test_shot_binding_conflicts_modes_and_reset_are_revision_scoped(repo, framing_job):
    job, clips, asset, _ = framing_job
    first, sibling = clips
    service = FramingService(repo)
    workspace = service.read(job.id, first["asset_id"], job.revision, first["recommendation"]["cut_id"])
    item = workspace.sequence.items[0]
    request = save_request(workspace, item, FramingOverride(mode="fit"))
    with pytest.raises(StoreError) as error:
        service.save(job.id, sibling["asset_id"], request)
    assert error.value.code == "framing_cut_mismatch"
    for changes, code in (({"item_id": new_id()}, "framing_item_mismatch"), ({"recipe_hash": "b" * 64}, "framing_recipe_mismatch")):
        with pytest.raises(StoreError) as error:
            service.save(job.id, first["asset_id"], request.model_copy(update=changes))
        assert error.value.code == code
    saved = service.save(job.id, first["asset_id"], request)
    with pytest.raises(StoreError) as error:
        service.save(job.id, first["asset_id"], request.model_copy(update={"save_id": new_id()}))
    assert error.value.code == "revision_conflict"
    with pytest.raises(StoreError) as error:
        service.save(job.id, first["asset_id"], request.model_copy(update={"override": FramingOverride(mode="fill")}))
    assert error.value.code == "idempotency_conflict"
    subject = next(subject for subject in workspace.subjects if subject.item_id == item.id)
    locked = service.save(job.id, first["asset_id"], save_request(saved, item, FramingOverride(mode="subject", subject_id=subject.subject_id)))
    assert locked.sequence.items[0].framing == "manual"
    both = service.save(job.id, first["asset_id"], save_request(locked, item, FramingOverride(mode="both")))
    assert both.sequence.items[0].framing == "panels"
    reset = service.save(job.id, first["asset_id"], save_request(both, item, None))
    assert reset.sequence.items == workspace.automatic_sequence.items
    assert service.read(job.id, first["asset_id"], job.revision, workspace.cut_id, edit_revision=saved.edit_revision).sequence.items[0].framing == "fit"
    assert repo.get_revision(job.project_id, job.revision).snapshot.sequences == []
    # A mark outside the item and a hidden mark are rejected before a new revision.
    current = repo.get_project(job.project_id).current_revision
    outside = FramingRegion(timeline=Interval(start_us=0, end_us=9_000_000), box=ProtectedArea(x=.8, y=.3, width=.1, height=.2))
    with pytest.raises(ValidationError):
        service.save(job.id, first["asset_id"], save_request(reset, item, FramingOverride(mode="region", regions=[outside])))
    hidden = FramingOverride(mode="manual", crop=[CropKeyframe(time_us=0, x=0, y=0, width=.3, height=1)],
        regions=[FramingRegion(timeline=Interval(start_us=0, end_us=1_000_000), box=ProtectedArea(x=.8, y=.3, width=.1, height=.2))])
    with pytest.raises(MediaError) as error:
        service.save(job.id, first["asset_id"], save_request(reset, item, hidden))
    assert error.value.code == "protected_region_outside_crop" and repo.get_project(job.project_id).current_revision == current


def test_timed_projection_checks_moving_zoom_and_retains_one_caption_band():
    source = new_id()
    keys = [CropKeyframe(time_us=0, x=.4, y=0, width=.5, height=1),
            CropKeyframe(time_us=999_999, x=.5, y=.1, width=.3, height=.8)]
    assert crop_at(keys, 500_000).width == pytest.approx(.4, abs=.00001)
    region = FramingRegion(timeline=Interval(start_us=100_000, end_us=900_000), box=ProtectedArea(x=.6, y=.5, width=.08, height=.2))
    sequence = Sequence(id=new_id(), width=540, height=960, duration_us=1_000_000,
        items=[SequenceItem(id=new_id(), asset_id=source, source=Interval(start_us=400_000, end_us=1_400_000),
            timeline=Interval(start_us=0, end_us=1_000_000), framing="manual", crop=keys, protected_regions=[region])])
    video = SimpleNamespace(width=640, height=360, sample_aspect_ratio=None, rotation=0, display_matrix=None)
    captions = track_from_entries([{"start": .2, "end": .8, "text": "Protect the marked region"}], 1_000_000)
    spec = ExportSpec.from_sequence(sequence)
    exclusions = project_sequence_regions(sequence, spec, {source: video}, captions)
    assert len(exclusions) == 1 and exclusions[0].timeline == Interval(start_us=200_000, end_us=800_000)
    layout = layout_group(captions.groups[0], captions, spec.width, spec.height, timed_areas=[area.area for area in exclusions])
    assert layout
    hidden = sequence.model_copy(deep=True)
    hidden.items[0].crop[-1] = CropKeyframe(time_us=999_999, x=0, y=0, width=.3, height=.8)
    with pytest.raises(MediaError) as error:
        project_sequence_regions(hidden, spec, {source: video}, captions)
    assert error.value.code == "protected_region_outside_crop"


@pytest.mark.parametrize("framing_job", [{"captions": False, "legacy": True}], indirect=True)
def test_older_ranked_recipe_keeps_its_captured_crop_on_reset(repo, framing_job):
    job, clips, _, _ = framing_job
    first = clips[0]
    service = FramingService(repo)
    workspace = service.read(job.id, first["asset_id"], job.revision, first["recommendation"]["cut_id"])
    assert len(workspace.sequence.items) == 1 and not workspace.subjects
    assert JobQueue(repo).results(job.id)["render"].data["shot_analysis"]["unavailable"] == "shot_scan_timeout"
    item = workspace.sequence.items[0]
    saved = service.save(job.id, first["asset_id"], save_request(workspace, item, FramingOverride(mode="fit")))
    export = PreviewService(repo).create_export(job.project_id, PreviewRequest(revision=saved.edit_revision, sequence_id=saved.sequence.id))
    assert repo.get_asset(export.asset_id).sha256 != repo.get_asset(first["asset_id"]).sha256
    reset = service.save(job.id, first["asset_id"], save_request(saved, item, None))
    reset_export = PreviewService(repo).create_export(job.project_id, PreviewRequest(revision=reset.edit_revision, sequence_id=reset.sequence.id))
    assert repo.get_asset(reset_export.asset_id).sha256 == repo.get_asset(first["asset_id"]).sha256
    both = service.save(job.id, first["asset_id"], save_request(reset, item, FramingOverride(mode="both")))
    assert both.sequence.items[0].framing == "fit" and "unavailable" in both.sequence.items[0].framing_review


@pytest.mark.parametrize("framing_job", [{"captions": False, "legacy": True}], indirect=True)
def test_switched_gameplay_reopens_the_exported_legacy_crop(repo, framing_job):
    job, clips, _, _ = framing_job
    first = clips[0]
    workspace = FramingService(repo).read(job.id, first["asset_id"], job.revision, first["recommendation"]["cut_id"])
    sequence = workspace.sequence.model_copy(update={"arcade_loop": LEGACY_ID})
    current = repo.get_revision(job.project_id)
    snapshot = current.snapshot.model_copy(update={"sequences": [sequence], "asset_ids": list(dict.fromkeys([
        *current.snapshot.asset_ids, first["asset_id"], sequence.captured_clip.recipe_asset_id]))})
    saved = repo.save(job.project_id, current.revision, snapshot)
    render = JobService(repo).submit(JobRequest(kind="export", project_id=job.project_id,
        revision=saved.revision, sequence_id=sequence.id, idempotency_key="legacy-gameplay"))
    done = finish(Worker(repo), render.id)
    assert done.state == "completed", done.errors
    output = repo.get_export(done.export_ids[0]).asset_id
    service = PlaybackService(repo)
    recipe = service._recipe(done, output)
    assert recipe.crop_x and recipe.crop_x != "500" and recipe.sequence.arcade_loop == LEGACY_ID
    preview = service.prepare(done.id, output, saved.revision)
    assert preview.clean_asset_id and preview.sequence.id == sequence.id


def test_decoded_zoom_keeps_timed_region_and_captions_clear(repo, tmp_path):
    source = tmp_path / "moving-mark-source.mp4"
    two_face_source(source)
    asset = AssetService(repo).import_source_path(source)
    item = SequenceItem(id=new_id(), asset_id=asset.id, source=Interval(start_us=400_000, end_us=1_400_000),
        timeline=Interval(start_us=0, end_us=1_000_000), framing="manual", crop=[
            CropKeyframe(time_us=0, x=.65, y=.3, width=.34, height=.7),
            CropKeyframe(time_us=966_667, x=.75, y=.32, width=.25, height=.62)],
        protected_regions=[FramingRegion(timeline=Interval(start_us=100_000, end_us=900_000),
                                        box=ProtectedArea(x=.83, y=.32, width=.09, height=.23))])
    sequence = Sequence(id=new_id(), width=270, height=480, duration_us=1_000_000, items=[item])
    captions = track_from_entries([{"start": .2, "end": .8, "text": "Keep the marked reaction"}], 1_000_000,
                                  style=CaptionStyle(size=60, highlight_color="#FF00FF"))
    output = repo.store.root / "clips" / "moving-mark-portrait.mp4"
    render_sequence(sequence, {asset.id: str(AssetService(repo).resolve(asset.id)[1])}, str(output), captions=captions)
    frames = marked_frames(output)
    assert len(frames) == 30 and frames[27]["faces"][1][2] > frames[3]["faces"][1][2] + 5
    assert all(frame["faces"][1][2] > 40 and not overlaps(frame["faces"][1], frame["caption"]) for frame in frames[3:27])
    (tmp_path / "moving-region-evidence.json").write_text(json.dumps({"sequence": sequence.model_dump(mode="json"),
        "source_sha256": asset.sha256, "output_sha256": sha256_file(output), "frames": frames}, indent=2), encoding="utf-8")


def test_ranked_submission_restores_its_measured_transcript_without_reselecting(repo, tmp_path, monkeypatch):
    import main

    monkeypatch.setenv("CLIPR_SHOT_FRAMING_ENABLED", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(main, "settings", get_settings())
    source = tmp_path / "ranked-edit-source.mp4"
    two_face_source(source)
    asset = AssetService(repo).import_source_path(source)
    monkeypatch.setattr(AssetService, "import_youtube", lambda self, url: asset)
    provider = FakeProvider(long_payload([(.4, 3.6, LINE)]))
    monkeypatch.setattr("app.storage.speech_service.GroqTranscriptionProvider", lambda: provider)
    monkeypatch.setattr("app.media.subject_tracking.haar_boxes", supplied_faces)
    monkeypatch.setattr("app.providers.text_generation.get_genai_client", model(anchor=LINE))
    with TestClient(main.app) as client:
        record = saved_job(client, max_clips=1)
        worker = Worker(repo)
        job = finish(worker, record["id"])
        assert job.state == "completed"
        before = worker.queue.results(job.id)
        clip, = before["render"].data["clips"]
        review = client.get(f"/api/v1/jobs/{job.id}/clip-review", params={"revision": job.revision, "output_asset_id": clip["asset_id"]})
        assert review.status_code == 200, review.json()
        assert review.json()["selection_method"] == "reviewed" and review.json()["cut_id"] == clip["recommendation"]["cut_id"]
        path = f"/api/v1/jobs/{job.id}/outputs/{clip['asset_id']}/framing"
        response = client.get(f"{path}?revision={job.revision}&cut_id={clip['recommendation']['cut_id']}")
        assert response.status_code == 200, response.json()
        workspace = FramingService(repo).read(job.id, clip["asset_id"], job.revision, clip["recommendation"]["cut_id"])
        assert len(workspace.sequence.items) == 1 and workspace.sequence.items[0].framing == "panels"
        calls = list(provider.calls)
        def unexpected(*args, **kwargs):
            pytest.fail("A framing edit must reuse captured observations and accepted selection")
        monkeypatch.setattr(ShotService, "_create", unexpected)
        monkeypatch.setattr("app.providers.text_generation.get_genai_client", unexpected)
        request = save_request(workspace, workspace.sequence.items[0], FramingOverride(mode="fit"))
        response = client.post(path, json=request.model_dump(mode="json"))
        assert response.status_code == 200, response.json()
        saved = repo.get_revision(job.project_id)
        speech = repo.get_speech_analysis(before["transcription"].data["analysis_id"])
        assert speech.transcript in saved.snapshot.transcripts
        track, _ = track_from_sequence(saved.snapshot.sequences[0], saved.snapshot.transcripts)
        playback = PlaybackService(repo).read(job.id, clip["asset_id"], job.revision)
        assert [group.words for group in track.groups] == [group.words for group in playback.captions.groups]
        assert worker.queue.results(job.id) == before and provider.calls == calls
        (tmp_path / "ranked-edit-evidence.json").write_text(json.dumps({"job_id": job.id, "source_sha256": asset.sha256,
            "selection_input_hash": before["selection"].data["selection_input_hash"], "workspace": response.json(),
            "transcript_id": speech.transcript.id, "speech_calls": len(calls)}, indent=2), encoding="utf-8")


@pytest.mark.parametrize("framing_job", [{"captions": False}, {"captions": True}], indirect=True)
def test_corrected_export_cancellation_and_failed_attempt_retry_keep_captured_edit(repo, framing_job, tmp_path, monkeypatch):
    import main
    job, clips, asset, source = framing_job
    first = clips[0]
    service = FramingService(repo)
    workspace = service.read(job.id, first["asset_id"], job.revision, first["recommendation"]["cut_id"])
    saved = service.save(job.id, first["asset_id"], save_request(workspace, workspace.sequence.items[0], FramingOverride(mode="fit")))
    original = repo.get_job(job.id)
    request = JobRequest(project_id=job.project_id, revision=saved.edit_revision, kind="export",
                         sequence_id=saved.sequence.id, idempotency_key="cancel-corrected")
    cancelled = JobQueue(repo).cancel(JobService(repo).submit(request).id)
    assert cancelled.state == "cancelled" and not cancelled.export_ids
    exported_job = JobService(repo).submit(request.model_copy(update={"idempotency_key": "retry-corrected"}))
    record_export = repo.record_export
    publications = []
    def transient(record, **kwargs):
        saved_record = record_export(record, **kwargs)
        publications.append(saved_record)
        if len(publications) == 1:
            raise MediaError("fixture_render_failed", "The corrected render was interrupted.", stage="render", retryable=True)
        return saved_record
    monkeypatch.setattr(repo, "record_export", transient)
    existing_files = set((repo.store.root / "clips").iterdir())
    worker = Worker(repo)
    try:
        assert worker.run_once() and worker.run_once()
        failed = repo.get_job(exported_job.id)
        assert failed.state == "failed", failed
        stage = next(stage for stage in failed.stages if stage.name == "render")
        assert 0 < stage.progress < 1
        assert not repo.list_exports(job.project_id) and set((repo.store.root / "clips").iterdir()) == existing_files
        with TestClient(main.app) as client:
            response = client.post(f"/api/v1/jobs/{failed.id}/retry", json={"expected_attempt_id": stage.attempts[-1].id})
            assert response.status_code == 202, response.json()
            completed = finish(worker, failed.id)
            assert completed.state == "completed" and len(completed.export_ids) == 1
            assert completed.export_ids == [publications[1].id]
            sidecar = client.get(f"/api/v1/exports/{completed.export_ids[0]}/captions/srt")
            assert sidecar.status_code == (200 if saved.sequence.captions else 404)
            duplicate = client.post(f"/api/v1/jobs/{failed.id}/retry", json={"expected_attempt_id": stage.attempts[-1].id})
            assert duplicate.status_code == 200 and duplicate.json()["id"] == completed.id
    finally:
        worker.queue.forget_worker(worker.worker_id)
    assert repo.get_job(job.id) == original and sha256_file(source) == asset.sha256
    assert repo.get_revision(job.project_id, saved.edit_revision).snapshot.sequences[0] == saved.sequence
    (tmp_path / "manual-retry-evidence.json").write_text(json.dumps({"cancelled_job": cancelled.model_dump(mode="json"),
        "failed_job": failed.model_dump(mode="json"), "completed_job": completed.model_dump(mode="json"),
        "source_sha256": asset.sha256, "captured_revision": saved.edit_revision}, indent=2), encoding="utf-8")
