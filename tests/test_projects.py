from concurrent.futures import ThreadPoolExecutor
import copy
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError
import pytest
import sqlalchemy as sa

from app.core.settings import load_settings
from app.domain.base import new_id, Rational, utc_now
from app.domain.hashing import dependency_hashes
from app.domain.records import Asset, Export, Job, ProjectCreate, Provenance, MediaMetadata
from app.domain.timeline import EditSnapshot, Interval, SequenceItem
from app.storage.asset_service import AssetService, sha256_file
from app.storage.database import Database
from app.storage.repository import Repository, StoreError
from app.storage import tables as t


@pytest.fixture
def repo(tmp_path):
    database = Database(tmp_path / "data")
    database.upgrade()
    yield Repository(database)
    database.close()


def video_asset(repo, duration=10_000_000):
    # Domain/storage fixture, not a decode claim. HTTP imports use actual media below.
    path = repo.store.root / "uploads" / f"{new_id()}.mp4"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"private-domain-fixture")
    asset = Asset(id=new_id(), sha256=sha256_file(path), size_bytes=path.stat().st_size, media_type="video/mp4",
        metadata=MediaMetadata(kind="video", duration_us=duration, width=1920, height=1080, has_audio=True),
        provenance=Provenance(origin="upload"), created_at=utc_now(), validated_at=utc_now(), validator_version="test")
    return repo.register_asset(asset, path)


def snapshot_for(asset):
    return EditSnapshot.model_validate({"asset_ids": [asset.id], "sequences": [{"id": new_id(), "duration_us": 2_000_000,
        "items": [{"id": new_id(), "asset_id": asset.id, "source": {"start_us": 3_000_000, "end_us": 5_000_000},
                   "timeline": {"start_us": 0, "end_us": 2_000_000}}]}]})


def test_revision_roundtrip_restart_and_immutable_database(repo):
    project = repo.create_project(ProjectCreate(name="Clip review"))
    asset = video_asset(repo)
    snapshot = snapshot_for(asset)
    saved = repo.save(project.id, 1, snapshot)
    assert saved.revision == 2 and repo.get_revision(project.id, 1).snapshot.sequences == []
    with pytest.raises(sa.exc.IntegrityError, match="immutable"):
        with repo.engine.begin() as connection:
            connection.execute(t.revisions.update().values(record={}))
    root = repo.store.root
    repo.database.close()
    restarted = Database(root)
    restarted.upgrade()
    restored = Repository(restarted)
    assert restored.get_revision(project.id) == saved
    assert restored.get_asset(asset.id).sha256 == asset.sha256
    with restarted.engine.connect() as connection:
        assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []
    restarted.close()


def test_upgrade_previous_fixture_database_preserves_project(tmp_path):
    database = Database(tmp_path / "prior-db")
    database.upgrade("0001")
    prior_repo = Repository(database)
    project = prior_repo.create_project(ProjectCreate(name="Previous schema fixture"))
    before = prior_repo.get_revision(project.id)
    database.upgrade()
    assert Repository(database).get_revision(project.id) == before
    with database.engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar() == "0012"
        assert "artifact_aliases" in sa.inspect(connection).get_table_names()
    database.close()


def test_competing_saves_have_one_winner_and_no_orphan_revision(repo):
    project = repo.create_project(ProjectCreate(name="Concurrent edits"))
    def save(name):
        try:
            return repo.save(project.id, 1, name=name).revision
        except StoreError as error:
            return error.code
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(save, ["First", "Second"]))
    assert sorted(map(str, results)) == ["2", "revision_conflict"]
    assert len(repo.list_revisions(project.id)) == 2
    with pytest.raises(StoreError) as stale:
        repo.save(project.id, 1, EditSnapshot())
    assert stale.value.current_revision == 2


@pytest.mark.parametrize("start,end", [(0, 0), (5, 4), (-1, 3), (0.5, 2), (True, 2), (0, float("inf")), (0, 2**53)])
def test_time_is_finite_ordered_integer_microseconds(start, end):
    with pytest.raises(ValidationError):
        Interval(start_us=start, end_us=end)


def test_source_mapping_and_rational_frame_boundaries(repo):
    item = snapshot_for(video_asset(repo)).sequences[0].items[0]
    assert item.source_to_sequence_us(3_500_001) == 500_001
    with pytest.raises(ValueError):
        item.source_to_sequence_us(2_999_999)
    rate = Rational(numerator=30_000, denominator=1001)
    assert rate.frame_time_us(30_000) == 1_001_000_000
    assert rate.frame_time_us(1) == 33_367


@pytest.mark.parametrize("mutation", ["duplicate", "gap", "overlap", "out_of_range", "missing_asset", "missing_word", "crop", "audio", "captions"])
def test_invalid_edits_do_not_advance_revision(repo, mutation):
    project = repo.create_project(ProjectCreate(name="Validate"))
    snapshot = snapshot_for(video_asset(repo)).model_dump(mode="json")
    sequence = snapshot["sequences"][0]
    item = sequence["items"][0]
    if mutation == "duplicate":
        item["id"] = sequence["id"]
    elif mutation == "gap":
        item["timeline"] = {"start_us": 1, "end_us": 2_000_001}
    elif mutation == "overlap":
        sequence["items"].append({**item, "id": new_id()})
    elif mutation == "out_of_range":
        item["source"] = {"start_us": 9_000_000, "end_us": 11_000_000}
    elif mutation == "missing_asset":
        item["asset_id"] = new_id()
    elif mutation == "missing_word":
        sequence["captions"] = [{"id": new_id(), "text": "unknown", "timeline": {"start_us": 0, "end_us": 1}, "word_ids": [new_id()]}]
    elif mutation == "crop":
        item["crop"] = [{"time_us": 0, "x": 0.8, "y": 0, "width": 0.5, "height": 1}]
    elif mutation == "audio":
        sequence["narration_required"] = True
    else:
        sequence["captions_required"] = True
    with pytest.raises((ValidationError, StoreError)):
        repo.save(project.id, 1, EditSnapshot.model_validate(snapshot))
    assert repo.get_project(project.id).current_revision == 1


def test_missing_persisted_asset_is_rejected(repo):
    snapshot = snapshot_for(video_asset(repo))
    other = new_id()
    payload = snapshot.model_dump(mode="json")
    payload["asset_ids"] = [other]
    payload["sequences"][0]["items"][0]["asset_id"] = other
    project = repo.create_project(ProjectCreate(name="Missing persisted asset"))
    with pytest.raises(StoreError, match="Asset not found"):
        repo.save(project.id, 1, EditSnapshot.model_validate(payload))


def test_export_keeps_revision_identity_after_edits(repo):
    project = repo.create_project(ProjectCreate(name="Export history"))
    asset = video_asset(repo)
    snapshot = snapshot_for(asset)
    repo.save(project.id, 1, snapshot)
    sequence_id = snapshot.sequences[0].id
    export = Export(id=new_id(), project_id=project.id, revision=2, sequence_id=sequence_id, asset_id=asset.id,
        renderer_version="test-renderer", preset_version="test-preset", created_at=utc_now(),
        input_hash=repo.hashes(project.id, 2, {"renderer": "test-renderer", "preset": "test-preset"})[f"render:{sequence_id}"])
    repo.record_export(export)
    repo.save(project.id, 2, name="Later name")
    assert repo.get_export(export.id) == export
    assert repo.list_exports(project.id)[0].revision == 2
    with pytest.raises(StoreError, match="hash"):
        repo.record_export(export.model_copy(update={"id": new_id(), "input_hash": "0" * 64}))


def test_stage_hashes_invalidate_only_affected_work(repo):
    asset = video_asset(repo)
    snapshot = snapshot_for(asset)
    sequence_id = snapshot.sequences[0].id
    def hashes(value, versions=None):
        return dependency_hashes(value, {asset.id: asset.sha256}, language="en", profile="dialogue", versions=versions)
    baseline = hashes(snapshot)
    edited = snapshot.model_copy(deep=True)
    edited.sequences[0].caption_style.position = "top"
    captions = hashes(edited)
    assert captions["selection"] == baseline["selection"]
    assert captions[f"framing:{sequence_id}"] == baseline[f"framing:{sequence_id}"]
    assert captions[f"captions:{sequence_id}"] != baseline[f"captions:{sequence_id}"]
    assert captions[f"render:{sequence_id}"] != baseline[f"render:{sequence_id}"]
    preset = hashes(snapshot, {"preset": "changed"})
    assert preset["narration"] == baseline["narration"]
    assert preset[f"render:{sequence_id}"] != baseline[f"render:{sequence_id}"]


def test_saved_manual_framing_survives_restart_and_reuses_caption_and_speech_work(repo):
    asset = video_asset(repo)
    snapshot = snapshot_for(asset)
    sequence_id = snapshot.sequences[0].id
    baseline = dependency_hashes(snapshot, {asset.id: asset.sha256}, language="en", profile="dialogue")
    payload = snapshot.model_dump(mode="json")
    payload["sequences"][0]["items"][0].update(framing="manual", crop=[
        {"time_us": 100003, "x": .1, "y": .2, "width": .4, "height": .5},
        {"time_us": 900007, "x": .2, "y": .1, "width": .6, "height": .7},
    ])
    edited = EditSnapshot.model_validate(payload)
    changed = dependency_hashes(edited, {asset.id: asset.sha256}, language="en", profile="dialogue")
    for key in ("transcription", "selection", "narration", "alignment", f"captions:{sequence_id}"):
        assert changed[key] == baseline[key]
    for key in (f"framing:{sequence_id}", f"render:{sequence_id}"):
        assert changed[key] != baseline[key]
    project = repo.create_project(ProjectCreate(name="Framing edits"))
    saved = repo.save(project.id, 1, edited)
    root = repo.store.root
    repo.database.close()
    restarted = Database(root)
    restarted.upgrade()
    try:
        restored = Repository(restarted)
        assert restored.get_revision(project.id).snapshot == saved.snapshot
        assert restored.hashes(project.id, saved.revision)[f"framing:{sequence_id}"] == changed[f"framing:{sequence_id}"]
    finally:
        restarted.close()


def test_captions_cover_mapped_source_speech(repo):
    project = repo.create_project(ProjectCreate(name="Caption coverage"))
    asset = video_asset(repo)
    payload = snapshot_for(asset).model_dump(mode="json")
    word_id = new_id()
    payload["transcripts"] = [{"id": new_id(), "asset_id": asset.id, "timing_granularity": "word", "text": "hello",
        "words": [{"id": word_id, "text": "hello", "source": {"start_us": 3_500_000, "end_us": 4_000_000}}]}]
    sequence = payload["sequences"][0]
    sequence["captions_required"] = True
    sequence["captions"] = [{"id": new_id(), "text": "Corrected display", "word_ids": [word_id],
                              "timeline": {"start_us": 500_000, "end_us": 600_000}}]
    with pytest.raises(StoreError, match="cover"):
        repo.save(project.id, 1, EditSnapshot.model_validate(payload))
    sequence["captions"][0]["timeline"]["end_us"] = 1_000_000
    saved = repo.save(project.id, 1, EditSnapshot.model_validate(payload))
    assert saved.snapshot.transcripts[0].text == "hello"
    assert saved.snapshot.sequences[0].captions[0].text == "Corrected display"


def test_scene_replacement_reuses_other_visuals_and_narration(repo):
    asset, replacement = video_asset(repo), video_asset(repo)
    snapshot = snapshot_for(asset).model_dump(mode="json")
    snapshot["asset_ids"].append(replacement.id)
    first_word, second_word = new_id(), new_id()
    snapshot["script"] = [{"id": first_word, "text": "first"}, {"id": second_word, "text": "second"}]
    sequence = snapshot["sequences"][0]
    first_item = sequence["items"][0]
    second_item = copy.deepcopy(first_item)
    second_item.update(id=new_id(), timeline={"start_us": 2_000_000, "end_us": 4_000_000})
    sequence["items"].append(second_item)
    sequence["duration_us"] = 4_000_000
    scenes = []
    for item, word in zip(sequence["items"], [first_word, second_word]):
        item["scene_id"] = new_id()
        scenes.append({"id": item["scene_id"], "script_word_ids": [word], "timeline": item["timeline"],
                       "asset_choices": [asset.id, replacement.id], "selected_asset_id": asset.id})
    snapshot["scenes"] = scenes
    def hashes(payload):
        return dependency_hashes(EditSnapshot.model_validate(payload), {asset.id: asset.sha256, replacement.id: replacement.sha256}, language="en", profile="general")
    baseline = hashes(snapshot)
    scenes[0]["selected_asset_id"] = replacement.id
    first_item["asset_id"] = replacement.id
    changed = hashes(snapshot)
    assert changed["narration"] == baseline["narration"]
    assert changed["alignment"] == baseline["alignment"]
    assert changed[f"visuals:{scenes[0]['id']}"] != baseline[f"visuals:{scenes[0]['id']}"]
    assert changed[f"visuals:{scenes[1]['id']}"] == baseline[f"visuals:{scenes[1]['id']}"]


def test_openapi_examples_validate_and_paths_are_private():
    from app.api.v1 import JOB_EXAMPLES
    for example in JOB_EXAMPLES.values():
        Job.model_validate(example["value"])
    import main
    schema = main.app.openapi()
    assert "/api/v1/projects/{project_id}/exports" in schema["paths"]
    assert "storage_key" not in json.dumps(schema)


@pytest.fixture
def api(tmp_path, monkeypatch):
    import main
    settings = load_settings({"CLIPR_ENV_FILE": "", "CLIPR_DATA_DIR": str(tmp_path / "http-data"),
                              "CLIPR_FFMPEG": "nonexistent", "CLIPR_FFPROBE": "nonexistent"})
    monkeypatch.setattr(main, "settings", settings)
    return main


def png_bytes():
    output = io.BytesIO()
    Image.new("RGB", (32, 24), "red").save(output, format="PNG")
    return output.getvalue()


def test_api_project_upload_revision_restart_conflict_archive(api):
    with TestClient(api.app) as client:
        created = client.post("/api/v1/projects", json={"name": "Persist me", "kind": "clips"})
        assert created.status_code == 201, created.text
        project_id = created.json()["id"]
        uploaded = client.post("/api/v1/assets/import", files={"file": ("../private\\original.png", png_bytes(), "image/png")})
        assert uploaded.status_code == 201, uploaded.text
        asset = uploaded.json()
        assert asset["provenance"]["original_name"] == "original.png"
        assert "storage_key" not in uploaded.text and str(api.settings.data_dir) not in uploaded.text
        attached = client.post(f"/api/v1/projects/{project_id}/assets", json={"expected_revision": 1, "asset_id": asset["id"]})
        assert attached.status_code == 201, attached.text
        assert client.get(f"/api/v1/assets/{asset['id']}/content").content == png_bytes()
        stale = client.post(f"/api/v1/projects/{project_id}/revisions", json={"expected_revision": 1, "snapshot": {}})
        assert stale.status_code == 409 and stale.json()["current_revision"] == 2
        assert client.get("/api/v1/capabilities").json()["durable_jobs"] is True
        unavailable = client.post("/api/v1/jobs", json={"project_id": project_id, "revision": 2, "kind": "analysis", "idempotency_key": "test"})
        assert unavailable.status_code == 422 and unavailable.json()["error"]["code"] == "analysis_source_missing"
    with TestClient(api.app) as client:
        restored = client.get(f"/api/v1/projects/{project_id}/revisions/current").json()
        assert restored["snapshot"]["asset_ids"] == [asset["id"]]
        assert restored["revision"] == 2
        assert client.delete(f"/api/v1/projects/{project_id}?expected_revision=2").status_code == 200
        assert client.get("/api/v1/projects").json() == []
        assert len(client.get("/api/v1/projects?include_archived=true").json()) == 1
        assert client.get(f"/api/v1/assets/{asset['id']}/content").status_code == 200
        assert client.patch(f"/api/v1/projects/{project_id}", json={"expected_revision": 3, "archived": False}).status_code == 200


@pytest.mark.parametrize("value", ["..", "..%2fsecret", "..%5csecret", "%2fetc%2fpasswd", "C:%5cWindows", "\\Windows", "%252e%252e%252fsecret", "0" * 32])
def test_asset_routes_never_accept_caller_paths(api, value):
    with TestClient(api.app) as client:
        response = client.get(f"/api/v1/assets/{value}/content")
        assert response.status_code in {404, 422}
        assert client.get(f"/download/clip/{value}/1").status_code in {404, 422}
        assert client.get(f"/download/short/{value}").status_code in {404, 422}


def test_api_rejects_corruption_and_does_not_autodiscover_files(api):
    with TestClient(api.app) as client:
        bad = client.post("/api/v1/assets/upload", files={"file": ("spoof.png", b"<html>not an image</html>", "image/png")})
        assert bad.status_code == 422
        assert bad.json()["error"]["code"] == "invalid_media"
        uploaded = client.post("/api/v1/assets/upload", files={"file": ("actual.png", png_bytes(), "image/png")}).json()
        _, path = api.app.state.repository.asset_path(uploaded["id"])
        path.write_bytes(b"changed")
        assert client.get(f"/api/v1/assets/{uploaded['id']}/content").status_code == 409
        path.unlink()
        assert client.get(f"/api/v1/assets/{uploaded['id']}").json()["availability"] == "missing"
        assert client.get(f"/api/v1/assets/{uploaded['id']}/content").status_code == 404
        assert client.get("/download/clip/unregistered/1").status_code == 404


def test_damaged_database_storage_key_cannot_escape(repo, tmp_path):
    asset = video_asset(repo)
    # Simulate DB corruption after removing the immutability guard solely in this fixture.
    with repo.engine.begin() as connection:
        connection.exec_driver_sql("DROP TRIGGER assets_no_update")
        connection.execute(t.assets.update().where(t.assets.c.id == asset.id).values(storage_key="uploads/../../outside.mp4"))
    with pytest.raises(StoreError, match="invalid"):
        repo.asset_path(asset.id)


def test_empty_success_and_segment_as_word_timing_are_rejected():
    with pytest.raises(ValidationError):
        Job(id=new_id(), project_id=new_id(), revision=1, kind="export", idempotency_key="one", input_hash="0" * 64,
            state="completed", created_at=utc_now(), updated_at=utc_now())
    from app.domain.timeline import Transcript
    with pytest.raises(ValidationError, match="masquerade"):
        Transcript(id=new_id(), asset_id=new_id(), text="word", timing_granularity="segment", segments=[Interval(start_us=0, end_us=100)],
                   words=[{"id": new_id(), "text": "word", "source": {"start_us": 0, "end_us": 100}}])
