"""Decoded draft/exact fidelity, immutable revisions, cache validation and HTTP."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
import threading

from fastapi.testclient import TestClient
import numpy as np
from pydantic import ValidationError
import pytest
import sqlalchemy as sa

from app.core.settings import get_settings, initialize_storage
from app.domain.base import Rational, new_id
from app.domain.export import ExportSpec
from app.domain.preview import PreviewRequest
from app.domain.records import ProjectCreate
from app.domain.timeline import (AudioItem, CaptionCue, CaptionStyle, CropKeyframe, EditSnapshot,
                                 Interval, ProtectedArea, Sequence, SequenceItem, Transcript, Word)
from app.media.captions import track_from_sequence
from app.media.errors import MediaError
from app.media.export import render_sequence
from app.media.preview import preview_spec, render_preview
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.storage import tables as tables
from app.storage.asset_service import AssetService, sha256_file
from app.storage.database import Database
from app.storage.preview_service import PreviewService
from app.storage.repository import Repository, StoreError


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPR_ENV_FILE", "")
    monkeypatch.setenv("CLIPR_DATA_DIR", str(tmp_path / "data"))
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "PEXELS_API_KEY", "PIXABAY_API_KEY"):
        monkeypatch.setenv(name, "")
    get_settings.cache_clear()
    settings = get_settings()
    initialize_storage(settings)
    database = Database(settings.data_dir)
    database.upgrade()
    yield Repository(database)
    database.close()
    get_settings.cache_clear()


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    from tools.generate_proxy_fixtures import generate
    return generate(tmp_path_factory.mktemp("preview-sources"))


@pytest.fixture
def encodes(monkeypatch):
    import app.media.render as renderer
    original, commands = renderer.run_process, []
    def observe(arguments, **kwargs):
        if "libx264" in arguments:
            commands.append(list(arguments))
        return original(arguments, **kwargs)
    monkeypatch.setattr(renderer, "run_process", observe)
    return commands


def saved(repo, media, *, image=False):
    project = repo.create_project(ProjectCreate(name="Preview revision"))
    source = AssetService(repo).import_source_path(media / "delayed_audio.mp4")
    visual = source
    if image:
        with (media / "quadrants.png").open("rb") as stream:
            visual = AssetService(repo).import_stream(stream, "original.png")
    duration, start = 800003, 133367
    span = Interval(start_us=0, end_us=duration)
    source_span = Interval(start_us=start, end_us=start + duration)
    words = [Word(id=new_id(), text=text, source=Interval(start_us=a, end_us=b))
             for text, a, b in (("Go,", 210003, 330007), ("go!", 580009, 730001))]
    transcript = Transcript(id=new_id(), asset_id=source.id, timing_granularity="word", text="Go, go!", words=words)
    cues = [CaptionCue(id=new_id(), text=w.text, word_ids=[w.id],
                       timeline=Interval(start_us=w.source.start_us - start, end_us=w.source.end_us - start)) for w in words]
    cues.append(CaptionCue(id=new_id(), text="Coarse phrase", timeline=Interval(start_us=650009, end_us=770003)))
    item = SequenceItem(id=new_id(), asset_id=visual.id, source=None if image else source_span, timeline=span,
        framing="manual", crop=[CropKeyframe(time_us=100003, x=.05, y=0, width=.5, height=1),
                                CropKeyframe(time_us=600001, x=.4, y=0, width=.5, height=1)])
    sequence = Sequence(id=new_id(), width=720, height=1280,
        frame_rate=Rational(numerator=30000, denominator=1001), duration_us=duration, items=[item],
        captions=cues, protected_areas=[ProtectedArea(x=0, y=.8, width=1, height=.2)],
        audio=[AudioItem(id=new_id(), asset_id=source.id, source=source_span, timeline=span,
                         role="narration" if image else "original")], narration_required=image)
    snapshot = EditSnapshot(asset_ids=list(dict.fromkeys([source.id, visual.id])), transcripts=[transcript], sequences=[sequence])
    revision = repo.save(project.id, 1, snapshot)
    return project.id, revision, source, visual


def decode(repo, path, *, audio=False):
    media = probe_media(path)
    with repo.store.attempt() as attempt:
        raw = attempt.path(".pcm" if audio else ".rgb")
        options = (["-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "f32le"] if audio else
                   ["-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo"])
        run_process([binary("ffmpeg"), "-v", "error", "-threads", "1", "-i", str(path), *options, "-threads", "1", raw])
        values = np.fromfile(raw, dtype=np.float32 if audio else np.uint8)
        return values if audio else values.reshape(-1, media.video.height, media.video.width, 3)


@pytest.mark.parametrize("width,height,expected", [(1080, 1920, (360, 640)), (1920, 1080, (640, 360)),
                                                  (1000, 1000, (640, 640)), (96, 160, (96, 160))])
def test_draft_changes_only_canvas_and_encoding_while_exact_reuses_final_spec(width, height, expected):
    final = ExportSpec(width=width, height=height, duration_us=973469,
        frame_rate=Rational(numerator=30000, denominator=1001), sample_rate=44100, channels=1, crf=18)
    draft = preview_spec(final, "draft")
    assert (draft.width, draft.height) == expected and draft.preset == "ultrafast" and draft.crf == 26
    assert (draft.frame_count, draft.sample_count, draft.duration_us, draft.channels) == (
        final.frame_count, final.sample_count, final.duration_us, final.channels)
    assert draft.frame_rate == final.frame_rate and draft.sample_rate == final.sample_rate
    assert preview_spec(final, "exact") == final


@pytest.mark.parametrize("image", [False, True])
def test_decoded_exact_preview_matches_export_and_draft_keeps_audio_clocks_and_saved_edits(repo, media, encodes, image):
    project_id, revision, source, visual = saved(repo, media, image=image)
    sequence = revision.snapshot.sequences[0]
    before = revision.snapshot.model_dump(mode="json")
    service = PreviewService(repo)
    exact = service.create(project_id, PreviewRequest(revision=2, sequence_id=sequence.id, mode="exact"))
    draft = service.create(project_id, PreviewRequest(revision=2, sequence_id=sequence.id))
    assert len(encodes) == 2
    assert exact.preview_label == "Exact render preview" and exact.render_spec == exact.export_spec
    assert draft.preview_label == "Draft preview (reduced resolution)" and (draft.render_spec.width, draft.render_spec.height) == (360, 640)
    assert exact.kind == draft.kind == "preview" and exact.revision == draft.revision == 2
    _, exact_path = AssetService(repo).resolve(exact.asset_id)
    _, draft_path = AssetService(repo).resolve(draft.asset_id)
    assert probe_media(exact_path).video.frame_rate == probe_media(draft_path).video.frame_rate == Fraction(30000, 1001)
    assert exact.render_spec.sample_count == draft.render_spec.sample_count
    assert np.array_equal(decode(repo, exact_path, audio=True), decode(repo, draft_path, audio=True))
    paths = {a: str(repo.asset_path(a)[1]) for a in revision.snapshot.asset_ids}
    track, warnings = track_from_sequence(sequence, revision.snapshot.transcripts)
    assert [g.id for g in track.groups] == [c.id for c in sequence.captions]
    assert [g.words[0].id for g in track.groups[:2]] == [w.id for w in revision.snapshot.transcripts[0].words]
    assert not track.groups[-1].words and warnings == exact.warnings
    assert track.protected_areas == sequence.protected_areas
    reference = repo.store.root / "clips" / "export-reference.mp4"
    render_sequence(sequence, paths, str(reference), captions=track, image_asset_ids={visual.id} if image else ())
    assert np.array_equal(decode(repo, exact_path), decode(repo, reference))
    assert np.array_equal(decode(repo, exact_path, audio=True), decode(repo, reference, audio=True))
    assert revision.snapshot.model_dump(mode="json") == before
    assert AssetService(repo).resolve(source.id)[0].sha256 == source.sha256
    assert not list((repo.store.root / "tmp").iterdir())


@pytest.fixture
def decodes(monkeypatch):
    """Every complete reading of a finished file."""
    from app.media import process
    original, commands = process.run_process, []
    def observe(arguments, **kwargs):
        if "-count_frames" in arguments or list(arguments[-3:]) == ["-f", "null", "-"]:
            commands.append(list(arguments))
        return original(arguments, **kwargs)
    monkeypatch.setattr("app.media.probe.run_process", observe)
    monkeypatch.setattr("app.media.export.run_process", observe, raising=False)
    return commands


@pytest.mark.parametrize("kind", ["preview", "export"])
def test_a_finished_file_is_decoded_once(repo, media, decodes, kind):
    from app.storage.asset_service import inspect_asset
    project_id, revision, _, _ = saved(repo, media)
    request = PreviewRequest(revision=revision.revision, sequence_id=revision.snapshot.sequences[0].id, mode="exact")
    decodes.clear()
    service = PreviewService(repo)
    result = service.create(project_id, request) if kind == "preview" else service.create_export(project_id, request)
    assert len(decodes) == 1
    asset, path = repo.asset_path(result.asset_id)
    assert inspect_asset(path) == (asset.metadata, asset.media_type) and sha256_file(path) == asset.sha256


def test_a_render_with_a_missing_picture_is_still_refused(repo, media, monkeypatch):
    from app.media import probe
    validate = probe.validate_media
    def one_less(path, *, pictures=None, **options):
        metadata = validate(path, pictures=pictures, **options)
        if pictures:
            pictures[0] -= 1
        return metadata
    project_id, revision, _, _ = saved(repo, media)
    monkeypatch.setattr(probe, "validate_media", one_less)
    with pytest.raises(MediaError) as error:
        PreviewService(repo).create(project_id, PreviewRequest(revision=revision.revision,
                                                               sequence_id=revision.snapshot.sequences[0].id, mode="exact"))
    assert error.value.code == "export_video_timing"


def test_preview_cache_persists_after_restart_and_old_revision_survives_new_edits(repo, media, encodes):
    project_id, revision, source, visual = saved(repo, media)
    sequence = revision.snapshot.sequences[0]
    request = PreviewRequest(revision=2, sequence_id=sequence.id)
    first = PreviewService(repo).create(project_id, request)
    assert PreviewService(repo).create(project_id, request) == first and len(encodes) == 1
    edited = revision.snapshot.model_copy(deep=True)
    edited.sequences[0].caption_style.position = "top"
    repo.save(project_id, 2, edited)
    assert PreviewService(repo).create(project_id, request) == first and len(encodes) == 1
    second = PreviewService(repo).create(project_id, request.model_copy(update={"revision": 3}))
    assert second.id != first.id and second.input_hash != first.input_hash and second.revision == 3
    database = Database(repo.store.root)
    database.upgrade()
    try:
        restarted = Repository(database)
        assert restarted.get_export(first.id) == first
        assert PreviewService(restarted).create(project_id, request) == first and len(encodes) == 2
        assert AssetService(restarted).resolve(first.asset_id)[0].metadata.kind == "video"
    finally:
        database.close()


@pytest.mark.parametrize("damage", ["changed", "missing"])
def test_missing_or_changed_preview_is_rebuilt_from_validated_originals(repo, media, encodes, damage):
    project_id, revision, source, visual = saved(repo, media)
    request = PreviewRequest(revision=2, sequence_id=revision.snapshot.sequences[0].id)
    service = PreviewService(repo)
    first = service.create(project_id, request)
    _, path = repo.asset_path(first.asset_id)
    if damage == "changed":
        with path.open("ab") as stream:
            stream.write(b"changed")
    else:
        path.unlink()
    second = service.create(project_id, request)
    assert second.id != first.id and second.asset_id != first.asset_id and len(encodes) == 2
    assert service.create(project_id, request) == second and len(encodes) == 2
    assert AssetService(repo).resolve(source.id)[0].sha256 == source.sha256


def test_export_settings_and_protected_area_changes_invalidate_only_preview_work(repo, media, encodes):
    project_id, revision, source, visual = saved(repo, media)
    sequence = revision.snapshot.sequences[0]
    default = PreviewRequest(revision=2, sequence_id=sequence.id, mode="exact")
    first = PreviewService(repo).create(project_id, default)
    final = ExportSpec.from_sequence(sequence, crf=12, sample_rate=44100, channels=1)
    second = PreviewService(repo).create(project_id, default.model_copy(update={"export_spec": final}))
    assert first.input_hash != second.input_hash and second.render_spec.sample_rate == 44100 and len(encodes) == 2
    changed = revision.snapshot.model_copy(deep=True)
    changed.sequences[0].protected_areas = [ProtectedArea(x=0, y=.75, width=1, height=.25)]
    repo.save(project_id, 2, changed)
    before, after = repo.hashes(project_id, 2), repo.hashes(project_id, 3)
    assert before["transcription"] == after["transcription"] and before["narration"] == after["narration"]
    assert before[f"captions:{sequence.id}"] != after[f"captions:{sequence.id}"]
    third = PreviewService(repo).create(project_id, default.model_copy(update={"revision": 3}))
    assert third.input_hash != first.input_hash and len(encodes) == 3


def test_word_count_edits_remain_phrase_timing_and_repeated_source_occurrences_get_unique_ids(repo, media):
    _, revision, _, _ = saved(repo, media)
    sequence = revision.snapshot.sequences[0].model_copy(deep=True)
    sequence.captions[0].text = "Corrected phrase"
    track, warnings = track_from_sequence(sequence, revision.snapshot.transcripts)
    assert track.groups[0].text == "Corrected phrase" and not track.groups[0].words and warnings
    # Repeat the same source edit. A repeated spoken source word has two distinct
    # output occurrences, retaining stable cue IDs across repeated previews.
    sequence = revision.snapshot.sequences[0].model_copy(deep=True)
    sequence.duration_us *= 2
    repeated = sequence.items[0].model_copy(deep=True)
    repeated.id = new_id()
    repeated.timeline = Interval(start_us=800003, end_us=1600006)
    sequence.items.append(repeated)
    for cue in list(sequence.captions):
        sequence.captions.append(cue.model_copy(update={"id": new_id(), "timeline": Interval(
            start_us=cue.timeline.start_us + 800003, end_us=cue.timeline.end_us + 800003)}))
    track, _ = track_from_sequence(sequence, revision.snapshot.transcripts)
    ids = [w.id for g in track.groups for w in g.words]
    assert len(ids) == len(set(ids)) == 4
    assert track == track_from_sequence(sequence, revision.snapshot.transcripts)[0]


def test_invalid_mode_mismatched_spec_missing_source_and_sequence_create_no_artifact(repo, media, encodes):
    project_id, revision, source, visual = saved(repo, media)
    sequence = revision.snapshot.sequences[0]
    with pytest.raises(ValidationError):
        PreviewRequest(revision=2, sequence_id=sequence.id, mode="final-ish")
    with pytest.raises(StoreError) as error:
        PreviewService(repo).create(project_id, PreviewRequest(revision=2, sequence_id=new_id()))
    assert error.value.code == "sequence_missing"
    with pytest.raises(StoreError) as error:
        PreviewService(repo).create(project_id, PreviewRequest(revision=2, sequence_id=sequence.id,
            export_spec=ExportSpec.from_sequence(sequence).model_copy(update={"width": 1080})))
    assert error.value.code == "export_spec_mismatch"
    _, path = repo.asset_path(source.id)
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(StoreError) as error:
        PreviewService(repo).create(project_id, PreviewRequest(revision=2, sequence_id=sequence.id))
    assert error.value.code == "asset_changed" and not encodes and not repo.list_exports(project_id)


def test_failed_database_publication_rolls_back_both_records_and_owned_output(repo, media):
    project_id, revision, source, visual = saved(repo, media)
    before = source.sha256
    with repo.engine.begin() as connection:
        count = connection.execute(sa.select(sa.func.count()).select_from(tables.assets)).scalar()
        connection.exec_driver_sql("CREATE TRIGGER reject_preview BEFORE INSERT ON exports BEGIN SELECT RAISE(ABORT, 'fixture publication failure'); END")
    with pytest.raises(sa.exc.IntegrityError):
        PreviewService(repo).create(project_id, PreviewRequest(revision=2, sequence_id=revision.snapshot.sequences[0].id))
    with repo.engine.connect() as connection:
        assert connection.execute(sa.select(sa.func.count()).select_from(tables.assets)).scalar() == count
    assert not repo.list_exports(project_id) and not list((repo.store.root / "clips").glob("*.mp4"))
    assert not list((repo.store.root / "tmp").iterdir())
    assert AssetService(repo).resolve(source.id)[0].sha256 == before


def test_preview_http_stays_responsive_limits_concurrency_and_restores_completed_output(repo, media, monkeypatch):
    import main
    import app.storage.preview_service as previews
    monkeypatch.setattr(main, "settings", get_settings())
    project_id, revision, source, visual = saved(repo, media)
    sequence = revision.snapshot.sequences[0]
    entered, release = threading.Event(), threading.Event()
    original = previews.render_preview
    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(10), "Fixture preview was not released"
        return original(*args, **kwargs)
    monkeypatch.setattr(previews, "render_preview", delayed)
    body = {"revision": 2, "sequence_id": sequence.id}
    with TestClient(main.app) as client, ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(client.post, f"/api/v1/projects/{project_id}/previews", json=body)
        try:
            assert entered.wait(10)
            assert client.get("/api/v1/capabilities").json()["preview_render"] is True
            busy = client.post(f"/api/v1/projects/{project_id}/previews", json=body)
            assert busy.status_code == 429 and busy.json()["error"]["code"] == "preview_busy"
            assert busy.json()["error"]["retryable"] is True
            edited = revision.snapshot.model_copy(deep=True)
            edited.sequences[0].caption_style.position = "top"
            assert client.post(f"/api/v1/projects/{project_id}/revisions", json={
                "expected_revision": 2, "snapshot": edited.model_dump(mode="json")}).status_code == 201
        finally:
            release.set()
        result = pending.result(timeout=30)
        assert result.status_code == 201, result.text
        preview = result.json()
        assert preview["revision"] == 2 and preview["preview_mode"] == "draft"
        assert preview["preview_label"] == "Draft preview (reduced resolution)"
        assert "storage_key" not in result.text and str(repo.store.root) not in result.text
        assert client.post(f"/api/v1/projects/{project_id}/previews", json=body).json()["id"] == preview["id"]
        assert client.post(f"/api/v1/projects/{project_id}/previews", json={**body, "mode": "unknown"}).status_code == 422
        queued = client.post(f"/api/v1/projects/{project_id}/exports", json={**body, "idempotency_key": "queued-export"})
        assert queued.status_code == 202 and queued.json()["state"] == "queued"
        assert queued.json()["revision"] == 2
    with TestClient(main.app) as client:
        restored = client.get(f"/api/v1/exports/{preview['id']}")
        assert restored.status_code == 200 and restored.json() == preview
        content = client.get(f"/api/v1/exports/{preview['id']}/content")
        assert content.status_code == 200 and content.headers["content-type"] == "video/mp4"
        assert content.headers["content-disposition"].startswith("attachment;")
        inline = client.get(f"/api/v1/exports/{preview['id']}/content?inline=true", headers={"Range": "bytes=0-15"})
        assert inline.status_code == 206 and inline.content == content.content[:16]
        assert inline.headers["content-disposition"].startswith("inline;")
        assert client.get(f"/api/v1/projects/{project_id}/exports").json()[0]["kind"] == "preview"
