"""P05.6 edit reuse, byte validation, realignment, restart and redacted facts."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
import io
import json
import logging
from pathlib import Path
import shutil
import threading

from fastapi.testclient import TestClient
from PIL import Image
import pytest
import sqlalchemy as sa

from app.core.observability import JsonFormatter, log_event, trace_scope
from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.hashing import dependency_hashes, digest
from app.domain.preview import PreviewRequest
from app.domain.records import ProjectCreate
from app.domain.timeline import EditSnapshot, ScriptWord
from app.media.errors import MediaError
from app.media.probe import validate_media
from app.media.versions import render_fingerprints
from app.providers.usage import provider_call
from app.storage import tables as t
from app.storage.asset_service import AssetService, sha256_file
from app.storage.cache_service import CacheService
from app.storage.database import Database
from app.storage.narration_service import NarrationService
from app.storage.proxy_service import ProxyService
from app.storage.preview_service import PreviewService
from app.storage.repository import Repository, StoreError
from app.storage.resource_service import operation
from app.storage.scene_asset_service import SceneAssetService
from app.storage.speech_service import SpeechService
from app.worker.contracts import StageOutput
from app.worker.queue import JobQueue
from app.worker.runtime import Worker
from test_narration import audio, Provider, request
from test_previews import encodes
from test_worker import repo, media, queued, saved, narrated_job, Clock, finish
from test_speech import FakeProvider


def story_snapshot():
    voice, first, second = new_id(), new_id(), new_id()
    words = [{"id": new_id(), "text": text} for text in ("First", "scene.", "Second", "scene.")]
    scenes, items = [], []
    for i, asset in enumerate((first, second)):
        span = {"start_us": i * 500_000, "end_us": (i + 1) * 500_000}
        scene_id = new_id()
        scenes.append({"id": scene_id, "script_word_ids": [w["id"] for w in words[2*i:2*i+2]],
                       "timeline": span, "visual_brief": "An approved visual", "asset_choices": [asset],
                       "selected_asset_id": asset, "review_state": "approved"})
        items.append({"id": new_id(), "asset_id": asset, "scene_id": scene_id, "timeline": span, "framing": "fit"})
    snapshot = EditSnapshot.model_validate({"asset_ids": [voice, first, second], "script": words, "scenes": scenes,
        "sequences": [{"id": new_id(), "width": 96, "height": 160, "duration_us": 1_000_000, "items": items,
                       "narration_required": True, "audio": [{"id": new_id(), "asset_id": voice,
                           "source": {"start_us": 0, "end_us": 1_000_000},
                           "timeline": {"start_us": 0, "end_us": 1_000_000}, "role": "narration"}]}]})
    return snapshot, {aid: digest(aid) for aid in snapshot.asset_ids}


@pytest.mark.parametrize("edit", ["caption", "framing", "voice", "script", "scene", "candidate", "selection", "preset"])
def test_edit_matrix_keeps_unaffected_work(edit):
    snapshot, hashes = story_snapshot()
    def calculate(value, versions=None):
        return dependency_hashes(value, hashes, language="en", profile="general", versions=versions)
    baseline = calculate(snapshot)
    changed = snapshot.model_copy(deep=True)
    seq, first, second = changed.sequences[0], changed.scenes[0], changed.scenes[1]
    versions = None
    if edit == "caption":
        seq.caption_style.color = "#FF0000"
    elif edit == "framing":
        seq.items[0].framing = "fill"
    elif edit == "voice":
        changed.settings.voice = "ryan"
    elif edit == "script":
        changed.script[0].text = "Changed"
    elif edit in {"scene", "candidate"}:
        alternative = new_id()
        changed.asset_ids.append(alternative)
        hashes[alternative] = digest(alternative)
        first.asset_choices.append(alternative)
        if edit == "scene":
            first.selected_asset_id = alternative
            seq.items[0].asset_id = alternative
    elif edit == "selection":
        changed.settings.selection_prompt = "Find a different kind of moment"
    else:
        versions = {"preset": "different-preset"}
    result = calculate(changed, versions)
    assert result["transcription"] == baseline["transcription"]
    assert result[f"visuals:{second.id}"] == baseline[f"visuals:{second.id}"]
    if edit not in {"voice", "script"}:
        assert result["narration"] == baseline["narration"]
        assert result["alignment"] == baseline["alignment"]
    else:
        assert result["narration"] != baseline["narration"] and result["alignment"] != baseline["alignment"]
        assert result[f"scene_timing:{first.id}"] != baseline[f"scene_timing:{first.id}"]
    if edit in {"voice", "caption", "framing", "candidate", "selection", "preset"}:
        assert result[f"visuals:{first.id}"] == baseline[f"visuals:{first.id}"]
    else:
        assert result[f"visuals:{first.id}"] != baseline[f"visuals:{first.id}"]
    if edit in {"candidate", "selection"}:
        assert result[f"render:{seq.id}"] == baseline[f"render:{seq.id}"]
    else:
        assert result[f"render:{seq.id}"] != baseline[f"render:{seq.id}"]
    if edit in {"framing", "scene", "candidate", "selection", "preset"}:
        assert result[f"captions:{seq.id}"] == baseline[f"captions:{seq.id}"]


def test_new_occurrence_ids_realign_same_audio_without_a_provider_request(repo, audio):
    provider, approved = Provider(audio), request()
    service = NarrationService(repo, provider)
    first = service.create(approved)
    revised = approved.model_copy(update={"script": [ScriptWord(id=new_id(), text=w.text) for w in approved.script]})
    second = service.create(revised)
    assert second.id != first.id and second.request == revised and second.outcome == "aligned"
    assert second.audio_asset_id == first.audio_asset_id and second.raw_timing_asset_id == first.raw_timing_asset_id
    assert [w.id for w in second.alignment.words] == [w.id for w in revised.script]
    assert service.resolve(first.id) == first and provider.calls == 1
    assert service.create(revised) == second and provider.calls == 1


def test_alignment_version_reuses_audio_but_provider_model_changes_synthesis(repo, audio, monkeypatch):
    import app.storage.narration_service as module
    provider, approved = Provider(audio), request()
    first = NarrationService(repo, provider).create(approved)
    monkeypatch.setattr(module, "ALIGNMENT_VERSION", "onset-alignment-test-v2")
    second = NarrationService(repo, provider).create(approved)
    assert second.input_hash != first.input_hash and second.audio_asset_id == first.audio_asset_id and provider.calls == 1
    provider.model = "changed-voice-model"
    third = NarrationService(repo, provider).create(approved)
    assert third.audio_asset_id != first.audio_asset_id and provider.calls == 2


def test_failed_alignment_preserves_and_reuses_independently_valid_audio(repo, audio):
    provider = Provider(audio, [{"type": "WordBoundary", "text": "different", "offset": 0, "duration": 1_000_000}])
    service, approved = NarrationService(repo, provider), request()
    first, second = service.create(approved), service.create(approved)
    assert first.outcome == second.outcome == "failed" and first.id != second.id
    assert first.error.code == second.error.code == "alignment_text_mismatch"
    assert first.audio_asset_id == second.audio_asset_id and provider.calls == 1
    assert service.resolve(first.id) == first
    assert CacheService(repo).find("narration", first.input_hash) is None


def test_distinct_occurrences_share_a_synthesis_lease(repo, audio):
    provider, approved = Provider(audio), request()
    entered, release = threading.Event(), threading.Event()
    original = provider.synthesize
    def held(*args):
        entered.set()
        assert release.wait(10)
        return original(*args)
    provider.synthesize = held
    revised = approved.model_copy(update={"script": [ScriptWord(id=new_id(), text=w.text) for w in approved.script]})
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(NarrationService(repo, provider).create, approved)
        try:
            assert entered.wait(10)
            with pytest.raises(StoreError) as error:
                NarrationService(repo, provider).create(revised)
            assert error.value.code == "narration_busy"
        finally:
            release.set()
        first = pending.result(15)
    second = NarrationService(repo, provider).create(revised)
    assert first.audio_asset_id == second.audio_asset_id and provider.calls == 1


def scene(index, brief):
    return {"scene_id": index, "visual_description": brief, "search_queries": [brief], "text": brief,
            "mood": "calm", "duration": .5}


def scene_acquirer(repo, calls):
    def acquire():
        calls.append(True)
        path = repo.store.root / "tmp" / f"{new_id()}.jpg"
        Image.new("RGB", (64, 96), "red").save(path)
        return {"path": str(path), "kind": "image", "effect": "pan_right", "width": 64, "height": 96}
    return acquire


def test_scene_replacement_and_timing_changes_reuse_other_originals_after_restart(repo):
    calls, service = [], SceneAssetService(repo)
    acquire = scene_acquirer(repo, calls)
    first, second = service.create(scene(1, "Forest"), acquire), service.create(scene(2, "Ocean"), acquire)
    root, original = repo.store.root, Path(first["path"]).read_bytes()
    reopened = Database(root)
    reopened.upgrade()
    try:
        service = SceneAssetService(Repository(reopened))
        assert service.create({**scene(1, "Forest"), "duration": 4}, acquire) == first
        assert service.create(scene(2, "Ocean"), acquire) == second
        replacement = service.create(scene(2, "Mountains"), acquire)
        assert replacement["asset_id"] != second["asset_id"] and len(calls) == 3
        assert service.create(scene(1, "Forest"), acquire) == first
        assert Path(first["path"]).read_bytes() == original and Path(second["path"]).is_file()
    finally:
        reopened.close()


@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_damaged_scene_original_is_rebuilt_and_rejected_evidence_is_retained(repo, damage):
    calls, service = [], SceneAssetService(repo)
    acquire = scene_acquirer(repo, calls)
    first = service.create(scene(1, "Forest"), acquire)
    path = Path(first["path"])
    path.unlink() if damage == "missing" else path.write_bytes(b"changed")
    second = service.create(scene(1, "Forest"), acquire)
    assert second["asset_id"] != first["asset_id"] and len(calls) == 2
    assert service.create(scene(1, "Forest"), acquire) == second and len(calls) == 2
    with repo.engine.connect() as connection:
        assert connection.execute(sa.select(sa.func.count()).select_from(t.artifact_cache_rejections)).scalar_one() == 1
        assert connection.execute(sa.select(sa.func.count()).select_from(t.scene_assets)).scalar_one() == 2
    with pytest.raises(sa.exc.IntegrityError, match="immutable"):
        with repo.engine.begin() as connection:
            connection.execute(t.artifact_cache_rejections.delete())


def test_cancelled_scene_acquisition_cannot_publish_a_cache_or_asset(repo):
    job, calls = queued(repo, stages=("only",)), []
    queue = JobQueue(repo)
    def handler(context):
        def acquire():
            result = scene_acquirer(repo, calls)()
            queue.cancel(job.id)
            return result
        SceneAssetService(repo).create(scene(1, "Forest"), acquire)
        return StageOutput()
    assert Worker(repo, handler=handler).run_once()
    assert repo.get_job(job.id).state == "cancelled"
    with repo.engine.connect() as connection:
        assert connection.execute(sa.select(sa.func.count()).select_from(t.scene_assets)).scalar_one() == 0
        assert connection.execute(sa.select(sa.func.count()).select_from(t.artifact_cache)).scalar_one() == 0


def test_identical_new_revision_reuses_export_bytes_and_keeps_both_identities(repo, media, encodes):
    project_id, revision, source = saved(repo, media)
    service = PreviewService(repo)
    first = service.create_export(project_id, PreviewRequest(revision=2, sequence_id=revision.snapshot.sequences[0].id))
    repo.save(project_id, 2, name="New project name")
    second = service.create_export(project_id, PreviewRequest(revision=3, sequence_id=first.sequence_id))
    assert first.asset_id == second.asset_id and first.id != second.id
    assert first.revision == 2 and second.revision == 3 and len(encodes) == 1
    assert repo.get_export(first.id) == first and len(repo.list_exports(project_id)) == 2
    assert sha256_file(AssetService(repo).resolve(source.id)[1]) == source.sha256


def test_caption_and_framing_edits_render_again_without_new_analysis(repo, media, encodes):
    project_id, revision, source = saved(repo, media)
    service = PreviewService(repo)
    first = service.create_export(project_id, PreviewRequest(revision=2, sequence_id=revision.snapshot.sequences[0].id))
    baseline = repo.hashes(project_id, 2)
    modified = revision.snapshot.model_copy(deep=True)
    modified.sequences[0].caption_style.position = "top"
    modified.sequences[0].items[0].framing = "fill"
    repo.save(project_id, 2, modified)
    second = service.create_export(project_id, PreviewRequest(revision=3, sequence_id=first.sequence_id))
    after = repo.hashes(project_id, 3)
    assert after["transcription"] == baseline["transcription"] and after["narration"] == baseline["narration"]
    assert first.asset_id != second.asset_id and len(encodes) == 2
    assert sha256_file(AssetService(repo).resolve(source.id)[1]) == source.sha256


def test_renderer_fingerprint_changes_invalidate_cached_outputs(repo, media, encodes, monkeypatch):
    import app.storage.preview_service as module
    project_id, revision, _ = saved(repo, media)
    service = PreviewService(repo)
    req = PreviewRequest(revision=2, sequence_id=revision.snapshot.sequences[0].id)
    first = service.create_export(project_id, req)
    versions = module.render_fingerprints()
    monkeypatch.setattr(module, "render_fingerprints", lambda: {**versions, "font": "0" * 64})
    second = service.create_export(project_id, req)
    assert first.asset_id != second.asset_id and first.input_hash != second.input_hash and len(encodes) == 2
    assert second.dependency_versions["font"] == "0" * 64


def test_font_fingerprint_uses_bytes_even_with_unchanged_size_and_timestamp(repo, tmp_path):
    font = tmp_path / "font.ttf"
    shutil.copyfile(get_settings().font_path, font)
    settings = replace(get_settings(), font_path=font)
    first = render_fingerprints(settings)
    import os
    before = font.stat()
    body = bytearray(font.read_bytes())
    body[-1] ^= 1
    font.write_bytes(body)
    os.utime(font, ns=(before.st_atime_ns, before.st_mtime_ns))
    second = render_fingerprints(settings)
    assert first["font"] != second["font"] and first["ffmpeg"] == second["ffmpeg"]


def test_lost_export_commit_acknowledgement_preserves_registered_output(repo, media, encodes, monkeypatch):
    project_id, revision, source = saved(repo, media)
    original = repo.record_export
    def lost(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("lost acknowledgement")
    monkeypatch.setattr(repo, "record_export", lost)
    req = PreviewRequest(revision=2, sequence_id=revision.snapshot.sequences[0].id)
    with pytest.raises(RuntimeError, match="lost acknowledgement"):
        PreviewService(repo).create_export(project_id, req)
    recorded = repo.list_exports(project_id)[0]
    validate_media(AssetService(repo).resolve(recorded.asset_id)[1], required=("video", "audio"))
    monkeypatch.setattr(repo, "record_export", original)
    assert PreviewService(repo).create_export(project_id, req) == recorded and len(encodes) == 1
    assert AssetService(repo).resolve(source.id)[0].sha256 == source.sha256


def test_changed_saved_stage_data_is_rejected_before_a_later_stage_runs(repo):
    job, entered = queued(repo), []
    def handler(context):
        entered.append(context.claim.stage)
        return StageOutput(data={"script": "Approved words"})
    worker = Worker(repo, handler=handler)
    assert worker.run_once()
    first = repo.get_job(job.id).stages[0]
    assert first.checkpoint_hash is not None
    with repo.engine.begin() as connection:
        results = connection.execute(sa.select(t.job_queue.c.results).where(t.job_queue.c.job_id == job.id)).scalar_one()
        results["first"]["data"]["script"] = "Changed without an edit"
        connection.execute(t.job_queue.update().where(t.job_queue.c.job_id == job.id).values(results=results))
    assert worker.run_once()
    failure = repo.get_job(job.id)
    assert failure.state == "failed" and failure.errors[0].code == "checkpoint_mismatch" and entered == ["first"]
    assert failure.stages[0].checkpoint_hash == first.checkpoint_hash


def test_checkpoint_checks_indirect_narration_artifacts_even_if_not_listed_as_outputs(repo, audio):
    job, provider, entered = queued(repo), Provider(audio), []
    def handler(context):
        entered.append(context.claim.stage)
        result = NarrationService(repo, provider).create(request())
        return StageOutput(narration_ids=[result.id])
    worker = Worker(repo, handler=handler)
    assert worker.run_once()
    saved = repo.get_job(job.id)
    narration = repo.get_narration(saved.narration_ids[0])
    repo.asset_path(narration.raw_timing_asset_id)[1].write_bytes(b"damaged indirectly referenced timing")
    assert worker.run_once()
    failed = repo.get_job(job.id)
    assert failed.state == "failed" and failed.errors[0].code == "asset_changed"
    assert entered == ["first"] and provider.calls == 1
    assert repo.get_narration(narration.id) == narration


def test_creation_crash_after_registration_reuses_final_bytes_without_encoding(repo, media, encodes, monkeypatch):
    job, source, provider = narrated_job(repo, media, monkeypatch)
    worker = Worker(repo)
    assert worker.run_once() and worker.run_once()
    claim = worker.queue.claim(new_id())
    lost = threading.Event()
    from app.worker.runtime import StageContext
    from app.worker.workflows import execute
    from app.providers.usage import usage_scope
    context = StageContext(worker.queue, claim, lost)
    with usage_scope(context), operation(repo, claim.plan.workflow, job_id=job.id, owner_id=claim.attempt_id,
            owner_check=context.assert_lease, check_on_exit=False):
        output = execute(context)
    assert len(encodes) == 1 and output.artifact_ids
    clock = Clock()
    clock.advance(31)
    restarted = Worker(repo)
    restarted.queue.clock = clock
    completed = finish(restarted, job.id)
    assert completed.state == "completed" and completed.artifact_ids == output.artifact_ids
    assert provider.calls == 1 and len(encodes) == 1
    assert AssetService(repo).resolve(source.id)[0].sha256 == source.sha256


@pytest.fixture
def events():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("clipr.events")
    level, propagate = logger.level, logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    yield stream
    logger.removeHandler(handler)
    logger.setLevel(level)
    logger.propagate = propagate


def records(events):
    return [json.loads(line) for line in events.getvalue().splitlines()]


def test_logs_allow_only_redacted_fields_and_never_serialize_messages(repo, events, monkeypatch):
    secret = "sk-private-value-that-must-stay-private"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    get_settings.cache_clear()
    trace = new_id()
    with trace_scope(trace):
        log_event("redaction_check", model=secret, provider="gemini", prompt=secret,
                  url="https://private.invalid/?key=" + secret, diagnostics=secret, code="provider_request_failed")
        logging.getLogger("clipr.events").error("URL and provider body: %s", secret, exc_info=RuntimeError(secret))
    assert secret not in events.getvalue() and "private.invalid" not in events.getvalue()
    data = records(events)
    assert data[0]["trace_id"] == trace and data[0]["model"] == "[redacted]"
    assert data[0]["code"] == "provider_request_failed" and data[1]["event"] == "diagnostic"


def test_stage_logs_correlate_errors_timing_queue_age_and_retries(repo, events):
    clock, entered = Clock(), []
    queue = JobQueue(repo, clock=clock)
    job = queued(repo, stages=("only",), queue=queue)
    clock.advance(2)
    def fail(context):
        entered.append(True)
        clock.advance(1)
        raise MediaError("fixture_failure", "Private diagnostic detail", diagnostics="never-log-this")
    worker = Worker(repo, handler=fail)
    worker.queue = queue
    assert worker.run_once()
    result = repo.get_job(job.id)
    attempt = result.stages[0].attempts[-1]
    assert result.errors[0].trace_id == attempt.trace_id
    data = records(events)
    claimed = next(r for r in data if r["event"] == "job_claimed")
    failed = next(r for r in data if r["event"] == "job_failed")
    assert claimed["queue_age_us"] == 2_000_000 and failed["stage_duration_us"] == 1_000_000
    assert claimed["trace_id"] == failed["trace_id"] == attempt.trace_id and failed["retry_count"] == 0
    assert "Private diagnostic detail" not in events.getvalue() and "never-log-this" not in events.getvalue()


def test_reported_zero_cost_is_distinct_from_an_unknown_price(repo, events):
    trace = new_id()
    with trace_scope(trace), operation(repo, "usage-fixture"):
        with provider_call("offline", "unpriced", requested_input_units=4, input_unit="characters"):
            pass
        with provider_call("offline", "priced", requested_input_units=5, input_unit="characters") as receipt:
            receipt.report(input_units=3, output_units=2, unit="tokens", cost_microunits=0, currency="USD")
    data = [r for r in records(events) if r["event"] == "execution_provider_observed"]
    assert data[0]["price_state"] == "unknown" and "reported_cost_microunits" not in data[0]
    assert data[1]["price_state"] == "reported" and data[1]["reported_cost_microunits"] == 0
    assert data[1]["reported_input_units"] == 3 and data[1]["reported_output_units"] == 2
    assert all(r["trace_id"] == trace for r in data)


def test_rolled_back_job_event_is_not_logged_as_committed(repo, events):
    queue, job = JobQueue(repo), queued(repo)
    before = queue.events(job.id)
    events.truncate(0)
    events.seek(0)
    with pytest.raises(RuntimeError):
        with queue.transaction() as connection:
            queue._event(connection, job.id, "failed", "Rollback fixture")
            raise RuntimeError("rollback")
    assert queue.events(job.id) == before and not records(events)


def test_api_errors_share_the_returned_trace_id_without_echoing_inputs(repo, events, monkeypatch):
    import main
    monkeypatch.setattr(main, "settings", get_settings())
    with TestClient(main.app) as client:
        response = client.get(f"/api/v1/jobs/{new_id()}")
    assert response.status_code == 404
    error = response.json()["error"]
    assert response.headers["X-Clipr-Trace-ID"] == error["trace_id"]
    assert any(r["trace_id"] == error["trace_id"] and r["code"] == error["code"] for r in records(events) if "code" in r)


def test_cache_migration_preserves_existing_proxy_speech_links_and_lazy_reuse(repo, media, tmp_path):
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    proxy = ProxyService(repo).create(source.id)
    from app.domain.speech import TranscriptionRequest
    provider = FakeProvider()
    speech = SpeechService(repo, provider).create(source.id, TranscriptionRequest(proxy_id=proxy.id))
    assert speech.outcome == "speech" and len(provider.calls) == 1
    with repo.engine.connect() as connection:
        assets = [dict(row) for row in connection.execute(sa.select(t.assets)).mappings()]
        proxies = [dict(row) for row in connection.execute(sa.select(t.analysis_proxies)).mappings()]
        analyses = [dict(row) for row in connection.execute(sa.select(t.speech_analyses)).mappings()]
    legacy = Database(tmp_path / "pre-cache")
    legacy.upgrade("0009")
    try:
        for row in assets:
            original = repo._path(row["storage_key"])
            target = legacy.store.root / row["storage_key"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
        with legacy.engine.begin() as connection:
            connection.execute(t.assets.insert(), assets)
            connection.execute(t.analysis_proxies.insert(), proxies)
            connection.execute(t.speech_analyses.insert(), analyses)
        legacy.upgrade()
        restored = Repository(legacy)
        with legacy.engine.connect() as connection:
            assert [dict(row) for row in connection.execute(sa.select(t.assets)).mappings()] == assets
            assert [dict(row) for row in connection.execute(sa.select(t.analysis_proxies)).mappings()] == proxies
            assert [dict(row) for row in connection.execute(sa.select(t.speech_analyses)).mappings()] == analyses
            assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []
            assert connection.execute(sa.select(sa.func.count()).select_from(t.artifact_cache)).scalar_one() == 0
        assert ProxyService(restored).create(source.id, proxy.spec) == proxy
        assert SpeechService(restored, provider).create(source.id, speech.request) == speech and len(provider.calls) == 1
        with legacy.engine.begin() as connection:
            # Equivalent new proxy attempts can coexist with old immutable links.
            replacement = proxy.model_copy(update={"id": new_id()})
            connection.execute(t.analysis_proxies.insert().values(id=replacement.id, source_asset_id=source.id,
                proxy_asset_id=proxy.proxy_asset_id, frame_map_asset_id=proxy.frame_map_asset_id,
                input_hash=proxy.input_hash, record=replacement.model_dump(mode="json")))
        with pytest.raises(sa.exc.IntegrityError, match="immutable"):
            with legacy.engine.begin() as connection:
                connection.execute(t.analysis_proxies.update().values(record={}))
        assert restored.get_speech_analysis(speech.id) == speech
        assert AssetService(restored).resolve(source.id)[0].sha256 == source.sha256
    finally:
        legacy.close()


def test_cache_cannot_authorize_an_unvalidated_asset_or_mismatched_request(repo, audio):
    source = AssetService(repo).import_source_path(audio)
    unvalidated = source.model_copy(update={"id": new_id(), "validator_version": "asserted-without-decode"})
    path = repo.store.root / "uploads" / f"{unvalidated.id}.mp3"
    shutil.copyfile(AssetService(repo).resolve(source.id)[1], path)
    repo.register_asset(unvalidated, path)
    assert CacheService(repo).register("creation", digest("unvalidated"), unvalidated) is None
    with pytest.raises(StoreError) as error:
        AssetService(repo).resolve(unvalidated.id)
    assert error.value.code == "asset_changed"
    narration = NarrationService(repo, Provider(audio)).create(request())
    with pytest.raises(StoreError) as error:
        CacheService(repo).register("narration", digest("different request"), narration)
    assert error.value.code == "cache_dependency_changed"
    assert CacheService(repo).find("narration", digest("different request")) is None
