import asyncio
import json
import shutil
import threading

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest
import sqlalchemy as sa

from app.domain.base import new_id
from app.domain.narration import Narration, NarrationRequest
from app.domain.timeline import ScriptWord
from app.media.errors import MediaError
from app.media.probe import binary
from app.media.process import run_process
from app.providers.edge_narration import EdgeNarrationProvider
from app.providers.narration_alignment import align_boundaries
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.narration_service import NarrationService
from app.storage.repository import Repository, StoreError
from app.storage import tables as t
from test_speech import environment, repo


def request(text="Go, go! Dr. Singh paid $42."):
    return NarrationRequest(text=text, script=[ScriptWord(id=new_id(), text=word) for word in text.split()])


def boundaries(req):
    return [{"type": "WordBoundary", "text": word.text, "offset": 1_000_000 + i * 6_000_000, "duration": 2_000_000}
            for i, word in enumerate(req.script)]


def aligned(req, events=None):
    return align_boundaries(json.dumps(events if events is not None else boundaries(req)).encode(), req.script, 4_000_000)


def test_approved_words_repetitions_numbers_punctuation_and_pauses_keep_ids():
    req = request()
    result = aligned(req)
    assert result.timing_granularity == "word"
    assert [(w.id, w.text) for w in result.words] == [(w.id, w.text) for w in req.script]
    assert result.words[1].source.start_us == 700_000
    assert result.words[1].source.start_us - result.words[0].source.end_us == 400_000
    assert result.words[-1].text == "$42."


@pytest.mark.parametrize("field,value", [("offset", -1), ("offset", 0.5), ("offset", True), ("duration", 0),
    ("duration", float("nan")), ("duration", "2000"), ("offset", 40_000_000), ("text", "wrong"), ("text", ""), ("type", "Unknown")])
def test_malformed_or_mismatched_timing_never_replaces_canonical_script(field, value):
    req = request()
    before = req.model_dump()
    events = boundaries(req)
    events[0][field] = value
    with pytest.raises(MediaError):
        aligned(req, events)
    assert req.model_dump() == before


def test_segment_and_split_word_timing_remain_explicitly_coarse():
    req = request("Don't stop.")
    sentence = [{"type": "SentenceBoundary", "text": "Don't stop.", "offset": 1_000_000, "duration": 10_000_000}]
    result = aligned(req, sentence)
    assert result.timing_granularity == "segment" and result.words == []
    assert result.phrases[0].script_word_ids == [w.id for w in req.script]
    events = [{"type": "WordBoundary", "text": text, "offset": i * 3_000_000, "duration": 2_000_000}
              for i, text in enumerate(["Don", "t", "stop"])]
    result = aligned(req, events)
    assert result.timing_granularity == "segment" and not result.words
    assert [p.text for p in result.phrases] == ["Don't", "stop."]


def test_missing_extra_reordered_overlapping_or_segment_as_word_is_rejected():
    req = request()
    events = boundaries(req)
    for invalid in (events[:-1], events[::-1], events + events[-1:]):
        with pytest.raises(MediaError):
            aligned(req, invalid)
    whole_phrase = aligned(req, [dict(events[0], text=req.text)])
    assert whole_phrase.timing_granularity == "segment" and whole_phrase.words == []
    events[1]["offset"] = events[0]["offset"]
    with pytest.raises(MediaError) as error:
        aligned(req, events)
    assert error.value.code == "alignment_order"


def test_standalone_punctuation_is_preserved_without_fabricating_onsets():
    req = request("Wait — go!")
    events = [{"type": "WordBoundary", "text": text, "offset": i * 5_000_000, "duration": 2_000_000}
              for i, text in enumerate(["Wait", "go"])]
    result = aligned(req, events)
    assert result.timing_granularity == "segment" and result.words == []
    assert result.phrases[0].text == req.text
    assert result.phrases[0].script_word_ids == [w.id for w in req.script]


def test_request_cannot_claim_a_different_approved_script_or_duplicate_ids():
    req = request()
    with pytest.raises(ValidationError):
        NarrationRequest.model_validate({**req.model_dump(), "text": "Another script"})
    bad = req.model_dump()
    bad["script"][1]["id"] = bad["script"][0]["id"]
    with pytest.raises(ValidationError):
        NarrationRequest.model_validate(bad)


@pytest.fixture(scope="module")
def audio(tmp_path_factory):
    path = tmp_path_factory.mktemp("narration") / "fixture.mp3"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
                 "-ac", "1", "-ar", "24000", "-c:a", "libmp3lame", "-b:a", "48k", str(path)])
    return path


class Provider:
    provider, version = "offline", "narration-v1"
    max_audio_bytes, max_timing_bytes = 1024 * 1024, 2 * 1024 * 1024

    def __init__(self, audio, events=None):
        self.audio, self.events, self.calls = audio, events, 0

    def synthesize(self, req, path):
        self.calls += 1
        shutil.copyfile(self.audio, path)
        return json.dumps(boundaries(req) if self.events is None else self.events).encode()


def test_persisted_audio_raw_timing_script_and_alignment_survive_restart(repo, audio):
    req, provider = request(), Provider(audio)
    result = NarrationService(repo, provider).create(req)
    assert result.outcome == "aligned" and result.request == req
    assert AssetService(repo).resolve(result.audio_asset_id)[1].read_bytes() == audio.read_bytes()
    assert json.loads(AssetService(repo).resolve(result.raw_timing_asset_id)[1].read_bytes()) == boundaries(req)
    restarted = Database(repo.store.root)
    restarted.upgrade()
    try:
        service = NarrationService(Repository(restarted), provider)
        assert service.resolve(result.id) == result
        assert service.create(req) == result and provider.calls == 1
    finally:
        restarted.close()
    assert not list((repo.store.root / "tmp").iterdir())
    with repo.engine.begin() as connection:
        with pytest.raises(sa.exc.IntegrityError):
            connection.execute(t.narrations.delete().where(t.narrations.c.id == result.id))


def test_failed_alignment_retains_audio_raw_and_approved_words(repo, audio):
    req = request()
    result = NarrationService(repo, Provider(audio, [{"type": "WordBoundary", "text": "wrong", "offset": 0, "duration": 1000000}])).create(req)
    assert result.outcome == "failed" and result.error.code == "alignment_text_mismatch"
    assert result.request == req and result.alignment is None
    assert result.audio_asset_id and result.raw_timing_asset_id
    assert NarrationService(repo).resolve(result.id) == result


def test_coarse_alignment_is_explicit_and_corrupt_cached_audio_is_rebuilt(repo, audio):
    req = request()
    provider = Provider(audio, [{"type": "SentenceBoundary", "text": req.text, "offset": 0, "duration": 30000000}])
    result = NarrationService(repo, provider).create(req)
    assert result.outcome == "coarse" and result.warnings and not result.alignment.words
    assert NarrationService(repo, provider).create(req) == result and provider.calls == 1
    repo.asset_path(result.audio_asset_id)[1].write_bytes(b"changed")
    with pytest.raises(StoreError) as error:
        NarrationService(repo, provider).resolve(result.id)
    assert error.value.code == "asset_changed"
    replacement = NarrationService(repo, provider).create(req)
    assert replacement.id != result.id and replacement.outcome == "coarse" and provider.calls == 2
    assert NarrationService(repo, provider).create(req) == replacement and provider.calls == 2


def test_voice_rate_script_and_adapter_changes_invalidate_alignment_cache(repo, audio):
    req, provider = request(), Provider(audio)
    service = NarrationService(repo, provider)
    service.create(req)
    for changed in (req.model_copy(update={"voice": "guy"}), req.model_copy(update={"rate_percent": 20}), request("New words.")):
        service.create(changed)
    provider.version = "v2"
    service.create(req)
    assert provider.calls == 5


def test_edge_adapter_requests_word_events_and_captures_original_boundaries(repo, audio):
    calls = []
    req = request()
    events = boundaries(req)
    class Communicate:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))
        async def stream(self):
            yield {"type": "audio", "data": audio.read_bytes()}
            for event in events:
                yield event
    provider = EdgeNarrationProvider(Communicate)
    result = NarrationService(repo, provider).create(req)
    assert result.outcome == "aligned"
    assert calls[0][0] == (req.text, "en-US-ChristopherNeural")
    assert calls[0][1]["boundary"] == "WordBoundary"
    assert json.loads(AssetService(repo).resolve(result.raw_timing_asset_id)[1].read_bytes()) == events


@pytest.mark.parametrize("kind", ["bytes", "timeout", "missing_audio"])
def test_edge_adapter_limits_never_publish_incomplete_audio(repo, audio, kind):
    class Communicate:
        def __init__(self, *args, **kwargs):
            pass
        async def stream(self):
            if kind == "timeout":
                await asyncio.sleep(2)
            if kind != "missing_audio":
                yield {"type": "audio", "data": audio.read_bytes()}
    provider = EdgeNarrationProvider(Communicate)
    if kind == "bytes":
        provider.max_audio_bytes = 1
    provider.timeout_seconds = .02 if kind == "timeout" else 2
    result = NarrationService(repo, provider).create(request())
    assert result.outcome == "failed" and result.audio_asset_id is None and result.raw_timing_asset_id is None
    assert not list((repo.store.root / "tmp").iterdir())


def test_legacy_generator_uses_approved_words_and_explicit_coarse_phrases(repo, audio, monkeypatch):
    import voice_generator
    import app.storage.narration_service as module
    provider = Provider(audio)
    monkeypatch.setattr(module, "EdgeNarrationProvider", lambda: provider)
    output = repo.store.root / "shorts" / "voice.mp3"
    words = voice_generator.generate_voice("Go, go!", "guy", str(output), repo)
    assert [w["word"] for w in words] == ["Go,", "go!"] and words[0]["id"] != words[1]["id"]
    assert output.read_bytes() == audio.read_bytes()
    provider.events = [{"type": "SentenceBoundary", "text": "Go, go!", "offset": 0, "duration": 10000000}]
    provider.version = "coarse-boundaries-v2"
    coarse = repo.store.root / "shorts" / "coarse.mp3"
    phrases = voice_generator.generate_voice("Go, go!", "guy", str(coarse), repo)
    assert len(phrases) == 1 and phrases[0]["text"] == "Go, go!"
    assert phrases[0]["timing_granularity"] == "segment" and len(phrases[0]["word_ids"]) == 2
    assert "word" not in phrases[0] and coarse.read_bytes() == audio.read_bytes()


def test_api_keeps_health_responsive_and_reopens_narration(environment, audio, monkeypatch):
    import main
    import app.storage.narration_service as module
    monkeypatch.setattr(main, "settings", environment)
    provider, entered, release = Provider(audio), threading.Event(), threading.Event()
    original = provider.synthesize
    def held(req, path):
        entered.set()
        assert release.wait(15)
        return original(req, path)
    provider.synthesize = held
    monkeypatch.setattr(module, "EdgeNarrationProvider", lambda: provider)
    req = request()
    with TestClient(main.app) as client:
        responses = []
        thread = threading.Thread(target=lambda: responses.append(client.post("/api/v1/narrations", json=req.model_dump(mode="json"))))
        thread.start()
        try:
            assert entered.wait(15)
            assert client.get("/health").status_code == 200
            assert client.post("/api/v1/narrations", json=req.model_dump(mode="json")).status_code == 429
        finally:
            release.set()
            thread.join(15)
        assert responses[0].status_code == 201
        result = responses[0].json()
        assert result["outcome"] == "aligned"
    with TestClient(main.app) as client:
        assert client.get(f"/api/v1/narrations/{result['id']}").json() == result
        assert client.get(f"/api/v1/assets/{result['raw_timing_asset_id']}/content").headers["x-content-type-options"] == "nosniff"
        assert client.post("/api/v1/narrations", json=req.model_dump(mode="json")).json() == result
        assert provider.calls == 1


def test_upgrade_from_0005_preserves_old_rows(environment):
    from app.domain.records import ProjectCreate
    database = Database(environment.data_dir)
    database.upgrade("0005")
    repo = Repository(database)
    project = repo.create_project(ProjectCreate(name="Before narration"))
    database.upgrade()
    assert repo.get_project(project.id) == project
    with repo.engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar() == "0012"
    database.close()
