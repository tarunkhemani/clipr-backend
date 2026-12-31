from dataclasses import replace
import io
import json
from pathlib import Path
import threading
import wave

from fastapi.testclient import TestClient
import httpx
import numpy as np
from pydantic import ValidationError
import pytest
import sqlalchemy as sa

from app.core.settings import get_settings, initialize_storage
from app.domain.base import new_id
from app.domain.records import ProjectCreate
from app.domain.speech import SpeechAnalysis, TranscriptionRequest, text_key
from app.domain.timeline import EditSnapshot, Interval
from app.media.errors import MediaError
from app.providers.groq_speech import GroqTranscriptionProvider
from app.providers.speech import AudioInput, ProviderResponse, SpeechLimits
from app.providers.speech_normalization import normalize_response
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.proxy_service import ProxyService
from app.storage.repository import Repository, StoreError
from app.storage.speech_service import SpeechService
from app.storage import tables as t


def response():
    return {"text": "Go, go!", "language": "english", "words": [
        {"word": "Go,", "start": 0.12, "end": 0.3, "probability": 0.9},
        {"word": "go!", "start": 0.7, "end": 0.92}],
        "segments": [{"text": "Go, go!", "start": 0.1, "end": 0.95, "avg_logprob": -0.2}]}


def normalized(payload=None, **kwargs):
    return normalize_response(json.dumps(payload if payload is not None else response()).encode(),
        analysis_id="1" * 32, source_asset_id="2" * 32, raw_asset_id="3" * 32, duration_us=1_000_000, **kwargs)


def test_word_occurrences_preserve_pause_confidence_and_microseconds():
    first, warnings = normalized(source_start_us=5_000_000)
    assert not warnings
    assert first == normalized(source_start_us=5_000_000)[0]
    assert first.language == "en" and first.timing_granularity == "word"
    assert [w.source.start_us for w in first.words] == [5_120_000, 5_700_000]
    assert first.words[0].id != first.words[1].id
    assert first.words[0].confidence == 0.9 and first.words[1].confidence == 0.819  # its passage: exp(-0.2)
    assert first.segment_texts == ["Go, go!"] and first.raw_asr_asset_id == "3" * 32


@pytest.mark.parametrize("requested_language", [None, "el"])
def test_groq_modern_greek_label_keeps_measured_text_and_source_offset(requested_language):
    payload = {"text": "Γεια σας!", "language": "Modern Greek (1453-)", "words": [
        {"word": "Γεια", "start": 0.12, "end": 0.3},
        {"word": "σας!", "start": 0.32, "end": 0.6}],
        "segments": [{"text": "Γεια σας!", "start": 0.1, "end": 0.64}]}
    transcript, warnings = normalized(payload, requested_language=requested_language, source_start_us=7_000_000)
    assert transcript.language == "el" and transcript.timing_granularity == "word"
    assert transcript.text == "Γεια σας!" and not warnings
    assert [(word.text, word.source.start_us, word.source.end_us) for word in transcript.words] == [
        ("Γεια", 7_120_000, 7_300_000), ("σας!", 7_320_000, 7_600_000)]


def test_segment_timing_is_never_split_into_fabricated_words():
    payload = response()
    payload.pop("words")
    transcript, warnings = normalized(payload)
    assert transcript.words == [] and transcript.timing_granularity == "segment"
    assert transcript.segment_texts == ["Go, go!"]
    assert "word highlighting" in warnings[0]


def test_conflicting_word_track_can_use_complete_valid_segments():
    payload = response()
    payload["words"][-1].update(word="gone", end=1.48)
    transcript, warnings = normalized(payload, source_start_us=2_000_000)
    assert transcript.text == payload["text"] and transcript.words == []
    assert transcript.timing_granularity == "segment"
    assert transcript.segment_texts == ["Go, go!"]
    assert transcript.segments == [Interval(start_us=2_100_000, end_us=2_950_000)]
    assert any("word track disagrees" in message for message in warnings)
    payload["segments"][0]["end"] = 1.1
    with pytest.raises(MediaError, match="outside"):
        normalized(payload)
    del payload["segments"]
    with pytest.raises(MediaError, match="no timed segments"):
        normalized(payload)


def test_last_word_overrun_retains_bounded_phrases_without_clamping():
    payload = response()
    payload["words"][-1]["end"] = 1.48
    transcript, warnings = normalized(payload, source_start_us=62_780_000)
    assert transcript.timing_granularity == "segment" and not transcript.words
    assert transcript.segment_texts == ["Go, go!"]
    assert transcript.segments == [Interval(start_us=62_880_000, end_us=63_730_000)]
    assert any("exceed the audio duration" in warning for warning in warnings)

    with pytest.raises(MediaError, match="outside"):
        normalized({**payload, "segments": []})
    payload["words"][0]["end"] = 1.1
    with pytest.raises(MediaError, match="outside"):
        normalized(payload)


@pytest.mark.parametrize("at", [0, 0.45, 1.0])
def test_blank_point_segment_is_ignored_without_losing_speech_or_changing_its_clock(at):
    payload = response()
    payload["words"][-1].update(word="gone", end=1.48)
    payload["segments"].insert(0, {"text": "", "start": at, "end": at})
    transcript, warnings = normalized(payload, source_start_us=595_000_000)
    assert transcript.segment_texts == [payload["text"]] and transcript.words == []
    assert transcript.segments == [Interval(start_us=595_100_000, end_us=595_950_000)]
    assert any("zero-duration" in warning for warning in warnings)
    payload["segments"][-1]["text"] = "Go!"
    with pytest.raises(MediaError, match="complete text"):
        normalized(payload)


@pytest.mark.parametrize("entry", [
    {"text": "lost", "start": 0.4, "end": 0.4}, {"text": "", "start": 0.4, "end": 0.5},
    {"text": "", "start": 1.1, "end": 1.1}, {"text": "", "start": -0.5, "end": -0.5},
    {"text": "", "start": 0.5, "end": 0.3}, {"start": 0.4, "end": 0.4},
])
def test_invalid_segment_cannot_be_discarded_as_an_empty_point(entry):
    payload = response()
    payload["segments"].append(entry)
    with pytest.raises(MediaError):
        normalized(payload)


def test_marker_only_response_distinguishes_silence_from_missing_timing():
    payload = {"text": "", "language": "en", "segments": [{"text": "  ", "start": 0, "end": 0}]}
    assert normalized(payload)[0] is None
    with pytest.raises(MediaError, match="without usable timing"):
        normalized({**payload, "text": "Speech"})


def test_final_segment_overrun_uses_only_its_matching_measured_words():
    payload = {"text": "Earlier. Thank you.", "language": "English",
        "segments": [{"text": "Earlier.", "start": .1, "end": .4},
                     {"text": "Thank you.", "start": .6, "end": 30.6}],
        "words": [{"word": "Early", "start": .1, "end": .3},
                  {"word": "Thank", "start": .6, "end": .75},
                  {"word": "you", "start": .75, "end": .82}]}
    transcript, warnings = normalized(payload, source_start_us=2_000_000)
    assert transcript.timing_granularity == "segment" and not transcript.words
    assert transcript.segment_texts == ["Earlier.", "Thank you."]
    assert transcript.segments == [Interval(start_us=2_100_000, end_us=2_400_000),
                                   Interval(start_us=2_600_000, end_us=2_820_000)]
    assert any("recovered from matching word timestamps" in w for w in warnings)

    # A different occurrence, missing text, or overrunning word supplies no endpoint.
    for change in ({"start": .61}, {"word": "thanks"}, {"end": 1.01}):
        words = [dict(word) for word in payload["words"]]
        words[1].update(change)
        with pytest.raises(MediaError):
            normalized({**payload, "words": words})


def test_unmeasured_final_phrase_can_use_complete_word_timing_but_cannot_hide_an_invalid_prefix():
    payload = {"text": "Before. Later.", "language": "en",
        "segments": [{"text": "Before.", "start": .1, "end": .3}, {"text": "Later.", "start": .7, "end": 1.2}],
        "words": [{"word": "Before", "start": .1, "end": .3}, {"word": "Later", "start": .72, "end": .95}]}
    gaps = []
    transcript, _ = normalized(payload, timing_conflicts=gaps)
    assert not gaps and not transcript.segments and transcript.words[-1].source == Interval(start_us=720_000, end_us=950_000)
    payload["words"][-1]["end"] = 1.3
    transcript, _ = normalized(payload, timing_conflicts=gaps)
    assert gaps == [Interval(start_us=300_000, end_us=1_000_000)]
    assert transcript.segment_texts == ["Before."] and not transcript.words
    payload["segments"][0]["end"] = 1.1
    gaps = []
    with pytest.raises(MediaError):
        normalized(payload, timing_conflicts=gaps)
    assert not gaps


def test_reversed_segment_with_conflicting_words_leaves_an_explicit_source_gap():
    # A provider phrase joined two passages whose word times jump backward.
    payload = {"text": "Before. First then second. After.", "language": "en",
        "segments": [{"text": "Before.", "start": .1, "end": .2},
                     {"text": "First then second.", "start": .55, "end": .45},
                     {"text": "After.", "start": .7, "end": .9}],
        "words": [{"word": "Before", "start": .1, "end": .2},
                  {"word": "First", "start": .55, "end": .6},
                  {"word": "then", "start": .6, "end": .61},
                  {"word": "second", "start": .4, "end": .45},
                  {"word": "After", "start": .7, "end": .9}]}
    with pytest.raises(MediaError, match="before its start"):
        normalized(payload)
    gaps = []
    transcript, warnings = normalized(payload, source_start_us=2_975_000_000, timing_conflicts=gaps)
    assert gaps == [Interval(start_us=2_975_200_000, end_us=2_975_700_000)]
    assert transcript.text == "Before. After." and transcript.segment_texts == ["Before.", "After."]
    assert [i.start_us for i in transcript.segments] == [2_975_100_000, 2_975_700_000]
    assert not transcript.words and any("reversed" in warning for warning in warnings)

    # An ordered word track can time the whole text, whatever the phrase track says.
    payload["words"][3].update(start=.62, end=.65)
    gaps = []
    transcript, _ = normalized(payload, timing_conflicts=gaps)
    assert not gaps and not transcript.segments and transcript.timing_granularity == "word"
    assert text_key(transcript.text) == text_key(payload["text"]) and len(transcript.words) == 5


@pytest.mark.parametrize("start,end", [(.55, .05), (.95, .45), (.55, .55), (1.1, .45)])
def test_uncorroborated_segment_cannot_be_hidden_as_a_local_conflict(start, end):
    payload = {"text": "A B C", "language": "en", "segments": [
        {"text": "A", "start": .1, "end": .2}, {"text": "B", "start": start, "end": end},
        {"text": "C", "start": .7, "end": .9}]}
    gaps = []
    with pytest.raises(MediaError):
        normalized(payload, timing_conflicts=gaps)
    assert not gaps


@pytest.mark.parametrize("segments", [True, False])
def test_live_provider_phrase_in_word_track_stays_explicitly_coarse(segments):
    # Reproduced on the owned local speech fixture with Groq, 2026-11-16.
    payload = {"text": "Go, go. Dr. Singh paid $42.", "language": "English", "words": [
        {"word": "Go,", "start": .1, "end": .62}, {"word": "go.", "start": .62, "end": 1.44},
        {"word": "Dr.", "start": 1.94, "end": 2.24}, {"word": "Singh", "start": 2.24, "end": 2.52},
        {"word": "paid $42.", "start": 2.52, "end": 3.82}]}
    if segments:
        payload["segments"] = [{"text": "Go, go.", "start": 0, "end": 1.02},
                               {"text": "Dr. Singh paid $42.", "start": 1.92, "end": 3.46}]
    transcript, warnings = normalize_response(json.dumps(payload).encode(), analysis_id="1" * 32,
        source_asset_id="2" * 32, raw_asset_id="3" * 32, duration_us=5_000_000)
    assert transcript.timing_granularity == "segment" and transcript.words == []
    assert transcript.segment_texts[-1] == "paid $42." and transcript.segments[-1].end_us == 3_820_000
    assert any("coarse phrase" in warning for warning in warnings)


@pytest.mark.parametrize("field,value", [
    ("start", -0.01), ("start", True), ("start", "0.1"), ("start", None),
    ("start", float("nan")), ("end", float("inf")), ("end", 1.0000001),
    ("end", 0.12), ("end", 0.12000001), ("word", "  "),
    ("word", 123), ("probability", -0.1), ("confidence", 1.01), ("confidence", True),
])
def test_invalid_word_values_never_normalize(field, value):
    payload = response()
    payload["words"][0][field] = value
    with pytest.raises(MediaError):
        normalized(payload)


@pytest.mark.parametrize("mutation", [
    lambda p: p.update(words="invalid"),
    lambda p: p.update(segments={}),
    lambda p: p.update(text=None),
    lambda p: p.update(language=None),
    lambda p: p.update(language="not a language"),
    lambda p: p.update(language="und"),
    lambda p: p.update(text=""),
    lambda p: p.update(text="Go go missing"),
    lambda p: p["segments"][0].update(text="different text"),
    lambda p: p["segments"][0].update(end=1.01),
    lambda p: p.update(words=[], segments=[]),
])
def test_invalid_shape_coverage_language_and_order(mutation):
    payload = response()
    mutation(payload)
    with pytest.raises(MediaError):
        normalized(payload)


@pytest.mark.parametrize("reverse", [False, True])
def test_out_of_order_word_timestamps_require_valid_complete_segment_fallback(reverse):
    payload = response()
    if reverse:
        payload["words"].reverse()
    else:
        payload["words"][0]["end"] = 0.99
    transcript, warnings = normalized(payload)
    assert transcript.timing_granularity == "segment" and not transcript.words
    assert transcript.segment_texts == ["Go, go!"] and "out of order" in warnings[0]
    del payload["segments"]
    with pytest.raises(MediaError, match="source order"):
        normalized(payload)


@pytest.mark.parametrize("body", [b"<html>not JSON</html>", b"[]", b"null", b'{"text":"", "text":"hidden"}', b'\xff', b'{"text":"", "x":NaN}'])
def test_raw_shape_is_not_assumed_to_be_success(body):
    with pytest.raises(MediaError):
        normalize_response(body, analysis_id=new_id(), source_asset_id=new_id(), raw_asset_id=new_id(), duration_us=1_000_000)


def test_silence_and_language_mismatch_are_explicit():
    assert normalized({"text": "  ", "words": [], "segments": []}) == (None, [])
    transcript, warnings = normalized(requested_language="hi")
    assert transcript.language == "en" and "differs" in warnings[0]
    payload = response()
    payload["language"] = "hindi"
    assert normalized(payload)[0].language == "hi"


def test_an_early_onset_moves_to_the_end_of_the_previous_word():
    payload = response()
    payload["words"][0]["end"] = 0.8
    transcript, warnings = normalized(payload)
    assert [(w.source.start_us, w.source.end_us) for w in transcript.words] == [(120_000, 800_000), (800_000, 920_000)]
    assert transcript.words[0].confidence == 0.9
    assert any("repaired" in warning for warning in warnings)


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPR_ENV_FILE", "")
    monkeypatch.setenv("CLIPR_DATA_DIR", str(tmp_path / "data"))
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "PEXELS_API_KEY", "PIXABAY_API_KEY"):
        monkeypatch.setenv(name, "")
    get_settings.cache_clear()
    settings = get_settings()
    initialize_storage(settings)
    yield settings
    get_settings.cache_clear()


@pytest.fixture
def repo(environment):
    database = Database(environment.data_dir)
    database.upgrade()
    yield Repository(database)
    database.close()


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    from tools.generate_proxy_fixtures import generate
    from app.media.probe import binary
    from app.media.process import run_process
    folder = generate(tmp_path_factory.mktemp("speech-sources"))
    run_process([binary("ffmpeg"), "-v", "error", "-copyts", "-itsoffset", "5", "-i", str(folder / "delayed_audio.mp4"),
                 "-c", "copy", str(folder / "offset_audio.mp4")])
    return folder


def imported(repo, path):
    with path.open("rb") as stream:
        return AssetService(repo).import_stream(stream, path.name)


class FakeProvider:
    provider, model, version = "offline", "fixture", "fixture-v1"
    limits = SpeechLimits(max_retries=0)  # One fixed reply, whatever is asked.

    def __init__(self, payload=None, error=None):
        self.body = json.dumps(payload if payload is not None else response()).encode()
        self.error, self.calls, self.audio_bytes = error, [], None

    def transcribe(self, audio):
        self.calls.append(audio)
        self.audio_bytes = audio.path.read_bytes()
        if self.error:
            raise self.error
        return ProviderResponse(self.body)


def test_persisted_raw_and_transcript_survive_restart_and_edits(repo, media):
    source = imported(repo, media / "delayed_audio.mp4")
    before = repo.get_asset(source.id)
    provider = FakeProvider()
    analysis = SpeechService(repo, provider).create(source.id)
    assert analysis.outcome == "speech"
    assert AssetService(repo).resolve(analysis.raw_response_asset_id)[1].read_bytes() == provider.body
    assert not provider.calls[0].path.exists()
    project = repo.create_project(ProjectCreate(name="Transcript corrections"))
    snapshot = EditSnapshot(asset_ids=[source.id, analysis.raw_response_asset_id], transcripts=[analysis.transcript])
    revision = repo.save(project.id, 1, snapshot)
    edited = snapshot.model_copy(deep=True)
    edited.transcripts[0].text = "A display correction"
    repo.save(project.id, 2, edited)
    assert repo.get_revision(project.id, 2) == revision
    assert repo.get_asset(source.id) == before
    assert AssetService(repo).resolve(source.id)[1].read_bytes() == (media / "delayed_audio.mp4").read_bytes()
    reopened = Database(repo.store.root)
    reopened.upgrade()
    try:
        recovered = SpeechService(Repository(reopened), provider).resolve(analysis.id)
        assert recovered == analysis
        assert recovered.transcript.text == "Go, go!"
        assert len(provider.calls) == 1
    finally:
        reopened.close()
    assert not list((repo.store.root / "tmp").iterdir())


@pytest.mark.parametrize("filename", ["delayed_audio.mp4", "offset_audio.mp4"])
def test_direct_and_proxy_audio_keep_leading_silence_and_source_bounds(repo, media, filename):
    source = imported(repo, media / filename)
    from app.domain.proxy import ProxySpec
    proxy = ProxyService(repo).create(source.id, ProxySpec(width=128, height=128))
    for request in (TranscriptionRequest(), TranscriptionRequest(proxy_id=proxy.id)):
        provider = FakeProvider()
        result = SpeechService(repo, provider).create(source.id, request)
        assert result.outcome == "speech" and result.transcript.asset_id == source.id
        assert result.source_interval.end_us == source.metadata.duration_us
        with wave.open(io.BytesIO(provider.audio_bytes), "rb") as audio:
            assert audio.getframerate() == 16_000 and audio.getnchannels() == 1
            samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
        assert np.max(np.abs(samples[:3200])) < 30
        assert np.max(np.abs(samples[9000:])) > 100
        assert result.transcript.words[0].source.start_us == 120_000


def test_proxy_frame_padding_cannot_extend_transcription(repo, media):
    source = imported(repo, media / "delayed_audio.mp4")
    from app.domain.base import Rational
    from app.domain.proxy import ProxySpec
    proxy = ProxyService(repo).create(source.id, ProxySpec(width=128, height=128, frame_rate=Rational(numerator=8, denominator=3)))
    assert proxy.proxy_duration_us > proxy.source_duration_us
    payload = {"text": "tail", "language": "en", "words": [
        {"word": "tail", "start": (proxy.source_duration_us - 1000) / 1_000_000, "end": proxy.proxy_duration_us / 1_000_000}]}
    result = SpeechService(repo, FakeProvider(payload)).create(source.id, TranscriptionRequest(proxy_id=proxy.id))
    assert result.outcome == "failed" and result.error.code == "transcription_bounds"
    assert result.raw_response_asset_id is not None and result.transcript is None


def test_no_audio_no_speech_and_provider_failure_have_distinct_records(repo, media):
    source = imported(repo, media / "source.mp4")
    provider = FakeProvider()
    no_audio = SpeechService(repo, provider).create(source.id)
    assert no_audio.outcome == "no_audio" and provider.calls == [] and no_audio.raw_response_asset_id is None
    source = imported(repo, media / "delayed_audio.mp4")
    silence = SpeechService(repo, FakeProvider({"text": "", "segments": []})).create(source.id)
    assert silence.outcome == "no_speech" and silence.raw_response_asset_id
    failure = MediaError("transcription_failed", "Provider unavailable.", stage="transcription", retryable=True)
    failed = SpeechService(repo, FakeProvider(error=failure)).create(source.id, TranscriptionRequest(language="en"))
    assert failed.outcome == "failed" and failed.error.retryable and failed.transcript is None
    assert failed.raw_response_asset_id is None


def test_invalid_body_is_retained_separately_from_failed_normalization(repo, media):
    source = imported(repo, media / "delayed_audio.mp4")
    provider = FakeProvider()
    provider.body = b"<html>upstream failure</html>"
    result = SpeechService(repo, provider).create(source.id)
    assert result.outcome == "failed" and result.raw_response_asset_id and result.transcript is None
    assert AssetService(repo).resolve(result.raw_response_asset_id)[1].read_bytes() == provider.body
    assert "html" not in result.model_dump_json()
    assert SpeechService(repo, provider).resolve(result.id) == result


def test_limits_stop_provider_calls_and_proxy_source_mismatch(repo, media):
    source = imported(repo, media / "delayed_audio.mp4")
    provider = FakeProvider()
    provider.limits = replace(provider.limits, max_duration_us=100_000, max_chunks=2)
    result = SpeechService(repo, provider).create(source.id)
    assert result.error.code == "transcription_too_many_chunks" and provider.calls == []
    other = imported(repo, media / "source.mp4")
    from app.domain.proxy import ProxySpec
    proxy = ProxyService(repo).create(other.id, ProxySpec(width=128, height=128))
    with pytest.raises(StoreError, match="belonging"):
        SpeechService(repo, provider).create(source.id, TranscriptionRequest(proxy_id=proxy.id))


def test_changed_raw_response_is_not_reused_or_served(repo, media):
    source = imported(repo, media / "delayed_audio.mp4")
    result = SpeechService(repo, FakeProvider()).create(source.id)
    _, path = repo.asset_path(result.raw_response_asset_id)
    path.write_bytes(b"changed")
    with pytest.raises(StoreError) as caught:
        SpeechService(repo).resolve(result.id)
    assert caught.value.code == "asset_changed"


def test_database_guard_and_registration_revalidation(repo, media):
    source = imported(repo, media / "source.mp4")
    result = SpeechService(repo, FakeProvider()).create(source.id)
    with repo.engine.begin() as connection:
        with pytest.raises(sa.exc.IntegrityError):
            connection.execute(t.speech_analyses.delete().where(t.speech_analyses.c.id == result.id))
    with pytest.raises(ValidationError):
        SpeechAnalysis.model_validate({**result.model_dump(), "outcome": "speech"})
    with pytest.raises(StoreError):
        repo.register_speech_analysis(result.model_copy(update={"id": new_id(), "source_interval": Interval(start_us=0, end_us=99_000_000)}), [])


def test_legacy_clip_adapter_uses_persisted_validated_timing(repo, media, monkeypatch):
    import transcriber
    provider = FakeProvider()
    monkeypatch.setattr(transcriber, "GroqTranscriptionProvider", lambda **kwargs: provider)
    segments = transcriber.transcribe_audio(str(media / "delayed_audio.mp4"), repo)
    assert segments == [{"start": 0.1, "end": 0.95, "text": "Go, go!"}]
    with repo.engine.connect() as connection:
        result = SpeechAnalysis.model_validate(connection.execute(sa.select(t.speech_analyses.c.record)).scalar_one())
    assert result.transcript.words[1].source.start_us == 700_000 and result.raw_response_asset_id
    assert segments.caption_entries[1]["id"] == result.transcript.words[1].id
    assert segments.caption_entries[1]["start_us"] == 700_000
    assert segments.caption_entries[1]["timing_granularity"] == "word"
    assert AssetService(repo).resolve(result.raw_response_asset_id)[1].read_bytes() == provider.body


def test_upgrade_from_0003_preserves_assets_and_projects(environment, media):
    from legacy_records import seed_asset
    database = Database(environment.data_dir)
    database.upgrade("0003")
    prior = Repository(database)
    source = seed_asset(prior, media / "source.mp4")
    project = prior.create_project(ProjectCreate(name="Before speech migration"))
    database.upgrade()
    assert prior.get_asset(source.id) == source and prior.get_project(project.id) == project
    with database.engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0021"
    database.close()


def test_actual_sdk_requests_words_and_segments_with_bounded_response(tmp_path):
    from groq import Groq
    path = tmp_path / "audio.wav"
    path.write_bytes(b"offline-audio-double")
    calls = []
    def handler(request):
        calls.append(request.read())
        return httpx.Response(200, json=response())
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = Groq(api_key="offline-placeholder", http_client=http)
        adapter = GroqTranscriptionProvider(client_factory=lambda: client, model="fixture-model")
        received = adapter.transcribe(AudioInput(path, 1_000_000, language="en"))
        assert json.loads(received.body) == response()
        assert b'word' in calls[0] and b'segment' in calls[0] and b'verbose_json' in calls[0]
        assert b'fixture-model' in calls[0] and b'audio.wav' in calls[0]
        adapter.limits = replace(adapter.limits, max_response_bytes=8)
        with pytest.raises(MediaError) as caught:
            adapter.transcribe(AudioInput(path, 1_000_000))
        assert caught.value.code == "provider_response_too_large"


@pytest.mark.parametrize("status,retryable", [(401, False), (429, True), (500, True)])
def test_sdk_failure_does_not_expose_body_or_implicitly_retry(tmp_path, status, retryable):
    from groq import Groq
    path = tmp_path / "audio.wav"
    path.write_bytes(b"double")
    calls = []
    def handler(request):
        calls.append(1)
        return httpx.Response(status, json={"error": {"message": "private provider detail"}})
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        adapter = GroqTranscriptionProvider(client_factory=lambda: Groq(api_key="offline", http_client=http))
        with pytest.raises(MediaError) as caught:
            adapter.transcribe(AudioInput(path, 1_000_000))
    assert len(calls) == 1 and caught.value.retryable == retryable
    assert "private" not in json.dumps(caught.value.public())


def test_api_remains_responsive_during_provider_call_and_recovers_after_restart(environment, media, monkeypatch):
    import main
    import app.storage.speech_service as module
    monkeypatch.setattr(main, "settings", environment)
    entered, release = threading.Event(), threading.Event()
    provider = FakeProvider()
    original = provider.transcribe
    def delayed(audio):
        entered.set()
        assert release.wait(15)
        return original(audio)
    provider.transcribe = delayed
    monkeypatch.setattr(module, "GroqTranscriptionProvider", lambda: provider)
    with TestClient(main.app) as client:
        source = imported(main.app.state.repository, media / "delayed_audio.mp4")
        results = []
        thread = threading.Thread(target=lambda: results.append(client.post(f"/api/v1/assets/{source.id}/transcriptions", json={})))
        thread.start()
        try:
            assert entered.wait(15)
            assert client.get("/health").status_code == 200
            busy = client.post(f"/api/v1/assets/{source.id}/transcriptions", json={})
            assert busy.status_code == 429 and busy.json()["error"]["code"] == "transcription_busy"
        finally:
            release.set()
            thread.join(15)
        assert results[0].status_code == 201, results[0].text
        result = results[0].json()
        assert result["outcome"] == "speech"
        assert client.get(f"/api/v1/assets/{source.id}/transcriptions").json() == [result]
        assert client.post(f"/api/v1/assets/{source.id}/transcriptions", json={"language": "../en"}).status_code == 422
        assert client.get("/api/v1/capabilities").json()["transcription_live_verified"] is False
    with TestClient(main.app) as client:
        assert client.get(f"/api/v1/transcriptions/{result['id']}").json() == result
        raw = client.get(f"/api/v1/assets/{result['raw_response_asset_id']}/content")
        assert raw.content == provider.body and raw.headers["x-content-type-options"] == "nosniff"
        assert len(provider.calls) == 1
@pytest.mark.parametrize("position,bounds", [("leading", (0, .2)), ("interior", (.4, .6)), ("trailing", (.8, 1))])
def test_positive_blank_spans_keep_measured_speech_and_explicit_gaps(position, bounds):
    segments = [{"text": "पहले।", "start": .2, "end": .4}, {"text": "बाद में।", "start": .6, "end": .8}]
    offset = {"leading": 0, "interior": 1, "trailing": 2}[position]
    left, right = bounds
    mid = (left + right) / 2
    segments[offset:offset] = [{"text": "", "start": left, "end": mid}, {"text": "  ", "start": mid, "end": right}]
    payload = {"language": "hindi", "text": "पहले। बाद में।", "segments": segments,
               "words": [{"word": "unverified", "start": left, "end": right}]}
    gaps = []
    transcript, _ = normalized(payload, source_start_us=2_000_000, timing_conflicts=gaps)
    assert transcript.language == "hi" and transcript.segment_texts == ["पहले।", "बाद में।"]
    assert not transcript.words and transcript.text == payload["text"]
    assert gaps == [Interval(start_us=2_000_000 + round(left * 1e6), end_us=2_000_000 + round(right * 1e6))]
    segments[offset]["start"] = .3  # Reversed or overlapping verified speech.
    segments[offset]["end"] = .7
    with pytest.raises(MediaError):
        normalized(payload, timing_conflicts=[])
