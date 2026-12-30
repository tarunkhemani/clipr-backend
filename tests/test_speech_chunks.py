"""Offline chunk/restart/coverage checks using real PCM and deliberately small budgets."""
from dataclasses import replace
import io
import json
import wave

from fastapi.testclient import TestClient
import numpy as np
from pydantic import ValidationError
import pytest
import sqlalchemy as sa

from app.core.settings import get_settings
from app.domain.base import new_id, utc_now
from app.domain.speech import SpeechAnalysis, TranscriptionRequest
from app.domain.timeline import Interval
from app.media.errors import MediaError
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.media.speech_audio import prepare_audio
from app.media.speech_chunks import coverage_for, merge_chunks, plan_chunks
from app.providers.speech import ProviderResponse, SpeechLimits
from app.providers.speech_normalization import normalize_response
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.repository import Repository, StoreError
from app.storage.speech_service import SpeechService
from app.storage import tables as t
from test_speech import environment, repo, imported  # shared isolated DB/settings fixtures

LIMITS = SpeechLimits(max_duration_us=3_000_000, overlap_us=750_000)
WORDS = [(0.2, 0.4, "We"), (2.4, 2.6, "go,"), (2.7, 2.9, "go!"),
         (4.6, 4.8, "Dr."), (4.9, 5.1, "Singh"), (5.6, 5.9, "waits.")]


@pytest.fixture(scope="module")
def audio_source(tmp_path_factory):
    path = tmp_path_factory.mktemp("chunk-audio") / "source.wav"
    # Every half second has a different, exactly measurable PCM value.
    samples = np.repeat(np.arange(12, dtype=np.int16) * 500, 8000)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(samples.tobytes())
    return path


class ChunkProvider:
    provider, model, version, limits = "offline", "chunk-fixture", "v1", LIMITS

    def __init__(self, *, fail=(), silence=False, coarse=()):
        self.fail, self.silence, self.coarse = set(fail), silence, set(coarse)
        self.calls, self.samples = [], []

    def transcribe(self, audio):
        self.calls.append(audio)
        assert audio.duration_us <= self.limits.max_duration_us
        assert audio.path.stat().st_size <= self.limits.max_audio_bytes
        with wave.open(str(audio.path), "rb") as stream:
            self.samples.append(np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").copy())
        if audio.source_start_us in self.fail:
            raise MediaError("provider_rate_limited", "Offline transient failure.", stage="transcription", retryable=True)
        start, end = audio.source_start_us / 1e6, (audio.source_start_us + audio.duration_us) / 1e6
        words = [{"word": text, "start": a - start, "end": b - start} for a, b, text in WORDS if a >= start and b <= end] if not self.silence else []
        payload = {"text": " ".join(w["word"] for w in words), "language": "english", "words": words}
        if audio.source_start_us in self.coarse and words:
            payload["segments"] = [{"text": payload["text"], "start": words[0]["start"], "end": words[-1]["end"]}]
            del payload["words"]
        return ProviderResponse(json.dumps(payload).encode())


@pytest.mark.parametrize("duration", [1, 600_000_000, 600_000_001, 1_195_000_000, 7_200_000_000])
def test_plans_cover_source_with_bounded_overlap_and_exact_tail(duration):
    windows = plan_chunks(duration, SpeechLimits())
    assert windows[0].start_us == 0 and windows[-1].end_us == duration
    assert len(windows) <= 128
    for window in windows:
        size = ((window.end_us - window.start_us) * 16000 + 999999) // 1000000 * 2 + 1024
        assert size <= SpeechLimits().max_audio_bytes
        assert window.end_us - window.start_us <= SpeechLimits().max_duration_us
    for a, b in zip(windows, windows[1:]):
        assert a.end_us - b.start_us == 5_000_000


def test_byte_budget_drives_chunk_duration_before_provider_call():
    limits = replace(LIMITS, max_audio_bytes=33_024)
    windows = plan_chunks(2_000_000, limits)
    assert windows[0] == Interval(start_us=0, end_us=1_000_000)
    assert windows[1].start_us == 750_000
    with pytest.raises(MediaError, match="chunk budget"):
        plan_chunks(100_000_000, replace(limits, max_chunks=2))
    with pytest.raises(MediaError, match="too small"):
        plan_chunks(1_000_000, replace(limits, max_audio_bytes=1024))


def test_chunks_preserve_pcm_offsets_repetitions_names_pauses_and_raw_bodies(repo, audio_source):
    source = imported(repo, audio_source)
    provider = ChunkProvider()
    result = SpeechService(repo, provider).create(source.id)
    assert result.outcome == "speech" and result.coverage.gaps == []
    assert result.coverage.covered_intervals == [Interval(start_us=0, end_us=6_000_000)]
    assert [a.source_start_us for a in provider.calls] == [0, 2_250_000, 4_500_000]
    original = np.frombuffer(audio_source.read_bytes()[44:], dtype="<i2")
    for call, samples in zip(provider.calls, provider.samples):
        first = call.source_start_us * 16000 // 1000000
        assert np.array_equal(samples, original[first:first + len(samples)])
        assert not call.path.exists()
    assert [(w.source.start_us, w.text) for w in result.transcript.words] == [(int(a * 1e6), text) for a, _, text in WORDS]
    assert len({w.id for w in result.transcript.words}) == 6
    assert result.transcript.raw_asr_asset_id is None and result.raw_response_asset_id is None
    for child_id in result.chunk_analysis_ids:
        child = SpeechService(repo).resolve(child_id)
        raw = AssetService(repo).resolve(child.raw_response_asset_id)[1].read_bytes()
        assert json.loads(raw)["text"] == child.transcript.text
    assert audio_source.read_bytes() == AssetService(repo).resolve(source.id)[1].read_bytes()
    assert not list((repo.store.root / "tmp").iterdir())


def test_partial_retry_after_restart_reuses_successful_chunks_only(repo, audio_source):
    source = imported(repo, audio_source)
    first_provider = ChunkProvider(fail=[2_250_000])
    partial = SpeechService(repo, first_provider).create(source.id)
    assert partial.outcome == "partial" and partial.error.retryable
    assert [(g.interval.start_us, g.interval.end_us, g.reason) for g in partial.coverage.gaps] == [(3_000_000, 4_500_000, "untranscribed")]
    assert partial.transcript.text == "We go, go! Dr. Singh waits."
    reopened = Database(repo.store.root)
    reopened.upgrade()
    try:
        provider = ChunkProvider()
        service = SpeechService(Repository(reopened), provider)
        result = service.create(source.id)
        assert result.outcome == "speech"
        assert [c.source_start_us for c in provider.calls] == [2_250_000]
        assert result.chunk_analysis_ids[0] == partial.chunk_analysis_ids[0]
        assert result.chunk_analysis_ids[2] == partial.chunk_analysis_ids[2]
        assert result.chunk_analysis_ids[1] != partial.chunk_analysis_ids[1]
        assert service.create(source.id) == result and len(provider.calls) == 1
        assert service.resolve(partial.id) == partial  # failure history stays immutable
    finally:
        reopened.close()


@pytest.mark.parametrize("mode", ["fresh", "replay", "at_limit", "repair_failed"])
def test_overrunning_tail_uses_independently_measured_audio_and_retains_uncovered_time(repo, audio_source, monkeypatch, mode):
    from app.storage import speech_service
    source = imported(repo, audio_source)
    windows = plan_chunks(source.metadata.duration_us, LIMITS)
    repair = Interval(start_us=1_050_000, end_us=3_750_000)

    class OverrunningProvider(ChunkProvider):
        def transcribe(self, audio):
            response = super().transcribe(audio)
            data = json.loads(response.body)
            words = data.pop("words")
            data["segments"] = [{"start": w["start"], "end": w["end"], "text": w["word"]} for w in words]
            if audio.source_start_us == 0:
                data["segments"] = [{"start": .2, "end": 1.8, "text": "We"}, {"start": 2.4, "end": 3.1, "text": "go, go!"}]
            elif mode == "repair_failed" and audio.source_start_us == repair.start_us:
                data["segments"] = [{"start": 0, "end": audio.duration_us / 1e6 + 1, "text": data["text"]}]
            return ProviderResponse(json.dumps(data).encode())

    if mode == "replay":
        with monkeypatch.context() as old_worker:
            old_worker.setattr(speech_service, "NORMALIZER_VERSION", "previous-normalizer")
            old_worker.setattr(speech_service, "normalize_response",
                lambda body, **kwargs: normalize_response(body, **{**kwargs, "timing_conflicts": None}))
            old = SpeechService(repo, OverrunningProvider()).create(source.id)
        rejected = repo.get_speech_analysis(old.chunk_analysis_ids[0])
        assert rejected.error.code == "transcription_bounds" and rejected.raw_response_asset_id

    provider = OverrunningProvider()
    if mode == "at_limit":
        provider.limits = replace(LIMITS, max_chunks=len(windows))
    result = SpeechService(repo, provider).create(source.id)
    calls = [Interval(start_us=a.source_start_us, end_us=a.source_start_us + a.duration_us) for a in provider.calls]
    assert calls == ([] if mode == "replay" else windows) + ([] if mode == "at_limit" else [repair])
    children = [repo.get_speech_analysis(i) for i in result.chunk_analysis_ids]
    assert children[0].has_only_boundary_conflicts and children[0].raw_response_asset_id
    assert children[0].coverage.gaps[0].interval == Interval(start_us=1_800_000, end_us=3_000_000)
    if mode == "replay":
        assert repo.get_speech_analysis(rejected.id) == rejected
        assert rejected.raw_response_asset_id == children[0].raw_response_asset_id
    if mode in {"at_limit", "repair_failed"}:
        assert result.has_only_boundary_conflicts
        assert [g.interval for g in result.coverage.gaps] == [Interval(start_us=1_800_000, end_us=2_250_000)]
    else:
        assert [c.source_interval for c in children] == [windows[0], repair, *windows[1:]]
        assert result.outcome == "speech" and result.coverage.covered_intervals == [result.source_interval]
        assert not result.coverage.gaps and result.transcript.segment_texts == [text for _, _, text in WORDS]
        restarted = OverrunningProvider()
        assert SpeechService(repo, restarted).create(source.id).id == result.id and not restarted.calls


@pytest.mark.parametrize("raw_state", ["recoverable", "invalid", "damaged"])
def test_normalizer_upgrade_replays_matching_raw_and_only_resends_unusable_audio(repo, audio_source, monkeypatch, raw_state):
    from app.storage import speech_service

    source = imported(repo, audio_source)
    first = ChunkProvider()
    transcribe = first.transcribe

    def old_response(audio):
        response = transcribe(audio)
        if audio.source_start_us != 2_250_000:
            return response
        data = json.loads(response.body)
        data["segments"] = [{"text": "", "start": 0.2, "end": 0.3 if raw_state == "invalid" else 0.2}]
        return ProviderResponse(json.dumps(data).encode())

    def old_normalize(body, **kwargs):
        if json.loads(body).get("segments"):
            raise MediaError("invalid_transcription", "Invalid provider segment.", stage="transcription")
        return normalize_response(body, **kwargs)

    with monkeypatch.context() as old:
        old.setattr(first, "transcribe", old_response)
        old.setattr(speech_service, "NORMALIZER_VERSION", "previous-normalizer")
        old.setattr(speech_service, "normalize_response", old_normalize)
        previous = SpeechService(repo, first).create(source.id)
    assert previous.outcome == "partial"
    assert "Chunk 2 starts at 0:02. Invalid provider segment." in previous.error.message
    previous_raw = [repo.get_speech_analysis(cid).raw_response_asset_id for cid in previous.chunk_analysis_ids]
    if raw_state == "damaged":
        repo.asset_path(previous_raw[1])[1].write_bytes(b"damaged")

    provider = ChunkProvider()
    service = SpeechService(repo, provider)
    result = service.create(source.id)
    assert result.outcome == "speech" and result.coverage.gaps == []
    current_raw = [repo.get_speech_analysis(cid).raw_response_asset_id for cid in result.chunk_analysis_ids]
    assert current_raw[::2] == previous_raw[::2]
    assert (current_raw[1] == previous_raw[1]) == (raw_state == "recoverable")
    assert [audio.source_start_us for audio in provider.calls] == ([] if raw_state == "recoverable" else [2_250_000])
    assert service.resolve(result.id) == result
    assert repo.get_speech_analysis(previous.id) == previous
    assert not set(result.chunk_analysis_ids).intersection(previous.chunk_analysis_ids)
    provider.calls.clear()
    service.create(source.id, TranscriptionRequest(language="hi"))
    assert len(provider.calls) == 3


def test_retryable_chunk_is_retried_even_with_a_separate_overlap_conflict(repo, audio_source):
    source = imported(repo, audio_source)
    partial = SpeechService(repo, ChunkProvider(coarse=[2_250_000], fail=[4_500_000])).create(source.id)
    assert {gap.reason for gap in partial.coverage.gaps} == {"boundary_conflict", "untranscribed"}
    assert partial.error.code == "provider_rate_limited" and partial.error.retryable
    assert "Chunk 3 starts at 0:04" in partial.error.message
    recovered = ChunkProvider(coarse=[2_250_000])
    result = SpeechService(repo, recovered).create(source.id)
    assert result.has_only_boundary_conflicts and not result.error.retryable
    assert [audio.source_start_us for audio in recovered.calls] == [4_500_000]


def test_reversed_phrase_preserves_both_sides_on_merge_restart_and_clip_checkpoint(repo, audio_source, monkeypatch):
    from app.domain.dialogue import dialogue_boundaries
    from app.domain.records import Stage
    from app.worker.contracts import StageOutput
    from app.worker.queue import JobQueue

    source = imported(repo, audio_source)
    provider = ChunkProvider()
    transcribe = provider.transcribe

    def with_reversed_segment(audio):
        response = transcribe(audio)
        if audio.source_start_us != 2_250_000:
            return response
        return ProviderResponse(json.dumps({"text": "Before. Disputed. After.", "language": "en",
            "segments": [{"text": "Before.", "start": .8, "end": .9},
                         {"text": "Disputed.", "start": 1.4, "end": 1.3},
                         {"text": "After.", "start": 1.9, "end": 2.0}],
            "words": [{"word": "different", "start": 2.9, "end": 3.5}]}).encode())

    monkeypatch.setattr(provider, "transcribe", with_reversed_segment)
    result = SpeechService(repo, provider).create(source.id)
    child = repo.get_speech_analysis(result.chunk_analysis_ids[1])
    assert child.has_only_boundary_conflicts and result.has_only_boundary_conflicts
    assert [gap.interval for gap in result.coverage.gaps] == [Interval(start_us=3_150_000, end_us=4_150_000)]
    assert result.coverage.gaps == child.coverage.gaps and not result.error.retryable
    damaged = child.model_dump(mode="json")
    damaged["coverage"]["covered_intervals"][0]["end_us"] -= 1
    damaged["coverage"]["gaps"][0]["interval"]["start_us"] -= 1
    with pytest.raises(ValidationError, match="bounded by consecutive timed segments"):
        SpeechAnalysis.model_validate(damaged)
    dialogue = dialogue_boundaries(result)
    sections = {u.text: section for u, section in zip(dialogue.units, dialogue.coverage_sections)}
    assert sections["Before."] == 0 and sections["After."] == 1
    assert "Disputed" not in result.transcript.text and dialogue.untimed_text is None

    fresh = ChunkProvider()
    replay = SpeechService(repo, fresh).create(source.id)
    assert replay.coverage == result.coverage and not fresh.calls
    assert repo.get_speech_analysis(replay.chunk_analysis_ids[1]).raw_response_asset_id == child.raw_response_asset_id
    queue = JobQueue(repo)
    stage = Stage(name="transcription", input_hash="1" * 64)
    checkpoint = StageOutput(transcription_ids=[replay.id], data={"outcome": "partial"})
    assert queue._checkpoint_hash(stage, checkpoint)
    repo.asset_path(child.raw_response_asset_id)[1].write_bytes(b"damaged fixture")
    with pytest.raises(StoreError) as caught:
        queue._checkpoint_hash(stage, checkpoint)
    assert caught.value.code == "asset_changed"


def test_interrupted_request_keeps_completed_chunks_for_manual_retry(repo, audio_source):
    source = imported(repo, audio_source)
    provider = ChunkProvider()
    original = provider.transcribe
    def interrupt(audio):
        if audio.source_start_us:
            raise KeyboardInterrupt("simulated worker loss")
        return original(audio)
    provider.transcribe = interrupt
    with pytest.raises(KeyboardInterrupt):
        SpeechService(repo, provider).create(source.id)
    assert len(repo.list_speech_analyses(source.id)) == 1
    retry = ChunkProvider()
    assert SpeechService(repo, retry).create(source.id).outcome == "speech"
    assert [c.source_start_us for c in retry.calls] == [2_250_000, 4_500_000]
    assert not list((repo.store.root / "tmp").iterdir())


def test_failed_chunks_and_no_speech_never_masquerade_as_complete_speech(repo, audio_source):
    source = imported(repo, audio_source)
    failed = SpeechService(repo, ChunkProvider(fail=[0, 2_250_000, 4_500_000])).create(source.id)
    assert failed.outcome == "failed" and failed.transcript is None
    assert failed.coverage.covered_intervals == []
    assert failed.coverage.gaps[0].interval == failed.source_interval
    provider = ChunkProvider(silence=True)
    silent = SpeechService(repo, provider).create(source.id)
    assert silent.outcome == "no_speech" and silent.coverage.gaps == [] and len(provider.calls) == 3
    assert SpeechService(repo, provider).create(source.id) == silent and len(provider.calls) == 3


def test_cache_identity_includes_language_model_adapter_and_chunk_bounds(repo, audio_source):
    source = imported(repo, audio_source)
    provider = ChunkProvider()
    service = SpeechService(repo, provider)
    service.create(source.id)
    assert len(provider.calls) == 3
    service.create(source.id, TranscriptionRequest(language="en"))
    assert len(provider.calls) == 6
    provider.model = "second-model"
    service.create(source.id)
    assert len(provider.calls) == 9
    provider.version = "v2"
    service.create(source.id)
    assert len(provider.calls) == 12
    provider.limits = replace(LIMITS, overlap_us=500_000)
    service.create(source.id)
    # The first exact window is reusable; only subsequent changed bounds rerun.
    assert [c.source_start_us for c in provider.calls[12:]] == [2_500_000, 5_000_000]


def test_corrupt_cached_chunk_is_rebuilt_while_valid_siblings_are_reused(repo, audio_source, monkeypatch):
    monkeypatch.setenv("CLIPR_KEEP_TRANSCRIPTS_DAYS", "0")  # Without a second copy of the reply.
    get_settings.cache_clear()
    source = imported(repo, audio_source)
    provider = ChunkProvider()
    result = SpeechService(repo, provider).create(source.id)
    child = repo.get_speech_analysis(result.chunk_analysis_ids[1])
    repo.asset_path(child.raw_response_asset_id)[1].write_bytes(b"corrupt")
    with pytest.raises(StoreError) as caught:
        SpeechService(repo, provider).resolve(result.id)
    assert caught.value.code == "asset_changed" and len(provider.calls) == 3
    replacement = SpeechService(repo, provider).create(source.id)
    assert replacement.outcome == "speech" and len(provider.calls) == 4
    assert replacement.chunk_analysis_ids[0] == result.chunk_analysis_ids[0]
    assert replacement.chunk_analysis_ids[2] == result.chunk_analysis_ids[2]
    assert replacement.chunk_analysis_ids[1] != child.id
    assert provider.calls[-1].source_start_us == child.source_interval.start_us
    assert SpeechService(repo, provider).create(source.id) == replacement and len(provider.calls) == 4
    assert repo.get_speech_analysis(result.id) == result


def chunk(start, end, words, *, coarse=False):
    analysis_id, source_id, raw_id = new_id(), "2" * 32, new_id()
    payload = {"text": " ".join(w[2] for w in words), "language": "en"}
    payload["segments" if coarse else "words"] = [{"start": (a - start) / 1e6, "end": (b - start) / 1e6,
                                                  "text" if coarse else "word": text} for a, b, text in words]
    transcript, warnings = normalize_response(json.dumps(payload).encode(), analysis_id=analysis_id, source_asset_id=source_id,
        raw_asset_id=raw_id, duration_us=end-start, source_start_us=start)
    return SpeechAnalysis(id=analysis_id, source_asset_id=source_id, source_interval=Interval(start_us=start, end_us=end),
        provider="offline", model="fixture", adapter_version="v1", input_hash="a" * 64, request=TranscriptionRequest(),
        outcome="speech", raw_response_asset_id=raw_id, transcript=transcript, warnings=warnings, created_at=utc_now())


def merged(*chunks):
    return merge_chunks(chunks, analysis_id="1" * 32, source_asset_id="2" * 32)


def test_boundary_repeated_occurrences_match_one_to_one_with_timing_jitter():
    left = chunk(0, 3_000_000, [(2_400_000, 2_600_000, "go"), (2_700_000, 2_900_000, "go")])
    right = chunk(2_250_000, 5_000_000, [(2_420_000, 2_620_000, "Go!"), (2_720_000, 2_920_000, "go"), (3_100_000, 3_300_000, "go")])
    transcript, conflicts, warnings = merged(left, right)
    assert not conflicts and not warnings and len(transcript.words) == 3
    assert len({w.id for w in transcript.words}) == 3
    assert transcript.words[-1].source.start_us == 3_100_000


def test_word_straddling_cut_uses_complete_interior_observation():
    left = chunk(0, 3_000_000, [(2_950_000, 3_000_000, "Singh")])
    right = chunk(2_250_000, 5_000_000, [(2_950_000, 3_200_000, "Singh")])
    transcript, conflicts, _ = merged(left, right)
    assert not conflicts and len(transcript.words) == 1
    assert transcript.words[0] == right.transcript.words[0]


def test_boundary_conflicting_names_are_retained_and_require_review():
    left = chunk(0, 3_000_000, [(2_400_000, 2_700_000, "Singh")])
    right = chunk(2_250_000, 5_000_000, [(2_410_000, 2_710_000, "Sing")])
    transcript, conflicts, warnings = merged(left, right)
    assert transcript.text == "Singh Sing" and conflicts and warnings
    coverage = coverage_for(Interval(start_us=0, end_us=5_000_000), [left, right], conflicts)
    assert coverage.gaps[0].reason == "boundary_conflict"


def test_ambiguous_simultaneous_repetitions_are_not_deduplicated():
    left = chunk(0, 3_000_000, [(2_400_000, 2_700_000, "go"), (2_400_000, 2_700_000, "go")])
    right = chunk(2_250_000, 5_000_000, [(2_400_000, 2_700_000, "go")])
    transcript, conflicts, _ = merged(left, right)
    assert len(transcript.words) == 3 and conflicts


def test_mixed_granularity_retains_phrases_without_invented_word_timing():
    left = chunk(0, 3_000_000, [(200_000, 400_000, "Hello")])
    right = chunk(2_250_000, 5_000_000, [(3_500_000, 4_000_000, "Dr. Singh")], coarse=True)
    transcript, conflicts, warnings = merged(left, right)
    assert transcript.timing_granularity == "segment" and transcript.words == []
    assert transcript.segment_texts == ["Hello", "Dr. Singh"] and not conflicts and warnings
    assert transcript.segments[1] == Interval(start_us=3_500_000, end_us=4_000_000)


def test_clip_checkpoint_verifies_boundary_conflicts_and_all_raw_chunks(repo, audio_source):
    from app.storage.cache_service import CacheService
    from app.worker.contracts import StageOutput
    from app.worker.queue import JobQueue
    from app.domain.records import Stage

    source = imported(repo, audio_source)
    analysis = SpeechService(repo, ChunkProvider(coarse=[2_250_000])).create(source.id)
    assert analysis.has_only_boundary_conflicts
    cache = CacheService(repo)
    assert cache.find("speech", analysis.input_hash) is None
    queue = JobQueue(repo)
    stage = Stage(name="transcription", input_hash="1" * 64)
    result = StageOutput(transcription_ids=[analysis.id], data={"outcome": "partial"})
    checksum = queue._checkpoint_hash(stage, result)
    assert checksum == queue._checkpoint_hash(stage, result)
    child = repo.get_speech_analysis(analysis.chunk_analysis_ids[1])
    repo.asset_path(child.raw_response_asset_id)[1].write_bytes(b"damaged fixture")
    with pytest.raises(StoreError) as caught:
        queue._checkpoint_hash(stage, result)
    assert caught.value.code == "asset_changed"


def test_coverage_contract_rejects_hidden_gaps_and_overlaps(repo, audio_source):
    source = imported(repo, audio_source)
    result = SpeechService(repo, ChunkProvider()).create(source.id)
    broken = result.model_dump(mode="json")
    broken["coverage"]["covered_intervals"][0]["end_us"] -= 1
    with pytest.raises(ValidationError):
        SpeechAnalysis.model_validate(broken)
    with repo.engine.begin() as connection:
        with pytest.raises(sa.exc.IntegrityError):
            connection.execute(t.speech_analysis_chunks.delete().where(t.speech_analysis_chunks.c.analysis_id == result.id))


def test_legacy_import_reuses_original_and_transcript_and_rejects_partial(repo, audio_source, monkeypatch):
    import transcriber
    provider = ChunkProvider(fail=[2_250_000])
    monkeypatch.setattr(transcriber, "GroqTranscriptionProvider", lambda **kwargs: provider)
    with pytest.raises(MediaError) as caught:
        transcriber.transcribe_audio(str(audio_source), repo)
    assert caught.value.code == "provider_rate_limited"
    provider.fail.clear()
    transcript = transcriber.transcribe_audio(str(audio_source), repo)
    assert len(transcript) == 6 and len(provider.calls) == 6
    assert transcriber.transcribe_audio(str(audio_source), repo) == transcript and len(provider.calls) == 6
    with repo.engine.connect() as connection:
        originals = connection.execute(sa.select(t.assets.c.record).where(t.assets.c.record["metadata"]["kind"].as_string() == "audio")).all()
    assert len(originals) == 1


@pytest.mark.parametrize("suffix", ["mkv", "mov"])
def test_window_seeking_preserves_nonzero_media_origin(repo, audio_source, suffix):
    offset = audio_source.parent / f"offset.{suffix}"
    run_process([binary("ffmpeg"), "-v", "error", "-copyts", "-itsoffset", "5", "-i", str(audio_source), "-c:a", "pcm_s16le", "-y", str(offset)])
    source = imported(repo, offset)
    assert source.metadata.start_us == 5_000_000 and source.metadata.duration_us == 6_000_000
    provider = ChunkProvider()
    result = SpeechService(repo, provider).create(source.id)
    assert result.outcome == "speech"
    assert [int(samples[0]) for samples in provider.samples] == [0, 2000, 4500]


def test_late_silent_windows_and_delayed_audio_keep_source_duration(repo, audio_source):
    path = audio_source.parent / "audio-middle.mkv"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=size=64x64:rate=2:duration=10",
                 "-itsoffset", "2", "-i", str(audio_source), "-c:v", "libx264", "-c:a", "pcm_s16le", "-y", str(path)])
    source = imported(repo, path)
    assert source.metadata.duration_us == 10_000_000
    provider = ChunkProvider(silence=True)
    result = SpeechService(repo, provider).create(source.id)
    assert result.outcome == "no_speech" and len(provider.calls) == 5
    assert not np.any(provider.samples[0][:32000])
    assert np.max(provider.samples[1]) > 0
    assert not np.any(provider.samples[-1])  # last window entirely after audio EOF


def test_real_recording_over_default_ten_minute_limit_is_chunked(repo, tmp_path):
    path = tmp_path / "long.wav"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                 "-t", "601", "-c:a", "pcm_s16le", str(path)])
    source = imported(repo, path)
    provider = ChunkProvider(silence=True)
    provider.limits = SpeechLimits()
    result = SpeechService(repo, provider).create(source.id)
    assert result.outcome == "no_speech" and result.coverage.gaps == []
    assert [(c.source_start_us, c.duration_us) for c in provider.calls] == [(0, 600_000_000), (595_000_000, 6_000_000)]


def test_proxy_chunks_use_original_bounds_and_have_separate_cache(repo, audio_source):
    from app.domain.proxy import ProxySpec
    from app.storage.proxy_service import ProxyService
    path = audio_source.parent / "proxy-source.mkv"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=size=64x64:rate=2:duration=6",
                 "-i", str(audio_source), "-c:v", "libx264", "-c:a", "pcm_s16le", "-y", str(path)])
    source = imported(repo, path)
    proxy = ProxyService(repo).create(source.id, ProxySpec(width=64, height=64))
    provider = ChunkProvider()
    service = SpeechService(repo, provider)
    direct = service.create(source.id)
    via_proxy = service.create(source.id, TranscriptionRequest(proxy_id=proxy.id))
    assert direct.outcome == via_proxy.outcome == "speech" and len(provider.calls) == 6
    assert direct.source_interval == via_proxy.source_interval
    assert [(w.text, w.source) for w in direct.transcript.words] == [(w.text, w.source) for w in via_proxy.transcript.words]
    assert service.create(source.id, TranscriptionRequest(proxy_id=proxy.id)) == via_proxy and len(provider.calls) == 6


def test_api_partial_and_retry_chunks_survive_restart(environment, audio_source, monkeypatch):
    import main
    import app.storage.speech_service as module
    monkeypatch.setattr(main, "settings", environment)
    provider = ChunkProvider(fail=[2_250_000])
    monkeypatch.setattr(module, "GroqTranscriptionProvider", lambda: provider)
    with TestClient(main.app) as client:
        source = imported(main.app.state.repository, audio_source)
        response = client.post(f"/api/v1/assets/{source.id}/transcriptions", json={})
        assert response.status_code == 201 and response.json()["outcome"] == "partial"
        partial = response.json()
        assert client.get("/api/v1/capabilities").json()["chunked_transcription"] is True
    with TestClient(main.app) as client:
        assert client.get(f"/api/v1/transcriptions/{partial['id']}").json() == partial
        provider.fail.clear()
        completed = client.post(f"/api/v1/assets/{source.id}/transcriptions", json={}).json()
        assert completed["outcome"] == "speech" and len(provider.calls) == 6
        assert [call.source_start_us for call in provider.calls] == [0, 2_250_000, 2_250_000, 2_250_000, 4_500_000, 2_250_000]
        for child_id in completed["chunk_analysis_ids"]:
            child = client.get(f"/api/v1/transcriptions/{child_id}").json()
            assert client.get(f"/api/v1/assets/{child['raw_response_asset_id']}/content").status_code == 200


def test_migration_from_0004_keeps_prior_speech(environment, audio_source):
    from legacy_records import seed_asset, seed_speech
    database = Database(environment.data_dir)
    database.upgrade("0004")
    prior = Repository(database)
    source = seed_asset(prior, audio_source)
    provider = ChunkProvider()
    provider.limits = SpeechLimits()
    result = seed_speech(prior, provider, source.id)
    database.upgrade()
    assert SpeechService(prior, provider).resolve(result.id) == result
    assert prior.get_asset(source.id) == source
    database.close()
