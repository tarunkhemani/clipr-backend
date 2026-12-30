"""Sound decoded once, two requests at a time, fewer second readings, saved replies and a used-up Groq limit."""
from dataclasses import replace
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import wave

import httpx
import numpy as np
import pytest

from app.core.settings import get_settings
from app.domain.speech import TranscriptionRequest
from app.domain.timeline import Interval
from app.media import speech_audio
from app.media.errors import MediaError
from app.media.probe import binary
from app.media.process import run_process
from app.providers.groq_speech import GroqTranscriptionProvider
from app.providers.pacing import Pacer
from app.providers.retry import ProviderError
from app.providers.speech import AudioInput, ProviderResponse
from app.storage import speech_service
from app.storage.repository import StoreError
from app.storage.speech_replies import FOLDER, SpeechReplies, prune_replies
from app.storage.speech_service import SpeechService
from test_speech import environment, imported, media, repo
from test_speech_chunks import LIMITS, WORDS, ChunkProvider, audio_source
from test_video_background import said


def as_job(monkeypatch):
    """The parts of a job may be sent side by side. A direct request takes one place."""
    job = SimpleNamespace(service=SimpleNamespace(remaining_provider_requests=lambda _: 200), record=SimpleNamespace(id="job"), job_id="job")
    monkeypatch.setattr(speech_service, "current_execution", lambda: job)


def reads_of(path, monkeypatch):
    """Count how often FFmpeg opens this file for its sound."""
    seen, original = [], speech_audio.run_process

    def run(args, **options):
        if "-i" in args and Path(args[args.index("-i") + 1]).suffix == path.suffix and "ffprobe" not in str(args[0]).lower():
            seen.append(args)
        return original(args, **options)

    monkeypatch.setattr(speech_audio, "run_process", run)
    return seen


# The sound is decoded once

def test_the_sound_of_a_long_video_is_decoded_once(repo, media, monkeypatch, tmp_path):
    video = tmp_path / "long.mkv"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x64:r=5:d=8", "-f", "lavfi", "-i", "sine=f=300:r=48000:d=8",
                 "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(video)])
    source, seen = imported(repo, video), reads_of(video, monkeypatch)
    provider = ChunkProvider()
    result = SpeechService(repo, provider).create(source.id)
    assert result.outcome == "speech" and len(provider.calls) == 4
    assert len(seen) == 1  # Before: once for each part.
    assert not list((repo.store.root / "tmp").iterdir())
    assert SpeechService(repo, provider).create(source.id).id == result.id and len(seen) == 1  # Nothing is decoded for a saved result.


@pytest.mark.parametrize("name", ["delayed_audio.mp4", "offset_audio.mp4"])
def test_parts_from_one_file_match_parts_cut_from_the_video(repo, media, name):
    from app.media.probe import probe_media
    path, limits = media / name, replace(LIMITS, max_duration_us=3_000_000)
    duration = probe_media(path).duration_us

    def samples(file):
        with wave.open(str(file), "rb") as stream:
            return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(int)

    with repo.store.attempt() as attempt:
        whole = speech_audio.SourceSound(path, attempt, duration_us=duration, limits=limits)
        alone = speech_audio.SourceSound(path, attempt, duration_us=duration, limits=limits, whole=False)
        for start, end in ((0, duration), (duration // 2, duration), (duration // 4, duration * 3 // 4)):
            window = Interval(start_us=start, end_us=end)
            a, b = samples(whole.part(attempt, window)), samples(alone.part(attempt, window))
            assert len(a) == len(b) and np.abs(a - b).mean() <= max(4, .05 * np.abs(b).mean())
        assert whole.file is not None and alone.file is None and whole.energy().windows and alone.energy() is None


def test_a_sound_that_cannot_be_decoded_whole_is_still_cut_in_parts(repo, audio_source, monkeypatch):
    def damaged(*_):
        raise MediaError("process_failed", "The media process failed.")
    monkeypatch.setattr(speech_audio.SourceSound, "_decode", damaged)
    result = SpeechService(repo, ChunkProvider()).create(imported(repo, audio_source).id)
    assert result.outcome == "speech" and result.transcript.text == "We go, go! Dr. Singh waits."


def test_loudness_comes_from_the_same_file_and_survives_saving(repo, audio_source):
    from app.worker.workflows import pack_energy, saved_energy
    from audio_analyzer import SourceEnergy, measure_source_energy
    source = imported(repo, audio_source)
    service = SpeechService(repo, ChunkProvider())
    service.create(source.id)
    assert service.energy == measure_source_energy(audio_source, repo.store) and len(service.energy.windows) == 6
    assert saved_energy(json.loads(json.dumps(pack_energy(service.energy)))) == service.energy
    silent = SourceEnergy(unavailable_reason="no_audio_samples")
    assert saved_energy(pack_energy(silent)) == silent


@pytest.mark.parametrize("layout", ["mono", "stereo", "5.1"])
def test_loudness_is_the_same_as_when_measured_from_the_video(repo, tmp_path, layout):
    from app.media.probe import probe_media
    from audio_analyzer import measure_source_energy
    path = tmp_path / "sound.mka"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "anoisesrc=d=6:c=pink:r=44100:a=0.2:seed=7", "-af",
                 f"volume='0.2+0.1*floor(t)':eval=frame,aformat=channel_layouts={layout}", "-c:a", "pcm_s16le", str(path)])
    with repo.store.attempt() as attempt:
        sound = speech_audio.SourceSound(path, attempt, duration_us=probe_media(path).duration_us, limits=LIMITS)
        quick, slow = sound.energy(), measure_source_energy(path, repo.store)
    if layout == "5.1":
        assert quick is None and slow.windows  # Then it is measured from the video, as before.
    else:
        assert len(quick.windows) == len(slow.windows) == 6
        assert all(abs(a.mean_square / b.mean_square - 1) < .01 for a, b in zip(quick.windows, slow.windows))


# Two requests at a time

class Together(ChunkProvider):
    """Holds each request until a second one has come, or gives up waiting."""
    def __init__(self, **options):
        super().__init__(**options)
        self.busy = self.most = 0
        self.lock, self.met = threading.Lock(), threading.Event()

    def transcribe(self, audio):
        with self.lock:
            self.busy += 1
            self.most = max(self.most, self.busy)
            if self.busy > 1:
                self.met.set()
        self.met.wait(3)
        try:
            return super().transcribe(audio)
        finally:
            with self.lock:
                self.busy -= 1


def test_a_job_reads_two_parts_at_a_time_with_the_same_words(repo, audio_source, monkeypatch):
    plain = SpeechService(repo, ChunkProvider()).create(imported(repo, audio_source).id)
    monkeypatch.setenv("CLIPR_KEEP_TRANSCRIPTS_DAYS", "0")
    get_settings.cache_clear()
    as_job(monkeypatch)
    provider = Together()
    result = SpeechService(repo, provider).create(imported(repo, audio_source).id)
    assert provider.most == 2 and len(provider.calls) == 3
    assert [(w.text, w.source) for w in result.transcript.words] == [(w.text, w.source) for w in plain.transcript.words]
    assert result.coverage == plain.coverage and result.outcome == "speech"


@pytest.mark.parametrize("requests,job", [("1", True), ("2", False)])
def test_one_at_a_time_when_switched_off_and_for_a_direct_request(repo, audio_source, monkeypatch, requests, job):
    monkeypatch.setenv("CLIPR_TRANSCRIPTION_REQUESTS", requests)
    get_settings.cache_clear()
    if job:
        as_job(monkeypatch)
    provider = Together()
    provider.met.set()
    assert SpeechService(repo, provider).create(imported(repo, audio_source).id).outcome == "speech"
    assert provider.most == 1


def test_a_stopped_job_sends_no_more_parts(repo, audio_source, monkeypatch):
    as_job(monkeypatch)

    class Stopped(ChunkProvider):
        def transcribe(self, audio):
            self.calls.append(audio)
            time.sleep(.2)
            raise StoreError("job_time_limit", "Out of time.", 408)

    provider = Stopped()
    with pytest.raises(StoreError, match="Out of time"):
        SpeechService(repo, provider).create(imported(repo, audio_source).id)
    assert len(provider.calls) <= 2 and not list((repo.store.root / "tmp").iterdir())


def test_the_pacer_counts_a_request_until_a_minute_after_it_arrived():
    now, starts, ends = [0.0], [], []
    pacer = Pacer(clock=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + max(seconds, .01)))
    for index in range(35):
        with pacer.turn():
            starts.append(now[0])
            now[0] += 6 if index < 2 else .3  # The first uploads are slow, so Groq counts them later than they began.
            ends.append(now[0])
    assert all(start - end >= 60 for end, start in zip(ends, starts[10:])) and starts[9] < 20


class Hurried(ChunkProvider):
    """Refuses one request because the minute is full, as Groq did in the real job."""
    def __init__(self, wait_us=20_000):
        super().__init__()
        self.wait_us, self.refused = wait_us, 0

    def transcribe(self, audio):
        if len(self.calls) == 1 and not self.refused:
            self.refused += 1
            raise ProviderError("provider_rate_limited", "Slow down.", stage="transcription", status=429, retryable=True, retry_after_us=self.wait_us)
        return super().transcribe(audio)


@pytest.mark.parametrize("wait_us,outcome", [(20_000, "speech"), (300_000_000, "partial")])
def test_a_full_minute_is_waited_out_once_inside_a_job(repo, audio_source, monkeypatch, wait_us, outcome):
    monkeypatch.setenv("CLIPR_TRANSCRIPTION_REQUESTS", "1")
    monkeypatch.setenv("CLIPR_PROVIDER_RETRY_ATTEMPTS", "1")  # As in a job, where the queue repeats a step.
    get_settings.cache_clear()
    as_job(monkeypatch)
    provider = Hurried(wait_us)
    assert SpeechService(repo, provider).create(imported(repo, audio_source).id).outcome == outcome and provider.refused == 1


# Names

HINT = "Award Ceremony. Kai Cenat Live."


def test_only_strong_matches_are_doubtful():
    from app.media.name_spelling import doubtful_names
    words = said("Say that again. Sit down. you say that and sit and he saw his son. Shut it. South. Son, Santana came. Kassanat came to Kai Cenat")
    assert [words[d.first].text for d in doubtful_names(words, HINT)] == ["Kassanat"]
    assert doubtful_names(words, None) == []


class TwoLanguages(ChunkProvider):
    """The second half is in Hindi. A reading that knows the names spells them, but guesses the language of a short piece wrong."""
    def __init__(self, calls=None, hint=None):
        super().__init__()
        self.calls, self.hint, self.model = [] if calls is None else calls, hint, "named" if hint else "plain"

    def with_hint(self, hint):
        return TwoLanguages(self.calls, hint)

    def transcribe(self, audio):
        self.calls.append((self.hint, audio.source_start_us, audio.duration_us, audio.language))
        start = audio.source_start_us / 1e6
        words = [(.5, 1, "hello"), (1, 1.5, "there"), (3.3, 3.8, "aur"), (4, 4.6, "Kaisenat," if self.hint else "Kassanat,"), (4.8, 5.3, "aaya")]
        words = [{"word": w, "start": a - start, "end": b - start} for a, b, w in words if a >= start and b <= start + audio.duration_us / 1e6]
        hindi = audio.source_start_us > 2_000_000
        spoken = {"hi": "hindi", "en": "english", None: "japanese" if self.hint else "hindi" if hindi else "english"}[audio.language]
        return ProviderResponse(json.dumps({"text": " ".join(w["word"] for w in words), "language": spoken, "words": words}).encode())


def test_names_are_corrected_in_a_video_with_two_languages(repo, audio_source):
    provider = TwoLanguages()
    result = SpeechService(repo, provider).create(imported(repo, audio_source).id, hint=HINT)
    assert result.transcript.language == "mul" and "aur Kai Cenat, aaya" in result.transcript.text
    named = [call for call in provider.calls if call[0]]
    assert len(named) == 1 and named[0][3] == "hi"  # It was told which language this part is in.


def test_a_later_note_corrects_a_saved_transcript(repo, audio_source):
    provider = TwoLanguages()
    source = imported(repo, audio_source)
    service = SpeechService(repo, provider)
    first = service.create(source.id)
    assert "Kassanat" in first.transcript.text
    asked = len(provider.calls)
    named = service.correct_names(first.id, HINT)
    assert "aur Kai Cenat, aaya" in named.transcript.text and named.id != first.id and len(provider.calls) == asked + 1
    assert named.chunk_analysis_ids == first.chunk_analysis_ids and service.resolve(named.id) == named
    assert service.correct_names(first.id, HINT).id == named.id and len(provider.calls) == asked + 1
    assert service.resolve(first.id) == first  # Older projects keep the transcript they had.
    assert service.correct_names(first.id, "A cooking show.") == first and service.correct_names(first.id, None) == first


def test_second_readings_are_short_and_a_confirmed_name_is_used_everywhere():
    from app.media.name_spelling import SpellingPlan, doubtful_names, respell_same
    filler = "and then we go on with it "
    words = said((filler * 60).join(["", "Kassanat came ", "Kassanat's here ", "Kaisinat ", "Bilso left "]) + filler * 40, step=400_000)
    hint = "Kai Cenat Live. Bilzo is here."
    whole = Interval(start_us=0, end_us=words[-1].source.end_us)
    plan, windows = SpellingPlan(words, doubtful_names(words, hint), whole), []
    while window := plan.next():
        windows.append(window)
        plan.heard([["Kassanat", "Kai Cenat"]] if plan.doubt.name == "kaicenat" and "kassanat" not in plan.corrections and
                   words[plan.doubt.first].text == "Kassanat" else [])
    assert len(windows) <= 5 and all(w.end_us - w.start_us == 30_000_000 for w in windows)
    fixed, count = respell_same(words, plan.corrections)
    text = " ".join(word.text for word in fixed)
    assert count == 2 and "Kai Cenat came" in text and "Kai Cenat's here" in text and "Bilso" in text
    assert all(a.source.end_us <= b.source.start_us for a, b in zip(fixed, fixed[1:]))


# Saved replies

def test_the_same_sound_is_not_sent_twice(repo, audio_source, tmp_path):
    first = ChunkProvider()
    before = SpeechService(repo, first).create(imported(repo, audio_source).id)
    copy = tmp_path / "again.flac"  # Another file with the same sound, as after a second download.
    run_process([binary("ffmpeg"), "-v", "error", "-i", str(audio_source), "-c:a", "flac", str(copy)])
    source, again = imported(repo, copy), ChunkProvider()
    result = SpeechService(repo, again).create(source.id)
    assert source.id != before.source_asset_id and not again.calls and result.transcript.text == before.transcript.text
    service = SpeechService(repo)
    assert all(service.resolve(c).raw_response_asset_id for c in result.chunk_analysis_ids)
    # Another model, or the wish to listen anew, asks Groq.
    other = ChunkProvider()
    other.model = "another"
    SpeechService(repo, other).create(source.id)
    anew = ChunkProvider()
    fresh = SpeechService(repo, anew).create(source.id, again="job-1")
    assert len(other.calls) == len(anew.calls) == 3 and fresh.id != result.id
    assert SpeechService(repo, anew).create(source.id, again="job-1").id == fresh.id and len(anew.calls) == 3  # A retry of that job.


@pytest.mark.parametrize("spoiled", ["damaged", "old", "off"])
def test_a_reply_that_cannot_be_used_is_asked_for_again(repo, audio_source, tmp_path, monkeypatch, spoiled):
    SpeechService(repo, ChunkProvider()).create(imported(repo, audio_source).id)
    saved = list((repo.store.root / FOLDER).iterdir())
    assert len(saved) == 3
    for path in saved:
        if spoiled == "damaged":
            body = path.read_bytes()  # Cut off, or with other bytes in the middle.
            path.write_bytes(body[:40] if path == saved[0] else body[:20] + b"\xff" * 20 + body[40:])
        if spoiled == "old":
            os.utime(path, (time.time() - 31 * 86_400,) * 2)
    if spoiled == "off":
        monkeypatch.setenv("CLIPR_KEEP_TRANSCRIPTS_DAYS", "0")
        get_settings.cache_clear()
    copy, provider = tmp_path / "again.flac", ChunkProvider()
    run_process([binary("ffmpeg"), "-v", "error", "-i", str(audio_source), "-c:a", "flac", str(copy)])
    assert SpeechService(repo, provider).create(imported(repo, copy).id).outcome == "speech" and len(provider.calls) == 3


def test_damage_anywhere_in_a_saved_reply_is_noticed(repo):
    replies, body = SpeechReplies(repo.store, 30), json.dumps({"text": "hello there " * 9}).encode()
    replies.save("a" * 64, body)
    path = repo.store.root / FOLDER / ("a" * 64 + ".json.gz")
    whole = path.read_bytes()
    assert replies.find("a" * 64, 10_000) == body
    for place in range(len(whole)):
        path.write_bytes(whole[:place] + bytes([whole[place] ^ 255]) + whole[place + 1:])
        assert replies.find("a" * 64, 10_000) in {None, body}


def test_old_replies_are_removed_and_nothing_else(tmp_path):
    folder = tmp_path / FOLDER
    folder.mkdir()
    for name, days in (("a" * 64 + ".json.gz", 31), ("b" * 64 + ".json.gz", 1), ("notes.txt", 90), ("c" * 32 + ".tmp", 1)):
        (folder / name).write_bytes(b"x")
        os.utime(folder / name, (time.time() - days * 86_400,) * 2)
    prune_replies(tmp_path, 30)
    assert sorted(p.name[:5] for p in folder.iterdir()) == ["bbbbb", "notes"]
    prune_replies(tmp_path, 0)  # Switched off: what is left goes too.
    assert [p.name for p in folder.iterdir()] == ["notes.txt"]
    prune_replies(tmp_path / "missing", 30)


# A used-up limit

def groq(answer):
    from groq import Groq
    client = httpx.Client(transport=httpx.MockTransport(answer))
    return GroqTranscriptionProvider(client_factory=lambda: Groq(api_key="offline-placeholder", http_client=client), model="fixture-model")


@pytest.mark.parametrize("text,headers,code,seconds", [
    ("on requests per day (RPD): Limit 100, Used 100, Requested 1. Please try again in 14m24s. Need more?", {}, "transcription_limit", 864),
    ("on seconds of audio per hour (ASH): Limit 7200. Please try again in 1h2m3.5s.", {"retry-after": "3724"}, "transcription_limit", 3724),
    ("on requests per minute (RPM): Limit 10, Used 10. Please try again in 6s.", {"retry-after": "6"}, "provider_rate_limited", 6),
    ("busy", {"retry-after": "900"}, "transcription_limit", 900),
])
def test_a_daily_limit_is_told_apart_from_a_busy_minute(tmp_path, text, headers, code, seconds):
    path = tmp_path / "audio.wav"
    path.write_bytes(b"double")
    message = f"Rate limit reached for model `fixture` in organization `org_private` {text}"
    provider = groq(lambda request: httpx.Response(429, headers=headers, json={"error": {"message": message, "type": "requests"}}))
    with pytest.raises(ProviderError) as caught:
        provider.transcribe(AudioInput(path, 1_000_000))
    assert caught.value.code == code and caught.value.retry_after_us == seconds * 1_000_000
    assert "org_private" not in json.dumps(caught.value.public())


def test_a_large_part_is_sent_smaller_with_the_same_samples(repo, tmp_path):
    path, sent = tmp_path / "part.wav", []
    samples = (np.sin(np.arange(16_000 * 60) / 9) * 9000).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        stream.writeframes(samples.tobytes())
    provider = groq(lambda request: sent.append(request.read()) or httpx.Response(200, json={}))
    packed = provider.pack(path)
    assert packed.suffix == ".flac" and packed.stat().st_size < .75 * path.stat().st_size
    run_process([binary("ffmpeg"), "-v", "error", "-i", str(packed), "-c:a", "pcm_s16le", str(tmp_path / "back.wav")])
    with wave.open(str(tmp_path / "back.wav"), "rb") as stream:
        assert stream.readframes(stream.getnframes()) == samples.tobytes()
    provider.transcribe(AudioInput(packed, 60_000_000))
    assert b'filename="audio.flac"' in sent[0] and b"audio/flac" in sent[0]


class UsedUp(ChunkProvider):
    def __init__(self, allowed):
        super().__init__()
        self.allowed = allowed

    def transcribe(self, audio):
        if len(self.calls) >= self.allowed:
            self.calls.append(audio)
            raise ProviderError("transcription_limit", "Groq's limit for transcription is used up.", stage="transcription",
                                status=429, retryable=True, retry_after_us=864_000_000)
        return super().transcribe(audio)


def test_a_used_up_limit_keeps_the_finished_parts_and_asks_no_more(repo, audio_source):
    source, provider = imported(repo, audio_source), UsedUp(1)
    stopped = SpeechService(repo, provider).create(source.id)
    assert len(provider.calls) == 2  # Not the third part as well.
    assert stopped.error.code == "transcription_limit" and stopped.error.retry_after_us == 864_000_000
    assert "1 of 3 parts are done" in stopped.error.message
    later = ChunkProvider()
    assert SpeechService(repo, later).create(source.id).outcome == "speech" and len(later.calls) == 2


def test_details_are_read_without_a_download():
    from tools import download_source
    asked = []

    class Reader:
        def __init__(self, options): pass
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def add_post_processor(self, *_, **__): raise AssertionError("Nothing is downloaded")
        def extract_info(self, url, download):
            asked.append(download)
            return {"title": "Office party", "channel": "Maya Live", "description": "d" * 50_000, "formats": []}

    from dataclasses import asdict
    from app.media.import_limits import ImportLimits
    payload = {"url": "https://www.youtube.com/watch?v=AbCdEfGhI_1", "details_only": True, "output_template": "x", "ffmpeg": "ffmpeg",
               "limits": asdict(ImportLimits.configured(youtube=True))}
    found = download_source.perform(payload, factory=Reader)["metadata"]
    assert found["title"] == "Office party" and found["channel"] == "Maya Live" and len(found["description"]) < 50_000 and asked == [False]
