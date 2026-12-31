"""Hindi-English recordings: how sure Groq was, a second reading as Hindi, the language choice and doubtful lines."""
from dataclasses import replace
import json
import math

import pytest

from app.core.settings import get_settings
from app.domain.dialogue import dialogue_boundaries
from app.domain.dialogue_discovery import wire
from app.domain.speech import TranscriptionRequest
from app.media.errors import MediaError
from app.media.language_retry import keep_surer, speaks_hindi, surer_passages, weak_passages
from app.media.process import run_process
from app.media.probe import binary
from app.providers.speech import ProviderResponse, SpeechLimits
from app.providers.speech_normalization import normalize_response
from app.storage.speech_service import SpeechService
from app.worker.moment_ranking import fitting_titles
from app.worker.runtime import Worker
from test_dialogue_discovery import long_source, wired
from test_dialogue_ranking import saved_job
from test_style_selection import scan_job
from test_moment_ranking import kind_of, payload, reviewer, talk_job
from test_speech import environment, imported, media
from test_style_delivery import PREFERENCES, enabled, script_provider
from test_worker import finish, repo

SURE, UNSURE = -.2, -.8
LIMITS = SpeechLimits(max_duration_us=14_000_000, overlap_us=1_000_000)


@pytest.fixture(scope="module")
def talk(tmp_path_factory):
    path = tmp_path_factory.mktemp("hindi") / "talk.wav"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "sine=f=300:r=16000:d=40", "-af", "volume='0.1+t/50':eval=frame", "-ac", "1", str(path)])
    return path


def line(start, text, sure):
    """Four seconds of talk."""
    return start, start + 4, text, sure


ENGLISH = [line(1, "welcome back to the show", SURE), line(6, "today we talk about games", SURE)]
TRANSLATED = [line(15, "now recently I met my friend", UNSURE), line(20, "he was very nervous bro", UNSURE)]
REALLY = [line(15, "अभी मैं अपने दोस्त से मिला", SURE), line(20, "वो बहुत डरा हुआ था भाई", SURE)]
HINDI = [line(28, "तो चलो आगे बढ़ते हैं", SURE), line(33, "यह बहुत अच्छा सवाल है", SURE)]


class Listener:
    """Hears `lines` by itself, and `as_hindi` when it is told that the sound is Hindi."""
    provider, model, version, limits = "offline", "listener", "v1", LIMITS

    def __init__(self, lines, as_hindi=(), refuse=False, spoken=None):
        self.lines, self.as_hindi, self.refuse, self.spoken, self.calls = lines, as_hindi, refuse, spoken, []

    def transcribe(self, audio):
        self.calls.append((audio.source_start_us // 1_000_000, audio.language))
        if audio.language == "hi" and self.refuse:
            raise MediaError("provider_rate_limited", "Busy.", stage="transcription", retryable=True)
        first, last = audio.source_start_us / 1e6, (audio.source_start_us + audio.duration_us) / 1e6
        heard = [l for l in (self.as_hindi if audio.language == "hi" else self.lines) if l[0] >= first and l[1] <= last]
        words, segments = [], []
        for start, end, text, sure in heard:
            parts = text.split()
            step = (end - start) / len(parts)
            segments.append({"text": text, "start": start - first, "end": end - first, "avg_logprob": sure})
            words += [{"word": word, "start": start - first + step * i, "end": start - first + step * (i + 1)} for i, word in enumerate(parts)]
        text = " ".join(l[2] for l in heard)
        hindi = sum("\u0900" <= c <= "\u097f" for c in text) * 2 > len(text)
        return ProviderResponse(json.dumps({"text": text, "language": audio.language or ("hindi" if hindi else "english"), "words": words,
                                            "segments": segments}).encode())

    @property
    def hindi_calls(self):
        return [start for start, language in self.calls if language == "hi"]


def heard(repo, source, listener, **options):
    return SpeechService(repo, listener).create(imported(repo, source).id, **options)


# How sure the provider was

def test_every_word_keeps_how_sure_the_provider_was():
    body = json.dumps({"text": "hello there दोस्त", "language": "english",
        "words": [{"word": "hello", "start": 0, "end": .5}, {"word": "there", "start": .5, "end": 1}, {"word": "दोस्त", "start": 3, "end": 3.5}],
        "segments": [{"text": "hello there", "start": 0, "end": 1, "avg_logprob": -.1}, {"text": "दोस्त", "start": 3, "end": 3.5, "avg_logprob": -.9}]})
    ids = {"analysis_id": "1" * 32, "source_asset_id": "2" * 32, "raw_asset_id": "3" * 32, "duration_us": 5_000_000}
    transcript, _ = normalize_response(body.encode(), **ids)
    assert [word.confidence for word in transcript.words] == pytest.approx([math.exp(-.1)] * 2 + [math.exp(-.9)], abs=.001)
    plain = json.loads(body)
    for segment in plain["segments"]:
        del segment["avg_logprob"]
    other, _ = normalize_response(json.dumps(plain).encode(), **ids)
    assert [word.confidence for word in other.words] == [None] * 3
    assert [(w.id, w.text, w.source) for w in other.words] == [(w.id, w.text, w.source) for w in transcript.words]


# The second reading

def test_hindi_that_was_turned_into_english_is_read_again(repo, talk):
    listener = Listener(ENGLISH + TRANSLATED + HINDI, REALLY + HINDI)
    result = heard(repo, talk, listener)
    assert result.transcript.text == " ".join(l[2] for l in ENGLISH + REALLY + HINDI)
    assert result.transcript.language == "mul" and result.outcome == "speech"
    assert listener.hindi_calls == [13]  # Only the part with the doubtful passages.
    assert any("again as Hindi" in warning for warning in result.warnings)
    assert all(a.source.end_us <= b.source.start_us for a, b in zip(result.transcript.words, result.transcript.words[1:]))
    service, asked = SpeechService(repo, listener), len(listener.calls)
    assert service.resolve(result.id) == result
    assert service.create(result.source_asset_id).id == result.id and len(listener.calls) == asked


@pytest.mark.parametrize("second", [
    [(a, b, text, UNSURE) for a, b, text, _ in REALLY],  # No surer than the first.
    [(a, b, text, UNSURE + .15) for a, b, text, _ in REALLY],  # A little surer, but still a guess.
    [line(15, "हाँ हाँ हाँ हाँ हाँ हाँ", SURE), line(20, "हाँ हाँ हाँ हाँ हाँ", SURE)],  # One word over and over.
    [line(15, "अभी", SURE)],  # Most of the talk is missing.
    [],
])
def test_the_first_reading_stays_unless_the_second_is_better(repo, talk, second):
    listener = Listener(ENGLISH + TRANSLATED + HINDI, second + HINDI)
    result = heard(repo, talk, listener)
    assert result.transcript.text == " ".join(l[2] for l in ENGLISH + TRANSLATED + HINDI) and listener.hindi_calls == [13]


def test_a_busy_provider_keeps_the_first_reading(repo, talk):
    result = heard(repo, talk, Listener(ENGLISH + TRANSLATED + HINDI, REALLY, refuse=True))
    assert result.outcome == "speech" and result.error is None and "I met my friend" in result.transcript.text


def test_mumbled_english_is_not_read_as_hindi(repo, talk):
    lines = ENGLISH + TRANSLATED + [line(28, "so let us go on", SURE)]
    listener = Listener(lines, REALLY)
    assert heard(repo, talk, listener).transcript.text == " ".join(l[2] for l in lines) and not listener.hindi_calls


def test_a_translation_that_sounds_sure_is_corrected_when_hindi_was_said(repo, talk):
    lines = ENGLISH + [(a, b, text, -.25) for a, b, text, _ in TRANSLATED] + HINDI
    listener = Listener(lines, [(a, b, text, -1.2) for a, b, text, _ in ENGLISH] + [(a, b, text, -.1) for a, b, text, _ in REALLY] + HINDI)
    assert heard(repo, talk, listener).transcript.text == " ".join(l[2] for l in lines) and not listener.hindi_calls
    result = heard(repo, talk, listener, hindi=True)
    assert result.transcript.text == " ".join(l[2] for l in ENGLISH + REALLY + HINDI)  # Real English stays.
    assert listener.hindi_calls == [0, 13]  # The part that is Hindi already is left alone.


def test_the_second_reading_also_fills_the_gaps(repo, talk):
    """Speech that the first reading left out is taken from the reading as Hindi, instead of asking for each gap."""
    listener = Listener(ENGLISH + TRANSLATED[:1] + HINDI, REALLY + HINDI)
    result = heard(repo, talk, listener)
    assert result.transcript.text == " ".join(l[2] for l in ENGLISH + REALLY + HINDI) and result.outcome == "speech"
    assert listener.hindi_calls == [13] and len(listener.calls) == 4  # Three parts, and one of them again.


def test_a_gap_is_not_filled_with_a_guess(repo, talk):
    unsure = [REALLY[0], (*REALLY[1][:3], UNSURE)]
    result = heard(repo, talk, Listener(ENGLISH + TRANSLATED[:1] + HINDI, unsure + HINDI))
    assert REALLY[0][2] in result.transcript.text and REALLY[1][2] not in result.transcript.text


@pytest.mark.parametrize(("first", "kept"), [("he was very nervous bro", False), ("please subscribe to my channel bro", True)])
def test_an_invented_call_to_subscribe_is_left_out(repo, talk, first, kept):
    """Whisper likes to write "subscribe" where a Hindi speaker pauses."""
    again = [REALLY[0], line(20, "वो बहुत डरा हुआ था सब्सक्राइब", SURE)]
    result = heard(repo, talk, Listener(ENGLISH + [TRANSLATED[0], line(20, first, UNSURE)] + HINDI, again + HINDI))
    assert "डरा हुआ था" in result.transcript.text and ("सब्सक्राइब" in result.transcript.text) == kept


def test_groq_reads_hindi_with_the_larger_model():
    from app.providers.groq_speech import GroqTranscriptionProvider
    first = GroqTranscriptionProvider(model="whisper-large-v3-turbo", client_factory=lambda: None)
    assert first.for_mixed_speech().model == "whisper-large-v3" and first.for_mixed_speech().hint is None


@pytest.mark.parametrize(("said", "switch", "asked"), [(True, "true", [0, 13]), (False, "true", []), (True, "false", []), (None, "true", [])])
def test_the_owner_can_say_whether_hindi_is_spoken(repo, talk, monkeypatch, said, switch, asked):
    monkeypatch.setenv("CLIPR_HINDI_SECOND_READING", switch)
    get_settings.cache_clear()
    listener = Listener(ENGLISH + TRANSLATED, REALLY)  # Nothing in the first reading shows that this is Hindi.
    result = heard(repo, talk, listener, hindi=said)
    assert listener.hindi_calls == asked and ("दोस्त" in result.transcript.text) == bool(asked)


def test_a_short_video_is_read_again_too(repo, talk):
    listener = Listener(TRANSLATED + HINDI, REALLY + HINDI)
    listener.limits = SpeechLimits()
    result = heard(repo, talk, listener)
    assert "दोस्त से मिला" in result.transcript.text and result.transcript.language == "hi" and listener.hindi_calls == [0]
    assert SpeechService(repo, listener).resolve(result.id) == result


# The language choice

@pytest.mark.usefixtures("earlier_selection")
@pytest.mark.parametrize(("chosen", "language", "hindi"), [(None, None, None), ("en", "en", False), ("hi-en", None, True)])
def test_the_language_choice_reaches_the_transcription(repo, enabled, monkeypatch, chosen, language, hindi):
    client, source, _ = enabled
    monkeypatch.setattr("app.storage.asset_service.AssetService.import_youtube", lambda *_: source)
    asked, original = [], SpeechService.create
    monkeypatch.setattr(SpeechService, "create", lambda self, asset, request, **k: asked.append((request.language, k["hindi"])) or original(self, asset, request, **k))
    job = saved_job(client, **PREFERENCES, **({"spoken_language": chosen} if chosen else {}))
    worker = Worker(repo)
    script_provider(monkeypatch, worker, job["id"])
    plan = worker.queue.plan_for(job["id"])
    assert plan.parameters["language"] == language and plan.parameters.get("spoken_language") == chosen
    assert finish(worker, job["id"]).state in {"completed", "partial"} and asked == [(language, hindi)]


@pytest.mark.usefixtures("earlier_selection")
def test_another_language_means_another_transcript(repo, enabled, monkeypatch):
    client, source, _ = enabled
    monkeypatch.setattr("app.storage.asset_service.AssetService.import_youtube", lambda *_: source)
    first = saved_job(client, **PREFERENCES)
    worker = Worker(repo)
    script_provider(monkeypatch, worker, first["id"])
    path = f"/api/v1/projects/{finish(worker, first['id']).project_id}"

    def another_style(key):
        revision = client.get(path + "/draft").json()["project"]["current_revision"]
        answer = client.post(path + "/creations", json={"expected_revision": revision, "source_job_id": first["id"],
                                                        "selection_mode": "new_style", "idempotency_key": key})
        assert answer.status_code == 202, answer.text
        return worker.queue.plan_for(answer.json()["id"]).parameters

    assert another_style("same").get("retained_analysis_id")
    draft = client.get(path + "/draft").json()
    saved = client.put(path + "/draft", json={"expected_revision": draft["project"]["current_revision"], "save_id": "a" * 32,
                                              "name": draft["project"]["name"], "draft": {**draft["draft"], "spoken_language": "hi-en"}})
    assert saved.status_code == 200, saved.text
    changed = another_style("hindi")
    assert "retained_analysis_id" not in changed and changed["spoken_language"] == "hi-en" and changed["source_asset_id"] == source.id


# Doubtful lines and titles

def test_the_finder_hears_which_lines_are_doubtful(talk_job, monkeypatch):
    from app.worker import workflows
    unsure, original = {3, 7}, workflows.planned_boundaries

    def boundaries(*args, **options):
        dialogue = original(*args, **options)
        return replace(dialogue, units=[unit.model_copy(update={"min_confidence": .4 if row in unsure else .8})
                                        for row, unit in enumerate(dialogue.units, 1)])

    monkeypatch.setattr(workflows, "planned_boundaries", boundaries)

    seen, answer = {}, reviewer()

    def respond(contents, manifest):
        request = payload(contents)
        seen.setdefault(kind_of(request), []).append((contents, request))
        return answer(contents, manifest)

    talk_job(respond)
    found = [row for _, request in seen["discovery"] for row in request.get("doubtful", [])]
    assert sorted(set(found)) == sorted(unsure)
    marked = [cut["text"] for _, request in seen["shortlist"] for cut in request["cuts"] if cut.get("doubtful")]
    assert len(marked) == 2 and "captions may be wrong" in seen["shortlist"][0][0]


def test_a_title_is_in_the_letters_of_its_clip():
    cuts = {"a": {"text": "He came from the car."}, "b": {"text": "वो car से आया"}}
    choice = lambda cut, title: {"cut_id": cut, "title": title, "evidence_quote": "x"}
    kept = fitting_titles([choice("a", "गाड़ी से आया"), choice("a", "Out of the car"), choice("b", "गाड़ी से आया"), choice("b", "Out of the car"),
                           {"cut_id": "a", "evidence_quote": "x"}], cuts)
    assert ["title" in item for item in kept] == [False, True, True, True, False] and kept[0] == {"cut_id": "a", "evidence_quote": "x"}
