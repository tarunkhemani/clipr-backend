"""Immutable raw-response and normalized transcript publication; durable jobs follow in P05."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from dataclasses import replace
import hashlib
from pathlib import Path
import threading
import time
from uuid import UUID, uuid5
import wave

from app.core.observability import log_event
from app.core.settings import get_settings
from app.domain.base import new_id, utc_now
from app.domain.hashing import digest
from app.domain.records import MediaMetadata, Provenance
from app.domain.speech import CoverageGap, SpeechAnalysis, SpeechCoverage, TranscriptionRequest
from app.domain.timeline import Interval, Transcript
from app.media.errors import MediaError
from app.media.probe import binary
from app.media.process import check_cancelled, run_process
from app.media.speech_audio import AUDIO_VERSION, MAX_WHOLE_SOUND_US, SourceSound
from app.media.speech_chunks import CHUNK_VERSION, MERGE_VERSION, complement, coverage_for, merge_chunks, plan_chunks, tail_repair_window
from app.media.name_spelling import SPELLING_VERSION, SPELLING_WINDOW_US, SpellingPlan, doubtful_names, respell, respell_same
from app.media.language_retry import LANGUAGE_RETRY_VERSION, SECOND_LANGUAGE, fill_gaps, in_hindi, keep_surer, speaks_hindi, weak_passages, without_inventions, worth_a_second_reading
from app.media.speech_retry import MIN_HOLE_US, MIN_REQUESTS_LEFT, RETRY_VERSION, fill_stretches, missing_stretches, plan_retries
from app.providers.groq_speech import SPEECH_LIMIT, GroqTranscriptionProvider
from app.providers.speech import AudioInput, ProviderResponse
from app.providers.usage import current_recorder, request_with_retry
from app.providers.retry import automatic, ProviderError
from app.providers.speech_normalization import NORMALIZER_VERSION, normalize_response
from app.storage.asset_service import AssetService, RAW_SPEECH_VALIDATOR_VERSION, sha256_file
from app.storage.proxy_service import ProxyService
from app.storage.repository import StoreError
from app.storage.resource_service import bounded_operation, capacity, check_execution, current_execution
from app.storage.speech_replies import SpeechReplies, ending_keys, reply_key


def coverage_error(chunks, planned=0):
    failures = [(index, chunk) for index, chunk in enumerate(chunks, 1) if chunk.outcome == "failed"]
    if not failures:
        return MediaError("transcription_coverage_incomplete",
            "The transcript contains passages with conflicting source timestamps.", stage="transcription").public()
    if used_up := next((chunk for _, chunk in failures if chunk.error.code == SPEECH_LIMIT), None):
        done, total = len(chunks) - len(failures), max(planned, len(chunks))
        return ProviderError(SPEECH_LIMIT, f"Groq's limit for transcription is used up. {done} of {total} parts are done and saved.",
            stage="transcription", status=429, retryable=True, retry_after_us=used_up.error.retry_after_us).public()
    index, first = failures[0]
    minutes, seconds = divmod(first.source_interval.start_us // 1_000_000, 60)
    message = (f"Transcription failed for {len(failures)} of {len(chunks)} audio chunks. "
               f"Chunk {index} starts at {minutes}:{seconds:02d}. {first.error.message}")
    if all(automatic(chunk.error) for _, chunk in failures):
        return ProviderError(first.error.code, message, stage="transcription", retryable=True,
            retry_after_us=max(chunk.error.retry_after_us or 0 for _, chunk in failures)).public()
    return MediaError("transcription_coverage_incomplete", message, stage="transcription",
        retryable=any(chunk.error.retryable for _, chunk in failures)).public()


# This one reply was unusable, which says nothing about the next one.
OWN_REPLY_ERRORS = {"invalid_transcription", "transcription_bounds", "transcription_order"}
MAX_PAUSE_US = 60_000_000
HEARD_AS_HINDI = "Some passages were transcribed again as Hindi, because the first reading was unsure of them."
RESPELLED = "Some names were respelled from the video's details and a second reading."


class SpeechService:
    def __init__(self, repository, provider=None):
        self.repository = repository
        self.assets = AssetService(repository)
        self.store = repository.store
        self.provider = provider or GroqTranscriptionProvider()
        self.replies = SpeechReplies(self.store, get_settings().keep_transcripts_days)
        self.energy = None  # The loudness of the last source, when its sound was decoded for a transcript.

    def resolve(self, analysis_id):
        record = self.repository.get_speech_analysis(analysis_id)
        self.assets.resolve(record.source_asset_id)
        if record.proxy_id:
            ProxyService(self.repository).resolve(record.proxy_id)
        if record.raw_response_asset_id:
            self.assets.resolve(record.raw_response_asset_id)
        for child_id in record.chunk_analysis_ids:
            child = self.repository.get_speech_analysis(child_id)
            if child.chunk_analysis_ids or child.source_asset_id != record.source_asset_id or child.proxy_id != record.proxy_id:
                raise StoreError("invalid_transcription", "The stored chunk relationship is invalid.", 409)
            if child.raw_response_asset_id:
                self.assets.resolve(child.raw_response_asset_id)
        return record

    @bounded_operation("transcription")
    def create(self, source_asset_id, request=None, *, hint=None, again=None, hindi=None):
        """`hint` names people and things in the recording. It only corrects how those names are spelled.

        `hindi` says whether Hindi is spoken. None means that nobody said, and the first reading shows it.

        `again` identifies a request to listen anew: saved replies from before it are left alone and not used.
        """
        request = TranscriptionRequest.model_validate((request or TranscriptionRequest()).model_dump(mode="json"))
        source, path = self.assets.resolve(source_asset_id)
        if source.metadata.kind not in {"video", "audio"}:
            raise StoreError("unsupported_speech_source", "Transcription requires a video or audio source.")
        proxy = None
        if request.proxy_id:
            proxy = ProxyService(self.repository).resolve(request.proxy_id)
            if proxy.source_asset_id != source.id:
                raise StoreError("transcription_source_mismatch", "Choose an analysis proxy belonging to this source.")
            _, path = self.assets.resolve(proxy.proxy_asset_id)
        key = digest({"source": source.id, "provider": self.provider.provider, "model": self.provider.model,
                      "adapter": self.provider.version, "request": request.model_dump(mode="json")})
        hint = hint if hasattr(self.provider, "with_hint") else None
        with capacity("cache", key=f"speech:{key}", busy_code="transcription_busy"):
            with self.store.attempt() as attempt:
                sound = SourceSound(path, attempt, limits=self.provider.limits, zero_origin=proxy is not None,
                                    duration_us=proxy.source_duration_us if proxy else source.metadata.duration_us,
                                    expected_us=None if proxy else source.metadata.duration_us)
                result = self._create(source, sound, request, proxy, hint, again, hindi)
                if sound.file is not None:
                    self.energy = sound.energy()
                return result

    @bounded_operation("transcription")
    def correct_names(self, analysis_id, hint):
        """Correct names in a saved transcript with a note that was written later. Without doubtful names it stays as it is."""
        record = self.resolve(analysis_id)
        if not hint or not hasattr(self.provider, "with_hint") or record.transcript is None or record.provider != self.provider.provider:
            return record
        input_hash = digest({"respelled": record.id, "transcript": record.input_hash, "hint": hint, "version": SPELLING_VERSION,
                             "model": self.provider.with_hint(hint).model})
        cached = self.repository.find_speech_analysis(input_hash)
        if cached:
            return self.resolve(cached.id)
        source, path = self.assets.resolve(record.source_asset_id)
        proxy = ProxyService(self.repository).resolve(record.proxy_id) if record.proxy_id else None
        if proxy:
            _, path = self.assets.resolve(proxy.proxy_asset_id)
        chunks = [self.repository.get_speech_analysis(cid) for cid in record.chunk_analysis_ids] or [record]
        analysis_id = new_id()
        with capacity("cache", key=f"speech:{input_hash}", busy_code="transcription_busy"), self.store.attempt() as attempt:
            sound = SourceSound(path, attempt, limits=self.provider.limits, zero_origin=proxy is not None,
                                duration_us=proxy.source_duration_us if proxy else source.metadata.duration_us,
                                expected_us=None if proxy else source.metadata.duration_us, whole=False)
            context = self._context(source, record.request, proxy, self.provider)
            transcript, named = self._respell(source, sound, record.request, proxy, context, chunks, record.transcript, analysis_id, hint)
        if not named:
            return record
        return self.repository.register_speech_analysis(record.model_copy(update={"id": analysis_id, "input_hash": input_hash,
            "transcript": transcript.model_copy(update={"raw_asr_asset_id": record.transcript.raw_asr_asset_id}),
            "warnings": list(dict.fromkeys([*record.warnings, RESPELLED])), "created_at": utc_now()}), [])

    def _context(self, source, request, proxy, provider):
        # The binary build and all output-affecting adapter/preparation settings
        # participate in cache identity. I/O timeouts do not change audio content.
        context = {"source": source.id, "sha256": source.sha256, "proxy": proxy.input_hash if proxy else None,
                   "request": request.model_dump(mode="json"), "provider": provider.provider, "model": provider.model,
                   "adapter": provider.version, "normalizer": NORMALIZER_VERSION, "audio": AUDIO_VERSION}
        context["ffmpeg"] = run_process([binary("ffmpeg"), "-version"], timeout=10).stdout.splitlines()[0] if source.metadata.has_audio else None
        return context

    def _first_readings(self, windows, read, *, first=True):
        """Read every part, a few at a time. Once a daily limit is used up, the other parts are not asked for."""
        execution, recorder = current_execution(), current_recorder()
        settings = get_settings()
        at_once = min(settings.transcription_requests, settings.provider_concurrency, len(windows))
        if execution is None or not execution.job_id:
            at_once = 1  # A direct request takes one place, and does not wait in line for a second one.
        stop, lock, done = threading.Event(), threading.Lock(), 0

        def work(window):
            nonlocal done
            if stop.is_set():
                return None
            try:
                chunk = read(window)
                if chunk.error and chunk.error.code == SPEECH_LIMIT:
                    stop.set()
                with lock:
                    done += 1
                    if first and recorder and len(windows) > 1:
                        recorder.report_progress(.95 * done / len(windows))
                return chunk
            except BaseException:
                stop.set()
                raise

        if at_once < 2:
            return [chunk for chunk in map(work, windows) if chunk]
        with ThreadPoolExecutor(at_once, thread_name_prefix="clipr-speech") as pool:
            futures = [pool.submit(copy_context().run, work, window) for window in windows]
        return [chunk for future in futures if (chunk := future.result())]

    def _create(self, source, sound, request, proxy, hint=None, again=None, hindi=None):
        provider = self.provider
        may_be_hindi = get_settings().hindi_second_reading and hindi is not False and request.language is None
        duration = proxy.source_duration_us if proxy else source.metadata.duration_us
        interval = Interval(start_us=0, end_us=duration)
        context = {"source": source.id, "request": request.model_dump(mode="json"), "provider": provider.provider}
        try:
            context = {**self._context(source, request, proxy, provider), **({"again": again} if again else {})}
            windows = plan_chunks(duration, provider.limits) if source.metadata.has_audio else [interval]
        except MediaError as error:
            return self._failed(source, request, interval, digest(context), error)
        if len(windows) == 1:
            only = self._first_readings(windows, lambda window: self._chunk(source, sound, request, proxy, window, context))[0]
            if only.outcome != "speech" or only.transcript.timing_granularity != "word":
                return only
        input_hash = digest({"context": context, "windows": [w.model_dump() for w in windows],
                             "chunker": CHUNK_VERSION, "merger": MERGE_VERSION, "retry": RETRY_VERSION,
                             "max_retries": provider.limits.max_retries,
                             "repair_overlap_us": provider.limits.overlap_us, "max_chunks": provider.limits.max_chunks,
                             **({"names": {"hint": hint, "version": SPELLING_VERSION}} if hint else {}),
                             **({"second_language": {"said": hindi, "version": LANGUAGE_RETRY_VERSION}} if may_be_hindi else {})})
        cached = self.repository.find_speech_analysis(input_hash)
        if cached:
            return self.resolve(cached.id)
        chunks = self._first_readings(windows, lambda window: self._chunk(source, sound, request, proxy, window, context))
        read = len(chunks)
        repairs = []
        for chunk, following in zip(chunks, chunks[1:]):
            if len(chunks) + len(repairs) >= provider.limits.max_chunks:
                break
            repair = tail_repair_window(chunk, following, provider.limits.overlap_us)
            if repair:
                repairs.append(self._chunk(source, sound, request, proxy, repair, context))
        # A failed optional observation supplies no coverage. Its raw body and
        # failure remain journaled, and the original chunk keeps its explicit gap.
        chunks.extend(c for c in repairs if c.outcome in {"speech", "no_speech"} or c.has_only_boundary_conflicts)
        chunks.sort(key=lambda c: c.source_interval.start_us)
        analysis_id = new_id()
        try:
            transcript, conflicts, warnings = merge_chunks(chunks, analysis_id=analysis_id, source_asset_id=source.id)
        except MediaError as error:
            # Every completed chunk is already durable even if merging fails.
            return self._failed(source, request, interval, input_hash, error, chunks=chunks)
        second, used = [], set()  # The parts that were read again as Hindi, and which of those readings the transcript needs.
        if may_be_hindi:
            transcript, second, used = self._read_as_hindi(source, sound, request, proxy, context, windows, chunks, transcript, analysis_id, hindi)
        transcript, conflicts, retried = self._recover(source, sound, request, proxy, context, interval, chunks, transcript,
                                                      conflicts, analysis_id, second, used)
        second = [reading for reading in second if reading.id in used]
        retried = [*retried, *second]
        named = False
        if hint:
            transcript, named = self._respell(source, sound, request, proxy, context, chunks, transcript, analysis_id, hint)
        if len(windows) == 1 and not retried and not named:
            return chunks[0]
        if len(windows) == 1 and not retried:
            transcript = transcript.model_copy(update={"raw_asr_asset_id": chunks[0].raw_response_asset_id})
            record = chunks[0].model_copy(update={"id": analysis_id, "input_hash": input_hash, "transcript": transcript,
                                                  "warnings": [*chunks[0].warnings, RESPELLED], "created_at": utc_now()})
            return self.repository.register_speech_analysis(record, [])
        chunks = sorted([*chunks, *retried], key=lambda c: (c.source_interval.start_us, c.source_interval.end_us, c.request != request))
        if second:
            warnings.append(HEARD_AS_HINDI)
        if len(retried) > len(second):
            warnings.append("Some speech missing from the first reading was recovered by transcribing those seconds again.")
        if named:
            warnings.append(RESPELLED)
        coverage = coverage_for(interval, chunks, conflicts)
        warnings = list(dict.fromkeys([w for c in chunks for w in c.warnings] + warnings))
        error = None
        if coverage.gaps:
            outcome = "partial" if coverage.covered_intervals or transcript else "failed"
            error = coverage_error(chunks, len(chunks) + len(windows) - read)
        else:
            outcome = "speech" if transcript else "no_speech"
        self.assets.resolve(source.id)
        if proxy:
            ProxyService(self.repository).resolve(proxy.id)
        record = SpeechAnalysis(id=analysis_id, source_asset_id=source.id, proxy_id=request.proxy_id,
            source_interval=interval, provider=provider.provider, model=provider.model,
            adapter_version=f"{provider.version}/{NORMALIZER_VERSION}/{MERGE_VERSION}", input_hash=input_hash,
            request=request, outcome=outcome, transcript=transcript, error=error, warnings=warnings, created_at=utc_now(),
            chunk_analysis_ids=[c.id for c in chunks], coverage=coverage)
        return self.repository.register_speech_analysis(record, [])

    def _read_as_hindi(self, source, sound, request, proxy, context, windows, chunks, transcript, analysis_id, hindi):
        """Read parts with uncertain passages once more as Hindi, and keep whichever reading of each passage is surer."""
        if (transcript is None or transcript.timing_granularity != "word" or any(c.outcome == "failed" for c in chunks)
                or not (hindi or speaks_hindi(c.transcript for c in chunks))):
            return transcript, [], set()
        provider = self.provider.for_mixed_speech() if hasattr(self.provider, "for_mixed_speech") else self.provider
        doubtful, middle = {}, lambda passage: (passage.interval.start_us + passage.interval.end_us) // 2
        for passage in weak_passages(transcript.words, said=bool(hindi)):
            window = next(w for w in windows if middle(passage) < w.end_us)
            doubtful.setdefault(window.start_us, (window, []))[1].append(passage)
        doubtful = [(window, passages) for window, passages in doubtful.values() if worth_a_second_reading(passages)]
        execution, spare = current_execution(), self.provider.limits.max_chunks - len(chunks)
        if execution:
            spare = min(spare, execution.service.remaining_provider_requests(execution.record.id) - MIN_REQUESTS_LEFT)
        doubtful = doubtful[:max(0, spare)]
        if not doubtful:
            return transcript, [], set()
        spoken = request.model_copy(update={"language": SECOND_LANGUAGE})
        context = {**context, "model": provider.model, "request": spoken.model_dump(mode="json")}
        readings = {reading.source_interval.start_us: reading for reading in self._first_readings(
            [window for window, _ in doubtful], lambda window: self._chunk(source, sound, spoken, proxy, window, context, provider), first=False)}
        usable, used = [], set()
        for window, passages in doubtful:
            reading = readings.get(window.start_us)  # Without one, for example at a used-up limit, the first reading stands.
            if reading is None or reading.outcome != "speech":
                continue
            usable.append(reading)
            transcript, replaced = keep_surer(transcript, passages, without_inventions(reading.transcript, transcript), analysis_id=analysis_id)
            if replaced:
                used.add(reading.id)
        return transcript, usable, used

    def _respell(self, source, sound, request, proxy, context, chunks, transcript, analysis_id, hint):
        """Read a few short stretches with a doubtful name once more, with the names given, and keep only their spelling."""
        if transcript is None or transcript.timing_granularity != "word":
            return transcript, False
        provider, execution = self.provider.with_hint(hint), current_execution()
        words, whole = list(transcript.words), Interval(start_us=0, end_us=sound.duration_us)
        plan = SpellingPlan(words, doubtful_names(words, hint), whole, min(SPELLING_WINDOW_US, provider.limits.max_duration_us))
        while window := plan.next():
            if execution and execution.service.remaining_provider_requests(execution.record.id) < MIN_REQUESTS_LEFT:
                break
            middle = (window.start_us + window.end_us) // 2
            # Parts of one video can be in different languages. Whisper is told this part's language, or it may guess another.
            heard_in = next((c.transcript.language for c in chunks if c.transcript
                             and c.source_interval.start_us <= middle < c.source_interval.end_us), transcript.language)
            if window_words := [in_hindi(word.text) for word in words if window.start_us <= word.source.start_us < window.end_us]:
                if 2 * sum(window_words) > len(window_words):
                    heard_in = SECOND_LANGUAGE
            spoken = request.model_copy(update={"language": request.language or (heard_in if heard_in not in {None, "mul"} else None)})
            reading = self._chunk(source, sound, spoken, proxy, window,
                                  {**context, "model": provider.model, "hint": hint, "request": spoken.model_dump(mode="json")}, provider)
            if reading.outcome == "failed":
                if reading.error.code not in OWN_REPLY_ERRORS:
                    break  # The provider is busy or refuses. The plain spelling stands.
                plan.heard([])
                continue
            heard, report = reading.transcript, []
            if heard is not None and heard.timing_granularity == "word" and heard.language == (spoken.language or heard.language):
                inside = [i for i, word in enumerate(words)
                          if window.start_us <= (word.source.start_us + word.source.end_us) // 2 < window.end_us]
                if inside:
                    _, report = respell(words[inside[0]:inside[-1] + 1], heard.words, hint)
            plan.heard(report)
        words, named = respell_same(words, plan.corrections)
        if not named:
            return transcript, False
        return Transcript(id=uuid5(UUID(analysis_id), "transcript").hex, asset_id=transcript.asset_id, language=transcript.language,
                          timing_granularity="word", text=" ".join(word.text for word in words), words=words), True

    def _recover(self, source, sound, request, proxy, context, interval, chunks, transcript, conflicts, analysis_id,
                 second=(), used=None):
        """Transcribe audible seconds without words once more. Never lose the first reading over it.

        Parts that were read again as Hindi are looked at first, and only what they leave open is asked for.
        """
        if transcript is None or transcript.timing_granularity != "word" or any(c.outcome == "failed" for c in chunks):
            return transcript, conflicts, []
        execution, limits = current_execution(), self.provider.limits
        if not limits.max_retries or execution and (
                execution.service.remaining_provider_requests(execution.record.id) < MIN_REQUESTS_LEFT + limits.max_retries):
            return transcript, conflicts, []
        edges = [interval.start_us, *(t for w in transcript.words for t in (w.source.start_us, w.source.end_us)), interval.end_us]
        energy = ()
        if any(b - a >= MIN_HOLE_US for a, b in zip(edges[::2], edges[1::2])):
            from audio_analyzer import measure_source_energy
            energy = (sound.energy() or measure_source_energy(sound.path, self.store)).windows
        retried, stretches = [], missing_stretches(transcript, conflicts, interval, energy)

        def settled(filled):
            return [c for c in conflicts if not any(s.disputed and s.interval.start_us <= c.start_us
                                                    and c.end_us <= s.interval.end_us for s in filled)]

        for reading in second:
            part = reading.source_interval
            inside = [replace(s, interval=Interval(start_us=max(part.start_us, s.interval.start_us), end_us=min(part.end_us, s.interval.end_us)))
                      for s in stretches if s.interval.start_us < part.end_us and part.start_us < s.interval.end_us]
            transcript, filled = fill_gaps(transcript, without_inventions(reading.transcript, transcript), inside, analysis_id=analysis_id)
            if filled:
                used.add(reading.id)
                conflicts = settled(filled)
                stretches = missing_stretches(transcript, conflicts, interval, energy)
        for window in plan_retries(stretches, interval, limits.max_retries):
            length = window.interval.end_us - window.interval.start_us
            if (len(chunks) + len(retried) >= limits.max_chunks or length > limits.max_duration_us
                    or any(c.source_interval == window.interval for c in chunks)):
                continue
            reading = self._chunk(source, sound, request, proxy, window.interval, context)
            if reading.outcome == "failed" and (automatic(reading.error) or reading.error.code == SPEECH_LIMIT):
                break  # The provider is busy. The first reading stands.
            transcript, filled = fill_stretches(transcript, reading.transcript, window.stretches, analysis_id=analysis_id)
            if filled:
                retried.append(reading)
                conflicts = settled(filled)
        return transcript, conflicts, retried

    def _failed(self, source, request, interval, input_hash, error, *, chunks=()):
        record = SpeechAnalysis(id=new_id(), source_asset_id=source.id, proxy_id=request.proxy_id,
            source_interval=interval, provider=self.provider.provider, model=self.provider.model,
            adapter_version=f"{self.provider.version}/{NORMALIZER_VERSION}", input_hash=input_hash, request=request,
            outcome="failed", error=error.public(), created_at=utc_now(), chunk_analysis_ids=[c.id for c in chunks],
            coverage=SpeechCoverage(gaps=[CoverageGap(interval=interval, reason="boundary_conflict" if chunks else "untranscribed")]))
        return self.repository.register_speech_analysis(record, [])

    def _replay_chunk(self, source, request, interval, context, analysis_id, provider):
        for version, input_hash, raw_id in self.repository.prior_speech_responses(
                source.id, interval, provider.provider, provider.model, f"{provider.version}/{NORMALIZER_VERSION}"):
            adapter, _, normalizer = version.rpartition("/")
            if adapter != provider.version:
                continue
            # Reuse bytes only for identical provider inputs. A previously partial
            # response can also be replayed under the same normalizer.
            prior_hash = digest({"context": {**context, "normalizer": normalizer},
                                 "window": interval.model_dump(), "chunker": CHUNK_VERSION})
            if input_hash != prior_hash:
                continue
            try:
                raw, path = self.assets.resolve(raw_id)
            except StoreError as error:
                if error.code in {"asset_missing", "asset_changed", "asset_expired"}:
                    continue
                raise
            if (raw.validator_version != RAW_SPEECH_VALIDATOR_VERSION or raw.provenance.parent_asset_ids != [source.id]
                    or raw.provenance.provider != provider.provider or raw.size_bytes > provider.limits.max_response_bytes):
                continue
            conflicts = []
            try:
                transcript, warnings = normalize_response(path.read_bytes(), analysis_id=analysis_id, source_asset_id=source.id,
                    raw_asset_id=raw.id, duration_us=interval.end_us - interval.start_us,
                    source_start_us=interval.start_us, requested_language=request.language, timing_conflicts=conflicts)
            except MediaError:
                continue  # A previously invalid response must not prevent a fresh request.
            return raw, transcript, warnings, conflicts
        return None

    @staticmethod
    def _ask(transcribe, provider, duration):
        if hasattr(provider, "check_configuration"):
            provider.check_configuration()
        def ask():
            with provider.turn() if hasattr(provider, "turn") else nullcontext():
                return request_with_retry(transcribe, provider.provider, provider.model, stage="transcription",
                                          requested_input_units=duration, input_unit="audio_us")
        try:
            return ask()
        except ProviderError as error:
            if error.code != "provider_rate_limited" or not 0 < (error.retry_after_us or 0) <= MAX_PAUSE_US:
                raise
            # Only this minute is full. Wait it out here: a second try costs less than a missing passage or a repeated step.
            due = time.monotonic() + error.retry_after_us / 1_000_000
        while (left := due - time.monotonic()) > 0:
            check_execution()
            check_cancelled()
            time.sleep(min(.5, left))
        return ask()

    @staticmethod
    def _readable(body, request, interval):
        try:
            normalize_response(body, analysis_id=new_id(), source_asset_id=new_id(), raw_asset_id=new_id(),
                duration_us=interval.end_us - interval.start_us, source_start_us=interval.start_us,
                requested_language=request.language, timing_conflicts=[])
        except MediaError:
            return False
        return True

    def _earlier_reply(self, keys, request, interval, provider):
        """What the provider answered to this sound before, if it can still be read."""
        for key in keys:
            body = self.replies.find(key, provider.limits.max_response_bytes)
            if body is not None and self._readable(body, request, interval):
                log_event("speech_reply_reused", stage="transcription", provider=provider.provider, model=provider.model, outcome="completed")
                return body
        return None

    @staticmethod
    def _reply_keys(audio_path, sound, interval, request, provider):
        with wave.open(str(audio_path), "rb") as part:
            samples = part.readframes(part.getnframes())
        keys = [reply_key(hashlib.sha256(samples).hexdigest(), provider, language=request.language)]
        if interval.end_us == sound.duration_us:
            keys += ending_keys(samples, provider, language=request.language)
        return keys

    def listen_ahead(self, path, request, stopped):
        """Transcribe the parts of a sound whose video is still on its way. Only the replies are kept.

        `create` finds them later by the sound itself. If the sound in the finished video differs, it asks again.
        Returns how many parts are ready.
        """
        provider, ready = self.provider, 0
        execution = current_execution()
        with self.store.attempt() as whole:
            # The stated length is not used: a sound in pieces often names a wrong one.
            sound = SourceSound(path, whole, duration_us=MAX_WHOLE_SOUND_US, limits=provider.limits)
            duration = sound.measure()
            for interval in plan_chunks(duration, provider.limits) if duration else ():
                if stopped.is_set() or execution and execution.service.remaining_provider_requests(execution.record.id) < MIN_REQUESTS_LEFT:
                    break
                with self.store.attempt() as attempt:
                    audio_path = sound.part(attempt, interval)
                    keys = self._reply_keys(audio_path, sound, interval, request, provider)
                    if self._earlier_reply(keys, request, interval, provider) is None:
                        if hasattr(provider, "pack"):
                            audio_path = provider.pack(audio_path)
                        length = interval.end_us - interval.start_us
                        body = self._ask(lambda receipt: self._transcribed(receipt, provider, audio_path, interval, request), provider, length).body
                        if not self._usable(body, provider) or not self._readable(body, request, interval):
                            continue  # The normal step asks again and reports it.
                        for key in keys:
                            self.replies.save(key, body)
                    ready += 1
        return ready

    @staticmethod
    def _usable(body, provider):
        return isinstance(body, bytes) and 0 < len(body) <= provider.limits.max_response_bytes

    @classmethod
    def _transcribed(cls, receipt, provider, audio_path, interval, request):
        response = provider.transcribe(AudioInput(audio_path, interval.end_us - interval.start_us,
                                                  source_start_us=interval.start_us, language=request.language))
        if cls._usable(response.body, provider):
            receipt.report_json(response.body)
        return response

    def _chunk(self, source, sound, request, proxy, interval, context, provider=None):
        provider = provider or self.provider
        duration = interval.end_us - interval.start_us
        input_hash = digest({"context": context, "window": interval.model_dump(), "chunker": CHUNK_VERSION})
        cached = self.repository.find_speech_analysis(input_hash)
        if cached:
            return self.resolve(cached.id)
        analysis_id, created = new_id(), utc_now()
        transcript, raw, error, artifacts, warnings, conflicts = None, None, None, [], [], []
        outcome = "no_audio"
        replay = self._replay_chunk(source, request, interval, context, analysis_id, provider) if source.metadata.has_audio else None
        if replay is not None:
            raw, transcript, warnings, conflicts = replay
            outcome = "speech" if transcript else "no_speech"
        elif source.metadata.has_audio:
            with self.store.attempt() as attempt:
                try:
                    audio_path = sound.part(attempt, interval)
                    keys = self._reply_keys(audio_path, sound, interval, request, provider)
                    body = self._earlier_reply(keys, request, interval, provider) if "again" not in context else None
                    if body is None and hasattr(provider, "pack"):
                        audio_path = provider.pack(audio_path)
                    response = ProviderResponse(body) if body else self._ask(
                        lambda receipt: self._transcribed(receipt, provider, audio_path, interval, request), provider, duration)
                    if not self._usable(response.body, provider):
                        raise MediaError("invalid_provider_response", "The provider response is empty or exceeds the local limit.", stage="transcription")
                    temporary = Path(attempt.path(".bin"))
                    temporary.write_bytes(response.body)
                    raw = self.assets._record(temporary, MediaMetadata(kind="data"), "application/octet-stream",
                        Provenance(origin="provider", provider=provider.provider, parent_asset_ids=[source.id]),
                        validator_version=RAW_SPEECH_VALIDATOR_VERSION)
                    destination = self.store.root / "uploads" / f"{raw.id}.bin"
                    def validate(candidate):
                        if sha256_file(candidate) != raw.sha256:
                            raise StoreError("asset_changed", "The raw response changed before publication.", 409)
                    self.store.publish(attempt, temporary, destination, validate=validate, inputs=(sound.path,))
                    artifacts.append((raw, destination))
                    transcript, warnings = normalize_response(response.body, analysis_id=analysis_id, source_asset_id=source.id,
                        raw_asset_id=raw.id, duration_us=duration, source_start_us=interval.start_us,
                        requested_language=request.language, timing_conflicts=conflicts)
                    outcome = "speech" if transcript else "no_speech"
                    if body is None:
                        for key in keys:
                            self.replies.save(key, response.body)
                except StoreError:
                    raise
                except MediaError as failure:
                    outcome, error = "failed", failure.public()
        # Recheck source/proxy bytes before committing the result; inputs remain immutable.
        self.assets.resolve(source.id)
        if proxy:
            ProxyService(self.repository).resolve(proxy.id)
        coverage = None
        if conflicts:
            outcome = "partial"
            error = MediaError("transcription_coverage_incomplete",
                "A passage has invalid segment timestamps. Its source interval is marked in coverage.", stage="transcription").public()
            coverage = SpeechCoverage(covered_intervals=complement(interval, conflicts),
                gaps=[CoverageGap(interval=part, reason="boundary_conflict") for part in conflicts])
        elif outcome == "failed":
            coverage = SpeechCoverage(gaps=[CoverageGap(interval=interval, reason="untranscribed")])
        elif outcome != "no_audio":
            coverage = SpeechCoverage(covered_intervals=[interval])
        record = SpeechAnalysis(id=analysis_id, source_asset_id=source.id, proxy_id=request.proxy_id,
            source_interval=interval, provider=provider.provider, model=provider.model,
            adapter_version=f"{provider.version}/{NORMALIZER_VERSION}", input_hash=input_hash, request=request,
            outcome=outcome, raw_response_asset_id=raw.id if raw else None, transcript=transcript, error=error,
            warnings=warnings, created_at=created, coverage=coverage)
        return self.repository.register_speech_analysis(record, artifacts)
