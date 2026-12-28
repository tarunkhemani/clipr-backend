"""Immutable raw-response and normalized transcript publication; durable jobs follow in P05."""
from pathlib import Path
import time
from uuid import UUID, uuid5

from app.domain.base import new_id, utc_now
from app.domain.hashing import digest
from app.domain.records import MediaMetadata, Provenance
from app.domain.speech import CoverageGap, SpeechAnalysis, SpeechCoverage, TranscriptionRequest
from app.domain.timeline import Interval, Transcript
from app.media.errors import MediaError
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.media.speech_audio import AUDIO_VERSION, measured_audio_origin, prepare_audio
from app.media.speech_chunks import CHUNK_VERSION, MERGE_VERSION, complement, coverage_for, merge_chunks, plan_chunks, tail_repair_window
from app.media.name_spelling import SPELLING_VERSION, may_misspell, respell
from app.media.speech_retry import MIN_HOLE_US, MIN_REQUESTS_LEFT, RETRY_VERSION, fill_stretches, missing_stretches, plan_retries
from app.providers.groq_speech import GroqTranscriptionProvider
from app.providers.speech import AudioInput
from app.providers.usage import request_with_retry
from app.providers.retry import automatic, ProviderError
from app.providers.speech_normalization import NORMALIZER_VERSION, normalize_response
from app.storage.asset_service import AssetService, RAW_SPEECH_VALIDATOR_VERSION, sha256_file
from app.storage.proxy_service import ProxyService
from app.storage.repository import StoreError
from app.storage.resource_service import bounded_operation, capacity, check_execution, current_execution


def coverage_error(chunks):
    failures = [(index, chunk) for index, chunk in enumerate(chunks, 1) if chunk.outcome == "failed"]
    if not failures:
        return MediaError("transcription_coverage_incomplete",
            "The transcript contains passages with conflicting source timestamps.", stage="transcription").public()
    index, first = failures[0]
    minutes, seconds = divmod(first.source_interval.start_us // 1_000_000, 60)
    message = (f"Transcription failed for {len(failures)} of {len(chunks)} audio chunks. "
               f"Chunk {index} starts at {minutes}:{seconds:02d}. {first.error.message}")
    if all(automatic(chunk.error) for _, chunk in failures):
        return ProviderError(first.error.code, message, stage="transcription", retryable=True,
            retry_after_us=max(chunk.error.retry_after_us or 0 for _, chunk in failures)).public()
    return MediaError("transcription_coverage_incomplete", message, stage="transcription",
        retryable=any(chunk.error.retryable for _, chunk in failures)).public()


class SpeechService:
    def __init__(self, repository, provider=None):
        self.repository = repository
        self.assets = AssetService(repository)
        self.store = repository.store
        self.provider = provider or GroqTranscriptionProvider()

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
    def create(self, source_asset_id, request=None, *, hint=None):
        """`hint` names people and things in the recording. It only corrects how those names are spelled."""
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
        with capacity("cache", key=f"speech:{key}", busy_code="transcription_busy"):
            return self._create(source, path, request, proxy, hint if hasattr(self.provider, "with_hint") else None)

    def _create(self, source, path, request, proxy, hint=None):
        provider = self.provider
        duration = proxy.source_duration_us if proxy else source.metadata.duration_us
        interval = Interval(start_us=0, end_us=duration)
        # The binary build and all output-affecting adapter/preparation settings
        # participate in cache identity. I/O timeouts do not change audio content.
        context = {"source": source.id, "sha256": source.sha256, "proxy": proxy.input_hash if proxy else None,
                   "request": request.model_dump(mode="json"), "provider": provider.provider, "model": provider.model,
                   "adapter": provider.version, "normalizer": NORMALIZER_VERSION, "audio": AUDIO_VERSION}
        try:
            context["ffmpeg"] = run_process([binary("ffmpeg"), "-version"], timeout=10).stdout.splitlines()[0] if source.metadata.has_audio else None
            windows = plan_chunks(duration, provider.limits) if source.metadata.has_audio else [interval]
        except MediaError as error:
            return self._failed(source, request, interval, digest(context), error)
        if len(windows) == 1:
            only = self._chunk(source, path, request, proxy, windows[0], context)
            if only.outcome != "speech" or only.transcript.timing_granularity != "word":
                return only
        input_hash = digest({"context": context, "windows": [w.model_dump() for w in windows],
                             "chunker": CHUNK_VERSION, "merger": MERGE_VERSION, "retry": RETRY_VERSION,
                             "max_retries": provider.limits.max_retries,
                             "repair_overlap_us": provider.limits.overlap_us, "max_chunks": provider.limits.max_chunks,
                             **({"names": {"hint": hint, "version": SPELLING_VERSION}} if hint else {})})
        cached = self.repository.find_speech_analysis(input_hash)
        if cached:
            return self.resolve(cached.id)
        chunks = [self._chunk(source, path, request, proxy, window, context) for window in windows]
        repairs = []
        for chunk, following in zip(chunks, chunks[1:]):
            if len(chunks) + len(repairs) >= provider.limits.max_chunks:
                break
            repair = tail_repair_window(chunk, following, provider.limits.overlap_us)
            if repair:
                repairs.append(self._chunk(source, path, request, proxy, repair, context))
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
        transcript, conflicts, retried = self._recover(source, path, request, proxy, context, interval, chunks, transcript,
                                                      conflicts, analysis_id)
        named = False
        if hint:
            transcript, named = self._respell(source, path, request, proxy, context, windows, transcript, analysis_id, hint)
        if len(windows) == 1 and not retried and not named:
            return chunks[0]
        respelled = "Some names were respelled from the video's details and a second reading."
        if len(windows) == 1 and not retried:
            transcript = transcript.model_copy(update={"raw_asr_asset_id": chunks[0].raw_response_asset_id})
            record = chunks[0].model_copy(update={"id": analysis_id, "input_hash": input_hash, "transcript": transcript,
                                                  "warnings": [*chunks[0].warnings, respelled], "created_at": utc_now()})
            return self.repository.register_speech_analysis(record, [])
        chunks = sorted([*chunks, *retried], key=lambda c: (c.source_interval.start_us, c.source_interval.end_us))
        if retried:
            warnings.append("Some speech missing from the first reading was recovered by transcribing those seconds again.")
        if named:
            warnings.append(respelled)
        coverage = coverage_for(interval, chunks, conflicts)
        warnings = list(dict.fromkeys([w for c in chunks for w in c.warnings] + warnings))
        error = None
        if coverage.gaps:
            outcome = "partial" if coverage.covered_intervals or transcript else "failed"
            error = coverage_error(chunks)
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

    def _respell(self, source, path, request, proxy, context, windows, transcript, analysis_id, hint):
        """Read the parts with a doubtful name once more, with the names given, and keep only their spelling."""
        if transcript is None or transcript.timing_granularity != "word":
            return transcript, False
        provider, execution = self.provider.with_hint(hint), current_execution()
        context = {**context, "model": provider.model, "hint": hint}
        words, named, resume = list(transcript.words), False, 0
        for window in windows:
            inside = [i for i, word in enumerate(words)
                      if window.start_us <= (word.source.start_us + word.source.end_us) // 2 < window.end_us]
            if not inside or not may_misspell(words[inside[0]:inside[-1] + 1], hint):
                continue
            if execution and execution.service.remaining_provider_requests(execution.record.id) < MIN_REQUESTS_LEFT:
                break
            while (left := resume - time.monotonic()) > 0:
                check_execution()
                time.sleep(min(.5, left))
            resume = time.monotonic() + provider.limits.retry_pause_seconds
            reading = self._chunk(source, path, request, proxy, window, context, provider)
            if reading.outcome == "failed":
                break  # The plain spelling stands.
            heard = reading.transcript
            if heard is None or heard.timing_granularity != "word" or heard.language != transcript.language:
                continue
            changed, report = respell(words[inside[0]:inside[-1] + 1], heard.words, hint)
            if report:
                words[inside[0]:inside[-1] + 1] = changed
                named = True
        if not named:
            return transcript, False
        return Transcript(id=uuid5(UUID(analysis_id), "transcript").hex, asset_id=transcript.asset_id, language=transcript.language,
                          timing_granularity="word", text=" ".join(word.text for word in words), words=words), True

    def _recover(self, source, path, request, proxy, context, interval, chunks, transcript, conflicts, analysis_id):
        """Transcribe audible seconds without words once more. Never lose the first reading over it."""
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
            energy = measure_source_energy(path, self.store).windows
        retried = []
        for window in plan_retries(missing_stretches(transcript, conflicts, interval, energy), interval, limits.max_retries):
            length = window.interval.end_us - window.interval.start_us
            if (len(chunks) + len(retried) >= limits.max_chunks or length > limits.max_duration_us
                    or any(c.source_interval == window.interval for c in chunks)):
                continue
            resume = time.monotonic() + limits.retry_pause_seconds
            while (left := resume - time.monotonic()) > 0:
                check_execution()
                time.sleep(min(.5, left))
            reading = self._chunk(source, path, request, proxy, window.interval, context)
            if reading.outcome == "failed" and automatic(reading.error):
                break  # The provider is busy. The first reading stands.
            transcript, filled = fill_stretches(transcript, reading.transcript, window.stretches, analysis_id=analysis_id)
            if filled:
                retried.append(reading)
                conflicts = [c for c in conflicts if not any(s.disputed and s.interval.start_us <= c.start_us
                                                             and c.end_us <= s.interval.end_us for s in filled)]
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

    def _chunk(self, source, path, request, proxy, interval, context, provider=None):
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
                    measured = probe_media(path, required=("audio",))
                    if not proxy and measured.duration_us != source.metadata.duration_us:
                        raise MediaError("source_timing_changed", "Source timing metadata has changed. Reimport this source before transcribing.", stage="transcription")
                    origin = 0 if proxy else measured_audio_origin(path, measured)
                    audio_path = prepare_audio(path, attempt, duration_us=duration, origin_us=origin, limits=provider.limits,
                                               source_start_us=interval.start_us)
                    if hasattr(provider, "check_configuration"):
                        provider.check_configuration()
                    def transcribe(receipt):
                        response = provider.transcribe(AudioInput(audio_path, duration, source_start_us=interval.start_us, language=request.language))
                        if isinstance(response.body, bytes) and 0 < len(response.body) <= provider.limits.max_response_bytes:
                            receipt.report_json(response.body)
                        return response
                    response = request_with_retry(transcribe, provider.provider, provider.model, stage="transcription",
                        requested_input_units=duration, input_unit="audio_us")
                    if not isinstance(response.body, bytes) or not response.body or len(response.body) > provider.limits.max_response_bytes:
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
                    self.store.publish(attempt, temporary, destination, validate=validate, inputs=(path,))
                    artifacts.append((raw, destination))
                    transcript, warnings = normalize_response(response.body, analysis_id=analysis_id, source_asset_id=source.id,
                        raw_asset_id=raw.id, duration_us=duration, source_start_us=interval.start_us,
                        requested_language=request.language, timing_conflicts=conflicts)
                    outcome = "speech" if transcript else "no_speech"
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
