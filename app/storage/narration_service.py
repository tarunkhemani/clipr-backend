"""Persist approved text, validated audio and separate raw/aligned provider timing."""
from pathlib import Path

from app.domain.base import new_id, utc_now
from app.domain.hashing import digest
from app.domain.narration import Narration, NarrationRequest, VOICES
from app.domain.records import MediaMetadata, Provenance
from app.media.errors import MediaError
from app.providers.edge_narration import EdgeNarrationProvider
from app.providers.usage import request_with_retry
from app.providers.narration_alignment import ALIGNMENT_VERSION, align_boundaries
from app.storage.asset_service import AssetService, RAW_SPEECH_VALIDATOR_VERSION, inspect_asset, sha256_file
from app.storage.repository import StoreError
from app.storage.resource_service import bounded_operation, capacity
from app.storage.cache_service import CacheService
from app.storage import tables as t
import sqlalchemy as sa


class NarrationService:
    def __init__(self, repository, provider=None):
        self.repository, self.store = repository, repository.store
        self.assets = AssetService(repository)
        self.provider = provider or EdgeNarrationProvider()

    def resolve(self, narration_id):
        record = self.repository.get_narration(narration_id)
        for asset_id in (record.audio_asset_id, record.raw_timing_asset_id):
            if asset_id:
                self.assets.resolve(asset_id)
        return record

    @bounded_operation("narration")
    def create(self, request):
        request = NarrationRequest.model_validate(request.model_dump(mode="json"))
        input_hash = digest({"request": request.model_dump(mode="json"), "provider": self.provider.provider,
                             "adapter": self.provider.version, "alignment": ALIGNMENT_VERSION,
                             **({"model": self.provider.model} if hasattr(self.provider, "model") else {})})
        synthesis_hash = digest({"text": request.text, "voice": request.voice, "rate_percent": request.rate_percent,
            "provider": self.provider.provider, "adapter": self.provider.version,
            "model": getattr(self.provider, "model", VOICES[request.voice][0])})
        cached = self.repository.find_narration(input_hash)
        if cached:
            CacheService(self.repository).register("narration_audio", synthesis_hash, cached)
            return self.resolve(cached.id)
        # Audio identity omits canonical occurrence IDs and alignment versions.
        # Separate projects/realignment still share one synthesis boundary.
        with capacity("cache", key=f"narration:{synthesis_hash}", busy_code="narration_busy"):
            cached = self.repository.find_narration(input_hash)
            if cached:
                return self.resolve(cached.id)
            audio = CacheService(self.repository).find("narration_audio", synthesis_hash)
            if audio is None:
                audio = self._legacy_audio(request, synthesis_hash)
            if audio is not None:
                return self._realign(request, input_hash, synthesis_hash, audio)
            return self._create(request, input_hash, synthesis_hash)

    def _legacy_audio(self, request, synthesis_hash):
        # Pre-P05.6 Edge requests encode the concrete voice in the request. A
        # provider with a newly explicit model must establish its new identity.
        if hasattr(self.provider, "model"):
            return None
        with self.repository.engine.connect() as connection:
            values = connection.execute(sa.select(t.narrations.c.record).where(
                t.narrations.c.record["provider"].as_string() == self.provider.provider,
                t.narrations.c.record["request"]["text"].as_string() == request.text,
                t.narrations.c.record["request"]["voice"].as_string() == request.voice,
                t.narrations.c.record["request"]["rate_percent"].as_integer() == request.rate_percent)
                .order_by(t.narrations.c.record["created_at"].as_string().desc())).scalars().all()
        for value in values:
            record = Narration.model_validate(value)
            if record.synthesis_hash is not None or not record.adapter_version.startswith(self.provider.version + "/"):
                continue
            try:
                if CacheService(self.repository).register("narration_audio", synthesis_hash, record) is not None:
                    return record
            except StoreError as error:
                if error.code not in {"asset_missing", "asset_changed"}:
                    raise
        return None

    def _realign(self, request, input_hash, synthesis_hash, previous):
        audio, _ = self.assets.resolve(previous.audio_asset_id)
        raw, path = self.assets.resolve(previous.raw_timing_asset_id)
        if raw.size_bytes > self.provider.max_timing_bytes:
            raise StoreError("invalid_narration_timing", "Retained narration timing exceeds the local limit.")
        alignment, error, warnings = None, None, []
        try:
            alignment = align_boundaries(path.read_bytes(), request.script, audio.metadata.duration_us)
            if alignment.timing_granularity == "segment":
                warnings.append("Only phrase timing could be established; word highlighting is unavailable. Approved text is unchanged.")
        except StoreError:
            raise
        except MediaError as failure:
            error = failure.public()
        record = Narration(id=new_id(), request=request, provider=self.provider.provider,
            adapter_version=f"{self.provider.version}/{ALIGNMENT_VERSION}", input_hash=input_hash, synthesis_hash=synthesis_hash,
            outcome="failed" if error else "aligned" if alignment.timing_granularity == "word" else "coarse",
            audio_asset_id=audio.id, raw_timing_asset_id=raw.id, duration_us=audio.metadata.duration_us,
            alignment=alignment, error=error, warnings=warnings, created_at=utc_now())
        return self.repository.register_narration(record, [])

    def _create(self, request, input_hash, synthesis_hash):
        provider = self.provider
        audio = raw = alignment = error = None
        artifacts, warnings = [], []
        with self.store.attempt() as attempt:
            try:
                # Streaming may have left partial bytes. Each request gets a
                # fresh owned path; failed bytes are never appended or published.
                def synthesize(receipt):
                    path = Path(attempt.path(".mp3"))
                    return provider.synthesize(request, path), path
                body, path = request_with_retry(synthesize, provider.provider, getattr(provider, "model", VOICES[request.voice][0]),
                    stage="narration", requested_input_units=len(request.text), input_unit="characters")
                if not isinstance(body, bytes) or not body or len(body) > provider.max_timing_bytes:
                    raise MediaError("invalid_narration_timing", "Narration timing is empty or exceeds the local limit.", stage="alignment")
                if path.stat().st_size > provider.max_audio_bytes:
                    raise MediaError("narration_audio_limit", "Narration audio exceeds the local limit.", stage="narration")
                metadata, media_type = inspect_asset(path)
                if metadata.kind != "audio" or not metadata.has_audio:
                    raise MediaError("invalid_narration_audio", "Narration must contain validated audio.", stage="narration")
                audio = self.assets._record(path, metadata, media_type, Provenance(origin="provider", provider=provider.provider))
                raw_path = Path(attempt.path(".bin"))
                raw_path.write_bytes(body)
                raw = self.assets._record(raw_path, MediaMetadata(kind="data"), "application/octet-stream",
                    Provenance(origin="provider", provider=provider.provider, parent_asset_ids=[audio.id]),
                    validator_version=RAW_SPEECH_VALIDATOR_VERSION)
                for asset, temporary, suffix in ((audio, path, ".mp3"), (raw, raw_path, ".bin")):
                    destination = self.store.root / "uploads" / f"{asset.id}{suffix}"
                    def validate(candidate, expected=asset.sha256):
                        if sha256_file(candidate) != expected:
                            raise StoreError("asset_changed", "Narration artifact changed before publication.", 409)
                    self.store.publish(attempt, temporary, destination, validate=validate)
                    artifacts.append((asset, destination))
                alignment = align_boundaries(body, request.script, audio.metadata.duration_us)
                if alignment.timing_granularity == "segment":
                    warnings.append("Only phrase timing could be established; word highlighting is unavailable. Approved text is unchanged.")
            except StoreError:
                raise
            except MediaError as failure:
                error = failure.public()
        record = Narration(id=new_id(), request=request, provider=provider.provider,
            adapter_version=f"{provider.version}/{ALIGNMENT_VERSION}", input_hash=input_hash, synthesis_hash=synthesis_hash,
            outcome="failed" if error else "aligned" if alignment.timing_granularity == "word" else "coarse",
            audio_asset_id=audio.id if audio else None, raw_timing_asset_id=raw.id if raw else None,
            duration_us=audio.metadata.duration_us if audio else None, alignment=alignment, error=error,
            warnings=warnings, created_at=utc_now())
        return self.repository.register_narration(record, artifacts)
