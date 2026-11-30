"""Seed pre-worker migration fixtures using their original storage contract.

Production services require startup migration through the execution tables.
These helpers create historical inputs before that migration is applied.
"""
import shutil
from unittest.mock import patch

from app.domain.records import Provenance
from app.storage.asset_service import AssetService, inspect_asset
from app.storage.speech_service import SpeechService
from app.storage.cache_service import CacheService


def seed_asset(repository, path):
    service = AssetService(repository)
    metadata, media_type = inspect_asset(path)
    asset = service._record(path, metadata, media_type, Provenance(origin="upload", original_name=path.name))
    destination = repository.store.output(repository.store.root / "uploads" / f"{asset.id}{path.suffix.lower()}")
    shutil.copyfile(path, destination)
    return repository.register_asset(asset, destination)


def seed_speech(repository, provider, source_id):
    # The original synchronous service contract predated execution decorators.
    # Its validated raw/normalized records remain the migration input here.
    # Neither cache evidence nor execution tables existed in this schema. Keep
    # the actual validated speech/raw artifact path while omitting those later
    # bookkeeping layers from this deliberately historical fixture.
    with patch.object(repository, "find_speech_analysis", return_value=None), patch.object(CacheService, "register", return_value=None):
        return SpeechService.create.__wrapped__(SpeechService(repository, provider), source_id)
