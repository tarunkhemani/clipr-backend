"""Shared limits for incoming bytes and downloaded source media."""
from dataclasses import dataclass
import shutil
import time

from app.core.settings import get_settings
from app.storage.repository import StoreError


@dataclass(frozen=True)
class ImportLimits:
    max_bytes: int = 512 * 1024 * 1024
    max_duration_seconds: int = 7200
    timeout_seconds: int = 600
    disk_reserve_bytes: int = 256 * 1024 * 1024

    @classmethod
    def configured(cls, *, youtube=False):
        settings = get_settings()
        return cls(settings.youtube_max_bytes if youtube else settings.import_max_bytes, settings.import_max_duration_seconds,
                   settings.youtube_download_timeout_seconds if youtube else settings.import_timeout_seconds,
                   settings.import_disk_reserve_bytes)

    def check_bytes(self, count):
        if count > self.max_bytes:
            raise StoreError("import_too_large", f"Import exceeds the {self.max_bytes}-byte limit.", 413)

    def check_duration(self, duration_us):
        if duration_us > self.max_duration_seconds * 1_000_000:
            raise StoreError("import_too_long", f"Import exceeds the {self.max_duration_seconds}-second duration limit.", 413)

    def check_disk(self, directory, incoming=0):
        if shutil.disk_usage(directory).free < self.disk_reserve_bytes + incoming:
            raise StoreError("import_disk_full", "Insufficient free space for this import. Free local disk space and retry.", 507)
        from app.storage.resource_service import current_execution
        context = current_execution()
        if context is not None:
            context.check(additional_bytes=incoming, force=True)

    def remaining(self, started):
        remaining = self.timeout_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise StoreError("import_timeout", "Import exceeded its time limit. Retry with a smaller source.", 408)
        from app.storage.resource_service import execution_timeout
        return execution_timeout(remaining)
