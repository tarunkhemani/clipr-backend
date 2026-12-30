"""Generated temporary paths, contained storage and validated atomic publication."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import threading
import time
import uuid

from app.core.settings import get_settings
from app.media.errors import MediaError

_publish_lock = threading.Lock()


def sha256_file(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_id(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", value) or value.upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(10)), *(f"LPT{i}" for i in range(10))}:
        raise MediaError("invalid_asset_id", "Invalid asset identifier.", stage="storage")
    return value


def assert_distinct(inputs, output):
    target = Path(output).resolve()
    for source in inputs:
        source = Path(source).resolve()
        if source == target or (source.exists() and target.exists() and os.path.samefile(source, target)):
            raise MediaError("input_output_alias", "Input and output must be different files.", stage="storage")


class AssetStore:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root if root is not None else get_settings().data_dir).absolute()
        self.check(self.root)

    def check(self, path: str | Path) -> Path:
        path = Path(path).absolute()
        if ".." in path.parts or not path.is_relative_to(self.root):
            raise MediaError("unsafe_storage_path", "The media path is outside application storage.", stage="storage")
        for attempt in range(5):
            # Refuse junctions/reparse points as well as symlinks, including ancestors.
            for part in (*reversed(path.parents), path):
                try:
                    info = part.lstat()
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                    raise MediaError("unsafe_storage_path", "Linked storage paths are not supported.", stage="storage")
            if path.resolve().is_relative_to(self.root.resolve()):
                return path
            # Windows briefly reports another location for a file that is being deleted. Do the whole check again.
            time.sleep(.01)
        raise MediaError("unsafe_storage_path", "The media path is outside application storage.", stage="storage")

    def output(self, path, *, inputs=()) -> Path:
        path = self.check(path)
        if path == self.root or path.relative_to(self.root).parts[0] not in {"tmp", "clips", "shorts", "downloads", "uploads"}:
            raise MediaError("unsafe_storage_path", "Unknown media storage location.", stage="storage")
        assert_distinct(inputs, path)
        if path.exists():
            raise MediaError("output_exists", "An output already exists at this location.", stage="storage")
        path.parent.mkdir(parents=True, exist_ok=True)
        from app.storage.resource_service import current_execution
        context = current_execution()
        if context is not None:
            context.track(path)
        return path

    @contextmanager
    def attempt(self):
        parent = self.check(self.root / "tmp")
        parent.mkdir(parents=True, exist_ok=True)
        directory = self.check(parent / uuid.uuid4().hex)
        directory.mkdir(exist_ok=False)
        attempt = Attempt(self, directory)
        from app.storage.resource_service import current_execution
        context = current_execution()
        try:
            if context is not None:
                context.track(directory, directory=True)
                context.check(force=True)
            yield attempt
        finally:
            # Only this generated attempt is deletable. Never clean an input path.
            if context is None:
                attempt.cleanup()
            else:
                # A Windows path-resolution check must not race removal of its
                # owned directory. This keeps the existing containment guards.
                with context.files_lock:
                    attempt.cleanup()

    def publish(self, attempt, source, destination, *, validate, inputs=(), cancel=None):
        from app.media.process import current_cancel
        from app.storage.resource_service import current_execution
        context = current_execution()
        cancel = cancel if cancel is not None else current_cancel()
        source = attempt.owned(source)
        destination = self.output(destination, inputs=(*inputs, source))
        if context is not None:
            context.check(force=True)
        validate(source)
        with _publish_lock:
            if cancel is not None and cancel.is_set():
                raise MediaError("process_cancelled", "Media processing was cancelled.")
            source = attempt.owned(source)
            destination = self.output(destination, inputs=(*inputs, source))
            if context is not None:
                context.check(force=True)
            os.replace(source, destination)  # Same data root/filesystem; no partial destination.
            if context is not None:
                try:
                    context.check(force=True)
                except BaseException:
                    # Return only this newly generated file to its private
                    # attempt; cleanup cannot touch a source or prior output.
                    os.replace(destination, source)
                    raise
        return str(destination)


class Attempt:
    def __init__(self, store: AssetStore, directory: Path):
        self.store, self.directory = store, directory

    def path(self, suffix: str) -> str:
        if not re.fullmatch(r"\.[a-z0-9]{1,10}", suffix):
            raise ValueError("Use a fixed media suffix")
        return str(self.owned(self.directory / f"{uuid.uuid4().hex}{suffix}"))

    def owned(self, path) -> Path:
        path = self.store.check(path)
        if path == self.directory or not path.is_relative_to(self.directory):
            raise MediaError("unowned_temporary_path", "This stage does not own that temporary file.", stage="storage")
        return path

    def cleanup(self):
        directory = self.store.check(self.directory)
        if directory.parent != self.store.root / "tmp" or not re.fullmatch(r"[0-9a-f]{32}", directory.name):
            raise MediaError("unowned_temporary_path", "Unsafe temporary directory cleanup refused.", stage="storage")
        if directory.exists():
            for parent, directories, files in os.walk(directory, followlinks=False):
                for name in directories + files:
                    self.owned(Path(parent) / name)
            shutil.rmtree(directory)


@contextmanager
def staged_output(output_path, *, inputs=(), required=("video",), image=False, cancel=None, validate=None,
                  validation_version=None):
    """`validate` gets the path, the metadata and the number of pictures, all from one decode of the file."""
    from app.media.probe import validate_media, validate_image
    store = AssetStore()
    destination = store.output(output_path, inputs=inputs)
    with store.attempt() as attempt:
        temporary = attempt.path(destination.suffix.lower())
        yield temporary
        checked = None

        def validator(path):
            nonlocal checked
            before = sha256_file(path) if validation_version else None
            pictures = [] if validate is not None and not image else None
            metadata = validate_image(path) if image else validate_media(
                path, required=required, **({} if pictures is None else {"pictures": pictures}))
            if validate is not None:
                validate(path, metadata, pictures[0] if pictures else None)
            if before is not None:
                from app.media.render_capture import RenderValidation
                checked = RenderValidation(validation_version, required, before, metadata)
                checked.verify(path)

        published = store.publish(attempt, temporary, destination, validate=validator, inputs=inputs, cancel=cancel)
        if checked is not None:
            from app.media.render_capture import record_validation
            record_validation(published, checked)
