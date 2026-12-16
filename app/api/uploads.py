"""Bounded request streaming, with parsing and disk writes outside the event loop.

No UploadFile/Form dependency is used: it would consume the entire multipart
body before our admission checks. An absent filename remains a valid file part.
"""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
import time

from python_multipart import MultipartParser
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header
from starlette.requests import ClientDisconnect

from app.core.settings import get_settings
from app.media.import_limits import ImportLimits
from app.storage.repository import StoreError
from app.storage.resource_service import ExecutionContext, ResourceService, current_execution, install_execution, check_execution

CHUNK_BYTES = 64 * 1024
FORM_BYTES = 64 * 1024


async def offload(function, *args, **kwargs):
    # A disconnected/cancelled request must not delete a file while its worker
    # is writing or validating it. Join the bounded operation before cleanup.
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        try:
            await task
        finally:
            raise


@asynccontextmanager
async def import_slot(application, *, operation="import"):
    state = application.state
    repo = getattr(state, "repository", None)
    if repo is None:
        raise StoreError("storage_unavailable", "Project storage is unavailable.", 503)
    previous = current_execution()
    context = previous or ExecutionContext(ResourceService(repo), operation)
    if previous is None:
        await offload(context.open)
    lease_id, failed = None, True
    try:
        with install_execution(context):
            await offload(context.check, force=True)
            lease_id = await offload(context.service.acquire, context, "import", "")
            if lease_id is None:
                raise StoreError("imports_busy", "Waiting for import capacity. Retry after an active import finishes.", 429, retryable=True)
            context.async_import_lease = True
            state.active_imports = getattr(state, "active_imports", 0) + 1
            try:
                yield
                await offload(context.check, force=True)
                failed = False
            finally:
                state.active_imports -= 1
    finally:
        if lease_id is not None:
            await offload(context.service.release, context, lease_id)
        context.async_import_lease = False
        if previous is None:
            await offload(context.close, failed)


@dataclass
class IncomingUpload:
    attempt: object
    path: Path
    filename: str | None
    fields: dict[str, str]
    limits: ImportLimits
    started: float


class MultipartSink:
    def __init__(self, stream, file_field, fields, limits, directory):
        self.stream, self.file_field, self.allowed_fields = stream, file_field, set(fields)
        self.limits, self.directory = limits, directory
        self.filename, self.fields = None, {}
        self.seen_file = self.complete = False
        self.size = self.header_size = self.field_size = self.parts = 0
        self.name = None
        self.headers, self.header_name, self.header_value, self.data = {}, bytearray(), bytearray(), bytearray()

    def on_part_begin(self):
        self.parts += 1
        if self.parts > len(self.allowed_fields) + 1:
            raise StoreError("invalid_upload", "Too many multipart fields.")
        self.headers, self.header_name, self.header_value, self.data = {}, bytearray(), bytearray(), bytearray()
        self.name = None

    def header(self, target, data, start, end):
        self.header_size += end - start
        if self.header_size > FORM_BYTES:
            raise StoreError("invalid_upload", "Upload headers are too large.", 413)
        target.extend(data[start:end])

    def on_header_field(self, data, start, end):
        self.header(self.header_name, data, start, end)

    def on_header_value(self, data, start, end):
        self.header(self.header_value, data, start, end)

    def on_header_end(self):
        key = bytes(self.header_name).lower()
        if key in self.headers:
            raise StoreError("invalid_upload", "Duplicate upload header.")
        self.headers[key] = bytes(self.header_value)
        self.header_name, self.header_value = bytearray(), bytearray()

    def on_headers_finished(self):
        disposition, options = parse_options_header(self.headers.get(b"content-disposition", b""))
        self.name = options.get(b"name", b"").decode("utf-8", errors="replace")
        if disposition != b"form-data":
            raise StoreError("invalid_upload", "Expected multipart form data.")
        if self.name == self.file_field:
            if self.seen_file:
                raise StoreError("invalid_upload", "Upload exactly one media file.")
            self.seen_file = True
            self.filename = options.get(b"filename", b"").decode("utf-8", errors="replace") or None
        elif self.name not in self.allowed_fields or self.name in self.fields or b"filename" in options:
            raise StoreError("invalid_upload", "Unexpected or duplicate upload field.")

    def on_part_data(self, data, start, end):
        if self.name == self.file_field:
            self.size += end - start
            self.limits.check_bytes(self.size)
            self.limits.check_disk(self.directory, end - start)
            self.stream.write(data[start:end])
        else:
            self.field_size += end - start
            if self.field_size > FORM_BYTES:
                raise StoreError("invalid_upload", "Upload form fields are too large.", 413)
            self.data.extend(data[start:end])

    def on_part_end(self):
        if self.name != self.file_field:
            try:
                self.fields[self.name] = self.data.decode("utf-8")
            except UnicodeDecodeError as error:
                raise StoreError("invalid_upload", "Form fields must contain UTF-8 text.") from error

    def on_end(self):
        self.complete = True


def upload_body(file_field="file", fields=()):
    return {"requestBody": {"required": True, "content": {
        "multipart/form-data": {"schema": {"type": "object", "required": [file_field], "properties": {
            file_field: {"type": "string", "format": "binary"}, **{name: {"type": "string"} for name in fields}}}},
        **({"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}} if file_field == "file" else {}),
    }}}


@asynccontextmanager
async def receive_upload(request, store, *, file_field="file", fields=(), limits=None):
    limits, started = limits or ImportLimits.configured(), time.monotonic()
    content_type, options = parse_options_header(request.headers.get("content-type", ""))
    raw = content_type == b"application/octet-stream" and file_field == "file"
    boundary = options.get(b"boundary")
    if not raw and (content_type != b"multipart/form-data" or not boundary or len(boundary) > 200):
        raise StoreError("invalid_upload", "Use multipart form data or an application/octet-stream upload.", 415)
    maximum = limits.max_bytes + (0 if raw else FORM_BYTES) if limits.max_bytes else None
    length = request.headers.get("content-length")
    if length is not None:
        try:
            if int(length) < 0:
                raise ValueError()
            if maximum is not None and int(length) > maximum:
                raise StoreError("import_too_large", "Upload exceeds the configured byte limit.", 413)
        except ValueError as error:
            raise StoreError("invalid_upload", "Invalid upload content length.") from error
    with store.attempt() as attempt:
        path = Path(attempt.path(".bin"))
        limits.check_disk(attempt.directory)
        stream = await offload(open, path, "xb")
        sink = MultipartSink(stream, file_field, fields, limits, attempt.directory)
        parser = None if raw else MultipartParser(boundary, {name: getattr(sink, name) for name in (
            "on_part_begin", "on_header_field", "on_header_value", "on_header_end", "on_headers_finished", "on_part_data", "on_part_end", "on_end")})
        total = 0
        try:
            iterator = request.stream().__aiter__()
            while True:
                try:
                    chunk = await asyncio.wait_for(anext(iterator), timeout=min(30, limits.remaining(started)))
                except StopAsyncIteration:
                    break
                total += len(chunk)
                if maximum is not None and total > maximum:
                    raise StoreError("import_too_large", "Upload exceeds the configured byte limit.", 413)
                for offset in range(0, len(chunk), CHUNK_BYTES):
                    piece = chunk[offset:offset + CHUNK_BYTES]
                    limits.remaining(started)
                    if raw:
                        sink.name = file_field
                        await offload(sink.on_part_data, piece, 0, len(piece))
                    else:
                        await offload(parser.write, piece)
            if not raw:
                await offload(parser.finalize)
                if not sink.complete or not sink.seen_file:
                    raise StoreError("invalid_upload", "Upload is incomplete or its media part is missing.")
            if not sink.size:
                raise StoreError("empty_upload", "The uploaded file is empty.")
        except (TimeoutError, ClientDisconnect) as error:
            check_execution()
            code = "import_timeout" if isinstance(error, TimeoutError) else "import_disconnected"
            raise StoreError(code, "Upload was interrupted. Retry the import.", 408) from error
        except MultipartParseError as error:
            raise StoreError("invalid_upload", "The multipart upload is malformed.") from error
        finally:
            await offload(stream.close)
        yield IncomingUpload(attempt, path, sink.filename, sink.fields, limits, started)
