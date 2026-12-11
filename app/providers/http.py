"""Bound response bytes and elapsed streaming time before accepting provider media."""
import json
import time

from app.media.errors import MediaError
from app.storage.resource_service import before_write, check_execution
from app.providers.retry import check_retry_deadline, retry_timeout


def transport_timeout(seconds):
    remaining = retry_timeout(seconds)
    return min(10, remaining), min(5, remaining)


def _chunks(response, maximum, started, seconds):
    length = response.headers.get("Content-Length")
    if length is not None:
        try:
            length = int(length)
        except ValueError as error:
            raise MediaError("invalid_provider_response", "The provider returned an invalid content length.", stage="provider") from error
        if length < 0 or length > maximum:
            raise MediaError("provider_response_too_large", "The provider response exceeds the configured byte limit.", stage="provider")
    size = 0
    for chunk in response.iter_content(chunk_size=64 * 1024):
        check_execution()
        check_retry_deadline()
        if time.monotonic() - started >= seconds:
            raise MediaError("provider_timeout", "The provider response exceeded its elapsed time limit.", stage="provider", retryable=True)
        size += len(chunk)
        if size > maximum:
            raise MediaError("provider_response_too_large", "The provider response exceeds the configured byte limit.", stage="provider")
        if chunk:
            yield chunk
    check_execution()
    check_retry_deadline()
    if time.monotonic() - started >= seconds:
        raise MediaError("provider_timeout", "The provider response exceeded its elapsed time limit.", stage="provider", retryable=True)


def response_json(response, *, started, seconds=10, maximum=2 * 1024 * 1024):
    return json.loads(b"".join(_chunks(response, maximum, started, seconds)))


def response_file(response, path, *, maximum, started, seconds, on_chunk=None):
    with open(path, "xb") as output:
        for chunk in _chunks(response, maximum, started, seconds):
            before_write(path, len(chunk))
            output.write(chunk)
            if on_chunk is not None:
                on_chunk(chunk)
        output.flush()
    check_execution()
