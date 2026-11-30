"""One status-based transport policy, with bounded, interruptible synchronous waits."""
from datetime import datetime, timezone
from contextvars import ContextVar
from email.utils import parsedate_to_datetime
from http import HTTPStatus
import math
import random
import threading
import time

from app.core.settings import get_settings
from app.domain.retry import RetryPolicy
from app.media.errors import MediaError
from app.storage.resource_service import check_execution, current_execution, execution_timeout

TRANSIENT_CODES = frozenset({"provider_timeout", "provider_connection", "provider_rate_limited", "provider_unavailable"})
TRANSIENT_STATUS = frozenset({408, 429, 500, 502, 503, 504})
MAX_GUIDANCE_US = 7 * 24 * 60 * 60 * 1_000_000
_retry_deadline = ContextVar("clipr_retry_deadline", default=None)


class ProviderError(MediaError):
    def __init__(self, code, message, *, stage="provider", status=None, retryable=False, retry_after_us=None):
        super().__init__(code, message, stage=stage, retryable=retryable)
        self.status_code, self.retry_after_us = status, retry_after_us

    def public(self):
        result = super().public()
        if self.retry_after_us is not None:
            result["retry_after_us"] = self.retry_after_us
        return result

    @classmethod
    def from_detail(cls, detail):
        error = cls(detail.code, detail.message, stage=detail.stage, retryable=detail.retryable,
            retry_after_us=detail.retry_after_us)
        error.trace_id = detail.trace_id
        return error


def error_chain(error):
    seen, pending = set(), [error]
    while pending:
        error = pending.pop()
        if not isinstance(error, BaseException) or id(error) in seen:
            continue
        seen.add(id(error))
        yield error
        pending.extend((error.__context__, getattr(error, "cause", None), error.__cause__))
        info = getattr(error, "exc_info", None)
        if isinstance(info, tuple) and len(info) > 1:
            pending.append(info[1])


def http_status(error):
    for item in error_chain(error):
        for candidate in (getattr(item, "status_code", None), getattr(item, "status", None) if not isinstance(item, MediaError) else None,
                getattr(item, "code", None), getattr(getattr(item, "response", None), "status_code", None)):
            if type(candidate) is int and 100 <= candidate <= 599:
                return candidate
    return None


def _headers(error):
    for item in error_chain(error):
        for source in (item, getattr(item, "response", None)):
            values = getattr(source, "headers", None)
            if values is not None and hasattr(values, "items"):
                return {str(key).lower(): str(value) for key, value in values.items()}
    return {}


def retry_guidance(error, *, now=None):
    """Return a minimum delay. Excessive guidance blocks retries rather than shortening it."""
    values, delays = _headers(error), []
    now = now or datetime.now(timezone.utc)
    for key, multiplier in (("retry-after-ms", 1000), ("retry-after", 1_000_000)):
        value = values.get(key)
        if value is None:
            continue
        try:
            seconds = float(value)
            if not math.isfinite(seconds) or seconds < 0:
                continue
            delay = MAX_GUIDANCE_US + 1 if seconds > MAX_GUIDANCE_US / multiplier else math.ceil(seconds * multiplier)
        except (ValueError, OverflowError):
            if key != "retry-after":
                continue
            try:
                stamp = parsedate_to_datetime(value)
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=timezone.utc)
                delay = max(0, math.ceil((stamp - now).total_seconds() * 1_000_000))
            except (TypeError, ValueError, OverflowError):
                continue
        delays.append(min(delay, MAX_GUIDANCE_US + 1))
    # Google's documented RetryInfo has a protobuf-duration retryDelay.
    for item in error_chain(error):
        body = getattr(item, "details", None) or getattr(item, "response_json", None)
        if isinstance(body, dict):
            body = body.get("error", body)
            body = body.get("details", []) if isinstance(body, dict) else []
        if not isinstance(body, list):
            continue
        for entry in body[:32]:
            if not isinstance(entry, dict) or not str(entry.get("@type", "")).endswith("google.rpc.RetryInfo"):
                continue
            duration = entry.get("retryDelay")
            if not isinstance(duration, str) or not duration.endswith("s"):
                continue
            try:
                seconds = float(duration[:-1])
                if math.isfinite(seconds) and seconds >= 0:
                    delays.append(MAX_GUIDANCE_US + 1 if seconds > MAX_GUIDANCE_US / 1_000_000 else math.ceil(seconds * 1_000_000))
            except (ValueError, OverflowError):
                pass
    return max(delays) if delays else None


def provider_error(error, *, stage="provider", now=None):
    if isinstance(error, ProviderError):
        return error
    # Local limits, cancellation, validation and arbitrary programming failures
    # never become transient just because an inner exception mentions HTTP.
    if isinstance(error, MediaError):
        return error
    status = http_status(error)
    if status is not None:
        retryable = status in TRANSIENT_STATUS and _headers(error).get("x-should-retry", "").lower() != "false"
        if status in {401, 403}:
            code, message = "provider_authentication", "The provider rejected authentication or access. Check its credentials and permissions."
        elif status == 404:
            code, message = "provider_model_unavailable", "The configured provider model or endpoint is unavailable. Check the model and configuration."
        elif status in {400, 405, 409, 413, 415, 422}:
            code, message = "provider_invalid_request", "The provider rejected this request. Check the input and supported provider options."
        elif status == 429:
            code, message = "provider_rate_limited", "The provider is rate limited. Processing can retry after its waiting period."
        elif status == 408:
            code, message = "provider_timeout", "The provider request timed out. Its remote outcome may be unknown."
        elif status in TRANSIENT_STATUS:
            code, message = "provider_unavailable", f"The provider returned HTTP {status} ({HTTPStatus(status).phrase})."
        else:
            code, message = "provider_request_failed", "The provider could not complete this request. Check its configuration."
        return ProviderError(code, message, stage=stage, status=status, retryable=retryable,
            retry_after_us=retry_guidance(error, now=now) if retryable else None)
    names = {type(item).__name__ for item in error_chain(error)}
    if any(isinstance(item, TimeoutError) for item in error_chain(error)) or names & {
            "Timeout", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout", "APITimeoutError", "ServerTimeoutError"}:
        return ProviderError("provider_timeout", "The provider request timed out. Its remote outcome may be unknown.", stage=stage, retryable=True)
    if names & {"ConnectionError", "ConnectError", "ReadError", "WriteError", "APIConnectionError", "ClientConnectionError",
                "ClientConnectorError", "ServerDisconnectedError", "RemoteProtocolError", "ChunkedEncodingError"}:
        return ProviderError("provider_connection", "The connection to the provider was interrupted. Its remote outcome may be unknown.", stage=stage, retryable=True)
    return ProviderError("provider_request_failed", "The provider could not complete this request. Check configuration and local diagnostics.", stage=stage)


def automatic(error):
    return bool(getattr(error, "retryable", False) and getattr(error, "code", None) in TRANSIENT_CODES)


def delay_us(policy, failed_attempts, error, *, random_value=None):
    ceiling = min(policy.max_delay_us, policy.base_delay_us * (2 ** min(max(0, failed_attempts - 1), 16)))
    value = random.random() if random_value is None else random_value
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Jitter must be between zero and one")
    jittered = math.ceil(ceiling * (.5 + .5 * value))
    return max(jittered, getattr(error, "retry_after_us", None) or 0)


def policy_for(recorder=None):
    if recorder is not None:
        return recorder.claim.job.retry_policy or RetryPolicy.configured(recorder.queue.settings)
    context = current_execution()
    return RetryPolicy.configured(context.service.settings if context else get_settings())


def check_retry_deadline():
    deadline = _retry_deadline.get()
    if deadline is not None and time.monotonic() >= deadline:
        raise MediaError("provider_retry_timeout", "The provider operation reached its total retry time limit.", stage="provider")


def retry_timeout(seconds):
    check_execution()
    check_retry_deadline()
    deadline = _retry_deadline.get()
    remaining = deadline - time.monotonic() if deadline is not None else math.inf
    return min(execution_timeout(seconds), remaining)


def run(operation, *, stage="provider", recorder=None, policy=None, timeout_seconds=None,
        clock=time.monotonic, wait=None, random_value=None):
    """Worker calls make one observed request; the durable queue schedules their retry."""
    policy = policy or policy_for(recorder)
    duration = policy.synchronous_timeout_us / 1_000_000 if timeout_seconds is None else timeout_seconds
    deadline = clock() + duration
    wait = wait or threading.Event().wait
    # Real transports use monotonic time even when a test injects a virtual clock.
    token = _retry_deadline.set(time.monotonic() + duration)
    try:
        for attempt in range(1, (1 if recorder is not None else policy.max_attempts) + 1):
            check_execution()
            check_retry_deadline()
            try:
                result = operation()
                check_execution()
                check_retry_deadline()
                return result
            except Exception as error:
                check_execution()
                failure = provider_error(error, stage=stage)
                if recorder is not None or not automatic(failure) or attempt >= policy.max_attempts:
                    if failure is error:
                        raise
                    raise failure from error
                delay = delay_us(policy, attempt, failure, random_value=random_value) / 1_000_000
                context = current_execution()
                remaining = min(deadline - clock(), context.remaining() if context else math.inf)
                if delay >= remaining:
                    raise failure from error
                target = clock() + delay
                while clock() < target:
                    check_execution()
                    check_retry_deadline()
                    wait(min(.1, target - clock()))
                check_execution()
        raise AssertionError("A bounded retry must return or raise")
    finally:
        _retry_deadline.reset(token)
