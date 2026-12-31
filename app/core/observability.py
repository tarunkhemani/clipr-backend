"""Content-free JSON diagnostics and persistent attempt trace correlation.

Only the explicit field vocabulary is logged. Scripts, prompts, URLs, paths,
headers, provider bodies, request IDs and exception messages are never accepted.
Configuration happens at application startup, with no import-time handlers.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import math
import re

_context = ContextVar("clipr_log_context", default={})
_pending = ContextVar("clipr_pending_logs", default=None)
ID_FIELDS = {"job_id", "project_id", "attempt_id", "trace_id", "request_trace_id", "worker_id", "record_id", "call_id", "execution_id"}
HASH_FIELDS = {"input_hash", "checkpoint_hash"}
NUMBER_FIELDS = {"revision", "cache_id", "queue_age_us", "stage_duration_us", "retry_count", "retry_delay_us",
                 "estimated_input_units", "reported_input_units", "reported_output_units", "reported_cost_microunits",
                 "estimated_cost_microunits", "generated_bytes", "provider_calls", "duration_us", "status"}
NUMBER_FIELDS.update({"cached_input_units", "reasoning_output_units"})
NUMBER_FIELDS.update({"item_count", "sample_count", "detection_count", "pause_count", "keyframe_count"})
LABEL_FIELDS = {"stage", "namespace", "code", "cause", "outcome", "provider", "model", "resource", "currency",
                "estimated_input_unit", "reported_unit", "price_state", "operation"}


def current_trace_id():
    return _context.get().get("trace_id")


def _label(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/+\-]{0,127}", value):
        return "[redacted]"
    if re.search(r"(?i)(?:^sk-|^AIza|^bearer[-:]|token=|https?:)", value):
        return "[redacted]"
    try:
        from app.core.settings import get_settings
        settings = get_settings()
        if any(secret and secret in value for secret in
               (settings.gemini_api_key, settings.openrouter_api_key, settings.agentrouter_api_key, settings.groq_api_key,
                settings.pexels_api_key, settings.pixabay_api_key, settings.agentrouter_proxy)):
            return "[redacted]"
    except (OSError, ValueError):
        return "[redacted]"
    return value


def sanitize(fields):
    result = {}
    for key, value in fields.items():
        if value is None:
            continue
        if key in ID_FIELDS:
            result[key] = value if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) else "[redacted]"
        elif key in HASH_FIELDS:
            result[key] = value if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) else "[redacted]"
        elif key in NUMBER_FIELDS and type(value) in {int, float} and value >= 0 and math.isfinite(value):
            result[key] = value
        elif key in LABEL_FIELDS:
            result[key] = _label(value)
    return result


@contextmanager
def trace_scope(trace_id, **fields):
    token = _context.set(sanitize({**_context.get(), **fields, "trace_id": trace_id}))
    try:
        yield
    finally:
        _context.reset(token)


def _emit(event):
    logging.getLogger("clipr.events").log(logging.ERROR if event.get("outcome") == "failed" else logging.INFO,
                                         event["event"], extra={"clipr_event": event})


def log_event(event, **fields):
    record = {"schema_version": 1, "event": _label(event),
              "created_at": datetime.now(timezone.utc).isoformat(), **sanitize({**_context.get(), **fields})}
    pending = _pending.get()
    if pending is None:
        _emit(record)
    else:
        pending.append(record)
    return record


@contextmanager
def committed_logs():
    """Buffer transaction facts until its caller has actually committed."""
    parent = _pending.get()
    pending = []
    token = _pending.set(pending)
    try:
        yield
    except BaseException:
        raise
    else:
        if parent is not None:
            parent.extend(pending)
        else:
            for record in pending:
                _emit(record)
    finally:
        _pending.reset(token)


class JsonFormatter(logging.Formatter):
    def format(self, record):
        # Accidental ordinary app logs cannot inject content or a traceback.
        event = getattr(record, "clipr_event", None) or {
            "schema_version": 1, "event": "diagnostic", "cause": _label(record.name),
            "created_at": datetime.now(timezone.utc).isoformat()}
        return json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def configure_logging(stream=None):
    logger = logging.getLogger("clipr")
    if not any(getattr(handler, "clipr_json", False) for handler in logger.handlers):
        handler = logging.StreamHandler(stream)
        handler.clipr_json = True
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
