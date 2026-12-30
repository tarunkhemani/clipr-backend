"""Private details of failed steps, kept in the data folder for a few days.

The page, the API and the shared log only get a safe message and a trace id. The file with the same
trace id says what really went wrong: the kind of error, where in the code it happened and FFmpeg's own text.
Nothing here is ever served, and a problem while writing never changes the failure being reported.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import traceback
from uuid import uuid4

from app.core.observability import current_trace_id

FOLDER = "failures"
MAX_FILES = 500
TEXT = 2_000
DIAGNOSTICS = 8_000
CHAIN = 6
NAME = re.compile(r"(\d{8}T\d{6})\d{6}-[0-9a-f]{32}-[0-9a-f]{8}\.json")
ROOT = Path(__file__).resolve().parents[2]
_scope = ContextVar("clipr_failure_scope", default=None)


@contextmanager
def failure_scope(root, days, **ids):
    """Errors made public inside this block are saved under `root`. Zero days switches it off."""
    token = _scope.set((Path(root), days, ids) if days else None)
    try:
        yield
    finally:
        _scope.reset(token)


def redact(text):
    from app.core.settings import get_settings
    try:
        settings = get_settings()
    except (OSError, ValueError):
        return "[not saved: settings are unreadable]"
    for secret in (settings.gemini_api_key, settings.openrouter_api_key, settings.agentrouter_api_key,
                   settings.groq_api_key, settings.pexels_api_key, settings.pixabay_api_key, settings.agentrouter_proxy):
        if secret:
            text = text.replace(secret, "[removed]")
    text = re.sub(r"(?i)\b((?:set-)?cookie|(?:proxy-)?authorization)\b(['\"]?\s*[:=]).*", r"\1\2 [removed]", text)
    text = re.sub(r"(https?://)[^\s/@]*@", r"\1", text)
    text = re.sub(r"(https?://[^\s?#'\"]*)[?#][^\s'\"]*", r"\1", text)
    text = re.sub(r"(?i)\b(bearer\s+|[a-z_-]*(?:key|token|secret|password)['\"]?\s*[=:]\s*['\"]?)[^\s'\",;&]+", r"\1[removed]", text)
    return re.sub(r"\b(?:sk-|gsk_|AIza)[\w-]{8,}", "[removed]", text)


def message(error):
    # Database and validation errors repeat the values they were given, which can be transcript text.
    original = getattr(error, "orig", None)
    if original is not None:
        return str(original)
    if callable(getattr(error, "errors", None)):
        try:
            return "; ".join(f"{'.'.join(map(str, item['loc']))}: {item['type']}" for item in error.errors()[:20])
        except Exception:
            return ""
    return str(error)


def place(frame):
    path = Path(frame.filename)
    name = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else "/".join(path.parts[-3:])
    return f"{name}:{frame.lineno} in {frame.name}"


def describe(error):
    result = {"type": type(error).__name__, "message": redact(message(error))[:TEXT],
              "at": [place(frame) for frame in traceback.extract_tb(error.__traceback__)[-25:]]}
    for name in ("code", "stage", "sqlite_errorname", "winerror"):
        value = getattr(error, name, None) or getattr(getattr(error, "orig", None), name, None)
        if isinstance(value, (str, int)):
            result[name] = value
    if diagnostics := getattr(error, "diagnostics", ""):
        result["diagnostics"] = redact(diagnostics)[-DIAGNOSTICS:]
    return result


def chain(error):
    seen = []
    while error is not None and error not in seen and len(seen) < CHAIN:
        seen.append(error)
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return seen


def already_saved(error):
    for _ in range(CHAIN):
        if error is None:
            return False
        if getattr(error, "_clipr_saved", False):
            return True
        error = error.__cause__
    return False


def record_failure(error, *, stage, trace_id=None, now=None):
    scope = _scope.get()
    if scope is None or already_saved(error):
        return
    root, days, ids = scope
    try:
        now = now or datetime.now(timezone.utc)
        trace_id = trace_id or getattr(error, "trace_id", None) or current_trace_id() or uuid4().hex
        record = {"schema_version": 1, "created_at": now.isoformat(), "trace_id": trace_id, **ids, "stage": stage,
                  "errors": [describe(item) for item in chain(error)]}
        body = json.dumps(record, ensure_ascii=False, indent=1)
        folder = root / FOLDER
        folder.mkdir(mode=0o700, exist_ok=True)
        path = folder / f"{now:%Y%m%dT%H%M%S%f}-{trace_id}-{uuid4().hex[:8]}.json"
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as stream:
            stream.write(body)
        error._clipr_saved = True
        prune(root, days, now=now)
    except Exception:
        pass  # The original failure matters more than its notes.


def prune(root, days, *, now=None):
    """Remove files older than `days`, and the oldest ones beyond MAX_FILES. Other files stay."""
    before = f"{(now or datetime.now(timezone.utc)) - timedelta(days=days):%Y%m%dT%H%M%S}"
    try:
        found = sorted((match[1], entry.path) for entry in os.scandir(Path(root) / FOLDER)
                       if (match := NAME.fullmatch(entry.name)) and entry.is_file(follow_symlinks=False))
        for index, (created, path) in enumerate(found):
            if created < before or index < len(found) - MAX_FILES:
                os.unlink(path)
    except OSError:
        pass  # Missing folder, or a file another process just removed. The next sweep tries again.
