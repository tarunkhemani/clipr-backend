"""Stable public errors; provider responses and local paths stay out of the API."""
import uuid


class MediaError(RuntimeError):
    def __init__(self, code: str, message: str, *, stage: str = "media", retryable: bool = False, diagnostics: str = ""):
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.retryable = retryable
        from app.core.observability import current_trace_id
        self.trace_id = current_trace_id() or uuid.uuid4().hex
        # Only for the private file in app/core/failures.py. Callers must not serialize raw process/provider output.
        self.diagnostics = diagnostics

    def public(self) -> dict:
        return {"code": self.code, "stage": self.stage, "message": str(self), "retryable": self.retryable, "trace_id": self.trace_id}


class JobCancelled(MediaError):
    """A durable stop request; the worker must drain before ending its lease."""
    def __init__(self):
        super().__init__("job_cancelled", "Cancellation requested. Processing is stopping; completed earlier work is preserved.", stage="worker")


def public_error(error: Exception, stage: str) -> dict:
    from app.core.failures import record_failure
    if isinstance(error, MediaError):
        record_failure(error, stage=stage)
        return error.public()
    shown = MediaError(f"{stage}_failed", f"The {stage.replace('_', ' ')} step failed. Please retry or check local diagnostics.", stage=stage)
    record_failure(error, stage=stage, trace_id=shown.trace_id)
    return shown.public()
