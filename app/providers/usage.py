"""Record request boundaries when executing a job; never infer a provider price."""
from contextlib import contextmanager
from contextvars import ContextVar
import json

from app.domain.records import Usage
from app.storage.resource_service import capacity, current_execution, check_execution

_recorder = ContextVar("clipr_provider_usage", default=None)
_selection_response = ContextVar("clipr_selection_response", default=(None, None))


def current_recorder():
    return _recorder.get()


def token_count(usage, name):
    value = usage.get(name)
    return value if type(value) is int and 0 <= value <= 9_007_199_254_740_991 else None


@contextmanager
def usage_scope(recorder):
    token = _recorder.set(recorder)
    try:
        yield
    finally:
        _recorder.reset(token)


@contextmanager
def selection_response_scope(checkpoint, *, estimated_input_tokens=None):
    token = _selection_response.set((checkpoint, estimated_input_tokens))
    try:
        yield
    finally:
        _selection_response.reset(token)


class Receipt:
    def __init__(self, provider, model):
        self.provider, self.model = provider, model
        self.outcome, self.usage, self.error_code = "completed", None, None
        self.selection_part = None

    def report(self, *, input_units=None, output_units=None, unit=None, request_id=None, cost_microunits=None, currency=None):
        self.usage = Usage(provider=self.provider, model=self.model, input_units=input_units,
            output_units=output_units, unit=unit, request_id=request_id,
            cost_microunits=cost_microunits, currency=currency)

    def report_json(self, body):
        try:
            data = json.loads(body)
        except (TypeError, ValueError, UnicodeError):
            return
        values = data.get("usage") if isinstance(data, dict) else None
        if not isinstance(values, dict):
            return
        currency = values.get("currency")
        currency = currency if isinstance(currency, str) and len(currency) == 3 and currency.isascii() and currency.isalpha() and currency.isupper() else None
        self.report(input_units=token_count(values, "input_units"), output_units=token_count(values, "output_units"),
            cost_microunits=token_count(values, "cost_microunits"), currency=currency,
            unit=values.get("unit") if isinstance(values.get("unit"), str) and len(values["unit"]) <= 32 else None)

    def status(self, status):
        if isinstance(status, int) and not 200 <= status < 300:
            self.outcome, self.error_code = "failed", f"provider_http_{status}"


@contextmanager
def provider_call(provider, model, *, requested_input_units=0, input_unit="requests"):
    recorder = _recorder.get()
    context = current_execution()
    receipt = Receipt(provider, model)
    with capacity("provider"):
        check_execution()
        execution_call = context.service.provider_started(context, provider, model, requested_input_units, input_unit) if context else None
        record = None
        try:
            record = recorder.provider_started(provider, model, requested_input_units, input_unit) if recorder else None
            yield receipt
        except BaseException as error:
            from app.providers.retry import http_status
            status = http_status(error)
            receipt.outcome = "failed" if isinstance(status, int) else "unknown"
            receipt.error_code = f"provider_http_{status}" if isinstance(status, int) else "provider_outcome_unknown"
            if getattr(error, "code", None) in {"provider_usage_limit", "transcription_limit"}:
                receipt.error_code = error.code  # The request was refused, so it used nothing.
            raise
        else:
            # A returned provider result stays observed even if the overall
            # execution deadline prevents using or publishing it.
            check_execution()
        finally:
            try:
                if recorder and record:
                    options = {"selection_part": receipt.selection_part} if receipt.selection_part is not None else {}
                    recorder.provider_finished(record.id, receipt.outcome, receipt.usage, receipt.error_code, **options)
            finally:
                if execution_call:
                    context.service.provider_finished(execution_call.id, receipt.outcome, receipt.usage, receipt.error_code)


def request_with_retry(operation, provider, model, *, stage="provider", requested_input_units=0, input_unit="requests",
                       timeout_seconds=None):
    from app.providers.retry import run
    checkpoint, estimated_input_tokens = _selection_response.get()
    if estimated_input_tokens is not None:
        requested_input_units, input_unit = estimated_input_tokens, "tokens"

    def observed():
        with provider_call(provider, model, requested_input_units=requested_input_units, input_unit=input_unit) as receipt:
            response = operation(receipt)
            if checkpoint is not None:
                receipt.selection_part = checkpoint(response)
            return response
    return run(observed, stage=stage, recorder=current_recorder(), timeout_seconds=timeout_seconds)


def tracked_generate_content(factory, *, timeout_seconds=None, **kwargs):
    # SDK retries are always disabled, including direct compatibility calls.
    # Every transport attempt passes through usage and shared provider capacity.
    from google.genai import types
    from app.providers.retry import retry_timeout
    config = types.GenerateContentConfig.model_validate(kwargs.get("config") or {})
    previous = config.http_options
    client = factory()
    def generate(receipt):
        timeout = retry_timeout(min(120, previous.timeout / 1000) if previous and previous.timeout else 120)
        options = (previous or types.HttpOptions()).model_copy(update={"timeout": max(1, int(timeout * 1000)),
            "retry_options": types.HttpRetryOptions(attempts=1)})
        request = {**kwargs, "config": config.model_copy(update={"http_options": options})}
        response = client.models.generate_content(**request)
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            def count(name):
                value = getattr(usage, name, None)
                return value if type(value) is int and 0 <= value <= 9_007_199_254_740_991 else None
            output = count("candidates_token_count")
            # Gemini reports thought tokens separately from candidate tokens.
            if output is not None:
                output += count("thoughts_token_count") or 0
                if output > 9_007_199_254_740_991:
                    output = None
            receipt.report(input_units=count("prompt_token_count"), output_units=output, unit="tokens")
        return response
    return request_with_retry(generate, "gemini", kwargs["model"], stage="model",
        requested_input_units=len(str(kwargs.get("contents", ""))), input_unit="characters", timeout_seconds=timeout_seconds)
