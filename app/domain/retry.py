"""Persisted retry limits; retries do not change a job's input identity or clocks."""
from typing import Annotated

from pydantic import Field, model_validator

from app.domain.base import Contract, Id, TimeUs, Versioned


class RetryPolicy(Contract):
    max_attempts: Annotated[int, Field(strict=True, ge=1, le=5)] = 3
    base_delay_us: TimeUs = 1_000_000
    max_delay_us: TimeUs = 30_000_000
    max_model_repairs: Annotated[int, Field(strict=True, ge=0, le=2)] = 1
    synchronous_timeout_us: TimeUs = 180_000_000

    @model_validator(mode="after")
    def bounded(self):
        if not 0 < self.base_delay_us <= self.max_delay_us <= 300_000_000:
            raise ValueError("Retry backoff must be positive and at most five minutes")
        if not 0 < self.synchronous_timeout_us <= 1_800_000_000:
            raise ValueError("Synchronous retry time must be positive and at most thirty minutes")
        return self

    @classmethod
    def configured(cls, settings):
        return cls(max_attempts=settings.provider_retry_attempts,
            base_delay_us=settings.provider_retry_base_ms * 1000,
            max_delay_us=settings.provider_retry_max_delay_seconds * 1_000_000,
            max_model_repairs=settings.model_repair_attempts,
            synchronous_timeout_us=settings.provider_retry_timeout_seconds * 1_000_000)


class JobRetryRequest(Versioned):
    expected_attempt_id: Id = Field(description="The failed attempt being retried; repeated requests cannot retry a later failure")
