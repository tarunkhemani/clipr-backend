"""Provider outcomes and the retry policy for a single reserved delivery."""
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Annotated, Literal, Protocol

from pydantic import AwareDatetime, Field, StringConstraints, model_validator

from app.domain.base import Contract
from app.domain.publishing import PublishingAccount

MAX_FAILURES = 5
MAX_POLLS = 60
ProviderId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,128}$")]


@dataclass(frozen=True)
class Operation:
    # The adapter must support looking up this reference even if send never returns.
    id: str
    delivery_id: str
    account: PublishingAccount
    sha256: str
    size_bytes: int
    provider_operation_id: str | None = None
    claim_id: str | None = None


class ProviderReply(Contract):
    outcome: Literal["published", "processing", "transient", "token_expired", "account_unavailable", "rejected",
                     "unknown", "private_ready", "visibility_mismatch", "invalid_short", "upload_unconfirmed",
                     "metadata_required", "quota_exhausted", "invalid_reel", "container_unconfirmed",
                     "processing_timeout", "reel_unconfirmed", "fetch_window_expired",
                     "not_published", "already_posted"]
    provider_operation_id: ProviderId | None = None
    post_id: ProviderId | None = None
    published_at: AwareDatetime | None = None
    visibility: Literal["private", "unlisted", "public"] | None = None
    permalink: Annotated[str, StringConstraints(pattern=r"^https://www\.instagram\.com/reel/[A-Za-z0-9_-]{1,128}/$")] | None = None
    retry_after_seconds: Annotated[int, Field(strict=True, ge=0, le=2_147_483_647)] = 0
    # Which YouTube limit refused the request. Waiting for it is not a failure.
    limit: Literal["channel", "project", "rate", "unknown"] | None = None

    @model_validator(mode="after")
    def confirmed_post(self):
        confirmed = self.outcome == "published"
        if (self.post_id is not None) != confirmed or (self.published_at is not None) != confirmed:
            raise ValueError("Only a confirmed publication has a post ID and actual publication time")
        return self


class PublishingProvider(Protocol):
    def send(self, operation: Operation, object_id: str) -> ProviderReply:
        """Return transient or token_expired only when the write was definitely refused."""
        ...

    def check(self, operation: Operation) -> ProviderReply:
        """Read the outcome without submitting media or changing remote state."""
        ...


@dataclass(frozen=True)
class Decision:
    state: str
    error: str | None = None
    next_attempt: datetime | None = None
    retries: int = 0
    polls: int = 0
    keep_operation: bool = True


def decide(reply: ProviderReply, *, checking: bool, retries: int, polls: int, scheduled_at: datetime,
           now: datetime) -> Decision:
    """Only a definite refusal of an initial send can schedule another send."""
    outcome = reply.outcome
    if outcome in {"visibility_mismatch", "invalid_short", "upload_unconfirmed", "metadata_required", "private_ready",
                   "invalid_reel", "container_unconfirmed", "processing_timeout", "reel_unconfirmed", "fetch_window_expired",
                   "already_posted"}:
        return Decision("needs_review", outcome)
    if outcome == "not_published":
        return Decision("failed", outcome)
    if outcome == "published":
        if not scheduled_at <= reply.published_at <= now:
            return Decision("needs_review", "invalid_publication_time")
        return Decision("published")
    if outcome == "rejected":
        return Decision("failed", "provider_rejected")
    if outcome in {"token_expired", "account_unavailable"}:
        return Decision("paused", outcome, retries=retries, polls=polls, keep_operation=checking)

    if outcome == "processing":
        if polls >= MAX_POLLS:
            return Decision("needs_review", "processing_timeout")
        delay = max(60, reply.retry_after_seconds)
        return Decision("processing", next_attempt=now + timedelta(seconds=delay), polls=polls + 1)

    # An outage during a status read gives no evidence about the original send.
    uncertain = checking or outcome == "unknown"
    error = {"unknown": "unconfirmed_publication", "quota_exhausted": "quota_exhausted"}.get(outcome, "provider_unavailable")
    if reply.limit:
        return Decision("processing" if uncertain else "retrying", error, now + timedelta(seconds=reply.retry_after_seconds),
                        retries, polls, keep_operation=uncertain)
    if retries + 1 >= MAX_FAILURES:
        if uncertain:
            return Decision("needs_review", "unconfirmed_publication")
        return Decision("failed", "retry_limit")
    delay = max(min(30 * 2**retries, 240), reply.retry_after_seconds)
    return Decision("processing" if uncertain else "retrying", error,
                    now + timedelta(seconds=delay), retries + 1, polls, keep_operation=uncertain)


def preparation_result(reply: ProviderReply, *, retries: int, polls: int, now: datetime) -> Decision:
    """Private transfer retries use the saved session. They never arm a public send."""
    if reply.outcome == "private_ready":
        return Decision("queued", keep_operation=False)
    if reply.outcome == "published":
        return Decision("needs_review", "visibility_mismatch", keep_operation=False)
    if reply.outcome == "unknown":
        reply = ProviderReply(outcome="transient")
    result = decide(reply, checking=False, retries=retries, polls=polls, scheduled_at=now, now=now)
    return Decision("retrying" if result.state == "processing" else result.state, result.error,
                    result.next_attempt, result.retries, result.polls, keep_operation=False)
