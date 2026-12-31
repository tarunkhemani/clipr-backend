"""Instagram publishing workflow with a private fetch signer."""
from dataclasses import dataclass
from datetime import datetime, timedelta
import re
from typing import Protocol

from app.domain.base import utc_now
from app.domain.publishing_delivery import MAX_FAILURES, ProviderReply
from app.domain.publishing_metadata import ApprovedReelCaption
from app.publisher.reel_media import valid_reel
from app.publisher.reel_match import matches_reel
from app.storage.publishing_staging import DEFAULT_STAGING_BYTES, PublishingStaging
from app.storage.publishing_metadata import PublishingMetadata
from app.storage.publishing_reels import ReelJournal
from app.storage.retention_service import from_us

CONTAINER_LIFETIME = timedelta(hours=24)
POLL_WINDOW = timedelta(minutes=5)


class RateLimited(Exception):
    """Only a definite refusal, never a timeout during a write."""
    def __init__(self, seconds):
        self.seconds = seconds


class ProviderRefusal(Exception):
    """An explicit provider refusal with no write accepted."""
    def __init__(self, outcome):
        self.outcome = outcome


@dataclass(frozen=True)
class Usage:
    posts: int
    containers: int | None
    retry_after_seconds: int
    post_limit: int = 100


@dataclass(frozen=True)
class Container:
    id: str
    account_id: str | None
    status_code: str
    fetch_expired: bool = False


@dataclass(frozen=True)
class Reel:
    id: str
    account_id: str
    container_id: str
    media_product_type: str
    permalink: str
    timestamp: datetime


class InstagramService(Protocol):
    """Reel operations scoped to the validated connected account."""
    def usage(self, token, account_id) -> Usage: ...
    def create(self, token, account_id, *, media_type, video_url, caption, is_ai_generated) -> str: ...
    def status(self, token, container_id) -> Container: ...
    def media_publish(self, token, account_id, *, creation_id) -> str: ...
    def resolve(self, token, account_id, container_id, media_id) -> Reel | None: ...


def _id(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9]{1,128}", value)


def _quota(error):
    return ProviderReply(outcome="quota_exhausted", retry_after_seconds=max(60, error.seconds))


class InstagramAdapter:
    """Use behind ConnectedProvider. Only send may perform a public write."""
    def __init__(self, repository, store, service: InstagramService, *, sign_get, clock=utc_now, instagram_owner=None):
        self.metadata = PublishingMetadata(repository, clock=clock)
        self.journal = ReelJournal(repository, clock, instagram_owner=instagram_owner)
        self.assets, self.store, self.service = repository.store, store, service
        self.staging = PublishingStaging(repository, store, max_bytes=DEFAULT_STAGING_BYTES, clock=clock)
        self.sign_get, self.clock = sign_get, clock

    def _limit(self, token, account, *, creating):
        usage = self.service.usage(token, account)
        if (not 0 <= usage.posts < min(100, usage.post_limit)
                or (creating and usage.containers is not None and not 0 <= usage.containers < 400)):
            raise RateLimited(usage.retry_after_seconds)

    def prepare(self, operation, object_id, *, access_token):
        approval = self.metadata.approved(operation.delivery_id)
        if not approval:
            return ProviderReply(outcome="metadata_required")
        if approval.visibility != "public":
            return ProviderReply(outcome="visibility_mismatch")
        row = self.journal.load(operation.delivery_id)
        try:
            if row and not row.container_id:
                # The reply to an earlier create was lost. Whatever it made is private and stays unused.
                self.journal.update(operation, row.id, retired=True, end_fetch=True)
                row = None
            if not row:
                for earlier in self.journal.sent_before(operation.delivery_id):
                    # The owner asked for another try. Instagram has the last word on whether the first one went out.
                    status = self.service.status(access_token, earlier).status_code
                    if status == "PUBLISHED":
                        return ProviderReply(outcome="already_posted")
                    if status == "IN_PROGRESS":
                        return ProviderReply(outcome="transient", retry_after_seconds=60)
                return self._create(operation, object_id, access_token, approval)
            problem = self._status(operation, row, access_token, sending=False)
            if problem:
                return problem
            self.journal.update(operation, row.id, end_fetch=True)
            return ProviderReply(outcome="private_ready", provider_operation_id=row.container_id)
        except RateLimited as error:
            return _quota(error)
        except ProviderRefusal as error:
            return ProviderReply(outcome=error.outcome)

    def _create(self, operation, object_id, token, approval):
        if self.journal.creations(operation.delivery_id) >= MAX_FAILURES:
            return ProviderReply(outcome="container_unconfirmed")
        if not valid_reel(self.assets, self.store, object_id, operation):
            return ProviderReply(outcome="invalid_reel")
        account = operation.account.account_id
        self._limit(token, account, creating=True)
        if not self.journal.permitted(operation):
            return ProviderReply(outcome="account_unavailable")
        deadline = self.journal.begin(operation, object_id)
        if not deadline:
            return ProviderReply(outcome="fetch_window_expired")
        try:
            url = self.sign_get(object_id, expires_at=deadline)
        except OSError:
            self.journal.update(operation, operation.claim_id, retired=True, end_fetch=True)
            return ProviderReply(outcome="transient", retry_after_seconds=60)
        if not url or not url.isascii() or not url.startswith("https://") or self.clock() >= deadline:
            self.journal.update(operation, operation.claim_id, retired=True, end_fetch=True)
            return ProviderReply(outcome="fetch_window_expired")
        if not self.journal.permitted(operation):
            self.journal.update(operation, operation.claim_id, retired=True, end_fetch=True)
            return ProviderReply(outcome="account_unavailable")
        caption, disclosure = ((approval.reel_caption, False) if isinstance(approval, ApprovedReelCaption)
                               else (approval.text.reel_caption, approval.contains_synthetic_media))
        try:
            container_id = self.service.create(token, account, media_type="REELS", video_url=url,
                caption=caption, is_ai_generated=disclosure)
        except (RateLimited, ProviderRefusal):
            self.journal.update(operation, operation.claim_id, retired=True, end_fetch=True)
            raise
        if not _id(container_id):
            return ProviderReply(outcome="transient", retry_after_seconds=60)
        self.journal.update(operation, operation.claim_id, container_id=container_id)
        return ProviderReply(outcome="processing")

    def _status(self, operation, row, token, *, sending):
        age = self.clock() - from_us(row.created_us)
        if age >= CONTAINER_LIFETIME:
            expired = True
        else:
            if not sending and age > POLL_WINDOW:
                return ProviderReply(outcome="processing_timeout")
            status = self.service.status(token, row.container_id)
            if status.id != row.container_id or status.account_id not in (None, operation.account.account_id):
                return ProviderReply(outcome="container_unconfirmed")
            if status.status_code == "FINISHED":
                return None
            if status.status_code == "IN_PROGRESS":
                if sending or age >= POLL_WINDOW:
                    return ProviderReply(outcome="processing_timeout")
                return ProviderReply(outcome="processing")
            expired = status.status_code == "EXPIRED" or (status.status_code == "ERROR" and status.fetch_expired)
            if status.status_code == "ERROR" and not expired:
                self.journal.update(operation, row.id, sending=sending, end_fetch=True)
                return ProviderReply(outcome="rejected")
        # Only definite expiry BEFORE a publish attempt may cause re-creation.
        if expired:
            self.journal.update(operation, row.id, sending=sending, retired=True, end_fetch=True)
            return ProviderReply(outcome="transient")
        return ProviderReply(outcome="container_unconfirmed")

    def send(self, operation, object_id, *, access_token):
        row = self.journal.load(operation.delivery_id)
        approval = self.metadata.approved(operation.delivery_id)
        if not row or row.ready_us is None or row.media_id or not approval or approval.visibility != "public":
            return ProviderReply(outcome="reel_unconfirmed")
        account = operation.account.account_id
        try:
            self._limit(access_token, account, creating=False)
            if self.clock() - from_us(row.ready_us) >= timedelta(minutes=1):
                problem = self._status(operation, row, access_token, sending=True)
                if problem:
                    return problem
        except RateLimited as error:
            return _quota(error)
        except ProviderRefusal as error:
            return ProviderReply(outcome=error.outcome)
        except OSError:
            return ProviderReply(outcome="transient", retry_after_seconds=60)
        if not self.journal.permitted(operation, sending=True):
            return ProviderReply(outcome="account_unavailable")
        try:
            media_id = self.service.media_publish(access_token, account, creation_id=row.container_id)
        except RateLimited as error:
            return _quota(error)
        except ProviderRefusal as error:
            return ProviderReply(outcome=error.outcome)
        except Exception:
            return ProviderReply(outcome="unknown", retry_after_seconds=60)
        if not _id(media_id):
            return ProviderReply(outcome="unknown", retry_after_seconds=60)
        self.journal.update(operation, row.id, sending=True, media_id=media_id)
        return self.check(operation, access_token=access_token)

    def _matches(self, operation, url):
        lease = self.staging.acquire_transfer(operation.delivery_id)
        try:
            return matches_reel(self.assets, self.store.read(lease.object_id), operation, url)
        finally:
            self.staging.release_transfer(lease.id)

    def check(self, operation, *, access_token):
        """Reconcile a possibly accepted write. Never infer a match from caption or time."""
        row = self.journal.load(operation.delivery_id)
        if not row or row.ready_us is None:
            return ProviderReply(outcome="reel_unconfirmed")
        account = operation.account.account_id
        try:
            if not row.media_id:
                status = self.service.status(access_token, row.container_id)
                if status.id != row.container_id or status.account_id not in (None, account):
                    return ProviderReply(outcome="reel_unconfirmed")
                if status.status_code == "EXPIRED":
                    # Meta: "The container was not published within 24 hours and has expired."
                    return ProviderReply(outcome="not_published")
                if status.status_code != "PUBLISHED":
                    return ProviderReply(outcome="unknown", retry_after_seconds=60)
            media = self.service.resolve(access_token, account, row.container_id, row.media_id)
            recover = getattr(self.service, "recover", None)
            if not media and not row.media_id and recover:
                approval = self.metadata.approved(operation.delivery_id)
                sent = self.journal.sent_at(operation)
                if sent and isinstance(approval, ApprovedReelCaption) and approval.visibility == "public":
                    media = recover(access_token, account, row.container_id, sent=sent, now=self.clock(),
                                    caption=approval.reel_caption, matches=lambda url: self._matches(operation, url))
        except RateLimited as error:
            return ProviderReply(outcome="unknown", retry_after_seconds=max(60, error.seconds))
        except ProviderRefusal as error:
            if error.outcome in {"token_expired", "account_unavailable"}:
                return ProviderReply(outcome=error.outcome)
            return ProviderReply(outcome="reel_unconfirmed")
        if not media:
            return ProviderReply(outcome="unknown", retry_after_seconds=60)
        if (not _id(media.id) or media.account_id != account or media.container_id != row.container_id
                or media.media_product_type != "REELS" or (row.media_id and row.media_id != media.id)):
            return ProviderReply(outcome="reel_unconfirmed")
        return ProviderReply(outcome="published", provider_operation_id=row.container_id, post_id=media.id,
                             published_at=media.timestamp, visibility="public", permalink=media.permalink)
