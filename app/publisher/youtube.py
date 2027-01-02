"""YouTube private preparation and due-time visibility using an injected service."""
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import re
from typing import Literal, Protocol

from app.domain.base import utc_now
from app.domain.publishing_delivery import ProviderReply
from app.media.errors import MediaError
from app.media.probe import validate_media
from app.storage.publishing_metadata import PublishingMetadata
from app.storage.publishing_uploads import UploadJournal

CHUNK_BYTES = 256 * 1024


class QuotaExceeded(Exception):
    """A definite refusal. The publisher works out the wait for a channel or project limit, otherwise the delay counts."""
    def __init__(self, delay_seconds, limit="unknown"):
        self.delay_seconds, self.limit = delay_seconds, limit


@dataclass(frozen=True)
class UploadResponse:
    status: int
    received_range: str | None = None
    video_id: str | None = None


@dataclass(frozen=True)
class VideoStatus:
    video_id: str
    channel_id: str
    processing: Literal["processing", "succeeded", "failed", "rejected"]
    privacy: Literal["public", "unlisted", "private"]
    visible_at: datetime | None = None


class YouTubeService(Protocol):
    """Implemented by youtube_data for the owner and by offline tests."""
    def initiate(self, token, metadata: dict, size: int) -> str: ...
    def put(self, token, session: str, content_range: str, payload: bytes) -> UploadResponse: ...
    def status(self, token, video_id: str) -> VideoStatus: ...
    def visibility(self, token, video_id: str, privacy: str) -> None: ...


def eligible_short(probe):
    video = probe.video
    if (not video or "mp4" not in probe.format_name.split(",") or
            not 0 < probe.duration_us <= 180_000_000 or (video.duration_us or 0) > 180_000_000):
        return False
    width, height = video.width * (video.sample_aspect_ratio or 1), video.height
    rotation = (video.rotation or 0) % 360
    if rotation in (90, 270):
        width, height = height, width
    elif rotation not in (0, 180):
        return False
    return width <= height


def private_metadata(approval):
    text = approval.text
    return {"snippet": {"title": text.title, "description": text.description, "defaultLanguage": text.language},
            "status": {"privacyStatus": "private", "selfDeclaredMadeForKids": approval.made_for_kids,
                       "containsSyntheticMedia": approval.contains_synthetic_media}}


def retry_quota(error):
    return ProviderReply(outcome="quota_exhausted", retry_after_seconds=error.delay_seconds, limit=error.limit)


class YouTubeAdapter:
    """Install behind ConnectedProvider. Only preparation may transfer media."""
    def __init__(self, repository, store, service: YouTubeService, *, key, clock=utc_now,
                 instagram_owner=None):
        self.metadata = PublishingMetadata(repository, clock=clock)
        self.journal = UploadJournal(repository, key=key, clock=clock, instagram_owner=instagram_owner)
        self.assets, self.store, self.service, self.clock = repository.store, store, service, clock

    def prepare(self, operation, object_id, *, access_token):
        approval = self.metadata.approved(operation.delivery_id)
        if approval is None:
            return ProviderReply(outcome="metadata_required")
        try:
            row = self.journal.load(operation.delivery_id)
            if not row or not row.video_id:
                problem = self._transfer(operation, object_id, approval, row, access_token)
                if problem:
                    return problem
                row = self.journal.load(operation.delivery_id)
            status = self.service.status(access_token, row.video_id)
            problem = self._verify(operation, row.video_id, status, "private")
            return problem or ProviderReply(outcome="private_ready", provider_operation_id=row.video_id)
        except QuotaExceeded as error:
            return retry_quota(error)

    def _transfer(self, operation, object_id, approval, row, token):
        total = operation.size_bytes
        payload = self.store.read(object_id)
        if len(payload) != total or sha256(payload).hexdigest() != operation.sha256:
            return ProviderReply(outcome="invalid_short")
        if row is None:
            # Decode the exact private bytes once before issuing any upload request.
            try:
                with self.assets.attempt() as attempt:
                    path = Path(attempt.path(".mp4"))
                    path.write_bytes(payload)
                    if not eligible_short(validate_media(path, allowed_formats=("mov", "mp4"))):
                        return ProviderReply(outcome="invalid_short")
            except MediaError:
                return ProviderReply(outcome="invalid_short")
            if not self.journal.permitted(operation):
                return ProviderReply(outcome="account_unavailable")
            session = self.service.initiate(token, private_metadata(approval), total)
            if not isinstance(session, str) or not 0 < len(session) <= 8192:
                return ProviderReply(outcome="upload_unconfirmed")
            self.journal.begin(operation, session)
            response = UploadResponse(308)
        else:
            session = self.journal.session(row)
            if not session:
                return ProviderReply(outcome="upload_unconfirmed")
            # After a lost reply even the final chunk may already have been accepted.
            response = self.service.put(token, session, f"bytes */{total}", b"")

        previous, end = -1, total
        while response.status == 308:
            offset = 0
            if response.received_range is not None:
                match = re.fullmatch(r"bytes=0-(\d{1,18})", response.received_range)
                if not match:
                    return ProviderReply(outcome="upload_unconfirmed")
                offset = int(match.group(1)) + 1
            if not previous < offset < total or offset > end:
                return ProviderReply(outcome="upload_unconfirmed")
            if not self.journal.permitted(operation):
                return ProviderReply(outcome="account_unavailable")
            previous, end = offset, min(total, offset + CHUNK_BYTES)
            response = self.service.put(token, session, f"bytes {offset}-{end - 1}/{total}", payload[offset:end])

        if response.status in (500, 502, 503, 504):
            return ProviderReply(outcome="transient")
        if response.status in (200, 201) and end == total and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", response.video_id or ""):
            self.journal.accepted(operation, response.video_id)
            return None
        return ProviderReply(outcome="upload_unconfirmed")

    @staticmethod
    def _verify(operation, video_id, status, privacy):
        if status.video_id != video_id or status.channel_id != operation.account.account_id:
            return ProviderReply(outcome="upload_unconfirmed")
        if status.processing in {"failed", "rejected"}:
            return ProviderReply(outcome="rejected")
        if status.privacy != privacy:
            return ProviderReply(outcome="visibility_mismatch")
        if status.processing != "succeeded":
            return ProviderReply(outcome="processing")
        return None

    def send(self, operation, object_id, *, access_token):
        """Change visibility once, only for a processed private draft in the current slot."""
        row = self.journal.load(operation.delivery_id)
        approval = self.metadata.approved(operation.delivery_id)
        if not row or not row.ready or not approval:
            return ProviderReply(outcome="upload_unconfirmed")
        try:
            status = self.service.status(access_token, row.video_id)
            problem = self._verify(operation, row.video_id, status, "private")
            if problem:
                return ProviderReply(outcome="transient") if problem.outcome == "processing" else problem
            if not self.journal.permitted(operation, sending=True):
                return ProviderReply(outcome="account_unavailable")
            if approval.visibility != "private":
                self.service.visibility(access_token, row.video_id, approval.visibility)
        except QuotaExceeded as error:
            return retry_quota(error)
        # Any read failure after the write must go through read-only reconciliation.
        return self.check(operation, access_token=access_token)

    def check(self, operation, *, access_token):
        row = self.journal.load(operation.delivery_id)
        approval = self.metadata.approved(operation.delivery_id)
        if not row or not row.ready or not approval:
            return ProviderReply(outcome="upload_unconfirmed")
        try:
            status = self.service.status(access_token, row.video_id)
        except QuotaExceeded as error:
            return ProviderReply(outcome="unknown", retry_after_seconds=error.delay_seconds, limit=error.limit)
        problem = self._verify(operation, row.video_id, status, approval.visibility)
        if problem:
            return problem
        # A private-only instruction completes at the due-time confirmation, never at upload.
        confirmed = self.clock() if approval.visibility == "private" else status.visible_at
        if confirmed is None:
            return ProviderReply(outcome="unknown")
        return ProviderReply(outcome="published", provider_operation_id=row.video_id,
                             post_id=row.video_id, published_at=confirmed, visibility=status.privacy)
