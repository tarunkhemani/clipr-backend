"""Post one finished or edited clip to Instagram, YouTube or both through the queue, and notice when its moment was posted before."""
from datetime import timedelta
from typing import Literal

import sqlalchemy as sa
from pydantic import AwareDatetime, Field, StrictBool, field_validator, model_validator

from app.domain.base import ClientId, Contract, Digest, Id
from app.domain.drafts import AcceptedInstagramLink, ClipDraft, InstagramQueueRequest
from app.domain.hashing import digest
from app.domain.publishing import (InstagramBinding, InstagramConsent, OriginalIdentity, PublishingAccount, PublishingDestination,
                                   PublishingInstruction)
from app.domain.publishing_metadata import typed_title
from app.domain.records import Asset, Job, JobRequest
from app.domain.youtube import linked_part, linked_video
from app.storage import tables as t
from app.storage.publishing_intake import PublishingIntake, receipt
from app.storage.publishing_service import CLOSED, save_intent
from app.storage.repository import StoreError
from app.storage.resource_service import time_us
from app.storage.retention_service import from_us
from app.storage.youtube_limits import upload_room

# An older version reads entries of finished clips only if they name a YouTube video. Clips from elsewhere get this ID,
# which no video has. Their real source is saved in clip_posts.
NO_VIDEO = "-----------"
SHORTEST_US, LONGEST_US = 3_000_000, 900_000_000
# YouTube takes Shorts of up to 180 seconds. The copy can end a few frames later than the clip.
LONGEST_SHORT_US = 179_900_000
PROBLEMS = {
    "expired": "This clip has expired. Make it again from the saved video.",
    ("instagram", "no_sound"): "Instagram Reels need sound, and this clip has none.",
    ("instagram", "too_short"): "Instagram Reels must last at least 3 seconds.",
    ("instagram", "too_long"): "Instagram Reels can last up to 15 minutes.",
    ("youtube", "no_sound"): "Clipr can only post clips with sound, and this clip has none.",
    ("youtube", "too_long"): "YouTube Shorts must be shorter than 3 minutes.",
    ("youtube", "not_vertical"): "YouTube Shorts must be vertical or square."}
HOUR_US = 3_600_000_000
posts = t.clip_posts


class SimilarPost(Contract):
    """An earlier or waiting post that shows the same moment of the same video."""
    sequence: int
    clip_number: int
    state: Literal["making", "scheduled", "published", "unclear"]
    at: AwareDatetime | None = None
    link: str | None = None


class ShortPostCheck(Contract):
    """The same answers for YouTube Shorts."""
    problem: Literal["too_long", "no_sound", "not_vertical", "expired"] | None = None
    similar: list[SimilarPost]
    similar_version: Digest
    next_slot: AwareDatetime | None = None


class ClipPostCheck(Contract):
    """What the owner has to know before posting. Everything outside `youtube` is about Instagram."""
    state: Literal["ready", "unscheduled", "queued", "running", "failed", "partial", "cancelled"]
    problem: Literal["too_short", "too_long", "no_sound", "expired"] | None = None
    media_asset_id: Id
    similar: list[SimilarPost]
    # Names what the owner was shown, so that a post added in the meantime is noticed.
    similar_version: Digest
    next_slot: AwareDatetime | None = None
    # Only for a page that asks for it. An older page does not know it.
    youtube: ShortPostCheck | None = Field(default=None, exclude_if=lambda value: value is None)


class ShortPost(Contract):
    title: str = Field(min_length=1, max_length=1000)
    similar_version: Digest
    repeat_confirmed: StrictBool = False

    @field_validator("title")
    @classmethod
    def usable_title(cls, value):
        return typed_title(value)


class ClipPostRequest(Contract):
    media_asset_id: Id
    client_id: ClientId = "local"
    idempotency_key: str = Field(min_length=1, max_length=128)
    consent: InstagramConsent
    # For Instagram. YouTube has its own.
    similar_version: Digest | None = None
    repeat_confirmed: StrictBool = False
    youtube: ShortPost | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def complete(self):
        if (self.consent.youtube is None) != (self.youtube is None):
            raise ValueError("A Short needs its title and its settings")
        if self.consent.written:
            raise ValueError("Approve the exact caption of this clip")
        if self.consent.account is not None and self.similar_version is None:
            raise ValueError("Confirm the earlier posts on Instagram")
        return self

    def confirmed(self, platform):
        """Which earlier posts on this platform were shown, and whether the owner wants to post anyway."""
        chosen = self if platform == "instagram" else self.youtube
        return chosen.similar_version, chosen.repeat_confirmed


def video_key(value):
    try:
        found = linked_video(value or "").key
    except ValueError:
        return None
    return None if found == NO_VIDEO else found


def post_for(db, sequence):
    return db.execute(sa.select(posts).where(posts.c.sequence == sequence)).one_or_none()


def _part_start(db, job_id):
    """Where the source of a job begins in its video, so that clips from different parts of one video can be compared."""
    q = t.job_queue.c
    row = db.execute(sa.select(q.results["import"]["data"]["part"]["start_us"].as_integer().label("start_us"),
        q.payload["parameters"]["url"].as_string().label("url")).where(q.job_id == job_id)).one_or_none()
    if row is None or row.start_us is not None:
        return row.start_us if row else 0
    # An uploaded part has only the times that were chosen. In the queue they are in the approved link.
    part = linked_part(row.url or db.scalar(sa.select(t.publishing_intents.c.instruction["instagram"]["source_url"].as_string())
                                            .where(t.publishing_intents.c.job_id == job_id)))
    return part[0] * 1_000_000 if part else 0


def _spans(db, job_id):
    """Which part of the video each clip of a job shows."""
    begins = _part_start(db, job_id)
    q = t.job_queue.c
    row = db.execute(sa.select(q.results["render"]["data"]["clips"], q.results["selection"]["data"]["candidates"])
                     .where(q.job_id == job_id)).one_or_none()
    found = {}
    for records in reversed(row or ()):
        for record in records if isinstance(records, list) else ():
            span = (record.get("recommendation") or {}).get("source") or record
            if type(span.get("start_us")) is int and type(span.get("end_us")) is int:
                found[record.get("clip_number")] = (begins + span["start_us"], begins + span["end_us"])
    return found


def _source(db, job_id):
    """The key and the file of the video a job worked on."""
    q, a = t.job_queue.c, t.assets.c
    row = db.execute(sa.select(q.payload["parameters"]["url"].as_string().label("url"),
        q.payload["parameters"]["source_asset_id"].as_string().label("given"),
        q.results["import"]["data"]["source_asset_id"].as_string().label("imported")).where(q.job_id == job_id)).one_or_none()
    record = db.scalar(sa.select(a.record).where(a.id == (row.imported or row.given))) if row else None
    asset = Asset.model_validate(record) if record else None
    approved = db.scalar(sa.select(t.publishing_intents.c.instruction["instagram"]["video_id"].as_string())
                         .where(t.publishing_intents.c.job_id == job_id))
    video = video_key(row.url if row else None) or video_key(asset.provenance.source_identity if asset else None)
    if video is None and approved and approved != NO_VIDEO:
        video = approved
    return video, asset.sha256 if asset else None


def _overlap(one, other):
    """The same moment: half of the shorter clip is also in the other one."""
    shared = min(one[1], other[1]) - max(one[0], other[0])
    return 2 * shared >= min(one[1] - one[0], other[1] - other[0]) > 0


def _post_state(row):
    if row.state == "published":
        return "published"
    return "unclear" if row.operation_id and row.state == "needs_review" else "scheduled"


def similar_posts(db, owner, video_id, source_sha256, span, *, but_not=(), platform="instagram"):
    """Posts of this moment on one platform that are public, waiting or unclear. Cancelled and refused ones do not count."""
    if span is None or not (video_id or source_sha256):
        return []
    q, b, i, d = t.job_queue.c, t.publishing_batches, t.publishing_intents.c, t.publishing_deliveries
    r, x, f, reel = t.publishing_reservations, t.publishing_dispatch, t.publishing_files, t.publishing_reels
    moments = {}  # job: (queue number, clip number: span)
    same = [column == value for column, value in ((posts.c.video_id, video_id), (posts.c.source_sha256, source_sha256)) if value]
    if video_id and ":" in video_id:  # Posts from before the queue knew streams were saved without their video.
        same.append(posts.c.video_id.is_(None))
    binding = i.instruction["instagram"]
    consent = binding["consent"]
    chosen = (consent["account"] if platform == "instagram" else consent["youtube"]["account"])["account_id"].as_string().is_not(None)
    for row in db.execute(sa.select(posts, q.state).join(t.publishing_intake, t.publishing_intake.c.sequence == posts.c.sequence)
            .join(t.job_queue, q.job_id == posts.c.job_id).join(t.publishing_intents, i.job_id == posts.c.job_id)
            .where(t.publishing_intake.c.owner_id == owner, posts.c.start_us.is_not(None), chosen, sa.or_(*same))).all():
        if row.video_id is None and row.source_sha256 != source_sha256 and _source(db, row.source_job_id)[0] != video_id:
            continue
        moments[row.job_id] = (row.sequence, {row.clip_number: (row.start_us, row.end_us)})
    same = [column == value for column, value in ((binding["video_id"].as_string(), video_id),
                                                  (binding["original"]["sha256"].as_string(), source_sha256)) if value]
    for job_id, sequence in db.execute(sa.select(i.job_id, binding["sequence"].as_integer()).where(
            binding["owner_id"].as_string() == owner, chosen, sa.or_(*same),
            i.job_id.not_in(sa.select(posts.c.job_id)))).all():
        moments[job_id] = (sequence, _spans(db, job_id))

    found = []
    for job_id, (sequence, spans) in moments.items():
        numbers = {number for number, other in spans.items() if _overlap(span, other)}
        if not numbers:
            continue
        rows = db.execute(sa.select(d.c.id, d.c.state, f.c.clip_number, x.c.operation_id, x.c.post_id, r.c.scheduled_us, r.c.published_us,
            reel.c.permalink).select_from(d.join(f).join(r).join(b, b.c.id == d.c.batch_id).outerjoin(x, x.c.delivery_id == d.c.id)
            .outerjoin(reel, sa.and_(reel.c.delivery_id == d.c.id, reel.c.retired.is_(False)))).where(
            b.c.job_id == job_id, r.c.platform == platform)).all()
        for row in rows:
            link = row.permalink if platform == "instagram" else row.post_id and f"https://www.youtube.com/shorts/{row.post_id}"
            if row.clip_number in numbers and row.state not in {"cancelled", "failed"} and row.id not in but_not:
                found.append((job_id, SimilarPost(sequence=sequence, clip_number=row.clip_number, state=_post_state(row),
                    at=from_us(row.published_us or row.scheduled_us), link=link if row.published_us else None)))
        if not rows and _being_made(db, job_id, sequence):
            found.extend((job_id, SimilarPost(sequence=sequence, clip_number=number, state="making")) for number in sorted(numbers))
    return [post for _, post in sorted(found, key=lambda item: (item[1].sequence, item[1].clip_number))]


def _being_made(db, job_id, sequence):
    q, b, controls = t.job_queue.c, t.publishing_batches.c, t.instagram_queue_controls.c
    if db.scalar(sa.select(controls.state).where(controls.sequence == sequence)) == "cancelled":
        return False
    return bool(db.scalar(sa.select(sa.exists().where(q.job_id == job_id, q.state.in_(("queued", "running"))))) or
                db.scalar(sa.select(sa.exists().where(b.job_id == job_id, b.expanded_us.is_(None)))))


def repeats_of(db, owner, job_id, items):
    """For the queue page: which waiting Reels of a job show a moment that is also posted elsewhere."""
    if not items:
        return {}
    post = db.execute(sa.select(posts).where(posts.c.job_id == job_id)).one_or_none()
    if post:
        video, file, spans = post.video_id, post.source_sha256, {post.clip_number: (post.start_us, post.end_us)}
        if post.start_us is None:
            return {}
    else:
        (video, file), spans = _source(db, job_id), _spans(db, job_id)
    return {item["id"]: similar_posts(db, owner, video, file, spans.get(item["clip_number"]), but_not={item["id"]},
                                      platform=item["platform"])
            for item in items}


def similar_version(similar):
    # Without the state, so that a post which goes out in the meantime does not count as new.
    return digest([[post.sequence, post.clip_number] for post in similar])


def _problem(platform, metadata, expired):
    """Why this account cannot take the clip, or None."""
    if expired:
        return "expired"
    if not metadata.has_audio:
        return "no_sound"
    if platform == "instagram":
        return "too_short" if metadata.duration_us < SHORTEST_US else "too_long" if metadata.duration_us > LONGEST_US else None
    if metadata.duration_us > LONGEST_SHORT_US:
        return "too_long"
    pixel = metadata.sample_aspect_ratio.fraction() if metadata.sample_aspect_ratio else 1
    width, height = metadata.width * pixel, metadata.height
    if (metadata.rotation or 0) % 180:
        width, height = height, width
    return "not_vertical" if width > height else None


class ClipPosts:
    def __init__(self, intake: PublishingIntake):
        from app.storage.job_service import JobService
        self.intake, self.repository, self.queue = intake, intake.repository, intake.queue
        self.jobs = JobService(self.repository, settings=self.queue.settings)
        self.jobs.queue.clock = self.queue.clock

    def _clip(self, job_id, output_asset_id):
        """The version of the clip that the results show, and the moment it comes from."""
        from app.storage.clip_output_service import ClipOutputService
        job = self.repository.get_job(job_id)
        output = ClipOutputService(self.jobs).read(job, output_asset_id)
        asset = self.repository.get_asset(output.media_asset_id)
        return job, output, asset

    def _problem(self, platform, output, asset):
        return _problem(platform, asset.metadata, output.expires_us is not None and output.expires_us <= time_us(self.queue.clock()))

    def _moment(self, db, job: Job, output):
        results = self.queue.results(job.id)["render"].data["clips"]
        card = next(card for card in results if card["asset_id"] == output.output_asset_id)
        span = _spans(db, job.id).get(card["clip_number"])
        snapshot = self.repository.get_revision(job.project_id, output.current_revision).snapshot
        for sequence in snapshot.sequences:
            clip = sequence.captured_clip
            if clip and (clip.job_id, clip.output_asset_id) == (job.id, output.output_asset_id):
                sources = [item.source for item in sequence.items if item.source and item.asset_id == clip.source_asset_id]
                if sources:  # An edit can start earlier or end later.
                    begins = _part_start(db, job.id)
                    span = begins + min(source.start_us for source in sources), begins + max(source.end_us for source in sources)
        return card, span, *_source(db, job.id)

    def _next_slot(self, db, owner, platform):
        r, d, a = t.publishing_reservations, t.publishing_deliveries, t.publishing_accounts.c
        now = self.queue.clock()
        account = db.scalar(sa.select(a.account_id).where(a.owner_id == owner, a.platform == platform))
        if account is None:
            return now
        last = db.scalar(sa.select(sa.func.max(sa.func.coalesce(r.c.published_us, r.c.scheduled_us))).select_from(r.join(d)).where(
            r.c.platform == platform, r.c.account_id == account, d.c.state.not_in(CLOSED)))
        due = max(now, from_us(last) + timedelta(hours=1)) if last else now
        room = upload_room(db, PublishingAccount(platform=platform, account_id=account), now, planned=True)
        return room.after(due) if room else due

    def check(self, owner, job_id, output_asset_id, *, youtube=False):
        job, output, asset = self._clip(job_id, output_asset_id)
        with self.repository.engine.connect() as db:
            db.exec_driver_sql("BEGIN")
            _, span, video, source = self._moment(db, job, output)

            def answers(platform):
                similar = similar_posts(db, owner, video, source, span, platform=platform)
                return dict(problem=self._problem(platform, output, asset), similar=similar,
                            similar_version=similar_version(similar), next_slot=self._next_slot(db, owner, platform))
            return ClipPostCheck(state=output.state, media_asset_id=output.media_asset_id, **answers("instagram"),
                                 youtube=ShortPostCheck(**answers("youtube")) if youtube else None)

    def post(self, owner, job_id, output_asset_id, request: ClipPostRequest):
        consent = request.consent
        platforms = [account.platform for account in consent.accounts]
        if isinstance(consent.metadata, tuple):
            raise StoreError("caption_count_mismatch", "Approve one caption for this clip.")
        request_hash = digest({"clip_post": [job_id, output_asset_id], "request": request.model_dump(mode="json")})
        project_id, queue = self.repository.get_job(job_id).project_id, t.publishing_intake
        with self.repository.engine.connect() as db:
            if prior := self._prior(db, owner, project_id, request, request_hash):
                return prior  # The clip itself may have expired since.
        job, output, asset = self._clip(job_id, output_asset_id)
        if output.state != "ready" or output.media_asset_id != request.media_asset_id:
            raise StoreError("clip_changed", "This clip changed. Look at the new version before you post it.", 409)
        for platform in platforms:
            if problem := self._problem(platform, output, asset):
                raise StoreError("clip_not_postable", PROBLEMS.get(problem) or PROBLEMS[platform, problem], 409)
        from app.storage.asset_service import AssetService
        AssetService(self.repository).resolve(asset.id)
        with self.queue.transaction() as db:
            if prior := self._prior(db, owner, project_id, request, request_hash):
                return prior
            self.intake._check_account(db, owner, request)
            card, span, video, source = self._moment(db, job, output)
            for platform in platforms:
                similar = similar_posts(db, owner, video, source, span, platform=platform)
                shown, anyway = request.confirmed(platform)
                if similar_version(similar) == shown and (anyway or not similar):
                    continue
                raise StoreError("moment_already_posted", "This moment was posted or queued before. Check the list and confirm.", 409)
            now_us, revision = time_us(self.queue.clock()), output.current_revision
            named = video if video and ":" not in video else NO_VIDEO
            url = f"https://www.youtube.com/watch?v={named}"
            approval = InstagramQueueRequest(expected_revision=revision, client_id=request.client_id,
                idempotency_key=request.idempotency_key, source_url=url, consent=consent)
            clip = OriginalIdentity(asset_id=asset.id, sha256=asset.sha256, authorized_us=now_us)
            link = AcceptedInstagramLink(approval=approval, original=clip,
                draft=ClipDraft(url=url, max_clips=1, include_captions=output.include_captions))
            sequence = db.execute(queue.insert().values(owner_id=owner, project_id=project_id, revision=revision,
                client_id=request.client_id, key=request.idempotency_key, request_hash=request_hash,
                request=link.model_dump(mode="json"), state="waiting", accepted_us=now_us)).inserted_primary_key[0]
            made = self._submit(db, project_id, revision, sequence, card, asset, platforms,
                                title=request.youtube.title if request.youtube else card["title"])
            db.execute(posts.insert().values(sequence=sequence, job_id=made.id, source_job_id=job.id,
                output_asset_id=output_asset_id, media_asset_id=asset.id, media_sha256=asset.sha256,
                clip_number=card["clip_number"], title=card["title"], video_id=video, source_sha256=source,
                start_us=span and span[0], end_us=span and span[1]))
            save_intent(db, made.id, approval, PublishingInstruction(enabled=True, source_eligible=True,
                destinations=tuple(PublishingDestination(account=account, authorized=True) for account in consent.accounts),
                interval_minutes=consent.interval_minutes, instagram=InstagramBinding(owner_id=owner, sequence=sequence,
                    approved_us=now_us, video_id=named, original=clip, consent=consent)))
            db.execute(queue.update().where(queue.c.sequence == sequence).values(state="promoted", job_id=made.id))
            return receipt(self.intake._owned(db, owner, sequence))

    def _submit(self, db, project_id, revision, sequence, card, asset, platforms, *, title):
        from app.worker.contracts import WorkPlan
        # A Short gets its title from the card of this copy, as in the queue for links.
        plan = WorkPlan(workflow="clip_extraction", stages=["render"], parameters={"post_clip": {
            "asset_id": asset.id, "sha256": asset.sha256, "sequence": sequence,
            "clip_number": card["clip_number"], "title": title, "platforms": platforms}})
        return self.queue.submit(JobRequest(project_id=project_id, revision=revision, kind="clip_extraction",
            client_id="instagram-post", idempotency_key=f"post-{sequence}"), plan, connection=db,
            estimate=self.queue.admission.estimate("clip_extraction", source_duration_us=asset.metadata.duration_us, local_only=True))

    @staticmethod
    def _prior(db, owner, project_id, request, request_hash):
        queue = t.publishing_intake
        row = db.execute(sa.select(queue).where(queue.c.owner_id == owner, queue.c.project_id == project_id,
            queue.c.client_id == request.client_id, queue.c.key == request.idempotency_key)).one_or_none()
        if row is not None and row.request_hash != request_hash:
            raise StoreError("idempotency_conflict", "This queue key already identifies different input.", 409)
        return receipt(row) if row is not None else None
