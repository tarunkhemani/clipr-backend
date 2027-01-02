"""What YouTube's refusals say about the next upload, read from the saved attempts."""
from datetime import timedelta

import sqlalchemy as sa

from app.domain.publishing import UPLOAD_WINDOW, UploadRoom
from app.storage import tables as t
from app.storage.publishing_staging import TERMINAL_DELIVERIES
from app.storage.resource_service import time_us
from app.storage.retention_service import from_us

# YouTube publishes no number for the channel limit and may raise it, so a learned one is forgotten again.
REMEMBERED = timedelta(days=7)
UNKNOWN_WAIT = timedelta(hours=6)
a, r, u = t.publishing_attempts, t.publishing_reservations, t.publishing_uploads


def _on(account):
    return sa.and_(r.c.platform == account.platform, r.c.account_id == account.account_id)


def _uploads(connection, account, now):
    """When each video of the last 24 hours had reached YouTube. Cancelled and refused ones were uploaded too."""
    arrived = a.c.record["response"].as_string().in_(("processing", "private_ready"))
    at = sa.func.coalesce(sa.func.min(sa.case((arrived, a.c.finished_us))), sa.func.max(a.c.finished_us))
    rows = connection.scalars(sa.select(at).select_from(a.join(u, u.c.delivery_id == a.c.delivery_id)
        .join(r, r.c.delivery_id == a.c.delivery_id)).where(_on(account), u.c.video_id.is_not(None),
            a.c.record["action"].as_string() == "prepare", a.c.finished_us.is_not(None))
        .group_by(a.c.delivery_id).having(at > time_us(now - UPLOAD_WINDOW)).order_by(at)).all()
    return [from_us(value) for value in rows]


def upload_room(connection, account, now, *, planned=False):
    """The room that is left on a channel, or None while YouTube has refused nothing for a week.

    With `planned` the waiting Shorts take their place too.
    """
    if account.platform != "youtube":
        return None
    kind = a.c.record["limit"].as_string()
    refusals = connection.execute(sa.select(kind.label("kind"), a.c.record["uploads"].as_integer().label("uploads"),
        a.c.record["wait_until_us"].as_integer().label("wait_until_us")).select_from(a.join(r, r.c.delivery_id == a.c.delivery_id))
        .where(_on(account), a.c.finished_us > time_us(now - REMEMBERED),
               # An older version saved only that there was a limit.
               sa.or_(kind.is_not(None), a.c.record["response"].as_string() == "quota_exhausted"))).all()
    if not refusals:
        return None
    # A lower number only means that the owner uploaded videos as well. They leave the 24 hours like the others.
    learned = max((row.uploads or 0 for row in refusals if row.kind == "channel"), default=0)
    times = _uploads(connection, account, now)
    if planned:
        d = t.publishing_deliveries
        waiting = connection.scalars(sa.select(r.c.scheduled_us).select_from(r.join(d).outerjoin(u, u.c.delivery_id == d.c.id))
            .where(_on(account), d.c.state.not_in(TERMINAL_DELIVERIES), u.c.video_id.is_(None))).all()
        times += [from_us(value) for value in waiting]
    return UploadRoom(times, limit=learned or None, opens=from_us(max((row.wait_until_us or 0 for row in refusals))) or None)


def refusal(connection, account, reply, now):
    """What to save about a refusal: which limit it was, how many uploads went through before it, and how long to wait."""
    uploads = _uploads(connection, account, now)
    if reply.limit == "channel":
        until = uploads[0] + UPLOAD_WINDOW if uploads else now + UNKNOWN_WAIT
    elif reply.limit == "project":
        # Google starts its day at midnight in California, which is 08:00 UTC in winter and 07:00 in summer.
        until = now.replace(hour=8, minute=5, second=0, microsecond=0)
        until += timedelta(days=until <= now)
    else:
        until = now + timedelta(seconds=reply.retry_after_seconds)
    return dict(limit=reply.limit, uploads=len(uploads), wait_until_us=time_us(until))
