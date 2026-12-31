"""What the list of projects shows. A project without a name of its own is shown under the title of its video.

The title is looked up, never saved. So it cannot collide with a draft that is open, and older projects get it too.
"""
from pathlib import PurePath
from typing import Literal

import sqlalchemy as sa

from app.core.settings import get_settings
from app.domain.records import Project
from app.storage import tables as t

# The names Clipr gives by itself. Anything else was typed by somebody.
GIVEN_NAMES = ("Untitled clips", "Untitled short", "Untitled script video", "Imported video clips")
NAMED_AFTER_VIDEO = {"Untitled clips", "Imported video clips"}
CREATIONS = ("clip_extraction", "template_video", "script_video")
MAX_NAME = 120  # As in the page's name field.


class ProjectSummary(Project):
    title: str
    video_url: str | None = None
    job_state: Literal["queued", "running", "completed", "partial", "failed", "cancelled"] | None = None
    clips: int = 0


def _short(text):
    return text if len(text) <= MAX_NAME else text[:MAX_NAME - 1].rstrip() + "…"


def _newest_jobs(repository, connection, project_ids):
    jobs, queue = t.jobs, t.job_queue
    record, parameters = jobs.c.record, queue.c.payload["parameters"]
    ranked = sa.select(jobs.c.id, jobs.c.project_id, record["state"].as_string().label("state"),
                       sa.func.json_array_length(record, "$.artifact_ids").label("clips"), queue.c.workflow,
                       parameters["url"].as_string().label("url"), parameters["source_asset_id"].as_string().label("source"),
                       sa.func.row_number().over(partition_by=jobs.c.project_id, order_by=(
                           record["created_at"].as_string().desc(), jobs.c.id.desc())).label("place")).join(
        queue, queue.c.job_id == jobs.c.id).where(jobs.c.project_id.in_(project_ids), queue.c.workflow.in_(CREATIONS))
    if repository.database.clip_posts_ready:
        ranked = ranked.where(jobs.c.id.not_in(sa.select(t.clip_posts.c.job_id)))
    ranked = ranked.subquery()
    return {row.project_id: row for row in connection.execute(sa.select(ranked).where(ranked.c.place == 1))}


def _video_title(connection, job):
    """What YouTube called the video of this job, else the name of the uploaded file."""
    video = t.job_queue.c.results["import"]["data"]["video"]["title"].as_string()

    def newest(*which):
        return connection.scalar(sa.select(video).where(*which, video.is_not(None)).order_by(t.job_queue.c.enqueued_us.desc()).limit(1))
    title = newest(t.job_queue.c.job_id == job.id)
    if not title and job.url:  # The same link in an earlier job.
        same = sa.select(t.job_queue.c.job_id).where(t.job_queue.c.payload["parameters"]["url"].as_string() == job.url)
        title = newest(t.job_queue.c.job_id.in_(same.scalar_subquery()))
    if not title and job.source:
        name = connection.scalar(sa.select(t.assets.c.record["provenance"]["original_name"].as_string()).where(t.assets.c.id == job.source))
        title = name and PurePath(name.replace("\\", "/")).stem
    return (title or "").strip()


def _draft_url(connection, project_id):
    drafts = t.project_drafts
    return connection.scalar(sa.select(drafts.c.record["draft"]["url"].as_string()).where(
        drafts.c.project_id == project_id).order_by(drafts.c.revision.desc()).limit(1))


def project_summaries(repository, *, project_id=None, archived=False, limit=100, offset=0):
    record = t.projects.c.record
    query = sa.select(record).order_by(record["updated_at"].as_string().desc(), t.projects.c.id.desc()).limit(limit).offset(offset)
    if project_id is not None:
        query = query.where(t.projects.c.id == project_id)
    else:
        # Opening "Clip extractor" makes a project. One that nobody typed anything into is not worth listing.
        unused = sa.and_(t.projects.c.current_revision == 1, record["name"].as_string().in_(GIVEN_NAMES),
                         ~sa.exists().where(t.jobs.c.project_id == t.projects.c.id))
        query = query.where(record["archived"].as_boolean() == archived, ~unused)
    after_video = get_settings().name_projects_after_video
    with repository.engine.connect() as connection:
        projects = [Project.model_validate(value) for value in connection.execute(query).scalars()]
        jobs = _newest_jobs(repository, connection, [project.id for project in projects])
        found = []
        for project in projects:
            job, title, url = jobs.get(project.id), "", None
            if project.name in NAMED_AFTER_VIDEO:
                title = _video_title(connection, job) if job and after_video else ""
                if not title:
                    url = (job.url if job else None) or _draft_url(connection, project.id) or None
            found.append(ProjectSummary(**project.model_dump(), title=_short(title) if title else project.name, video_url=url,
                job_state=job.state if job else None, clips=job.clips if job and job.workflow == "clip_extraction" else 0))
        return found
