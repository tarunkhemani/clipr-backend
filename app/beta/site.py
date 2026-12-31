"""Public YouTube clipping surface. The private workspace API is a separate app."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ConfigDict
import sqlalchemy as sa

from app.api.v1 import artifact_response, install_errors
from app.beta.visitors import COOKIE, SESSION_AGE, daily_admission, issue_cookie, signing_key, visitor
from app.core.settings import initialize_storage
from app.domain.base import Id
from app.domain.clip_review import ClipOutputOptions
from app.domain.drafts import ClipRequest
from app.media.youtube import canonical_youtube_url
from app.storage import tables
from app.storage.clip_output_service import ClipOutputService
from app.storage.database import Database
from app.storage.job_service import JobService
from app.storage.repository import Repository, StoreError
from app.worker.workflows import creation_status

WEB = Path(__file__).with_name("web")


def youtube_only(body):
    """Other sites are only for the owner's own app."""
    canonical_youtube_url(body.youtube_url)
    return body.youtube_url


class Submission(ClipRequest):
    model_config = ConfigDict(extra="forbid")
    # Older clients sent a layout choice. Keep their submission replay keys.
    layout: Literal["simple", "arcade"] | None = None
    submission_id: Id


def owned_job(request, job_id):
    owner = visitor(request)
    queue = request.app.state.jobs.queue
    job = queue.get_job(job_id)
    if job.kind != "clip_extraction" or job.client_id != owner:
        raise StoreError("job_missing", "Job not found.", 404)
    return queue, job


def original_asset(repo, job, number):
    if 1 <= number <= 5:
        asset_id = repo.resolve_alias("clip", job.id, number)
        if asset_id in job.artifact_ids:
            return asset_id
    raise StoreError("clip_missing", "Clip not found.", 404)


def public_status(queue, job):
    result = creation_status(queue, job)
    plan = queue.plan_for(job.id)
    original_gameplay = bool(plan.parameters.get("arcade_loop"))
    revision = queue.repository.get_revision(job.project_id) if result["clips"] else None
    outputs = ClipOutputService(JobService(queue.repository, settings=queue.settings))
    clips = []
    for c in result["clips"]:
        if c["asset_id"] not in job.artifact_ids:
            continue
        version = outputs.read(job, c["asset_id"], revision=revision, parameters=plan.parameters)
        url = f"/api/clips/{job.id}/files/{c['clip_number']}"
        if version.export_id:
            url += f"/edits/{version.export_id}"
        clips.append({"number": c["clip_number"], "title": c["title"], "duration": c["duration"],
                      "draft": c.get("selection_method") == "transcript_draft", "url": url,
                      "include_gameplay": version.include_gameplay, "include_captions": version.include_captions,
                      "editable": version.editable, "layout_state": version.state})
    message = result["message"]
    if job.state == "queued" and not queue.status()["running"]:
        message = "Your video is queued. Processing will resume when a worker is available."
    return {"id": job.id, "state": job.state, "stage": result["stage"], "message": message,
            "layout": "arcade" if original_gameplay else "simple", "revision": revision.revision if revision else job.revision,
            "url": plan.parameters["url"], "created_at": job.created_at.isoformat(),
            "progress": result["progress"], "clips": clips}


def create_app(settings, *, per_visitor=3, per_network=12):
    @asynccontextmanager
    async def lifespan(app):
        initialize_storage(settings)
        db = Database(settings.data_dir)
        try:
            db.upgrade()
            app.state.jobs = JobService(Repository(db), settings=settings)
            app.state.signing_key = signing_key(settings.data_dir)
            yield
        finally:
            db.close()

    app = FastAPI(title="Clipr public beta", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    install_errors(app)
    check = daily_admission(per_visitor, per_network)

    @app.middleware("http")
    async def browser_boundary(request, call_next):
        # Same-origin JSON mutations with a custom header. This app never enables CORS.
        if request.method == "POST" and (request.headers.get("x-clipr-request") != "1"
                                         or request.headers.get("sec-fetch-site") == "cross-site"):
            return JSONResponse({"detail": "Open Clipr to submit this request."}, status_code=403)
        if request.method == "POST":
            # Browser fetch sends a known length. Bound buffering before JSON parsing.
            raw = request.headers.get("content-length", "")
            if not raw.isascii() or not raw.isdigit() or len(raw) > 5 or int(raw) > 8192:
                return JSONResponse({"detail": "Send a clipping request of at most 8 KiB."}, status_code=413)
        response = await call_next(request)
        response.headers["Cache-Control"] = "private, no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = ("default-src 'self'; frame-ancestors 'none'; "
                                                       "object-src 'none'; base-uri 'none'; form-action 'self'")
        return response

    @app.get("/")
    def home(request: Request):
        response = FileResponse(WEB / "index.html")
        try:
            visitor(request)
        except StoreError:
            response.set_cookie(COOKIE, issue_cookie(request, request.app.state.signing_key), max_age=SESSION_AGE,
                                secure=True, httponly=True, samesite="lax", path="/")
        return response

    @app.get("/healthz")
    def health(request: Request):
        running = request.app.state.jobs.queue.status()["running"]
        return JSONResponse({"ready": running}, status_code=200 if running else 503)

    @app.get("/type/bebas.ttf")
    def typeface(request: Request):
        return FileResponse(request.app.state.jobs.settings.font_path, media_type="font/ttf")

    @app.get("/type/OFL.txt")
    def font_license():
        return FileResponse(WEB.parents[2] / "fonts" / "OFL.txt", media_type="text/plain")

    @app.get("/api/clips")
    def recent(request: Request):
        owner = visitor(request)
        jobs = request.app.state.jobs
        with jobs.repository.engine.connect() as connection:
            rows = connection.execute(sa.select(tables.job_admissions.c.job_id).join(tables.job_queue,
                tables.job_queue.c.job_id == tables.job_admissions.c.job_id)
                .where(tables.job_admissions.c.client_id == owner, tables.job_queue.c.workflow == "clip_extraction")
                .order_by(tables.job_admissions.c.created_us.desc()).limit(12)).scalars().all()
        return [public_status(jobs.queue, jobs.queue.get_job(job_id)) for job_id in rows]

    @app.post("/api/clips", status_code=202)
    def submit(request: Request, body: Submission):
        owner = visitor(request)
        jobs = request.app.state.jobs
        parameters = {"url": youtube_only(body),
                      **body.model_dump(exclude={"submission_id", "youtube_url", "layout"})}
        if body.layout is not None and body.include_gameplay is not None and (body.layout == "arcade") != body.include_gameplay:
            raise StoreError("invalid_clip_layout", "Choose one layout for these clips.", 422)
        if body.layout == "simple" and body.include_gameplay is None:
            # Historical simple requests shared their hash with an omitted layout.
            prior = jobs.queue.find_submission(owner, "creation", body.submission_id)
            if not prior or "include_gameplay" in jobs.queue.plan_for(prior.id).parameters:
                parameters["include_gameplay"] = False
        job = jobs.submit_creation("clip_extraction", parameters, client_id=owner, idempotency_key=body.submission_id,
                                   arcade_split=body.layout == "arcade", check_visitor_limit=check)
        return public_status(jobs.queue, job)

    @app.get("/api/clips/{job_id}")
    def status(request: Request, job_id: Id):
        return public_status(*owned_job(request, job_id))

    @app.post("/api/clips/{job_id}/cancel")
    def cancel(request: Request, job_id: Id):
        queue, job = owned_job(request, job_id)
        return public_status(queue, queue.cancel(job.id))

    @app.post("/api/clips/{job_id}/files/{number}/layout")
    def change_layout(request: Request, job_id: Id, number: int, body: ClipOutputOptions):
        queue, job = owned_job(request, job_id)
        repo = queue.repository
        asset_id = original_asset(repo, job, number)
        ClipOutputService(request.app.state.jobs).change(job, asset_id, body)
        return public_status(queue, job)

    @app.get("/api/clips/{job_id}/files/{number}")
    def media(request: Request, job_id: Id, number: int, download: bool = False):
        queue, job = owned_job(request, job_id)
        repo = queue.repository
        return artifact_response(repo, original_asset(repo, job, number), f"clipr-{number}.mp4", inline=not download)

    @app.get("/api/clips/{job_id}/files/{number}/edits/{export_id}")
    def edited_media(request: Request, job_id: Id, number: int, export_id: Id, download: bool = False):
        queue, job = owned_job(request, job_id)
        repo = queue.repository
        original = original_asset(repo, job, number)
        record = repo.get_export(export_id)
        if record.project_id != job.project_id or record.kind != "export" or not any(
            seq.id == record.sequence_id and seq.captured_clip and seq.captured_clip.job_id == job.id
            and seq.captured_clip.output_asset_id == original for seq in repo.get_revision(job.project_id, record.revision).snapshot.sequences
        ):
            raise StoreError("clip_missing", "Clip not found.", 404)
        return artifact_response(repo, record.asset_id, f"clipr-{number}.mp4", inline=not download)

    app.mount("/static", StaticFiles(directory=WEB / "static"), name="static")
    return app
