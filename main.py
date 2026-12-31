"""Local API: persist submissions; the separately started worker executes them."""
from contextlib import asynccontextmanager

from fastapi import FastAPI, Form, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app.api.owner_session import install_owner_sessions
from app.api.publishing import install_publishing
from app.api.uploads import import_slot, offload, receive_upload, upload_body
from app.api.v1 import artifact_response, install_errors, router as project_router
from app.core.capabilities import inspect_capabilities
from app.core.settings import get_settings, initialize_storage
from app.core.failures import failure_scope, record_failure
from app.core.observability import configure_logging, log_event, trace_scope
from app.domain.base import Id, new_id
from app.domain.narration import VOICES
from app.domain.retry import JobRetryRequest
from app.media.assets import safe_id
from app.media.errors import MediaError
from app.publisher.instagram_login import instagram_from_environment
from app.publisher.youtube_data import google_from_environment
from app.domain.drafts import ClipRequest
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.job_service import JobService, submission_identity
from app.storage.publishing_accounts import AccountService
from app.storage.repository import Repository, StoreError
from app.worker.queue import JobQueue
from app.storage.resource_service import ResourceService
from app.worker.workflows import creation_status
from voice_generator import get_voices_list

settings = get_settings()
instagram, publishing_key = instagram_from_environment()
google = google_from_environment()
if google is not None and instagram is None:
    raise ValueError("The YouTube connection shares the Instagram queue settings. Configure those first.")
DOWNLOADS_DIR = str(settings.directory("downloads"))
CLIPS_DIR = str(settings.directory("clips"))
SHORTS_DIR = str(settings.directory("shorts"))
UPLOADS_DIR = str(settings.directory("uploads"))


@asynccontextmanager
async def lifespan(application: FastAPI):
    configure_logging()
    initialized, database = True, None
    application.state.repository = None
    application.state.publishing_accounts = None
    try:
        initialize_storage(settings)
    except OSError:
        initialized = False
    application.state.capabilities = inspect_capabilities(settings)
    application.state.capabilities["storage"]["initialized"] = initialized
    if not initialized:
        application.state.capabilities["local_media_ready"] = False
    if initialized:
        try:
            database = Database(settings.data_dir)
            database.upgrade()
            application.state.repository = Repository(database)
        except Exception as error:
            log_event("storage_startup_failed", cause=type(error).__name__, outcome="failed")
    application.state.capabilities["projects"] = {"available": application.state.repository is not None, "schema_version": 1}
    if instagram is not None and application.state.repository is not None:
        application.state.publishing_accounts = AccountService(application.state.repository,
                                                               {"instagram": instagram, **({"youtube": google} if google else {})},
                                                               key=publishing_key)
    try:
        yield
    finally:
        application.state.publishing_accounts = None
        application.state.repository = None
        if database is not None:
            database.close()


app = FastAPI(title="Clipr API", version="2.0.0", lifespan=lifespan)
app.include_router(project_router)
install_errors(app)
owner_access = install_owner_sessions(app, instagram_enabled=instagram is not None,
                                      youtube_enabled=google is not None)
if instagram is not None:
    if owner_access is None:
        raise ValueError("Instagram connection requires an authenticated HTTPS owner gateway")
    install_publishing(app, None, owner_access, connections_only=True, instagram_queue=settings.instagram_queue_enabled)
app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                   allow_credentials=False, allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def request_trace(request, call_next):
    trace_id = new_id()
    with trace_scope(trace_id), failure_scope(settings.data_dir, settings.failure_details_days):
        try:
            response = await call_next(request)
        except Exception as error:
            record_failure(error, stage="api")
            raise
        response.headers["X-Clipr-Trace-ID"] = trace_id
        return response


def repository(request):
    repo = getattr(request.app.state, "repository", None)
    if repo is None:
        raise StoreError("storage_unavailable", "Project storage is unavailable. Check local diagnostics.", 503)
    return repo


def persist_legacy_output(path, kind, legacy_id, item=0):
    repo = getattr(app.state, "repository", None)
    if repo is None:
        raise StoreError("storage_unavailable", "Artifact storage is unavailable. Check local diagnostics.", 503)
    return AssetService(repo).register_legacy_output(path, kind, legacy_id, item)


def submitted(repo, workflow, parameters, client_id, key, upload=None):
    service = JobService(repo, settings=settings)
    job = service.submit_creation(workflow, parameters, client_id=client_id, idempotency_key=key, upload=upload)
    return creation_status(service.queue, job)


def request_identity(request):
    return submission_identity(request.headers.get("x-clipr-client-id", "local"), request.headers.get("idempotency-key"))


SUBMISSION_HEADERS = {"parameters": [
    {"name": "X-Clipr-Client-ID", "in": "header", "required": False,
     "description": "Persistent local client scope; defaults to local. This is not authentication.",
     "schema": {"type": "string", "pattern": "^[A-Za-z0-9._:-]{1,128}$", "default": "local"}},
    {"name": "Idempotency-Key", "in": "header", "required": False,
     "description": "Save before sending. Repeating the same key/input returns its original job; changed input returns 409. Omission creates a new server key.",
     "schema": {"type": "string", "minLength": 1, "maxLength": 128}},
]}


@app.post("/process", openapi_extra=SUBMISSION_HEADERS)
async def start_clip_extraction(request: ClipRequest, req: Request):
    parameters = {"url": request.youtube_url, **request.model_dump(exclude={"youtube_url"})}
    repo = repository(req)
    client_id, key = request_identity(req)
    return await offload(submitted, repo, "clip_extraction", parameters, client_id, key)


@app.post("/create-short", openapi_extra={**upload_body("background_video", ("template", "topic", "voice")), **SUBMISSION_HEADERS})
async def start_short_creation(req: Request):
    repo = repository(req)
    client_id, key = request_identity(req)
    async with import_slot(app), receive_upload(req, repo.store, file_field="background_video", fields=("template", "topic", "voice")) as upload:
        topic, template = upload.fields.get("topic", "").strip(), upload.fields.get("template", "").strip()
        voice = upload.fields.get("voice", "christopher")
        if not topic or not template:
            raise HTTPException(status_code=400, detail="Topic and template are required")
        if voice not in VOICES:
            raise StoreError("invalid_voice", "Choose an available narration voice.")
        return await offload(submitted, repo, "template_video",
            {"template": template, "topic": topic, "voice": voice}, client_id, key, upload)


@app.post("/script-to-video", openapi_extra=SUBMISSION_HEADERS)
async def start_script_to_video(req: Request, script: str = Form(...), voice: str = Form("christopher")):
    if not script.strip():
        raise HTTPException(status_code=400, detail="Script is required")
    if len(script.split()) < 20:
        raise HTTPException(status_code=400, detail="Script too short — write at least 20 words")
    repo = repository(req)
    if voice not in VOICES:
        raise StoreError("invalid_voice", "Choose an available narration voice.")
    client_id, key = request_identity(req)
    return await offload(submitted, repo, "script_video", {"script": script.strip(), "voice": voice}, client_id, key)


@app.get("/submissions", openapi_extra={"parameters": [SUBMISSION_HEADERS["parameters"][0]]})
def recover_submission(req: Request, key: str):
    service = JobService(repository(req), settings=settings)
    job = service.recover(req.headers.get("x-clipr-client-id", "local"), key)
    return creation_status(service.queue, job)


@app.get("/download/clip/{unique_id}/{clip_number}")
def download_clip(unique_id: str, clip_number: int, req: Request):
    try:
        safe_id(unique_id)
        if not 1 <= clip_number <= 1000:
            raise ValueError("Invalid clip number")
        repo = repository(req)
        asset_id = repo.resolve_alias("clip", unique_id, clip_number)
        return artifact_response(repo, asset_id, f"viral_clip_{clip_number}.mp4")
    except StoreError as error:
        if error.code == "asset_expired":
            raise
        raise HTTPException(status_code=404, detail="Clip not found")
    except (MediaError, ValueError, OSError):
        raise HTTPException(status_code=404, detail="Clip not found")


@app.get("/download/short/{short_id}")
def download_short(short_id: str, req: Request):
    try:
        safe_id(short_id)
        repo = repository(req)
        asset_id = repo.resolve_alias("short", short_id)
        return artifact_response(repo, asset_id, "clipr_short.mp4")
    except StoreError as error:
        if error.code == "asset_expired":
            raise
        raise HTTPException(status_code=404, detail="Short not found")
    except (MediaError, ValueError, OSError):
        raise HTTPException(status_code=404, detail="Short not found")


def local_capabilities(req):
    result = dict(req.app.state.capabilities)
    repo = getattr(req.app.state, "repository", None)
    result["worker"] = JobQueue(repo, settings=settings).status() if repo else {
        "running": False, "worker_count": 0, "max_active_stages": 1, "active_job_id": None, "queued_jobs": 0}
    if repo:
        result["local_limits"] = JobQueue(repo, settings=settings).admission.limits().model_dump(mode="json")
        result["resources"] = ResourceService(repo, settings=settings).status().model_dump(mode="json")
    return result


@app.get("/")
def root():
    return {"message": "Clipr API v2 is running!"}


@app.get("/health")
def health(req: Request):
    report = local_capabilities(req)
    return {"status": "ok" if report["local_media_ready"] else "degraded", "capabilities": report}


@app.get("/capabilities")
def capabilities(req: Request):
    return local_capabilities(req)


@app.get("/status/{job_id}")
def get_status(job_id: str, req: Request):
    repo = repository(req)
    queue = JobQueue(repo, settings=settings)
    try:
        job = queue.get_job(job_id)
    except StoreError as error:
        if error.code == "job_missing":
            raise HTTPException(status_code=404, detail="Job not found")
        raise
    return creation_status(queue, job)


@app.post("/cancel/{job_id}", description="Request durable cancellation for a creation job. Poll its status until processing has stopped.")
def cancel_creation(job_id: Id, req: Request, response: Response):
    queue = JobQueue(repository(req), settings=settings)
    job = queue.cancel(job_id)
    response.status_code = 202 if job.state == "running" else 200
    return creation_status(queue, job)


@app.post("/retry/{job_id}", description="Retry a specific failed creation step within the existing job's bounds and deadline.")
def retry_creation(job_id: Id, body: JobRetryRequest, req: Request, response: Response):
    queue = JobQueue(repository(req), settings=settings)
    job = queue.retry(job_id, body)
    response.status_code = 202 if job.state in {"queued", "running"} else 200
    return creation_status(queue, job)


@app.get("/voices")
def list_voices():
    return get_voices_list()


# Retention runs only in the separate worker, using references and ownership.
if __name__ == "__main__":
    from run import main
    main()
