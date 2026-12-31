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
    with trace_scope(trace_id):
        response = await call_next(request)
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

# import os
# import shutil
# import asyncio
# import uuid
# from fastapi import FastAPI, HTTPException, BackgroundTasks
# from fastapi.middleware.cors import CORSMiddleware
# from fastapi.responses import FileResponse
# from pydantic import BaseModel
# from dotenv import load_dotenv

# from downloader import download_video, cleanup_file
# from transcriber import transcribe_audio
# from analyzer import find_viral_clips
# from clipper import process_all_clips

# load_dotenv()

# app = FastAPI(title="Clipr API", version="1.0.0")

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# jobs: dict = {}

# DOWNLOADS_DIR = "downloads"
# CLIPS_DIR = "clips"
# os.makedirs(DOWNLOADS_DIR, exist_ok=True)
# os.makedirs(CLIPS_DIR, exist_ok=True)


# class ProcessRequest(BaseModel):
#     youtube_url: str


# async def process_video_job(job_id: str, youtube_url: str):
#     video_path = None

#     try:
#         jobs[job_id].update({
#             "status": "processing",
#             "progress": 10,
#             "message": "Downloading video from YouTube...",
#         })

#         loop = asyncio.get_event_loop()
#         video_info = await loop.run_in_executor(
#             None, download_video, youtube_url, DOWNLOADS_DIR
#         )
#         video_path = video_info["video_path"]
#         unique_id = video_info["unique_id"]
#         duration = video_info["duration"]

#         jobs[job_id].update({
#             "progress": 30,
#             "message": f"Downloaded. Now transcribing audio...",
#         })

#         segments = await loop.run_in_executor(
#             None, transcribe_audio, video_path
#         )

#         jobs[job_id].update({
#             "progress": 55,
#             "message": f"Transcribed. Finding viral moments with AI...",
#         })

#         viral_clips = await loop.run_in_executor(
#             None, find_viral_clips, segments, duration
#         )

#         if not viral_clips:
#             raise ValueError("No viral clips found in this video. Try a different video.")

#         jobs[job_id].update({
#             "progress": 70,
#             "message": f"Found {len(viral_clips)} viral clips! Processing video...",
#         })

#         clip_output_dir = os.path.join(CLIPS_DIR, unique_id)
#         processed = await loop.run_in_executor(
#             None,
#             process_all_clips,
#             video_path,
#             viral_clips,
#             segments,
#             clip_output_dir,
#             unique_id,
#             True,
#         )

#         result_clips = []
#         for clip in processed:
#             if clip["status"] == "success":
#                 result_clips.append({
#                     "clip_number": clip["clip_number"],
#                     "title": clip["title"],
#                     "hook": clip["hook"],
#                     "why_viral": clip["why_viral"],
#                     "viral_score": clip["viral_score"],
#                     "duration": clip["duration"],
#                     "download_url": f"/download/{unique_id}/{clip['clip_number']}",
#                 })

#         jobs[job_id].update({
#             "status": "done",
#             "progress": 100,
#             "message": f"Done! {len(result_clips)} clips ready.",
#             "clips": result_clips,
#         })

#     except Exception as e:
#         jobs[job_id].update({
#             "status": "error",
#             "progress": 0,
#             "message": "Something went wrong.",
#             "error": str(e),
#         })

#     finally:
#         if video_path and os.path.exists(video_path):
#             cleanup_file(video_path)


# @app.get("/")
# def root():
#     return {"message": "Clipr API is running!"}


# @app.post("/process")
# async def start_processing(request: ProcessRequest, background_tasks: BackgroundTasks):
#     url = request.youtube_url.strip()
#     if not url:
#         raise HTTPException(status_code=400, detail="YouTube URL is required")
#     if "youtube.com" not in url and "youtu.be" not in url:
#         raise HTTPException(status_code=400, detail="Please provide a valid YouTube URL")

#     job_id = str(uuid.uuid4())[:12]
#     jobs[job_id] = {
#         "job_id": job_id,
#         "status": "pending",
#         "progress": 0,
#         "message": "Starting...",
#         "clips": [],
#         "error": "",
#     }

#     background_tasks.add_task(process_video_job, job_id, url)
#     return jobs[job_id]


# @app.get("/status/{job_id}")
# def get_status(job_id: str):
#     if job_id not in jobs:
#         raise HTTPException(status_code=404, detail="Job not found")
#     return jobs[job_id]


# @app.get("/download/{unique_id}/{clip_number}")
# def download_clip(unique_id: str, clip_number: int):
#     clip_path = os.path.join(CLIPS_DIR, unique_id, f"{unique_id}_clip{clip_number}.mp4")
#     if not os.path.exists(clip_path):
#         raise HTTPException(status_code=404, detail="Clip not found or expired")
#     return FileResponse(
#         path=clip_path,
#         media_type="video/mp4",
#         filename=f"viral_clip_{clip_number}.mp4",
#     )


# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
