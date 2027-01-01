from dataclasses import replace
import logging
import time
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import Field
from sqlalchemy.exc import SQLAlchemyError

from app.domain.base import ClientId, Id, PositiveInt, Versioned
from app.domain.submissions import JobUsage, LocalLimits
from app.domain.execution import ExecutionUsage, ResourceStatus
from app.domain.retention import AssetLifecycle, RetentionStatus
from app.domain.drafts import DraftSave, ProjectCreationRequest, ProjectWorkspace
from app.domain.export import ExportSpec
from app.domain.retry import JobRetryRequest
from app.domain.records import (Asset, AssetReference, CaptionSidecarFormat, ErrorResponse, Export, Job, JobEvent, Provenance,
                                JobKind, JobRequest, Project, ProjectCreate, ProjectRevision, ProjectUpdate, RevisionSave)
from app.media.errors import MediaError
from app.media.import_limits import ImportLimits
from app.media.youtube import canonical_source_link, video_length
from app.storage.asset_service import AssetService, MAX_IMPORT_BYTES
from app.storage.repository import StoreError
from app.api.uploads import import_slot, offload, receive_upload, upload_body
from app.core.settings import Settings, get_settings
from app.domain.proxy import AnalysisProxy, ProxySpec
from app.storage.proxy_service import ProxyService
from app.domain.speech import SpeechAnalysis, TranscriptionRequest
from app.storage.speech_service import SpeechService
from app.domain.narration import Narration, NarrationRequest
from app.storage.narration_service import NarrationService
from app.domain.preview import DRAFT_MAX_SIDE, PreviewRequest
from app.domain.playback import PlaybackManifest, PlaybackRequest
from app.domain.framing import FramingSave, FramingWorkspace
from app.domain.clip_review import ClipOutput, ClipOutputOptions, ClipReview, ClipReviewEdit, ClipReviewFrames, ClipReviewSave
from app.storage.playback_service import PlaybackService
from app.storage.framing_service import FramingService
from app.storage.clip_review_service import ClipReviewService
from app.storage.clip_output_service import ClipOutputService
from app.storage.preview_service import PreviewService
from app.storage.job_service import JobService
from app.storage.project_summaries import ProjectSummary, project_summaries
from app.worker.queue import JobQueue
from app.storage.resource_service import ResourceService
from app.storage.retention_service import RetentionService
from app.storage.draft_service import DraftService
from app.api.artifacts import LeasedFileResponse

ERROR_EXAMPLES = {
    "stale_save": {"summary": "Reload current edits, then merge and retry", "value": {"schema_version": 1,
        "error": {"code": "revision_conflict", "stage": "storage", "message": "Newer edits exist. Reload before saving.", "retryable": False, "trace_id": "example"}, "current_revision": 3}},
    "missing_asset": {"summary": "Reimport the missing source", "value": {"schema_version": 1,
        "error": {"code": "asset_missing", "stage": "storage", "message": "Asset not found.", "retryable": False, "trace_id": "example"}, "current_revision": None}},
}
router = APIRouter(prefix="/api/v1", responses={
    404: {"model": ErrorResponse, "content": {"application/json": {"examples": {"missing": ERROR_EXAMPLES["missing_asset"]}}}},
    409: {"model": ErrorResponse, "content": {"application/json": {"examples": {"recovery": ERROR_EXAMPLES["stale_save"]}}}},
    410: {"model": ErrorResponse, "description": "File expired under the local retention policy; reimport as a new asset."},
    413: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse},
})


def repository(request: Request):
    result = getattr(request.app.state, "repository", None)
    if result is None:
        raise StoreError("storage_unavailable", "Project storage is unavailable. Check local diagnostics.", 503)
    return result


Repo = Annotated[object, Depends(repository)]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0)]


class VersionedCapabilities(Versioned):
    publishing_simulation: bool = Field(default=False, exclude_if=lambda enabled: not enabled)
    instagram_queue: bool = Field(default=False, exclude_if=lambda enabled: not enabled)
    instagram_public_posting: bool = Field(default=False, exclude_if=lambda enabled: not enabled)
    post_finished_clips: bool = Field(default=False, exclude_if=lambda enabled: not enabled)
    links_off: list[Literal["twitch", "kick"]] = Field(default=[], exclude_if=lambda sites: not sites,
        description="Sites whose links are switched off on this server.")
    projects: bool
    project_drafts: bool = False
    style_clips: bool = Field(default=False, exclude_if=lambda enabled: not enabled)
    asset_upload: bool
    durable_jobs: bool = False
    idempotent_submissions: bool = False
    usage_reporting: bool = False
    execution_limits: bool = False
    worker_retention: bool = False
    file_expiry: bool = False
    download_protection: bool = False
    worker_required: bool = True
    worker_running: bool = False
    max_active_stages: int = 1
    job_cancellation: bool = False
    job_retry: bool = False
    preview_render: bool = False
    preview_modes: list[str] = Field(default_factory=lambda: ["draft", "exact"])
    draft_preview_max_side: int = DRAFT_MAX_SIDE
    export_render: bool = False
    url_import: bool = False
    max_import_bytes: int = MAX_IMPORT_BYTES
    max_youtube_bytes: int = Settings.youtube_max_bytes
    max_import_duration_seconds: int = 7200
    import_timeout_seconds: int = 600
    youtube_download_timeout_seconds: int = Settings.youtube_download_timeout_seconds
    youtube_download_idle_seconds: int = Settings.youtube_download_idle_seconds
    youtube_validation_timeout_seconds: int = Settings.youtube_validation_timeout_seconds
    max_concurrent_imports: int = 2
    max_concurrent_renders: int = 1
    max_concurrent_provider_calls: int = 2
    youtube_cookies_configured: bool = False
    url_import_live_verified: bool = False
    analysis_proxies: bool = False
    normalized_transcription: bool = False
    chunked_transcription: bool = False
    transcription_live_verified: bool = False
    script_alignment: bool = False
    narration_live_verified: bool = False
    time_unit: str = "microseconds"
    historical_media: str = "Explicit upload/import only; no automatic discovery"


EXAMPLE_JOB = {"schema_version": 1, "id": "a" * 32, "project_id": "b" * 32, "revision": 2,
    "kind": "export", "sequence_id": "c" * 32, "idempotency_key": "render-r2", "input_hash": "d" * 64,
    "stages": [], "created_at": "2026-11-15T12:00:00Z", "updated_at": "2026-11-15T12:01:00Z"}
EXAMPLE_FAILURE = {"code": "render_failed", "stage": "render", "message": "One requested output failed.",
                   "retryable": True, "trace_id": "example"}
JOB_EXAMPLES = {
    "success": {"value": {**EXAMPLE_JOB, "state": "completed", "artifact_ids": ["e" * 32], "errors": []}},
    "partial": {"value": {**EXAMPLE_JOB, "state": "partial", "artifact_ids": ["e" * 32], "errors": [EXAMPLE_FAILURE]}},
    "failure": {"value": {**EXAMPLE_JOB, "state": "failed", "artifact_ids": [], "errors": [EXAMPLE_FAILURE]}},
}


@router.get("/capabilities", response_model=VersionedCapabilities, tags=["capabilities"])
def capabilities(request: Request):
    ready = getattr(request.app.state, "repository", None) is not None
    settings = get_settings()
    worker = JobQueue(request.app.state.repository).status() if ready else {"running": False}
    instagram_queue = (ready and bool(getattr(request.app.state, "instagram_queue_access", None))
                       and request.app.state.repository.database.instagram_queue_controls_ready)
    return VersionedCapabilities(projects=ready, project_drafts=ready, asset_upload=ready, url_import=ready, analysis_proxies=ready, normalized_transcription=ready, chunked_transcription=ready, script_alignment=ready, preview_render=ready,
        style_clips=ready and settings.style_clips_enabled, links_off=list(settings.links_off),
        publishing_simulation=ready and getattr(request.app.state, "publishing_simulation", False),
        instagram_queue=instagram_queue, instagram_public_posting=instagram_queue and settings.instagram_public_posting,
        post_finished_clips=instagram_queue and settings.post_finished_clips and request.app.state.repository.database.clip_posts_ready,
        durable_jobs=ready, idempotent_submissions=ready, usage_reporting=ready, execution_limits=ready, export_render=ready, worker_running=worker["running"], job_cancellation=ready, job_retry=ready,
        worker_retention=ready and settings.retention_enabled, file_expiry=ready, download_protection=ready,
        max_import_bytes=settings.import_max_bytes, max_youtube_bytes=settings.youtube_max_bytes,
        max_import_duration_seconds=settings.import_max_duration_seconds,
        import_timeout_seconds=settings.import_timeout_seconds, youtube_download_timeout_seconds=settings.youtube_download_timeout_seconds,
        youtube_download_idle_seconds=settings.youtube_download_idle_seconds, youtube_validation_timeout_seconds=settings.youtube_validation_timeout_seconds,
        max_concurrent_imports=settings.import_concurrency,
        max_concurrent_renders=settings.render_concurrency, max_concurrent_provider_calls=settings.provider_concurrency,
        youtube_cookies_configured=settings.cookie_file is not None)


@router.post("/projects", response_model=Project, status_code=201, tags=["projects"])
def create_project(body: ProjectCreate, repo: Repo, request: Request):
    if "idempotency-key" in request.headers:
        return DraftService(repo).create(body, request.headers.get("x-clipr-client-id", "local"), request.headers["idempotency-key"])
    return repo.create_project(body)


@router.get("/projects", response_model=list[Project], tags=["projects"])
def list_projects(repo: Repo, include_archived: bool = False, limit: Limit = 100, offset: Offset = 0):
    return repo.list_projects(include_archived=include_archived, limit=limit, offset=offset)


@router.get("/project-summaries", response_model=list[ProjectSummary], tags=["projects"],
            description="Projects for the list: shown under the title of their video when nobody named them, with the state of the newest job.")
def list_project_summaries(repo: Repo, archived: bool = False, limit: Limit = 100, offset: Offset = 0):
    return project_summaries(repo, archived=archived, limit=limit, offset=offset)


@router.get("/project-summaries/{project_id}", response_model=ProjectSummary, tags=["projects"])
def get_project_summary(project_id: Id, repo: Repo):
    repo.get_project(project_id)
    return project_summaries(repo, project_id=project_id)[0]


@router.get("/projects/{project_id}", response_model=Project, tags=["projects"])
def get_project(project_id: Id, repo: Repo):
    return repo.get_project(project_id)


@router.get("/projects/{project_id}/draft", response_model=ProjectWorkspace, tags=["drafts"])
def get_project_draft(project_id: Id, repo: Repo):
    return DraftService(repo).get(project_id)


@router.put("/projects/{project_id}/draft", response_model=ProjectWorkspace, tags=["drafts"],
            description="Save input against the current project revision. Repeating the same save_id/input returns its original receipt. 409 leaves saved and unsynced edits intact.")
def save_project_draft(project_id: Id, body: DraftSave, repo: Repo):
    return DraftService(repo).save(project_id, body)


@router.post("/projects/{project_id}/creations", response_model=Job, status_code=202, tags=["jobs"],
             description="Submit the saved creation draft. The job captures an immutable revision and uses a project-scoped recovery key.")
def submit_project_creation(project_id: Id, body: ProjectCreationRequest, repo: Repo, request: Request):
    owner = None
    if body.publishing and body.publishing.enabled:
        access = getattr(request.app.state, "publishing_access", None)
        if access is None:
            raise StoreError("publishing_unavailable", "Publishing is not enabled on this server.", 403)
        owner = access.owner(request).owner_id
    simulate = getattr(request.app.state, "publishing_simulation", False)
    if body.publishing and body.publishing.simulation and not simulate:
        raise StoreError("publishing_unavailable", "This server does not run the publishing simulation.", 403)
    return JobService(repo, publishing_owner=owner, publishing_simulation=simulate).submit_saved_creation(project_id, body)


@router.patch("/projects/{project_id}", response_model=Project, tags=["projects"])
def update_project(project_id: Id, body: ProjectUpdate, repo: Repo):
    repo.save(project_id, body.expected_revision, name=body.name, archived=body.archived)
    return repo.get_project(project_id)


@router.delete("/projects/{project_id}", response_model=Project, tags=["projects"], description="Archive a project. Revisions, exports and source assets remain intact; PATCH can restore it.")
def archive_project(project_id: Id, expected_revision: Annotated[int, Query(gt=0)], repo: Repo):
    repo.save(project_id, expected_revision, archived=True)
    return repo.get_project(project_id)


@router.get("/projects/{project_id}/revisions", response_model=list[ProjectRevision], tags=["revisions"])
def list_revisions(project_id: Id, repo: Repo, limit: Limit = 100, offset: Offset = 0):
    return repo.list_revisions(project_id, limit=limit, offset=offset)


@router.get("/projects/{project_id}/revisions/current", response_model=ProjectRevision, tags=["revisions"])
def current_revision(project_id: Id, repo: Repo):
    return repo.get_revision(project_id)


@router.get("/projects/{project_id}/revisions/{revision}", response_model=ProjectRevision, tags=["revisions"])
def get_revision(project_id: Id, revision: int, repo: Repo):
    return repo.get_revision(project_id, revision)


@router.post("/projects/{project_id}/revisions", response_model=ProjectRevision, status_code=201, tags=["revisions"],
             description="Save a complete edit snapshot against expected_revision. 409 preserves both saved edits and the unsaved client snapshot; reload/merge before retrying.")
def save_revision(project_id: Id, body: RevisionSave, repo: Repo):
    return repo.save(project_id, body.expected_revision, body.snapshot, restore_from_revision=body.restore_from_revision)


@router.post("/projects/{project_id}/assets", response_model=ProjectRevision, status_code=201, tags=["assets"])
def attach_asset(project_id: Id, body: AssetReference, repo: Repo):
    return repo.save(project_id, body.expected_revision, add_asset=body.asset_id)


@router.post("/assets/import", response_model=Asset, status_code=201, tags=["assets"],
             description="Bounded import of local or historical media. Filenames are optional metadata; content determines the format. Original bytes are preserved.", openapi_extra=upload_body())
@router.post("/assets/upload", response_model=Asset, status_code=201, tags=["assets"], openapi_extra=upload_body())
async def upload_asset(request: Request, repo: Repo):
    async with import_slot(request.app), receive_upload(request, repo.store) as upload:
        return await offload(AssetService(repo).import_owned, upload.attempt, upload.path, upload.filename,
                             limits=upload.limits, started=upload.started)


async def receive_clip_source(request, repo, *, source_identity=None):
    limits = ImportLimits.configured(youtube=True)
    async with import_slot(request.app, operation="youtube_import"), receive_upload(request, repo.store, limits=limits) as upload:
        name = upload.filename.replace("\\", "/").rsplit("/", 1)[-1][:255] if upload.filename else None
        provenance = Provenance(origin="upload", original_name=name, source_identity=source_identity)
        return await offload(AssetService(repo).import_owned, upload.attempt, upload.path, require_video=True,
                             provenance=provenance, started=time.monotonic(),
                             limits=replace(limits, timeout_seconds=get_settings().youtube_validation_timeout_seconds))


@router.post("/assets/clip-source", response_model=Asset, status_code=201, tags=["assets"],
             description="Upload a video for clip extraction using the source-video transfer and validation limits.",
             openapi_extra=upload_body())
async def upload_clip_source(request: Request, repo: Repo):
    return await receive_clip_source(request, repo)


@router.post("/jobs/{job_id}/source-upload", response_model=Asset, status_code=201, tags=["jobs"],
             description="Supply the original video for a failed link import. Submit its asset ID with the failed job ID to resume automatic clip selection.",
             openapi_extra=upload_body())
async def upload_job_source(job_id: Id, request: Request, repo: Repo):
    job = repo.get_job(job_id)
    plan = JobQueue(repo).plan_for(job_id)
    if (job.kind != "clip_extraction" or job.state != "failed" or not plan or not plan.parameters.get("url")
            or not any(stage.name == "import" and stage.state == "failed" for stage in job.stages)):
        raise StoreError("clip_source_job_mismatch", "Choose a clip job whose video download failed.", 409)
    return await receive_clip_source(request, repo, source_identity=plan.parameters["url"])


class YouTubeImport(Versioned):
    url: str = Field(min_length=1, max_length=2048)


@router.post("/assets/youtube", response_model=Asset, status_code=201, tags=["assets"],
             description="Import one YouTube video or recorded Twitch or Kick stream after metadata preflight, with bounded bytes, duration, disk use and elapsed time. Network availability is not guaranteed.")
async def import_youtube(body: YouTubeImport, request: Request, repo: Repo):
    url = canonical_source_link(body.url)
    async with import_slot(request.app, operation="youtube_import"):
        return await offload(AssetService(repo).import_youtube, url)


class VideoLength(Versioned):
    duration_seconds: PositiveInt | None = Field(description="None when the site does not say, as for a live stream.")
    live: bool = Field(description="The stream runs, will come, or is still processed by the site.")
    title: str | None


@router.post("/video-length", response_model=VideoLength, tags=["assets"],
             description="Ask how long a linked video is, without downloading it. Pages use it to offer a part of a long video. A failure does not mean that a job would fail.")
def get_video_length(body: YouTubeImport, repo: Repo):
    return VideoLength(**video_length(repo, body.url))


@router.get("/assets/{asset_id}", response_model=Asset, tags=["assets"])
def get_asset(asset_id: Id, repo: Repo):
    return repo.get_asset(asset_id)


@router.get("/assets/{asset_id}/retention", response_model=AssetLifecycle, tags=["assets"])
def asset_retention(asset_id: Id, repo: Repo):
    return RetentionService(repo).asset_lifecycle(asset_id)


@router.get("/retention", response_model=RetentionStatus, tags=["capabilities"])
def retention_status(repo: Repo):
    return RetentionService(repo).status()


@router.post("/assets/{asset_id}/proxies", response_model=AnalysisProxy, status_code=201, tags=["assets"],
             description="Prepare or reuse a validated analysis proxy and frame map. Source assets and edit revisions remain immutable.")
async def create_proxy(asset_id: Id, body: ProxySpec, request: Request, repo: Repo):
    async with import_slot(request.app):
        return await offload(ProxyService(repo).create, asset_id, body)


@router.get("/assets/{asset_id}/proxies", response_model=list[AnalysisProxy], tags=["assets"])
def list_proxies(asset_id: Id, repo: Repo, limit: Limit = 100, offset: Offset = 0):
    return repo.list_proxies(asset_id, limit=limit, offset=offset)


@router.get("/proxies/{proxy_id}", response_model=AnalysisProxy, tags=["assets"])
def get_proxy(proxy_id: Id, repo: Repo):
    return ProxyService(repo).resolve(proxy_id)


@router.post("/assets/{asset_id}/transcriptions", response_model=SpeechAnalysis, status_code=201, tags=["transcription"],
             description="Transcribe bounded overlapping source chunks and reuse validated results. Inspect outcome and coverage: partial/failed results identify gaps; no_audio/no_speech are distinct. Combined results link individually readable chunk records and raw bodies. Durable jobs follow in P05.")
def create_transcription(asset_id: Id, body: TranscriptionRequest, repo: Repo):
    return SpeechService(repo).create(asset_id, body)


@router.get("/assets/{asset_id}/transcriptions", response_model=list[SpeechAnalysis], tags=["transcription"])
def list_transcriptions(asset_id: Id, repo: Repo, limit: Limit = 100, offset: Offset = 0):
    return repo.list_speech_analyses(asset_id, limit=limit, offset=offset)


@router.get("/transcriptions/{analysis_id}", response_model=SpeechAnalysis, tags=["transcription"])
def get_transcription(analysis_id: Id, repo: Repo):
    return SpeechService(repo).resolve(analysis_id)


@router.post("/narrations", response_model=Narration, status_code=201, tags=["narration"],
             description="Generate narration for supplied approved text/occurrences. Retain raw TTS timing separately and preserve script wording/IDs. Inspect aligned/coarse/failed; live voice availability and word accuracy remain unverified.")
def create_narration(body: NarrationRequest, repo: Repo):
    return NarrationService(repo).create(body)


@router.get("/narrations/{narration_id}", response_model=Narration, tags=["narration"])
def get_narration(narration_id: Id, repo: Repo):
    return NarrationService(repo).resolve(narration_id)


def artifact_response(repo, asset_id, filename=None, *, inline=False, job_id=None, export_id=None):
    retention = RetentionService(repo)
    lease_id = retention.acquire_download(asset_id, job_id=job_id, export_id=export_id)
    try:
        asset, path = AssetService(repo).resolve(asset_id)
        return LeasedFileResponse(path, media_type=asset.media_type, filename=filename or f"clipr-{asset.id}{path.suffix}",
            content_disposition_type="inline" if inline else "attachment",
            headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff", "ETag": f'"{asset.sha256}"'},
            retention=retention, lease_id=lease_id)
    except BaseException:
        retention.release_download(lease_id)
        raise


@router.get("/assets/{asset_id}/content", tags=["assets"], response_class=FileResponse,
            description="Read validated content. Set inline=true for a player; downloads default to attachment. Both retain byte ranges and renewable download protection.")
def asset_content(asset_id: Id, repo: Repo, inline: bool = False, job_id: Id | None = None):
    return artifact_response(repo, asset_id, inline=inline, job_id=job_id)


@router.get("/projects/{project_id}/jobs", response_model=list[Job], tags=["jobs"])
def list_jobs(project_id: Id, repo: Repo, limit: Limit = 100, offset: Offset = 0,
              kind: JobKind | None = None, sequence_id: Id | None = None):
    return repo.list_jobs(project_id, limit=limit, offset=offset, kind=kind, sequence_id=sequence_id)


@router.get("/jobs/{job_id}", response_model=Job, tags=["jobs"], responses={200: {"content": {"application/json": {"examples": JOB_EXAMPLES}}}})
def get_job(job_id: Id, repo: Repo):
    return JobQueue(repo).get_job(job_id)


@router.get("/jobs/{job_id}/outputs/{asset_id}/playback", response_model=PlaybackManifest, tags=["playback"],
            description="Read output-bound source/sequence clocks, timed text and any saved clean preview. No provider or render work is started.")
def get_output_playback(job_id: Id, asset_id: Id, revision: Annotated[int, Query(gt=0)], repo: Repo):
    return PlaybackService(repo).read(job_id, asset_id, revision)


@router.get("/jobs/{job_id}/outputs/{asset_id}/framing", response_model=FramingWorkspace, tags=["framing"])
def get_output_framing(job_id: Id, asset_id: Id, revision: Annotated[int, Query(gt=0)], cut_id: Id, repo: Repo,
                       edit_revision: Annotated[int | None, Query(gt=0)] = None):
    return FramingService(repo).read(job_id, asset_id, revision, cut_id, edit_revision=edit_revision)


@router.get("/jobs/{job_id}/outputs/{asset_id}/options", response_model=ClipOutput, tags=["clips"])
def get_clip_output(job_id: Id, asset_id: Id, repo: Repo):
    return ClipOutputService(JobService(repo)).read(repo.get_job(job_id), asset_id)


@router.post("/jobs/{job_id}/outputs/{asset_id}/options", response_model=ClipOutput, tags=["clips"])
async def change_clip_output(job_id: Id, asset_id: Id, body: ClipOutputOptions, repo: Repo):
    return await offload(ClipOutputService(JobService(repo)).change, repo.get_job(job_id), asset_id, body)


@router.get("/jobs/{job_id}/clip-review", response_model=ClipReview, tags=["clips"])
def get_clip_review(job_id: Id, revision: Annotated[int, Query(gt=0)], repo: Repo, output_asset_id: Id | None = None):
    return ClipReviewService(repo).read(job_id, revision, output_asset_id)


@router.post("/jobs/{job_id}/clip-review", response_model=ClipReview, tags=["clips"])
async def save_clip_review(job_id: Id, body: ClipReviewSave, repo: Repo):
    return await offload(ClipReviewService(repo).save, job_id, body)


@router.post("/jobs/{job_id}/clip-review/sequence", response_model=ClipReview, tags=["clips"])
async def save_reviewed_sequence(job_id: Id, body: ClipReviewEdit, repo: Repo):
    return await offload(ClipReviewService(repo).edit, job_id, body)


@router.get("/jobs/{job_id}/clip-review/frames", response_model=ClipReviewFrames, tags=["clips"])
async def get_reviewed_frame_bounds(job_id: Id, revision: Annotated[int, Query(gt=0)],
                                    at_us: Annotated[int, Query(ge=0, le=9_007_199_254_740_991)],
                                    repo: Repo, output_asset_id: Id | None = None):
    return await offload(ClipReviewService(repo).frames, job_id, revision, output_asset_id, at_us)


@router.post("/jobs/{job_id}/outputs/{asset_id}/framing", response_model=FramingWorkspace, tags=["framing"],
             description="Save one captured shot in a new revision; null override resets that shot. Save IDs recover lost replies without overwriting newer edits.")
async def save_output_framing(job_id: Id, asset_id: Id, body: FramingSave, repo: Repo,
                              client_id: Annotated[ClientId, Header(alias="X-Clipr-Client-ID")] = "local"):
    return await offload(FramingService(repo).save, job_id, asset_id, body, client_id=client_id)


@router.post("/jobs/{job_id}/outputs/{asset_id}/playback", response_model=PlaybackManifest, tags=["playback"],
            description="Prepare or reuse a clean draft and thumbnails from saved render decisions. Clips with protected screen results also get a captioned draft using the saved caption placement.")
async def prepare_output_playback(job_id: Id, asset_id: Id, body: PlaybackRequest, repo: Repo):
    return await offload(PlaybackService(repo).prepare, job_id, asset_id, body.revision)




def submission_client(body, client_id):
    if client_id is None:
        return body
    if "client_id" in body.model_fields_set and body.client_id != client_id:
        raise StoreError("client_id_conflict", "The request and header must identify the same local client.")
    return body.model_copy(update={"client_id": client_id})


@router.post("/jobs", response_model=Job, status_code=202, tags=["jobs"],
             description="Queue revision-bound source transcription, preview or export. Processing runs in the separately started local worker.")
def create_job(body: JobRequest, repo: Repo, client_id: Annotated[ClientId | None, Header(alias="X-Clipr-Client-ID")] = None):
    return JobService(repo).submit(submission_client(body, client_id))


@router.get("/submissions", response_model=Job, tags=["jobs"],
            description="Recover an accepted submission by client/key and optional project scope, without uploading or starting another job.")
def recover_submission(repo: Repo, key: str, project_id: Id | None = None,
                       client_id: Annotated[ClientId, Header(alias="X-Clipr-Client-ID")] = "local"):
    return JobService(repo).recover(client_id, key, project_id=project_id)


@router.get("/jobs/{job_id}/usage", response_model=JobUsage, tags=["jobs"],
            description="Admission estimates, observed provider calls and reported cost. Missing prices and interrupted remote outcomes remain explicit.")
def job_usage(job_id: Id, repo: Repo):
    return JobQueue(repo).usage(job_id)


@router.get("/limits", response_model=LocalLimits, tags=["capabilities"])
def local_limits(repo: Repo):
    return JobQueue(repo).admission.limits()


@router.get("/resources", response_model=ResourceStatus, tags=["capabilities"])
def execution_resources(repo: Repo):
    return ResourceService(repo).status()


@router.get("/executions/{execution_id}", response_model=ExecutionUsage, tags=["jobs"])
def execution_usage(execution_id: Id, repo: Repo):
    return ResourceService(repo).usage(execution_id)


@router.get("/jobs/{job_id}/events", response_model=list[JobEvent], tags=["jobs"],
            description="Ordered durable stage events. Resume after the last received event ID.")
def job_events(job_id: Id, repo: Repo, after: Annotated[int, Query(ge=0)] = 0, limit: Limit = 100):
    return JobQueue(repo).events(job_id, after=after, limit=limit)


@router.post("/jobs/{job_id}/cancel", response_model=Job, tags=["jobs"], responses={202: {"model": Job}},
             description="Cancel queued work immediately, or durably request a running worker to stop. A running response retains capacity until in-flight transports and subprocesses have unwound. Repeated requests return the same job; completed work and observed remote use remain preserved.")
def cancel_job(job_id: Id, repo: Repo, response: Response):
    job = JobQueue(repo).cancel(job_id)
    response.status_code = 202 if job.state == "running" else 200
    return job


@router.post("/jobs/{job_id}/retry", response_model=Job, tags=["jobs"], responses={202: {"model": Job}},
             description="Retry the identified failed attempt within its original deadline and attempt limit. Duplicate requests recover the same action even after another failure. Completed stages and measured provider use are preserved; cancelled jobs and permanent failures cannot be retried.")
def retry_job(job_id: Id, body: JobRetryRequest, repo: Repo, response: Response):
    job = JobQueue(repo).retry(job_id, body)
    response.status_code = 202 if job.state in {"queued", "running"} else 200
    return job


class RenderRequest(Versioned):
    revision: PositiveInt
    sequence_id: Id
    idempotency_key: str = Field(min_length=1, max_length=128)
    client_id: ClientId = "local"
    export_spec: ExportSpec | None = None


@router.post("/projects/{project_id}/previews", response_model=Export, status_code=201, tags=["exports"],
             responses={429: {"model": ErrorResponse, "description": "Another local preview is rendering; retry later."}})
async def preview(project_id: Id, body: PreviewRequest, repo: Repo):
    return await offload(PreviewService(repo).create, project_id, body)


@router.post("/projects/{project_id}/exports", response_model=Job, status_code=202, tags=["exports"])
def render(project_id: Id, body: RenderRequest, repo: Repo, client_id: Annotated[ClientId | None, Header(alias="X-Clipr-Client-ID")] = None):
    body = submission_client(body, client_id)
    return JobService(repo).submit(JobRequest(project_id=project_id, revision=body.revision,
        kind="export", sequence_id=body.sequence_id, idempotency_key=body.idempotency_key, client_id=body.client_id, export_spec=body.export_spec))


@router.get("/projects/{project_id}/exports", response_model=list[Export], tags=["exports"])
def list_exports(project_id: Id, repo: Repo, limit: Limit = 100, offset: Offset = 0):
    return repo.list_exports(project_id, limit=limit, offset=offset)


@router.get("/exports/{export_id}", response_model=Export, tags=["exports"])
def get_export(export_id: Id, repo: Repo):
    return repo.get_export(export_id)


@router.get("/exports/{export_id}/content", response_class=FileResponse, tags=["exports"])
def export_content(export_id: Id, repo: Repo, inline: bool = False):
    export = repo.get_export(export_id)
    return artifact_response(repo, export.asset_id, f"clipr-r{export.revision}-{export.id}.mp4", inline=inline, export_id=export.id)


@router.get("/exports/{export_id}/captions/{format}", response_class=FileResponse, tags=["exports"])
def export_captions(export_id: Id, format: CaptionSidecarFormat, repo: Repo):
    export = repo.get_export(export_id)
    if export.caption_sidecars is None:
        raise StoreError("export_captions_missing", "There is no caption file for this export.", 404)
    asset_id = getattr(export.caption_sidecars, format)
    return artifact_response(repo, asset_id, f"clipr-r{export.revision}-{export.id}.{format}", export_id=export.id)


def install_errors(application):
    @application.exception_handler(MediaError)
    async def media_error(request, error):
        from app.core.failures import chain, record_failure
        from app.core.observability import log_event
        if getattr(error, "status", 422) >= 500 or any(getattr(item, "diagnostics", "") for item in chain(error)):
            record_failure(error, stage=error.stage)
        log_event("api_operation_failed", trace_id=error.trace_id, stage=error.stage, code=error.code, outcome="failed")
        body = ErrorResponse(error=error.public(), current_revision=getattr(error, "current_revision", None))
        return JSONResponse(status_code=getattr(error, "status", 422), content=body.model_dump(mode="json"))

    @application.exception_handler(SQLAlchemyError)
    @application.exception_handler(OSError)
    async def storage_failure(request, error):
        detail = MediaError("storage_unavailable", "Local storage could not complete this operation. Check diagnostics before retrying.", stage="storage", retryable=True)
        from app.core.failures import record_failure
        from app.core.observability import log_event
        record_failure(error, stage=detail.stage, trace_id=detail.trace_id)
        log_event("api_storage_failed", trace_id=detail.trace_id, stage=detail.stage, code=detail.code,
                  cause=type(error).__name__, outcome="failed")
        return JSONResponse(status_code=503, content=ErrorResponse(error=detail.public()).model_dump(mode="json"))

    @application.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        if not request.url.path.startswith("/api/v1/"):
            from fastapi.exception_handlers import request_validation_exception_handler
            return await request_validation_exception_handler(request, error)
        # Pydantic errors can echo input values; expose locations/types, never media paths/secrets.
        fields = ", ".join(".".join(map(str, e["loc"])) for e in error.errors()[:5])
        detail = MediaError("invalid_request", f"Invalid request fields: {fields}.", stage="validation")
        from app.core.observability import log_event
        log_event("api_validation_failed", trace_id=detail.trace_id, stage=detail.stage, code=detail.code, outcome="failed")
        return JSONResponse(status_code=422, content=ErrorResponse(error=detail.public()).model_dump(mode="json"))
