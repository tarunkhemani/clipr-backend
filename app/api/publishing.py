"""Opt-in owner routes. Never infer a session from a client ID or a proxy header."""
from typing import Annotated
from urllib.parse import parse_qs, urlsplit

from fastapi import APIRouter, Depends, Path, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import Field, StrictBool
from starlette.datastructures import MutableHeaders

from app.api.v1 import repository
from app.domain.base import ClientId, Contract, Digest, Id
from app.domain.drafts import InstagramQueueReceipt, InstagramQueueRequest
from app.storage.clip_posts import ClipPostCheck, ClipPostRequest, ClipPosts
from app.storage.instagram_queue_dashboard import InstagramQueueDashboard, InstagramQueueStatus, ReelAnswer, ReelCaptionChange, ReelQueueChange
from app.storage.publishing_accounts import OwnerSession, denied
from app.storage.publishing_dashboard import DeliveryChange, PublishingDashboard
from app.storage.publishing_intake import PublishingIntake
from app.storage.publishing_originals import attach_original, withdraw_original
from app.storage.repository import StoreError
from app.worker.queue import JobQueue

PREFIX = "/api/v1/publishing"
PRIVATE = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}


class Original(Contract):
    asset_id: Id
    rights_confirmed: StrictBool
    url: str | None = Field(default=None, max_length=2048)


class QueueRecovery(Contract):
    client_id: ClientId
    idempotency_key: str = Field(min_length=1, max_length=128)


queue_router = APIRouter(prefix=PREFIX, tags=["Instagram queue"])
QueueNumber = Annotated[int, Path(ge=1, le=2_147_483_647)]


def queue_owner(request: Request):
    return request.app.state.instagram_queue_access.owner(request).owner_id


def intake(request: Request):
    repo = repository(request)
    if not repo.database.publishing_intake_ready:
        raise StoreError("storage_unavailable", "Publishing queue storage is unavailable.", 503)
    return PublishingIntake(JobQueue(repo))


@queue_router.post("/projects/{project_id}/queue", status_code=202, response_model=InstagramQueueReceipt)
def enqueue(project_id: Id, body: InstagramQueueRequest, owner_id: str = Depends(queue_owner),
            service: PublishingIntake = Depends(intake)):
    return service.enqueue_instagram(owner_id, project_id, body)


@queue_router.post("/projects/{project_id}/queue/recover", response_model=InstagramQueueReceipt)
def recover(project_id: Id, body: QueueRecovery, owner_id: str = Depends(queue_owner),
            service: PublishingIntake = Depends(intake)):
    return service.recover_instagram(owner_id, project_id, body.client_id, body.idempotency_key)


def clip_posts(service: PublishingIntake = Depends(intake)):
    if not service.queue.settings.post_finished_clips or not service.repository.database.clip_posts_ready:
        raise StoreError("clip_posts_disabled", "Posting finished clips is switched off on this server.", 404)
    return ClipPosts(service)


@queue_router.get("/clips/{job_id}/{asset_id}", response_model=ClipPostCheck)
def check_clip(job_id: Id, asset_id: Id, owner_id: str = Depends(queue_owner), posts: ClipPosts = Depends(clip_posts)):
    return posts.check(owner_id, job_id, asset_id)


@queue_router.get("/clips/{job_id}/{asset_id}/accounts", response_model=ClipPostCheck)
def check_clip_accounts(job_id: Id, asset_id: Id, owner_id: str = Depends(queue_owner), posts: ClipPosts = Depends(clip_posts)):
    """Also answers for YouTube. An older page does not know that part, so it has its own address."""
    return posts.check(owner_id, job_id, asset_id, youtube=True)


@queue_router.post("/clips/{job_id}/{asset_id}", status_code=202, response_model=InstagramQueueReceipt)
def post_clip(job_id: Id, asset_id: Id, body: ClipPostRequest, owner_id: str = Depends(queue_owner),
              posts: ClipPosts = Depends(clip_posts)):
    return posts.post(owner_id, job_id, asset_id, body)


def instagram_dashboard(service: PublishingIntake = Depends(intake)):
    if not service.repository.database.instagram_queue_controls_ready:
        raise StoreError("storage_unavailable", "Queue controls are unavailable.", 503)
    return InstagramQueueDashboard(service, clock=service.queue.clock)


@queue_router.get("/overview", response_model=list[InstagramQueueStatus])
def overview(owner_id: str = Depends(queue_owner), dashboard: InstagramQueueDashboard = Depends(instagram_dashboard)):
    return dashboard.overview(owner_id)


@queue_router.get("/overview/before/{before}", response_model=list[InstagramQueueStatus])
def overview_before(before: QueueNumber, owner_id: str = Depends(queue_owner),
                    dashboard: InstagramQueueDashboard = Depends(instagram_dashboard)):
    return dashboard.overview(owner_id, before=before)


@queue_router.post("/queue/{sequence}/reels", status_code=204)
def change_reels(sequence: QueueNumber, body: ReelQueueChange, owner_id: str = Depends(queue_owner),
                 dashboard: InstagramQueueDashboard = Depends(instagram_dashboard)):
    dashboard.change(owner_id, sequence, body.action)
    return Response(status_code=204)


@queue_router.post("/queue/{sequence}/reels/{delivery_id}", status_code=204)
def edit_reel(sequence: QueueNumber, delivery_id: Digest, body: ReelCaptionChange,
              owner_id: str = Depends(queue_owner), dashboard: InstagramQueueDashboard = Depends(instagram_dashboard)):
    dashboard.edit(owner_id, sequence, delivery_id, body)
    return Response(status_code=204)


@queue_router.post("/queue/{sequence}/reels/{delivery_id}/answer", status_code=204)
def answer_reel(sequence: QueueNumber, delivery_id: Digest, body: ReelAnswer,
                owner_id: str = Depends(queue_owner), dashboard: InstagramQueueDashboard = Depends(instagram_dashboard)):
    dashboard.answer(owner_id, sequence, delivery_id, body)
    return Response(status_code=204)


@queue_router.get("/queue", response_model=list[InstagramQueueReceipt])
def entries(owner_id: str = Depends(queue_owner), service: PublishingIntake = Depends(intake)):
    return service.list_instagram(owner_id)


@queue_router.get("/queue/before/{before}", response_model=list[InstagramQueueReceipt])
def earlier_entries(before: QueueNumber, owner_id: str = Depends(queue_owner),
                    service: PublishingIntake = Depends(intake)):
    return service.list_instagram(owner_id, before=before)


@queue_router.get("/queue/{sequence}", response_model=InstagramQueueReceipt)
def entry(sequence: QueueNumber, owner_id: str = Depends(queue_owner), service: PublishingIntake = Depends(intake)):
    return service.get(owner_id, sequence, instagram_only=True)


@queue_router.post("/queue/{sequence}/original", response_model=InstagramQueueReceipt)
def attach_to_entry(sequence: QueueNumber, body: Original, owner_id: str = Depends(queue_owner),
                    service: PublishingIntake = Depends(intake)):
    return service.attach_instagram(owner_id, sequence, **body.model_dump())


@queue_router.delete("/queue/{sequence}", response_model=InstagramQueueReceipt)
def cancel_entry(sequence: QueueNumber, owner_id: str = Depends(queue_owner), service: PublishingIntake = Depends(intake)):
    return service.cancel(owner_id, sequence, instagram_only=True)


@queue_router.post("/originals")
def declare(body: Original, owner_id: str = Depends(queue_owner), service: PublishingIntake = Depends(intake)):
    return attach_original(service.repository, owner_id, **body.model_dump())


@queue_router.delete("/originals/{asset_id}", status_code=204)
def withdraw(asset_id: Id, owner_id: str = Depends(queue_owner), service: PublishingIntake = Depends(intake)):
    with service.queue.transaction() as connection:
        withdraw_original(connection, owner_id, asset_id)
    return Response(status_code=204)


class PrivateCallback:
    """Remove the query before access logging, including rejected callbacks."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith(PREFIX + "/"):
            return await self.app(scope, receive, send)
        query = scope["query_string"]
        scope["query_string"] = b""
        if scope["path"].endswith("/callback") and len(query) <= 8192:
            scope["publishing_query"] = query

        async def private_send(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = PRIVATE["Cache-Control"]
                headers.setdefault("Referrer-Policy", PRIVATE["Referrer-Policy"])
            await send(message)

        await self.app(scope, receive, private_send)


class PublishingAccess:
    def __init__(self, *, origin, owner_id, authenticate):
        url = urlsplit(origin)
        if (not owner_id or url.scheme != "https" or not url.hostname or url.username is not None
                or origin != "https://" + url.netloc):
            raise ValueError("Require an owner and exact HTTPS origin")
        self.origin, self.owner_id, self.authenticate = origin, owner_id, authenticate

    def owner(self, request):
        session = self.authenticate(request)
        if (not isinstance(session, OwnerSession) or session.owner_id != self.owner_id or not session.session_id
                or str(request.base_url) != self.origin + "/"
                or (request.method != "GET" and request.headers.getlist("origin") != [self.origin])):
            raise denied()
        return session


def install_publishing(app, service, access, *, simulation=False, connections_only=False, instagram_queue=False):
    """Only install with a server-verified owner session and approved provider clients."""
    if simulation and instagram_queue:
        raise ValueError("Install the Instagram queue in a separate workspace from publishing simulation")
    if instagram_queue:
        app.state.instagram_queue_access = access
        app.include_router(queue_router)
    if not connections_only:
        app.state.publishing_access = access
        app.state.publishing_simulation = simulation
    app.add_middleware(PrivateCallback)
    router = APIRouter(prefix=PREFIX, include_in_schema=not connections_only)

    def account_service(request):
        instance = service if service is not None else getattr(request.app.state, "publishing_accounts", None)
        if instance is None:
            raise StoreError("storage_unavailable", "Publishing account storage is unavailable.", 503)
        return instance

    if simulation:
        def dashboard(request):
            return PublishingDashboard(request.app.state.repository, access.owner(request).owner_id)

        @router.get("/jobs/{job_id}")
        def status(job_id: Id, request: Request):
            return dashboard(request).status(job_id)

        @router.post("/jobs/{job_id}/{delivery_id}")
        def change(job_id: Id, delivery_id: Digest, body: DeliveryChange, request: Request):
            return dashboard(request).change(job_id, delivery_id, body)

    @router.get("/accounts")
    def identities(request: Request):
        owner = access.owner(request)
        return account_service(request).identities(owner.owner_id)

    if not connections_only and not instagram_queue:
        @router.post("/originals")
        def attach(body: Original, request: Request):
            owner = access.owner(request)
            return attach_original(repository(request), owner.owner_id, **body.model_dump())

    def redirect_uri(platform):
        return f"{access.origin}{PREFIX}/{platform}/callback"

    def start_authorization(request, platform):
        session = access.owner(request)
        return account_service(request).start(session, platform, redirect_uri(platform))

    if connections_only:
        @router.post("/{platform}/authorization")
        def authorization(platform: str, request: Request):
            return {"url": start_authorization(request, platform)}

    @router.post("/{platform}/connect")
    def connect(platform: str, request: Request):
        url = start_authorization(request, platform)
        return RedirectResponse(url, status_code=303)

    @router.get("/{platform}/callback")
    def callback(platform: str, request: Request):
        session = access.owner(request)
        if (str(request.url) != redirect_uri(platform)
                or request.scope["raw_path"] != request.url.path.encode()):
            raise denied()
        try:
            query = parse_qs(request.scope.pop("publishing_query", b"").decode("ascii"),
                             keep_blank_values=True, max_num_fields=20, strict_parsing=True)
        except ValueError:
            raise denied() from None
        if (any(len(values) != 1 for values in query.values()) or "state" not in query
                or {"redirect_uri", "redirect", "next"} & query.keys()):
            raise denied()
        code = None if "error" in query else query.get("code", [None])[0]
        service = account_service(request)
        revoked = service.finish(session, platform, redirect_uri(platform), query["state"][0], code)
        if not revoked:
            return JSONResponse({"manual_revocation_required": [platform],
                                 "accounts": service.identities(session.owner_id)})
        return RedirectResponse(PREFIX + "/accounts", status_code=303)

    @router.delete("/{platform}/connection")
    def disconnect(platform: str, request: Request):
        owner = access.owner(request)
        return account_service(request).remove(owner.owner_id, platform, enabled_only=connections_only)

    if not connections_only:
        @router.delete("/data")
        def delete_connections_and_originals(request: Request):
            owner = access.owner(request)
            return account_service(request).remove(owner.owner_id)

    app.include_router(router)
