"""Opt-in owner routes. Never infer a session from a client ID or a proxy header."""
from urllib.parse import parse_qs, urlsplit

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import Field, StrictBool
from starlette.datastructures import MutableHeaders

from app.domain.base import Contract, Digest, Id
from app.storage.publishing_accounts import OwnerSession, denied
from app.storage.publishing_dashboard import DeliveryChange, PublishingDashboard
from app.storage.publishing_originals import attach_original
from app.storage.repository import StoreError

PREFIX = "/api/v1/publishing"
PRIVATE = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}


class Original(Contract):
    asset_id: Id
    rights_confirmed: StrictBool
    url: str | None = Field(default=None, max_length=2048)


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


def install_publishing(app, service, access, *, simulation=False, connections_only=False):
    """Only install with a server-verified owner session and approved provider clients."""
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

    if not connections_only:
        @router.post("/originals")
        def attach(body: Original, request: Request):
            return attach_original(request.app.state.repository, access.owner(request).owner_id, **body.model_dump())

    def redirect_uri(platform):
        return f"{access.origin}{PREFIX}/{platform}/callback"

    def start_authorization(request, platform):
        session = access.owner(request)
        return account_service(request).start(session, platform, redirect_uri(platform))

    if connections_only:
        @router.post("/instagram/authorization")
        def instagram_authorization(request: Request):
            return {"url": start_authorization(request, "instagram")}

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
