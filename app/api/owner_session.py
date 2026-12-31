"""Issue short-lived publishing sessions behind the authenticated owner gateway."""
from hmac import compare_digest
import os
import re
import secrets
from time import time
from urllib.parse import urlsplit

from cryptography.fernet import Fernet, InvalidToken
from fastapi import Request, Response
from starlette.datastructures import Headers

from app.api.instagram_setup import setup_page
from app.api.publishing import PREFIX, PRIVATE, PublishingAccess
from app.storage.publishing_accounts import OwnerSession, denied


COOKIE = "__Host-clipr-publishing"
GATEWAY_HEADER = "x-clipr-owner-gateway"
SESSION_SECONDS = 30 * 60
TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")


class OwnerGateway:
    def __init__(self, app, *, sessions):
        self.app = app
        self.sessions = sessions

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"].startswith(PREFIX + "/"):
            headers = Headers(scope=scope)
            proofs = headers.getlist(GATEWAY_HEADER)
            if (len(proofs) == 1 and compare_digest(proofs[0].encode("latin-1"), self.sessions.gateway_token)
                    and headers.getlist("host") == [urlsplit(self.sessions.access.origin).netloc]
                    and headers.getlist("x-forwarded-proto") == ["https"]):
                # The API's Docker peer need not be on Uvicorn's trusted proxy list.
                scope = dict(scope, scheme="https", clipr_owner_gateway=self.sessions)
        await self.app(scope, receive, send)


class OwnerSessions:
    def __init__(self, *, origin, gateway_token, session_key, clock=time):
        if not TOKEN.fullmatch(gateway_token):
            raise ValueError("Invalid owner gateway token")
        self.gateway_token = gateway_token.encode("ascii")
        self.cipher = Fernet(session_key)
        self.clock = clock
        self.access = PublishingAccess(origin=origin, owner_id="owner", authenticate=self.authenticate)

    def _behind_gateway(self, request):
        return request.scope.get("clipr_owner_gateway") is self

    def authenticate(self, request):
        if not self._behind_gateway(request):
            return None
        try:
            session_id = self.cipher.decrypt_at_time(
                request.cookies.get(COOKIE, "").encode(), ttl=SESSION_SECONDS, current_time=int(self.clock()))
        except InvalidToken:
            return None
        return OwnerSession(self.access.owner_id, session_id.decode("ascii"))

    def issue(self, request: Request):
        if (not self._behind_gateway(request)
                or request.headers.getlist("origin") != [self.access.origin]):
            raise denied()
        response = Response(status_code=204, headers=PRIVATE)
        if self.authenticate(request) is None:
            token = self.cipher.encrypt_at_time(secrets.token_urlsafe(32).encode(), int(self.clock()))
            response.set_cookie(COOKIE, token.decode("ascii"), max_age=SESSION_SECONDS, path="/",
                                secure=True, httponly=True, samesite="lax")
        return response

    def instagram_setup(self, request: Request):
        if not self._behind_gateway(request):
            raise denied()
        return setup_page()

    def youtube_setup(self, request: Request):
        if not self._behind_gateway(request):
            raise denied()
        return setup_page("youtube")


def install_owner_sessions(app, *, clock=time, instagram_enabled=False, youtube_enabled=False):
    gateway_token = os.environ.get("CLIPR_OWNER_GATEWAY_TOKEN", "")
    session_key = os.environ.get("CLIPR_OWNER_SESSION_KEY", "")
    origin = os.environ.get("CLIPR_OWNER_ORIGIN", "")
    if not any((gateway_token, session_key, origin)):
        return None
    sessions = OwnerSessions(origin=origin, gateway_token=gateway_token, session_key=session_key, clock=clock)
    app.add_middleware(OwnerGateway, sessions=sessions)
    app.add_api_route(PREFIX + "/session", sessions.issue, methods=["POST"], include_in_schema=False)
    if instagram_enabled:
        app.add_api_route(PREFIX + "/instagram/setup", sessions.instagram_setup, methods=["GET"],
                          include_in_schema=False)
    if youtube_enabled:
        app.add_api_route(PREFIX + "/youtube/setup", sessions.youtube_setup, methods=["GET"], include_in_schema=False)
    return sessions.access
