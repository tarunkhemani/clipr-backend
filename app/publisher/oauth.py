"""Shared grant storage and the original offline authorization-code clients."""
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from urllib.parse import urlencode
from typing import Callable, Protocol

from pydantic import AwareDatetime, Field

from app.domain.base import Contract, utc_now
from app.domain.publishing_delivery import ProviderId


SCOPES = {
    # Making a private upload public needs videos.update, which the upload-only scope refuses.
    "youtube": ("https://www.googleapis.com/auth/youtube.force-ssl",),
    "instagram": ("instagram_business_basic", "instagram_business_content_publish"),
}


class InstagramBusiness(Contract):
    app_id: ProviderId
    config_id: ProviderId
    business_id: ProviderId


class Grant(Contract):
    account_id: ProviderId
    display_name: str = Field(min_length=1, max_length=200)
    access_token: str = Field(min_length=1, repr=False)
    refresh_token: str | None = Field(default=None, min_length=1, repr=False)
    expires_at: AwareDatetime | None
    instagram_business: InstagramBusiness | None = None


class Transport(Protocol):
    """Injected by offline tests. Return parsed successes only, never follow redirects."""
    def __call__(self, method: str, url: str, *, data=None, params=None, bearer=None) -> dict: ...


@dataclass(frozen=True)
class OAuthClient:
    platform: str
    client_id: str
    secret: str = field(repr=False)
    request: Transport = field(repr=False)
    clock: Callable[[], datetime] = utc_now

    def authorize(self, redirect, state):
        fields = dict(client_id=self.client_id, redirect_uri=redirect, state=state, response_type="code")
        if self.platform == "youtube":
            endpoint = "https://accounts.google.com/o/oauth2/v2/auth"
            fields.update(scope=" ".join(SCOPES[self.platform]), access_type="offline", prompt="consent")
        else:
            endpoint = "https://www.instagram.com/oauth/authorize"
            fields.update(scope=",".join(SCOPES[self.platform]))
        return endpoint + "?" + urlencode(fields)

    def exchange(self, code, redirect):
        data = dict(client_id=self.client_id, client_secret=self.secret, redirect_uri=redirect,
                    code=code, grant_type="authorization_code")
        if self.platform == "youtube":
            return self._google(data)
        short = self.request("POST", "https://api.instagram.com/oauth/access_token", data=data)
        permissions = short["permissions"]
        if isinstance(permissions, str):
            permissions = permissions.split(",")
        if set(permissions) != set(SCOPES["instagram"]):
            raise ValueError()
        tokens = self.request("GET", "https://graph.instagram.com/access_token", params={
            "grant_type": "ig_exchange_token", "client_secret": self.secret, "access_token": short["access_token"]})
        return self._instagram(tokens, str(short["user_id"]))

    def refresh(self, grant):
        if self.platform == "youtube":
            return self._google(dict(client_id=self.client_id, client_secret=self.secret,
                grant_type="refresh_token", refresh_token=grant.refresh_token), previous=grant)
        tokens = self.request("GET", "https://graph.instagram.com/refresh_access_token",
            params={"grant_type": "ig_refresh_token", "access_token": grant.access_token})
        return self._instagram(tokens, grant.account_id)

    def usable_grant(self, grant, now):
        if grant.instagram_business or grant.expires_at is None:
            raise ValueError()
        margin = timedelta(days=7) if self.platform == "instagram" else timedelta(minutes=5)
        if grant.expires_at > now + margin:
            return grant
        if self.platform == "instagram" and grant.expires_at <= now:
            raise ValueError()
        renewed = self.refresh(grant)
        if renewed.expires_at <= now + margin:
            raise ValueError()
        return renewed

    def _google(self, data, previous=None):
        tokens = self.request("POST", "https://oauth2.googleapis.com/token", data=data)
        if not previous or "scope" in tokens:
            if set(tokens["scope"].split()) != set(SCOPES["youtube"]):
                raise ValueError()
        refresh = tokens.get("refresh_token") or (previous and previous.refresh_token)
        if not refresh:
            raise ValueError()
        channel, = self.request("GET", "https://www.googleapis.com/youtube/v3/channels",
            params={"part": "snippet", "mine": "true"}, bearer=tokens["access_token"])["items"]
        return Grant(account_id=channel["id"], display_name=channel["snippet"]["title"],
            access_token=tokens["access_token"], refresh_token=refresh,
            expires_at=self.clock() + timedelta(seconds=tokens["expires_in"]))

    def _instagram(self, tokens, expected):
        user = self.request("GET", "https://graph.instagram.com/me",
            params={"fields": "user_id,username,account_type"}, bearer=tokens["access_token"])
        if str(user["user_id"]) != expected or user["account_type"] not in ("BUSINESS", "MEDIA_CREATOR", "CREATOR"):
            raise ValueError()
        return Grant(account_id=expected, display_name=user["username"], access_token=tokens["access_token"],
                     expires_at=self.clock() + timedelta(seconds=tokens["expires_in"]))

    def revoke(self, grant):
        if grant.instagram_business:
            return False
        if self.platform == "youtube":
            self.request("POST", "https://oauth2.googleapis.com/revoke", data={"token": grant.refresh_token})
        else:
            result = self.request("DELETE", f"https://graph.instagram.com/{grant.account_id}/permissions",
                                  bearer=grant.access_token)
            if result.get("success") is not True:
                raise ValueError()
        return True
