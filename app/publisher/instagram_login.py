"""Owner connection through Instagram API with Unified Login."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.client import HTTPSConnection, HTTPException
import json
import os
import re
from typing import Callable
from urllib.parse import urlencode

from cryptography.fernet import Fernet

from app.domain.base import utc_now
from app.publisher.oauth import Grant, InstagramBusiness


GRAPH_HOST = "graph.facebook.com"
GRAPH_VERSION = "v27.0"
SCOPES = {"instagram_basic", "instagram_content_publish"}
RESPONSE_LIMIT = 256 * 1024


def graph_get(path, *, params, bearer=None):
    """Use direct TLS and keep Meta's credential-bearing GET targets out of HTTP client logs."""
    connection = HTTPSConnection(GRAPH_HOST, timeout=10)
    try:
        headers = {"Authorization": f"Bearer {bearer}"} if bearer else {}
        connection.request("GET", f"/{GRAPH_VERSION}/{path}?{urlencode(params)}", headers=headers)
        with connection.getresponse() as response:
            if response.status != 200:
                raise ValueError("Meta rejected the request")
            body = response.read(RESPONSE_LIMIT + 1)
        if len(body) > RESPONSE_LIMIT:
            raise ValueError("Meta response exceeded the size limit")
        result = json.loads(body)
        if not isinstance(result, dict) or "error" in result:
            raise ValueError("Meta returned an invalid response")
        return result
    except (HTTPException, OSError, ValueError):
        raise ValueError("Meta request failed") from None
    finally:
        connection.close()


def meta_id(value):
    if not isinstance(value, (str, int)) or not re.fullmatch(r"[1-9][0-9]{0,31}", str(value)):
        raise ValueError("Invalid Meta ID")
    return str(value)


@dataclass(frozen=True)
class InstagramUnifiedLogin:
    client_id: str
    config_id: str
    account_id: str
    secret: str = field(repr=False)
    get: Callable = field(default=graph_get, repr=False)
    clock: Callable[[], datetime] = utc_now
    platform = "instagram"

    def __post_init__(self):
        for value in (self.client_id, self.config_id, self.account_id):
            meta_id(value)
        if not self.secret or any(char.isspace() for char in self.secret):
            raise ValueError("Invalid Meta app secret")

    def authorize(self, redirect, state):
        return "https://www.facebook.com/dialog/oauth?" + urlencode({
            "client_id": self.client_id, "config_id": self.config_id, "redirect_uri": redirect,
            "response_type": "code", "prompt": "login", "state": state,
        })

    def exchange(self, code, redirect):
        token = self.get("oauth/access_token", params={"client_id": self.client_id, "client_secret": self.secret,
                         "redirect_uri": redirect, "code": code})["access_token"]
        return self._identity(token)

    def _identity(self, token):
        if not isinstance(token, str) or not token or any(char.isspace() for char in token):
            raise ValueError("Invalid Meta token")
        details = self.get("debug_token", params={"input_token": token},
                           bearer=f"{self.client_id}|{self.secret}")["data"]
        scopes = set(details["scopes"])
        if (details["is_valid"] is not True or meta_id(details["app_id"]) != self.client_id
                or details["type"] != "SYSTEM_USER" or scopes - {"public_profile"} != SCOPES):
            raise ValueError("Unexpected Meta token or permissions")
        for entry in details.get("granular_scopes", []):
            targets = entry.get("target_ids")
            if entry["scope"] in SCOPES and targets is not None and {meta_id(i) for i in targets} != {self.account_id}:
                raise ValueError("Unexpected Meta permission targets")

        deadlines = (details["expires_at"], details.get("data_access_expires_at", 0))
        if any(type(value) is not int or value < 0 for value in deadlines):
            raise ValueError("Invalid Meta token expiration")
        expires_at = min((datetime.fromtimestamp(value, timezone.utc) for value in deadlines if value), default=None)
        if expires_at is not None and expires_at <= self.clock():
            raise ValueError("Expired Meta token")

        business = self.get("me", params={"fields": "client_business_id"}, bearer=token)
        if meta_id(business["id"]) != meta_id(details["user_id"]):
            raise ValueError("Unexpected Meta system user")
        identity = InstagramBusiness(app_id=self.client_id, config_id=self.config_id,
                                     business_id=meta_id(business["client_business_id"]))
        assigned = self.get("me/assigned_instagram_accounts", params={"fields": "id,username", "limit": 2},
                            bearer=token)
        account, = assigned["data"]
        if assigned.get("paging", {}).get("next") or meta_id(account["id"]) != self.account_id:
            raise ValueError("Select only the configured Instagram professional account")
        return Grant(account_id=self.account_id, display_name=account["username"], access_token=token,
                     expires_at=expires_at, instagram_business=identity)

    def usable_grant(self, grant, now):
        identity = grant.instagram_business
        if (identity is None or identity.app_id != self.client_id or identity.config_id != self.config_id
                or grant.account_id != self.account_id or (grant.expires_at is not None and grant.expires_at <= now)):
            raise ValueError("Reconnect Instagram")
        checked = self._identity(grant.access_token)
        if checked.instagram_business != identity:
            raise ValueError("The Instagram business changed")
        return checked

    def revoke(self, grant):
        """The owner removes the integration in Meta Business settings."""
        return False


def instagram_from_environment():
    names = ("CLIPR_META_APP_ID", "CLIPR_META_CONFIG_ID", "CLIPR_META_INSTAGRAM_ACCOUNT_ID",
             "CLIPR_META_APP_SECRET", "CLIPR_PUBLISHING_CREDENTIAL_KEY")
    values = [os.environ.get(name, "") for name in names]
    if not any(values):
        return None, None
    if not all(values):
        raise ValueError("Instagram connection requires all five owner settings")
    client_id, config_id, account_id, secret, key = values
    Fernet(key)
    return InstagramUnifiedLogin(client_id, config_id, account_id, secret, get=graph_get), key
