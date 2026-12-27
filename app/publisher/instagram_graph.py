"""Meta Graph publishing for the connected Instagram Unified Login account."""
from datetime import datetime, timedelta
from http.client import HTTPSConnection, HTTPException
import json
import re
from urllib.parse import urlencode

from app.publisher.instagram import Container, ProviderRefusal, RateLimited, Reel, Usage
from app.publisher.instagram_login import GRAPH_HOST, GRAPH_VERSION, RESPONSE_LIMIT, meta_id

RATE_CODES = {4, 17, 32, 613, 80002}
MEDIA_REJECTIONS = {352, 9004, 9005, 36001}
PERMALINK = re.compile(r"https://www\.instagram\.com/reel/[A-Za-z0-9_-]{1,128}/")


def graph_request(method, path, *, token, params):
    """Use one request per write, with credentials in headers and media URLs in the body."""
    # Publishing can take longer than a status read. Never retry a POST on timeout.
    connection = HTTPSConnection(GRAPH_HOST, timeout=60 if path.endswith("/media_publish") else 10)
    try:
        headers = {"Authorization": f"Bearer {token}"}
        target = f"/{GRAPH_VERSION}/{path}"
        body = None
        if method == "GET":
            target += "?" + urlencode(params)
        else:
            body = urlencode(params)
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        connection.request(method, target, body=body, headers=headers)
        with connection.getresponse() as response:
            status = response.status
            retry_after = response.getheader("Retry-After") or ""
            payload = response.read(RESPONSE_LIMIT + 1)
        if len(payload) > RESPONSE_LIMIT:
            raise ValueError()
        result = json.loads(payload)
        if not isinstance(result, dict):
            raise ValueError()
    except (HTTPException, OSError, ValueError):
        raise OSError("Instagram Graph request could not be confirmed") from None
    finally:
        connection.close()

    error = result.get("error")
    if status == 200 and "error" not in result:
        return result
    code = error.get("code") if isinstance(error, dict) else None
    if 400 <= status < 500 and type(code) is int:
        if code in RATE_CODES:
            delay = int(retry_after) if re.fullmatch(r"[0-9]{1,8}", retry_after) else 60
            raise RateLimited(min(max(60, delay), 86_400))
        if code == 190:
            raise ProviderRefusal("token_expired")
        if code in {10, 200}:
            raise ProviderRefusal("account_unavailable")
        if code in MEDIA_REJECTIONS or (path.endswith("/media") and code == 100):
            raise ProviderRefusal("rejected")
    # A generic public endpoint error may describe a write that already succeeded.
    raise OSError("Instagram Graph request could not be confirmed")


class InstagramGraph:
    def __init__(self, *, request=graph_request):
        self.request = request

    def usage(self, token, account_id):
        data = self.request("GET", f"{meta_id(account_id)}/content_publishing_limit", token=token,
                            params={"fields": "quota_usage,config"})
        try:
            quota, = data["data"]
            used, limit = quota["quota_usage"], quota["config"]["quota_total"]
            if type(used) is not int or type(limit) is not int or used < 0 or limit <= 0:
                raise ValueError()
        except (KeyError, TypeError, ValueError):
            raise OSError("Instagram publishing quota could not be verified") from None
        # The quota endpoint reports publications. Meta returns container throttles on create.
        return Usage(used, None, 300, limit)

    def create(self, token, account_id, *, media_type, video_url, caption, is_ai_generated):
        params = dict(media_type=media_type, video_url=video_url, caption=caption)
        if is_ai_generated:
            params["is_ai_generated"] = "true"
        return self.request("POST", f"{meta_id(account_id)}/media", token=token, params=params).get("id")

    def status(self, token, container_id):
        result = self.request("GET", meta_id(container_id), token=token, params={"fields": "id,status_code"})
        # The scoped token and the container ID returned by the account's create operation bind this read.
        return Container(result.get("id"), None, result.get("status_code"))

    def media_publish(self, token, account_id, *, creation_id):
        params = {"creation_id": meta_id(creation_id)}
        return self.request("POST", f"{meta_id(account_id)}/media_publish", token=token, params=params).get("id")

    def resolve(self, token, account_id, container_id, media_id):
        if media_id is None:
            # Container status confirms publication without identifying the public media ID.
            return None
        result = self.request("GET", meta_id(media_id), token=token,
                              params={"fields": "id,owner,media_product_type,permalink,timestamp"})
        return self._reel(result, account_id, container_id, media_id)

    def recover(self, token, account_id, container_id, *, sent, now, caption, matches):
        """Only after PUBLISHED. Refuse ambiguous, incomplete or unverified results."""
        end = min(now, sent + timedelta(minutes=5))
        result = self.request("GET", f"{meta_id(account_id)}/media", token=token, params={
            "fields": "id,owner,media_product_type,permalink,timestamp,caption,media_url",
            "since": int(sent.timestamp()) - 1, "until": int(end.timestamp()) + 1, "limit": 25})
        if result.get("paging", {}).get("next") or len(result["data"]) >= 25:
            return None
        candidates = []
        for item in result["data"]:
            reel = self._reel(item, account_id, container_id, meta_id(item["id"]))
            if reel and sent <= reel.timestamp <= end and item.get("caption", "") == caption:
                candidates.append((reel, item.get("media_url")))
        if len(candidates) != 1:
            return None
        reel, url = candidates[0]
        return reel if url and matches(url) else None

    @staticmethod
    def _reel(result, account_id, container_id, media_id):
        try:
            owner = meta_id(result["owner"]["id"])
            stamp = datetime.fromisoformat(result["timestamp"])
            link = result["permalink"]
            if (result["id"] != media_id or owner != account_id or result["media_product_type"] != "REELS"
                    or stamp.utcoffset() is None or not PERMALINK.fullmatch(link)):
                raise ValueError()
        except (KeyError, TypeError, ValueError):
            return None
        return Reel(media_id, owner, container_id, "REELS", link, stamp)
