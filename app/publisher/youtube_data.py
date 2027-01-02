"""YouTube Data API uploads for the connected owner channel."""
from http.client import HTTPSConnection, HTTPException
import json
import os
import re
from urllib.parse import urlencode, urlsplit

from app.domain.base import utc_now
from app.publisher.oauth import OAuthClient
from app.publisher.youtube import QuotaExceeded, UploadResponse, VideoStatus

API_HOST = "www.googleapis.com"
TOKEN_HOSTS = {API_HOST, "oauth2.googleapis.com"}
RESPONSE_LIMIT = 1024 * 1024
# The reply never says when a limit ends.
DAILY_DELAY = 6 * 60 * 60
RATE_DELAY = 5 * 60
LIMITS = {"uploadLimitExceeded": ("channel", DAILY_DELAY),
          "quotaExceeded": ("project", DAILY_DELAY), "dailyLimitExceeded": ("project", DAILY_DELAY),
          "rateLimitExceeded": ("rate", RATE_DELAY), "userRateLimitExceeded": ("rate", RATE_DELAY)}
PROCESSING = {"uploaded": "processing", "processed": "succeeded", "failed": "failed", "rejected": "rejected",
              "deleted": "rejected"}
# videos.update drops any of these that a request leaves out.
STATUS_FIELDS = ("embeddable", "license", "publicStatsViewable", "selfDeclaredMadeForKids", "containsSyntheticMedia")


def google_call(method, url, *, headers=None, body=None, timeout=30):
    """One direct TLS request. Never follow redirects, retry, or log the URL and credentials."""
    target = urlsplit(url)
    if target.scheme != "https" or target.port or not re.fullmatch(r"([a-z0-9-]+\.)+googleapis\.com", target.hostname or ""):
        raise OSError("Unexpected Google address")
    connection = HTTPSConnection(target.hostname, timeout=timeout)
    try:
        connection.request(method, target.path + ("?" + target.query if target.query else ""), body=body, headers=headers or {})
        with connection.getresponse() as response:
            payload = response.read(RESPONSE_LIMIT + 1)
            if len(payload) > RESPONSE_LIMIT:
                raise ValueError()
            return response.status, response.headers, payload
    except (HTTPException, OSError, ValueError):
        raise OSError("The Google request could not be confirmed") from None
    finally:
        connection.close()


def parsed(payload):
    try:
        result = json.loads(payload)
    except ValueError:
        result = None
    return result if isinstance(result, dict) else {}


def google_request(method, url, *, data=None, params=None, bearer=None, call=google_call):
    """OAuthClient transport. Return parsed successes only."""
    if urlsplit(url).hostname not in TOKEN_HOSTS:
        raise ValueError("Unexpected Google address")
    headers = {"Authorization": f"Bearer {bearer}"} if bearer else {}
    body = None
    if data is not None:
        body = urlencode(data)
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    status, _, payload = call(method, url + ("?" + urlencode(params) if params else ""), headers=headers, body=body)
    if status != 200:
        raise ValueError("Google rejected the request")
    return parsed(payload)


def check_limits(status, payload):
    error = parsed(payload).get("error")
    reasons = [item.get("reason") for item in error.get("errors", []) if isinstance(item, dict)] if isinstance(error, dict) else []
    # Only an explicit Google limit is a definite refusal that can be sent again later.
    if status in (400, 403, 429):
        for reason in reasons:
            if reason in LIMITS:
                limit, delay = LIMITS[reason]
                raise QuotaExceeded(delay, limit)


class YouTubeData:
    def __init__(self, *, call=google_call, clock=utc_now):
        self.call, self.clock = call, clock

    def _json(self, method, path, token, *, params, body=None):
        headers = {"Authorization": f"Bearer {token}"}
        if body is not None:
            body = json.dumps(body).encode()
            headers["Content-Type"] = "application/json; charset=UTF-8"
        status, _, payload = self.call(method, f"https://{API_HOST}/youtube/v3/{path}?{urlencode(params)}",
                                       headers=headers, body=body)
        if status == 200:
            return parsed(payload)
        check_limits(status, payload)
        raise OSError("The YouTube request could not be confirmed")

    def _video(self, token, video_id):
        items = self._json("GET", "videos", token, params={"part": "snippet,status", "id": video_id}).get("items", [])
        if len(items) != 1:
            raise OSError("The YouTube video could not be read")
        return items[0]

    def initiate(self, token, metadata, size):
        body = json.dumps(metadata).encode()
        status, headers, payload = self.call("POST",
            f"https://{API_HOST}/upload/youtube/v3/videos?uploadType=resumable&part=snippet%2Cstatus", body=body, headers={
                "Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Length": str(size), "X-Upload-Content-Type": "video/mp4"})
        if status != 200:
            check_limits(status, payload)
            raise OSError("YouTube did not start the upload")
        return headers.get("Location")

    def put(self, token, session, content_range, payload):
        status, headers, body = self.call("PUT", session, body=payload, timeout=120, headers={
            "Authorization": f"Bearer {token}", "Content-Length": str(len(payload)), "Content-Range": content_range})
        check_limits(status, body)
        return UploadResponse(status, headers.get("Range"), parsed(body).get("id") if status in (200, 201) else None)

    def status(self, token, video_id):
        video = self._video(token, video_id)
        state = video["status"]
        # YouTube's own publish time has whole seconds and can keep the upload time,
        # so space posts from when Freeclip saw the video in its current visibility.
        return VideoStatus(video["id"], video["snippet"]["channelId"], PROCESSING[state["uploadStatus"]],
                           state["privacyStatus"], self.clock())

    def visibility(self, token, video_id, privacy):
        current = self._video(token, video_id)["status"]
        status = {name: current[name] for name in STATUS_FIELDS if name in current}
        self._json("PUT", "videos", token, params={"part": "status"},
                   body={"id": video_id, "status": {**status, "privacyStatus": privacy}})


def google_from_environment():
    client_id = os.environ.get("CLIPR_GOOGLE_CLIENT_ID", "")
    secret = os.environ.get("CLIPR_GOOGLE_CLIENT_SECRET", "")
    if not client_id and not secret:
        return None
    if not re.fullmatch(r"[0-9a-z-]+\.apps\.googleusercontent\.com", client_id) or not secret or any(map(str.isspace, secret)):
        raise ValueError("YouTube connection requires the Google web client ID and secret")
    return OAuthClient("youtube", client_id, secret, google_request)
