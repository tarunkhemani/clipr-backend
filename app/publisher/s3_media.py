"""Private, checksum-verified S3 staging for the publisher."""
from base64 import b64decode, b64encode
from contextlib import closing
from datetime import timedelta
import re
from urllib.parse import urlsplit

from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.domain.base import utc_now
from app.publisher.reel_media import MAX_BYTES
from app.storage.publishing_staging import DEFAULT_STAGING_BYTES, ObjectReceipt

OBJECT_ID = re.compile(r"[0-9a-f]{32}")
MAX_SIGNED_SECONDS = 900


class S3PublishingStore:
    def __init__(self, session, *, bucket, region, bucket_owner, prefix="publishing/", clock=utc_now):
        if (not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", bucket)
                or not re.fullmatch(r"[a-z]{2}(?:-[a-z]+)+-\d", region)
                or not re.fullmatch(r"[0-9]{12}", bucket_owner)
                or not re.fullmatch(r"(?:[a-z0-9][a-z0-9-]*/)+", prefix)):
            raise ValueError("Invalid private staging location")
        self.session, self.prefix, self.clock = session, prefix, clock
        self.bucket = {"Bucket": bucket, "ExpectedBucketOwner": bucket_owner}
        self.host = f"{bucket}.s3.{region}.amazonaws.com"
        self.client = session.client("s3", region_name=region, endpoint_url=f"https://s3.{region}.amazonaws.com",
            config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"},
                          connect_timeout=5, read_timeout=30, retries={"total_max_attempts": 1}))

    def _key(self, object_id):
        if not OBJECT_ID.fullmatch(object_id):
            raise ValueError("Invalid staged object ID")
        return self.prefix + object_id + ".mp4"

    def head(self, object_id):
        try:
            result = self.client.head_object(**self.bucket, Key=self._key(object_id), ChecksumMode="ENABLED")
        except ClientError as error:
            if error.response["ResponseMetadata"]["HTTPStatusCode"] == 404:
                return None
            raise OSError("Private staging verification failed") from None
        except BotoCoreError:
            raise OSError("Private staging verification failed") from None
        # A present object with an absent or bad checksum is an integrity mismatch.
        try:
            raw = b64decode(result.get("ChecksumSHA256", ""), validate=True)
            checksum = raw.hex() if len(raw) == 32 and result.get("ChecksumType") != "COMPOSITE" else ""
        except (TypeError, ValueError):
            checksum = ""
        return ObjectReceipt(result["ContentLength"], checksum)

    def put_if_absent(self, object_id, source_path, *, size_bytes, sha256):
        if not 0 < size_bytes <= DEFAULT_STAGING_BYTES:
            raise ValueError("Staged object exceeds the S3 upload bound")
        checksum = b64encode(bytes.fromhex(sha256)).decode("ascii")
        try:
            with source_path.open("rb") as source:
                self.client.put_object(**self.bucket, Key=self._key(object_id), Body=source, ContentLength=size_bytes,
                    ContentType="video/mp4", CacheControl="private, no-store", ServerSideEncryption="AES256",
                    IfNoneMatch="*", ChecksumSHA256=checksum)
        except (ClientError, BotoCoreError, OSError):
            # A lost response or a conditional conflict may follow a complete write.
            # The caller checks the returned object's size and checksum before marking it ready.
            if self.head(object_id) is None:
                raise OSError("Private staging upload could not be confirmed") from None

    def read(self, object_id):
        try:
            result = self.client.get_object(**self.bucket, Key=self._key(object_id))
            with closing(result["Body"]) as body:
                if not 0 < result["ContentLength"] <= MAX_BYTES:
                    return b""
                return body.read(MAX_BYTES + 1)
        except (ClientError, BotoCoreError, OSError):
            raise OSError("Private staging read failed") from None

    def sign_get(self, object_id, *, expires_at, min_seconds=170):
        """Issue a whole-object HTTPS GET within the media and temporary credential deadlines."""
        key = self._key(object_id)
        try:
            credentials = self.session.get_credentials()
            if credentials is None or not credentials.get_frozen_credentials().token:
                return None
            # Botocore refreshes the session above. A token without a known expiration is unusable.
            expiration = getattr(credentials, "_expiry_time", None)
            if expiration is None:
                return None
            now = self.clock()
            deadline = min(expires_at, expiration) - timedelta(seconds=5)
            ttl = min(MAX_SIGNED_SECONDS, int((deadline - now).total_seconds()))
            if ttl < max(1, min_seconds):
                return None
            url = self.client.generate_presigned_url("get_object", Params={"Bucket": self.bucket["Bucket"],
                "Key": key}, ExpiresIn=ttl, HttpMethod="GET")
            if self.clock() - now > timedelta(seconds=5):
                return None
            parsed = urlsplit(url)
            if parsed.scheme == "https" and parsed.netloc == self.host and parsed.path == "/" + key:
                return url
        except (ClientError, BotoCoreError, OSError, ValueError):
            raise OSError("Private staging signing failed") from None
        return None

    def delete(self, object_id):
        try:
            self.client.delete_object(**self.bucket, Key=self._key(object_id))
        except (ClientError, BotoCoreError):
            raise OSError("Private staging deletion failed") from None

    def old_objects(self, before):
        try:
            pages = self.client.get_paginator("list_objects_v2")
            for page in pages.paginate(**self.bucket, Prefix=self.prefix):
                for item in page.get("Contents", ()):
                    suffix = item["Key"].removeprefix(self.prefix)
                    if (item["Key"].startswith(self.prefix) and suffix.endswith(".mp4")
                            and OBJECT_ID.fullmatch(suffix[:-4]) and item["LastModified"] < before):
                        yield suffix[:-4]
        except (ClientError, BotoCoreError):
            raise OSError("Private staging listing failed") from None
