from base64 import b64encode
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import boto3
from botocore.exceptions import ReadTimeoutError
from botocore.stub import ANY, Stubber
import pytest

from app.publisher.s3_media import S3PublishingStore
from app.storage.publishing_staging import ObjectReceipt

NOW = datetime(2026, 12, 27, tzinfo=timezone.utc)
OBJECT = "a" * 32
LOCATION = dict(Bucket="clipr-disposable-fixture", ExpectedBucketOwner="123456789012")
KEY = "publishing/" + OBJECT + ".mp4"


@pytest.fixture
def store():
    session = boto3.Session(aws_access_key_id="fixture-key", aws_secret_access_key="fixture-secret",
                            aws_session_token="fixture-token")
    session.get_credentials()._expiry_time = NOW + timedelta(hours=1)
    return S3PublishingStore(session, bucket=LOCATION["Bucket"], region="ap-south-1",
                             bucket_owner=LOCATION["ExpectedBucketOwner"], clock=lambda: NOW)


def test_conditional_upload_checksum_and_access_error(store, tmp_path, monkeypatch):
    path = tmp_path / "original.mp4"
    payload = b"Generated test bytes"
    path.write_bytes(payload)
    checksum = sha256(payload)
    encoded = b64encode(checksum.digest()).decode("ascii")
    params = dict(LOCATION, Key=KEY, ChecksumMode="ENABLED")
    receipt = dict(ContentLength=len(payload), ChecksumSHA256=encoded, ChecksumType="FULL_OBJECT")
    with Stubber(store.client) as stub:
        stub.add_client_error("head_object", "404", http_status_code=404, expected_params=params)
        stub.add_response("put_object", {}, dict(LOCATION, Key=KEY, Body=ANY, ContentLength=len(payload),
            ContentType="video/mp4", IfNoneMatch="*", ChecksumSHA256=encoded, CacheControl="private, no-store",
            ServerSideEncryption="AES256"))
        stub.add_response("head_object", receipt, params)
        stub.add_response("head_object", {**receipt, "ChecksumType": "COMPOSITE"}, params)
        stub.add_client_error("head_object", "403", http_status_code=403, expected_params=params)
        assert store.head(OBJECT) is None
        store.put_if_absent(OBJECT, path, size_bytes=len(payload), sha256=checksum.hexdigest())
        assert store.head(OBJECT) == ObjectReceipt(len(payload), checksum.hexdigest())
        assert store.head(OBJECT).sha256 == ""
        with pytest.raises(OSError, match="verification failed"):
            store.head(OBJECT)
        stub.assert_no_pending_responses()

    def lost_response(**kwargs):
        raise ReadTimeoutError(endpoint_url="https://private.invalid/?secret=fixture")

    monkeypatch.setattr(store.client, "put_object", lost_response)
    with Stubber(store.client) as stub:
        stub.add_response("head_object", receipt, params)
        store.put_if_absent(OBJECT, path, size_bytes=len(payload), sha256=checksum.hexdigest())
        stub.add_client_error("head_object", "404", http_status_code=404, expected_params=params)
        with pytest.raises(OSError, match="upload could not be confirmed") as failure:
            store.put_if_absent(OBJECT, path, size_bytes=len(payload), sha256=checksum.hexdigest())
        assert "fixture" not in str(failure.value)


def test_signature_bounds_and_prefix_scoped_cleanup(store, monkeypatch):
    def signed_seconds(deadline):
        parsed = urlsplit(store.sign_get(OBJECT, expires_at=deadline))
        query = parse_qs(parsed.query)
        assert parsed.scheme == "https" and parsed.netloc == store.host and parsed.path == "/" + KEY
        assert query["X-Amz-SignedHeaders"] == ["host"]
        return query["X-Amz-Expires"]

    assert signed_seconds(NOW + timedelta(hours=1)) == ["900"]
    assert signed_seconds(NOW + timedelta(minutes=3)) == ["175"]
    credentials = store.session.get_credentials()
    credentials._expiry_time = NOW + timedelta(minutes=3)
    assert signed_seconds(NOW + timedelta(hours=1)) == ["175"]
    credentials._expiry_time = NOW + timedelta(seconds=165)
    assert store.sign_get(OBJECT, expires_at=NOW + timedelta(minutes=15)) is None
    monkeypatch.setattr(store.session, "get_credentials", lambda: SimpleNamespace(
        get_frozen_credentials=lambda: SimpleNamespace(token=None)))
    assert store.sign_get(OBJECT, expires_at=NOW + timedelta(minutes=15)) is None
    with pytest.raises(ValueError, match="object ID"):
        store.delete("../other.mp4")
    old = NOW - timedelta(hours=2)
    with Stubber(store.client) as stub:
        stub.add_response("list_objects_v2", {"Contents": [{"Key": key, "LastModified": stamp}
            for key, stamp in ((KEY, old), ("other/" + OBJECT + ".mp4", old), ("publishing/" + "b" * 32 + ".mp4", NOW))]},
            {**LOCATION, "Prefix": "publishing/"})
        stub.add_response("delete_object", {}, dict(LOCATION, Key=KEY))
        assert list(store.old_objects(NOW - timedelta(hours=1))) == [OBJECT]
        store.delete(OBJECT)
        stub.assert_no_pending_responses()
