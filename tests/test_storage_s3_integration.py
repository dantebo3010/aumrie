"""S3 storage against a real S3-compatible endpoint (MinIO in CI).

Skipped unless ``AUMRIE_TEST_S3_ENDPOINT`` is set, so the default suite
needs no services. Credentials come from boto3's standard environment
variables; the CI workflow supplies throwaway ones for its MinIO
service container. No credentials live in this file.
"""

import html
import io
import json
import os
import re
import urllib.request
import uuid

import pytest

ENDPOINT = os.environ.get("AUMRIE_TEST_S3_ENDPOINT")

pytestmark = pytest.mark.skipif(
    not ENDPOINT, reason="AUMRIE_TEST_S3_ENDPOINT is not set"
)

flask = pytest.importorskip("flask")
boto3 = pytest.importorskip("boto3")

from app import create_app  # noqa: E402
from app.broker import MemoryBroker  # noqa: E402
from app.config import AppConfig  # noqa: E402
from aumrie._fake import FAKE_STORAGE_REPLY  # noqa: E402
from aumrie.vlm import FakeVLMClient  # noqa: E402

REGION = os.environ.get("AUMRIE_S3_REGION", "us-east-1")


@pytest.fixture()
def bucket():
    """A throwaway bucket, readable anonymously for the public-base URL."""
    client = boto3.client("s3", endpoint_url=ENDPOINT, region_name=REGION)
    name = f"aumrie-test-{uuid.uuid4().hex[:12]}"
    client.create_bucket(Bucket=name)
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"AWS": ["*"]},
                "Action": ["s3:GetObject"],
                "Resource": [f"arn:aws:s3:::{name}/*"],
            }
        ],
    }
    client.put_bucket_policy(Bucket=name, Policy=json.dumps(policy))
    yield client, name
    for obj in client.list_objects_v2(Bucket=name).get("Contents", []):
        client.delete_object(Bucket=name, Key=obj["Key"])
    client.delete_bucket(Bucket=name)


def make_client(tmp_path, bucket_name, **overrides):
    cfg = AppConfig(
        data_dir=tmp_path / "var",
        task_mode="sync",
        storage="s3",
        s3_bucket=bucket_name,
        s3_endpoint_url=ENDPOINT,
        s3_region=REGION,
        **overrides,
    )
    app = create_app(
        cfg, vlm=FakeVLMClient([FAKE_STORAGE_REPLY]), broker=MemoryBroker()
    )
    return app.test_client()


def upload(client, fixtures):
    data = {"file": (io.BytesIO((fixtures / "tiny_shelf.jpg").read_bytes()), "my shelf.jpg")}
    response = client.post("/upload", data=data, content_type="multipart/form-data")
    assert response.status_code == 200
    results = client.get("/api/results").get_json()
    assert len(results) == 1 and results[0]["status"] == "done"
    return results[0]["filename"]


def fetch(url):
    with urllib.request.urlopen(url, timeout=10) as response:  # noqa: S310
        return response.read()


def test_s3_upload_presigned_feed_url_and_no_local_copy(tmp_path, fixtures, bucket):
    client_s3, bucket_name = bucket
    client = make_client(tmp_path, bucket_name, s3_keep_local=False)
    filename = upload(client, fixtures)

    objects = client_s3.list_objects_v2(Bucket=bucket_name).get("Contents", [])
    keys = [obj["Key"] for obj in objects if obj["Key"].endswith(filename)]
    assert len(keys) == 1
    head = client_s3.head_object(Bucket=bucket_name, Key=keys[0])
    assert head["ContentType"] == "image/jpeg"
    assert head["ContentLength"] == (fixtures / "tiny_shelf.jpg").stat().st_size

    feed = client.get("/feed").get_data(as_text=True)
    match = re.search(r'https?://[^"\'<> ]*X-Amz-Signature=[^"\'<> ]*', feed)
    assert match, "feed should contain a presigned URL for the upload"
    assert fetch(html.unescape(match.group(0))) == (
        fixtures / "tiny_shelf.jpg"
    ).read_bytes()

    # AUMRIE_S3_KEEP_LOCAL off: no local mirror of the uploaded photo.
    assert not list(tmp_path.rglob(filename))


def test_s3_public_base_feed_url_and_keep_local(tmp_path, fixtures, bucket):
    client_s3, bucket_name = bucket
    public_base = f"{ENDPOINT}/{bucket_name}"
    client = make_client(
        tmp_path,
        bucket_name,
        s3_keep_local=True,
        s3_public_base_url=public_base,
    )
    filename = upload(client, fixtures)

    feed = client.get("/feed").get_data(as_text=True)
    match = re.search(rf'{re.escape(public_base)}/[^"\'<> ]*{re.escape(filename)}', feed)
    assert match, "feed should contain the public-base URL for the upload"
    assert "X-Amz-Signature" not in match.group(0)
    assert fetch(html.unescape(match.group(0))) == (
        fixtures / "tiny_shelf.jpg"
    ).read_bytes()

    # AUMRIE_S3_KEEP_LOCAL on: the local copy is kept alongside the object.
    local = list(tmp_path.rglob(filename))
    assert len(local) == 1
    assert local[0].read_bytes() == (fixtures / "tiny_shelf.jpg").read_bytes()
