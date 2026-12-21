"""Flask app routes with a fake VLM client: upload, feed, SSE, dish mode, inventory."""

import io
import json
import time

import pytest

flask = pytest.importorskip("flask")

from app import create_app  # noqa: E402
from app.broker import MemoryBroker  # noqa: E402
from app.config import AppConfig  # noqa: E402
from app.storage import S3Storage  # noqa: E402
from aumrie._fake import FAKE_STORAGE_REPLY  # noqa: E402
from aumrie.vlm import FakeVLMClient  # noqa: E402

DISH_REPLY = json.dumps(
    {
        "kind": "dish",
        "dish": {
            "name": "shepherd's pie",
            "shelf_life_days": 3,
            "cooking_cost": {"amount": 7.5, "currency": "GBP"},
            "ingredients": [{"name": "lamb mince", "amount": "500 g"}, {"name": "potatoes"}],
        },
    }
)


def make(tmp_path, replies=(FAKE_STORAGE_REPLY,), mode="sync", **kw):
    cfg = AppConfig(data_dir=tmp_path / "var", task_mode=mode, **kw)
    fake = FakeVLMClient(list(replies))
    app = create_app(cfg, vlm_client=fake, broker=MemoryBroker())
    return app, app.test_client(), fake


def upload(client, fixtures, **form):
    data = {
        "file": (io.BytesIO((fixtures / "tiny_shelf.jpg").read_bytes()), "my shelf.jpg"),
        **form,
    }
    return client.post("/upload", data=data, content_type="multipart/form-data")


def test_index_has_upload_form_mode_select_and_sse(tmp_path):
    _, c, _ = make(tmp_path)
    html = c.get("/").get_data(as_text=True)
    assert 'hx-post="/upload"' in html and 'name="note"' in html and 'name="mode"' in html
    assert 'sse-connect="/stream"' in html and "sse:update" in html


def test_sync_upload_storage_snapshot_then_feed(tmp_path, fixtures):
    app, c, fake = make(tmp_path)
    r = upload(c, fixtures, note="door shelf is drinks")
    assert r.status_code == 200 and "done" in r.get_data(as_text=True)
    assert "door shelf is drinks" in fake.calls[0]["prompt"]
    results = c.get("/api/results").get_json()
    assert len(results) == 1 and results[0]["status"] == "done"
    rec = results[0]
    assert rec["snapshot"]["kind"] == "storage" and rec["filename"] == "my_shelf.jpg"
    feed = c.get("/feed").get_data(as_text=True)
    assert "yoghurt" in feed and "orange juice" in feed and "/uploads/" in feed
    img = c.get(f"/uploads/{rec['image_key']}")
    assert img.status_code == 200 and img.data[:2] == b"\xff\xd8"
    assert c.get(f"/api/results/{rec['id']}").get_json()["id"] == rec["id"]
    assert c.get("/api/results/nope").status_code == 404


def test_dish_mode(tmp_path, fixtures):
    _, c, fake = make(tmp_path, replies=[DISH_REPLY])
    upload(c, fixtures, mode="dish")
    assert "kind='dish'" in fake.calls[0]["prompt"]
    assert fake.calls[0]["schema"]["properties"]["kind"]["const"] == "dish"
    feed = c.get("/feed").get_data(as_text=True)
    assert "Dish: shepherd&#39;s pie" in feed and "lamb mince (500 g)" in feed


def test_invalid_model_output_is_flagged_not_shown_as_inventory(tmp_path, fixtures):
    _, c, _ = make(tmp_path, replies=["I think it is a fridge."])
    upload(c, fixtures)
    rec = c.get("/api/results").get_json()[0]
    assert rec["status"] == "invalid" and rec["raw_text"] == "I think it is a fridge."
    assert "snapshot" not in rec


def test_rejects_bad_uploads(tmp_path):
    _, c, fake = make(tmp_path)
    assert c.post("/upload", data={}, content_type="multipart/form-data").status_code == 400
    r = c.post(
        "/upload",
        data={"file": (io.BytesIO(b"#!/bin/sh"), "x.sh")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400
    r = c.post(
        "/upload",
        data={"file": (io.BytesIO(b"not an image"), "x.jpg")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400 and "not a readable image" in r.get_data(as_text=True)
    assert fake.calls == []


def test_sse_stream_publishes_updates(tmp_path, fixtures):
    app, c, _ = make(tmp_path)
    resp = c.get("/stream", buffered=False)
    assert resp.mimetype == "text/event-stream"
    chunks = iter(resp.response)
    assert next(chunks).startswith(b": connected")
    app.extensions["aumrie"]["broker"].publish("update", {"id": "abc", "status": "done"})
    assert next(chunks) == b'event: update\ndata: {"id": "abc", "status": "done"}\n\n'
    resp.close()


def test_thread_mode_processes_in_background(tmp_path, fixtures):
    _, c, _ = make(tmp_path, mode="thread")
    assert upload(c, fixtures).status_code == 200
    for _ in range(100):
        if c.get("/api/results").get_json()[0]["status"] == "done":
            break
        time.sleep(0.05)
    assert c.get("/api/results").get_json()[0]["status"] == "done"


def test_celery_mode_eager(tmp_path, fixtures):
    pytest.importorskip("celery")
    cfg = AppConfig(data_dir=tmp_path / "var", task_mode="celery", redis_url="redis://unused")
    app = create_app(cfg, vlm_client=FakeVLMClient([FAKE_STORAGE_REPLY]), broker=MemoryBroker())
    app.extensions["celery"].conf.update(task_always_eager=True)
    c = app.test_client()
    assert upload(c, fixtures).status_code == 200
    assert c.get("/api/results").get_json()[0]["status"] == "done"


def test_live_inventory_applies_events_after_snapshot(tmp_path, fixtures):
    _, c, _ = make(tmp_path)
    upload(c, fixtures)
    r = c.post("/api/events", json={"action": "take", "item": "eggs", "quantity": 2})
    assert r.status_code == 201
    assert c.post("/api/events", json={"action": "eat", "item": "eggs"}).status_code == 400
    c.post("/api/events", json={"action": "take", "item": "caviar"})
    inv = c.get("/api/inventory").get_json()
    door = {
        i["name"]: i["quantity"]
        for s in inv["inventory"]["shelves"]
        if s["name"] == "door"
        for i in s["items"]
    }
    assert door["eggs"] == 1 and len(inv["warnings"]) == 1
    page = c.get("/inventory").get_data(as_text=True)
    assert "Live inventory" in page and "caviar" in page


def test_config_validation(tmp_path):
    with pytest.raises(ValueError):
        AppConfig(task_mode="celery").validate()
    with pytest.raises(ValueError):
        AppConfig(storage="s3").validate()
    cfg = AppConfig.from_env({"AUMRIE_DATA_DIR": str(tmp_path), "AUMRIE_CURRENCY": "eur"})
    assert cfg.currency == "EUR" and cfg.task_mode == "sync" and cfg.storage == "local"


class FakeS3:
    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body, ContentType):
        self.objects[(Bucket, Key)] = Body

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def generate_presigned_url(self, op, Params, ExpiresIn):
        return f"https://s3.test/{Params['Bucket']}/{Params['Key']}?signed"


def test_s3_storage_mode(tmp_path, fixtures):
    cfg = AppConfig(data_dir=tmp_path / "var", storage="s3", s3_bucket="test-bucket")
    s3 = FakeS3()
    app = create_app(
        cfg,
        vlm_client=FakeVLMClient([FAKE_STORAGE_REPLY]),
        storage=S3Storage(cfg, client=s3),
        broker=MemoryBroker(),
    )
    c = app.test_client()
    upload(c, fixtures)
    rec = c.get("/api/results").get_json()[0]
    assert rec["status"] == "done" and ("test-bucket", rec["image_key"]) in s3.objects
    assert not (cfg.uploads_dir / rec["image_key"]).exists()
    assert "https://s3.test/test-bucket/" in c.get("/feed").get_data(as_text=True)
    assert c.get(f"/uploads/{rec['image_key']}").status_code == 404
