"""aumrie web app: upload a photo, read it with a VLM, watch the feed update live.

Ported from a 2024 Flask + Celery + Redis prototype. Every feature is kept
(upload, async processing, SSE feed, dish mode); what changed is that all
configuration comes from the environment, storage defaults to the local disk,
Celery/Redis are optional, and model output is validated before it is shown.

Run locally::

    AUMRIE_VLM_BASE_URL=http://127.0.0.1:8095/v1 flask --app app run
"""

from __future__ import annotations

import io
import uuid
from datetime import datetime

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    render_template,
    request,
    send_from_directory,
    stream_with_context,
)
from pydantic import ValidationError
from werkzeug.utils import secure_filename

from aumrie.inventory import EventLog, Inventory, InventoryEvent

from .broker import MemoryBroker, RedisBroker, sse_format
from .config import AppConfig
from .storage import LocalStorage, storage_from_config
from .tasks import Dispatcher, ResultStore, init_celery, now, process_upload

ALLOWED = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}
MODES = ("auto", "storage", "dish")


def create_app(
    config: AppConfig | None = None, vlm_client=None, storage=None, broker=None
) -> Flask:
    cfg = config or AppConfig.from_env()
    cfg.validate()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = cfg.max_upload_mb * 1024 * 1024
    cfg.data_dir.mkdir(parents=True, exist_ok=True)

    storage = storage or storage_from_config(cfg)
    results = ResultStore(cfg.results_dir)
    events = EventLog(cfg.events_path)
    if broker is None:
        broker = RedisBroker(cfg.redis_url) if cfg.task_mode == "celery" else MemoryBroker()

    def client():
        nonlocal vlm_client
        if vlm_client is None:
            from aumrie.vlm import client_from_env

            vlm_client = client_from_env()
        return vlm_client

    def run(rid, key, mode, note):
        return process_upload(
            rid,
            key,
            mode,
            note,
            storage=storage,
            results=results,
            client=client(),
            broker=broker,
            currency=cfg.currency,
            grounding=cfg.grounding,
        )

    dispatcher = Dispatcher(cfg.task_mode, run)
    if cfg.task_mode == "celery":
        app.config["CELERY"] = {
            "broker_url": cfg.redis_url,
            "result_backend": cfg.redis_url,
            "task_ignore_result": True,
        }
        _, dispatcher.celery_task = init_celery(app, run)

    app.extensions["aumrie"] = {
        "config": cfg,
        "results": results,
        "broker": broker,
        "storage": storage,
        "events": events,
        "dispatcher": dispatcher,
    }

    # ------------------------------------------------------------------ pages
    @app.get("/")
    def index():
        return render_template("index.html", modes=MODES, task_mode=cfg.task_mode)

    @app.post("/upload")
    def upload():
        file = request.files.get("file")
        if file is None or not file.filename:
            return render_template(
                "_message.html", kind="warning", message="Choose a photo first."
            ), 400
        name = secure_filename(file.filename) or "upload"
        ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
        if ext not in ALLOWED:
            return render_template(
                "_message.html", kind="danger", message="Only JPEG, PNG or WebP photos."
            ), 400
        data = file.read()
        try:
            from PIL import Image

            Image.open(io.BytesIO(data)).verify()
        except Exception:
            return render_template(
                "_message.html", kind="danger", message="That file is not a readable image."
            ), 400
        mode = request.form.get("mode", "auto")
        if mode not in MODES:
            mode = "auto"
        note = (request.form.get("note") or "").strip()[:500] or None
        rid = uuid.uuid4().hex
        key = f"{rid}.{ext}"
        storage.save(key, data, ALLOWED[ext])
        results.put(
            rid,
            {
                "id": rid,
                "status": "queued",
                "created_at": now(),
                "mode": mode,
                "note": note,
                "image_key": key,
                "filename": name,
            },
        )
        broker.publish("update", {"id": rid, "status": "queued"})
        dispatcher.submit(rid, key, mode, note)
        status = (results.get(rid) or {}).get("status", "queued")
        return render_template(
            "_message.html", kind="success", message=f"Uploaded {name}: {status}."
        )

    @app.get("/feed")
    def feed():
        recs = results.all()
        for r in recs:
            r["image_url"] = storage.url(r["image_key"]) if r.get("image_key") else None
        return render_template("feed.html", results=recs)

    @app.get("/stream")
    def stream():
        sub = broker.subscribe()

        def gen():
            yield ": connected\n\n"
            for msg in sub:
                if msg is None:
                    yield ": keep-alive\n\n"
                else:
                    yield sse_format(*msg)

        return Response(
            stream_with_context(gen()),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/uploads/<path:key>")
    def uploads(key):
        if not isinstance(storage, LocalStorage):
            abort(404)
        return send_from_directory(storage.root.resolve(), secure_filename(key))

    @app.get("/inventory")
    def inventory_page():
        inv, base, warnings = live_inventory()
        return render_template("inventory.html", inventory=inv, base=base, warnings=warnings)

    # ------------------------------------------------------------------ JSON API
    @app.get("/api/results")
    def api_results():
        return jsonify(results.all())

    @app.get("/api/results/<rid>")
    def api_result(rid):
        try:
            rec = results.get(rid)
        except ValueError:
            abort(404)
        return jsonify(rec) if rec else abort(404)

    def live_inventory():
        base = next(
            (
                r
                for r in results.all()
                if r.get("status") == "done" and r.get("snapshot", {}).get("kind") == "storage"
            ),
            None,
        )
        inv = Inventory.model_validate(base["snapshot"]["inventory"]) if base else Inventory()
        since = datetime.fromisoformat(base["finished_at"]) if base else None
        res = events.replay(inv, since=since)
        return res.inventory, base, res.warnings

    @app.get("/api/inventory")
    def api_inventory():
        inv, base, warnings = live_inventory()
        return jsonify(
            {
                "baseline": base["id"] if base else None,
                "inventory": inv.model_dump(mode="json", exclude_none=True),
                "warnings": warnings,
            }
        )

    @app.post("/api/events")
    def api_events():
        try:
            ev = InventoryEvent.model_validate(request.get_json(force=True, silent=False))
        except (ValidationError, ValueError) as exc:
            return jsonify({"error": str(exc)[:500]}), 400
        events.append(ev)
        broker.publish("inventory", {"action": ev.action, "item": ev.item})
        return jsonify(ev.model_dump(mode="json")), 201

    return app
