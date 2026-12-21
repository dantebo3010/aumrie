"""Processing an upload: VLM snapshot read -> validated result -> SSE notification.

Three dispatch modes, chosen by ``AUMRIE_TASK_MODE``:

* ``sync`` (default): process inside the request. Simplest for local use.
* ``thread``: a background thread in the web process; the page updates over SSE.
* ``celery``: a Celery worker with Redis as broker, as in the 2024 prototype.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from aumrie.inventory import SnapshotError, SnapshotReader
from aumrie.vlm import VLMError


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResultStore:
    """One JSON file per upload (the 2024 ``outputs/`` folder, now structured)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, rid: str) -> Path:
        if not rid.replace("-", "").isalnum():
            raise ValueError("invalid result id")
        return self.root / f"{rid}.json"

    def put(self, rid: str, record: dict) -> None:
        tmp = self._path(rid).with_suffix(".tmp")
        tmp.write_text(json.dumps(record, default=str))
        tmp.replace(self._path(rid))

    def get(self, rid: str) -> dict | None:
        p = self._path(rid)
        return json.loads(p.read_text()) if p.exists() else None

    def update(self, rid: str, **fields) -> dict:
        rec = self.get(rid) or {"id": rid}
        rec.update(fields)
        self.put(rid, rec)
        return rec

    def all(self) -> list[dict]:
        recs = [json.loads(p.read_text()) for p in self.root.glob("*.json")]
        return sorted(recs, key=lambda r: r.get("created_at", ""), reverse=True)


def process_upload(
    rid: str,
    key: str,
    mode: str,
    note: str | None,
    *,
    storage,
    results,
    client,
    broker,
    currency: str = "GBP",
    grounding: bool = True,
) -> dict:
    """Run the snapshot reader on a stored image and record the outcome."""
    results.update(rid, status="processing")
    broker.publish("update", {"id": rid, "status": "processing"})
    try:
        image = storage.read(key)
        rec = SnapshotReader(client, currency=currency, grounding=grounding).read(
            image, mode=mode, note=note, image_label=key
        )
        out = results.update(
            rid,
            status="done",
            finished_at=now(),
            snapshot=rec.snapshot.model_dump(mode="json", exclude_none=True),
            raw_text=rec.raw_text,
            repairs=rec.repairs,
            model=rec.model,
            structured=rec.structured,
            elapsed_s=rec.elapsed_s,
        )
    except SnapshotError as exc:
        out = results.update(
            rid, status="invalid", finished_at=now(), error=str(exc)[:500], raw_text=exc.raw_text
        )
    except (VLMError, OSError, ValueError) as exc:
        out = results.update(rid, status="error", finished_at=now(), error=str(exc)[:500])
    broker.publish("update", {"id": rid, "status": out["status"]})
    return out


class Dispatcher:
    def __init__(self, mode: str, run):
        self.mode = mode
        self._run = run
        self._pool = ThreadPoolExecutor(max_workers=1) if mode == "thread" else None
        self.celery_task = None

    def submit(self, *args) -> None:
        if self.mode == "sync":
            self._run(*args)
        elif self.mode == "thread":
            self._pool.submit(self._run, *args)
        else:
            self.celery_task.delay(*args)


def init_celery(flask_app, run):
    """Celery app bound to Flask (pattern from the 2024 ``celery_utils``)."""
    try:
        from celery import Celery, Task
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise ImportError("AUMRIE_TASK_MODE=celery needs pip install 'aumrie[queue]'") from exc

    class FlaskTask(Task):
        def __call__(self, *args, **kwargs):
            with flask_app.app_context():
                return self.run(*args, **kwargs)

    celery_app = Celery(flask_app.name, task_cls=FlaskTask)
    celery_app.config_from_object(flask_app.config["CELERY"])
    celery_app.set_default()
    flask_app.extensions["celery"] = celery_app

    @celery_app.task(name="aumrie.process_upload", ignore_result=True)
    def process(rid, key, mode, note):
        return run(rid, key, mode, note)

    return celery_app, process
