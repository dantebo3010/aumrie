"""Server-sent events fan-out: in-process by default, Redis pub/sub across processes.

The 2024 prototype used flask-sse, which always needs Redis. Here the in-memory
broker serves the default single-process mode, and Redis is only needed when a
separate Celery worker publishes updates.
"""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Iterator

CHANNEL = "aumrie-events"


class MemoryBroker:
    def __init__(self) -> None:
        self._subs: list[queue.Queue] = []
        self._lock = threading.Lock()

    def publish(self, event: str, data: dict) -> None:
        msg = (event, json.dumps(data))
        with self._lock:
            for q in list(self._subs):
                q.put(msg)

    def subscribe(self, timeout: float = 15.0) -> Iterator[tuple[str, str] | None]:
        """Register now; the iterator yields ``(event, data)``, or ``None`` on timeout
        so callers can send keep-alives."""
        q: queue.Queue = queue.Queue()
        with self._lock:
            self._subs.append(q)
        return self._iter(q, timeout)

    def _iter(self, q: queue.Queue, timeout: float) -> Iterator[tuple[str, str] | None]:
        try:
            while True:
                try:
                    yield q.get(timeout=timeout)
                except queue.Empty:
                    yield None
        finally:
            with self._lock:
                self._subs.remove(q)

    @property
    def subscribers(self) -> int:
        return len(self._subs)


class RedisBroker:
    def __init__(self, url: str):
        try:
            import redis
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise ImportError("Redis SSE needs pip install 'aumrie[queue]'") from exc
        self.r = redis.Redis.from_url(url)

    def publish(self, event: str, data: dict) -> None:
        self.r.publish(CHANNEL, json.dumps({"event": event, "data": data}))

    def subscribe(self, timeout: float = 15.0) -> Iterator[tuple[str, str] | None]:
        ps = self.r.pubsub(ignore_subscribe_messages=True)
        ps.subscribe(CHANNEL)
        return self._iter(ps, timeout)

    def _iter(self, ps, timeout: float) -> Iterator[tuple[str, str] | None]:
        try:
            while True:
                msg = ps.get_message(timeout=timeout)
                if msg is None:
                    yield None
                    continue
                body = json.loads(msg["data"])
                yield body["event"], json.dumps(body["data"])
        finally:
            ps.close()


def sse_format(event: str, data: str) -> str:
    return f"event: {event}\ndata: {data}\n\n"
