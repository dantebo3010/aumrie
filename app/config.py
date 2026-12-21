"""App configuration, from environment variables only. No secrets live in code.

=============================  ===========================================================
``AUMRIE_DATA_DIR``            where uploads, results and the event log go (default ``./var``)
``AUMRIE_TASK_MODE``           ``sync`` (default), ``thread`` or ``celery``
``AUMRIE_REDIS_URL``           Redis for Celery and cross-process SSE (``celery`` mode)
``AUMRIE_STORAGE``             ``local`` (default) or ``s3``
``AUMRIE_S3_BUCKET``           bucket name (s3)
``AUMRIE_S3_ENDPOINT_URL``     S3-compatible endpoint, e.g. MinIO or R2 (s3, optional)
``AUMRIE_S3_REGION``           region (s3, optional; ``auto`` for some providers)
``AUMRIE_S3_PUBLIC_BASE_URL``  public URL prefix for objects; else presigned URLs (s3)
``AUMRIE_S3_KEEP_LOCAL``       ``1`` to keep the local copy after upload (s3)
``AUMRIE_CURRENCY``            ISO 4217 code for cost estimates (default ``GBP``)
``AUMRIE_GROUNDING``           ``0`` to stop asking the VLM for boxes (default ``1``)
``AUMRIE_MAX_UPLOAD_MB``       default 16
=============================  ===========================================================

S3 credentials are read by boto3 from its standard sources (``AWS_ACCESS_KEY_ID``,
``AWS_SECRET_ACCESS_KEY``, profiles, instance roles), never from this repo.
The VLM is configured with ``AUMRIE_VLM_*`` (see :mod:`aumrie.vlm.client`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class AppConfig:
    data_dir: Path = Path("var")
    task_mode: str = "sync"
    redis_url: str | None = None
    storage: str = "local"
    s3_bucket: str | None = None
    s3_endpoint_url: str | None = None
    s3_region: str | None = None
    s3_public_base_url: str | None = None
    s3_keep_local: bool = False
    currency: str = "GBP"
    grounding: bool = True
    max_upload_mb: int = 16

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> AppConfig:
        e = os.environ if env is None else env
        cfg = cls(
            data_dir=Path(e.get("AUMRIE_DATA_DIR", "var")),
            task_mode=e.get("AUMRIE_TASK_MODE", "sync"),
            redis_url=e.get("AUMRIE_REDIS_URL") or None,
            storage=e.get("AUMRIE_STORAGE", "local"),
            s3_bucket=e.get("AUMRIE_S3_BUCKET") or None,
            s3_endpoint_url=e.get("AUMRIE_S3_ENDPOINT_URL") or None,
            s3_region=e.get("AUMRIE_S3_REGION") or None,
            s3_public_base_url=e.get("AUMRIE_S3_PUBLIC_BASE_URL") or None,
            s3_keep_local=e.get("AUMRIE_S3_KEEP_LOCAL", "0") == "1",
            currency=e.get("AUMRIE_CURRENCY", "GBP").upper(),
            grounding=e.get("AUMRIE_GROUNDING", "1") != "0",
            max_upload_mb=int(e.get("AUMRIE_MAX_UPLOAD_MB", 16)),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.task_mode not in ("sync", "thread", "celery"):
            raise ValueError("AUMRIE_TASK_MODE must be sync, thread or celery")
        if self.task_mode == "celery" and not self.redis_url:
            raise ValueError("AUMRIE_TASK_MODE=celery needs AUMRIE_REDIS_URL")
        if self.storage not in ("local", "s3"):
            raise ValueError("AUMRIE_STORAGE must be local or s3")
        if self.storage == "s3" and not self.s3_bucket:
            raise ValueError("AUMRIE_STORAGE=s3 needs AUMRIE_S3_BUCKET")

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def results_dir(self) -> Path:
        return self.data_dir / "results"

    @property
    def events_path(self) -> Path:
        return self.data_dir / "events.jsonl"
