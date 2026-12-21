"""Where uploaded photos live: the local filesystem (default) or S3-compatible storage."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .config import AppConfig


class Storage(Protocol):
    def save(self, key: str, data: bytes, content_type: str) -> None: ...
    def read(self, key: str) -> bytes: ...
    def url(self, key: str) -> str: ...


class LocalStorage:
    def __init__(self, root: Path, url_prefix: str = "/uploads/"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.url_prefix = url_prefix

    def _path(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if self.root.resolve() not in p.parents:
            raise ValueError("invalid key")
        return p

    def save(self, key: str, data: bytes, content_type: str) -> None:
        self._path(key).write_bytes(data)

    def read(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def url(self, key: str) -> str:
        return self.url_prefix + key


class S3Storage:
    """Any S3-compatible service (AWS S3, MinIO, Cloudflare R2, ...), configured by env."""

    def __init__(self, cfg: AppConfig, client=None):
        if client is None:
            try:
                import boto3
            except ImportError as exc:  # pragma: no cover - depends on extras
                raise ImportError("AUMRIE_STORAGE=s3 needs pip install 'aumrie[s3]'") from exc
            client = boto3.client("s3", endpoint_url=cfg.s3_endpoint_url, region_name=cfg.s3_region)
        self.s3 = client
        self.bucket = cfg.s3_bucket
        self.public = cfg.s3_public_base_url.rstrip("/") + "/" if cfg.s3_public_base_url else None
        self.keep_local = cfg.s3_keep_local
        self.local = LocalStorage(cfg.uploads_dir) if cfg.s3_keep_local else None

    def save(self, key: str, data: bytes, content_type: str) -> None:
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)
        if self.local is not None:
            self.local.save(key, data, content_type)

    def read(self, key: str) -> bytes:
        if self.local is not None:
            try:
                return self.local.read(key)
            except FileNotFoundError:
                pass
        return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def url(self, key: str) -> str:
        if self.public:
            return self.public + key
        return self.s3.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=3600
        )


def storage_from_config(cfg: AppConfig) -> Storage:
    return S3Storage(cfg) if cfg.storage == "s3" else LocalStorage(cfg.uploads_dir)
