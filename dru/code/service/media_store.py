import base64
import logging
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError

from .config import PipelineConfig

logger = logging.getLogger("dru.media_store")

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9_-]+\.png$")


def _validate_segment(value: str, field_name: str) -> str:
    if not _SAFE_SEGMENT_RE.match(value):
        raise ValueError(f"Invalid {field_name}: '{value}'")
    return value


def b64_to_png_bytes(b64_str: str) -> bytes:
    """Decode a base64 PNG string into raw PNG bytes."""
    return base64.b64decode(b64_str.encode("ascii"))


class MediaStore(ABC):
    """Abstract storage interface for decoupled clinical ROI/overlay PNG artifacts."""

    backend_name: str = "abstract"

    @abstractmethod
    def save_png(self, case_id: str, name: str, png_bytes: bytes) -> str:
        """Persist PNG bytes and return an accessible URL or path."""

    @abstractmethod
    def load_bytes(self, case_id: str, name: str) -> bytes:
        """Load raw PNG bytes for an artifact previously saved via save_png."""


class LocalStaticMediaStore(MediaStore):
    """Local filesystem storage served via FastAPI GET /media/{case_id}/{filename}."""

    backend_name = "local"

    def __init__(self, base_dir: Path, url_prefix: str = "/media") -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.url_prefix = url_prefix.rstrip("/") or "/media"

    def save_png(self, case_id: str, name: str, png_bytes: bytes) -> str:
        safe_case = _validate_segment(case_id, "case_id")
        safe_name = _validate_segment(name, "name")
        case_dir = self.base_dir / safe_case
        case_dir.mkdir(parents=True, exist_ok=True)
        target = case_dir / f"{safe_name}.png"
        target.write_bytes(png_bytes)
        return f"{self.url_prefix}/{safe_case}/{safe_name}.png"

    def load_bytes(self, case_id: str, name: str) -> bytes:
        safe_name = _validate_segment(name, "name")
        target = self.resolve_local_path(case_id, f"{safe_name}.png")
        if not target.is_file():
            raise FileNotFoundError(f"Media file not found: {target}")
        return target.read_bytes()

    def resolve_local_path(self, case_id: str, filename: str) -> Path:
        """Safely resolve a stored PNG path while preventing directory traversal."""
        safe_case = _validate_segment(case_id, "case_id")
        if not _SAFE_FILENAME_RE.match(filename):
            raise ValueError(f"Invalid media filename: '{filename}'")
        candidate = (self.base_dir / safe_case / filename).resolve()
        if self.base_dir not in candidate.parents:
            raise ValueError("Path escapes media root directory")
        return candidate


class S3MediaStore(MediaStore):
    """S3 / MinIO-compatible object storage backed by boto3."""

    backend_name = "s3"

    def __init__(
        self,
        endpoint_url: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        region: str = "us-east-1",
        public_url: str = "",
        use_presigned_url: bool = True,
        presigned_expire_s: int = 3600,
        client: Optional[Any] = None,
    ) -> None:
        self.endpoint_url = endpoint_url.strip()
        self.bucket = bucket.strip()
        self.public_url = public_url.strip()
        self.use_presigned_url = use_presigned_url
        self.presigned_expire_s = int(presigned_expire_s)
        self._client = client or boto3.client(
            "s3",
            endpoint_url=self.endpoint_url or None,
            aws_access_key_id=access_key or None,
            aws_secret_access_key=secret_key or None,
            region_name=region or "us-east-1",
            config=BotoConfig(signature_version="s3v4"),
        )
        self.ensure_bucket()

    def ensure_bucket(self) -> None:
        """Best-effort bucket existence check and creation."""
        try:
            self._client.head_bucket(Bucket=self.bucket)
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in {"404", "NoSuchBucket", "NotFound"}:
                try:
                    self._client.create_bucket(Bucket=self.bucket)
                    logger.info("Created S3 bucket '%s'", self.bucket)
                except (ClientError, BotoCoreError) as create_exc:
                    logger.warning(
                        "Failed to create S3 bucket '%s': %s", self.bucket, create_exc
                    )
            else:
                logger.warning("Unable to verify S3 bucket '%s': %s", self.bucket, exc)
        except BotoCoreError as exc:
            logger.warning("S3 endpoint unreachable during bucket check: %s", exc)

    def save_png(self, case_id: str, name: str, png_bytes: bytes) -> str:
        safe_case = _validate_segment(case_id, "case_id")
        safe_name = _validate_segment(name, "name")
        key = f"cases/{safe_case}/{safe_name}.png"
        self._client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=png_bytes,
            ContentType="image/png",
        )
        if self.public_url:
            return f"{self.public_url.rstrip('/')}/{key}"
        if self.use_presigned_url:
            return self._client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket, "Key": key},
                ExpiresIn=self.presigned_expire_s,
            )
        base = self.endpoint_url.rstrip("/")
        return f"{base}/{self.bucket}/{key}"

    def load_bytes(self, case_id: str, name: str) -> bytes:
        safe_case = _validate_segment(case_id, "case_id")
        safe_name = _validate_segment(name, "name")
        key = f"cases/{safe_case}/{safe_name}.png"
        resp = self._client.get_object(Bucket=self.bucket, Key=key)
        return resp["Body"].read()


def create_media_store(cfg: PipelineConfig) -> MediaStore:
    """Factory selecting S3MediaStore or LocalStaticMediaStore from PipelineConfig."""
    mode = cfg.media_backend.strip().lower()
    if mode == "s3" or (mode == "auto" and cfg.s3_endpoint and cfg.s3_bucket):
        return S3MediaStore(
            endpoint_url=cfg.s3_endpoint,
            access_key=cfg.s3_access_key,
            secret_key=cfg.s3_secret_key,
            bucket=cfg.s3_bucket,
            region=cfg.s3_region,
            public_url=cfg.s3_public_url,
            use_presigned_url=cfg.s3_use_presigned_url,
            presigned_expire_s=cfg.s3_presigned_expire_s,
        )
    return LocalStaticMediaStore(
        base_dir=cfg.media_dir,
        url_prefix=cfg.media_url_prefix,
    )
