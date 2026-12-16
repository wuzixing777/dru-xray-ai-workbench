import os
from dataclasses import dataclass
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent


@dataclass
class PipelineConfig:
    """Centralized configuration for the in-memory DRU inference pipeline and API."""

    faster_rcnn_weights: Path = CODE_DIR / "faster_rcnn" / "model_epoch_49.pkl"
    nested_unet_weights: Path = CODE_DIR / "nested_unet" / "checkpoints" / "epoch_188.pth"
    radius_cls_weights: Path = (
        CODE_DIR
        / "densenet"
        / "result"
        / "ablation"
        / "radius_swin_b"
        / "2026-12-08-19-1"
        / "model_epoch_best.pth"
    )
    ulna_cls_weights: Path = (
        CODE_DIR
        / "densenet"
        / "result"
        / "ablation"
        / "ulna_swin_b"
        / "2026-12-08-21-14"
        / "model_epoch_best.pth"
    )

    onnx_dir: Path = Path(__file__).resolve().parent / "onnx_models"
    seg_input_size: int = 256
    seg_threshold: float = 0.8
    cls_input_size: int = 224
    device: str = "cuda:0"
    precision: str = "fp32"

    # Batching & service guardrails
    max_batch_size: int = 8
    max_file_size_mb: int = 10
    max_batch_files: int = 16
    max_concurrency: int = 1
    inference_timeout_s: float = 30.0
    dynamic_batching: bool = True
    batch_max_size: int = 4
    batch_max_wait_ms: int = 20
    batch_max_queue_size: int = 32

    # Clinical review warning thresholds
    det_score_warn_threshold: float = 0.9
    cls_conf_warn_threshold: float = 0.85

    # Human-in-the-loop review store & VLM reporter settings
    review_db_path: Path = Path(__file__).resolve().parent / "review_cases.db"
    vlm_api_base: str = ""
    vlm_api_key: str = ""
    vlm_model: str = ""
    vlm_timeout_s: float = 30.0

    # Media storage decoupling (local static or S3/MinIO)
    media_backend: str = "auto"
    media_dir: Path = Path(__file__).resolve().parent / "media"
    media_url_prefix: str = "/media"
    s3_endpoint: str = ""
    s3_access_key: str = ""
    s3_secret_key: str = ""
    s3_bucket: str = "dru-media"
    s3_region: str = "us-east-1"
    s3_public_url: str = ""
    s3_use_presigned_url: bool = True
    s3_presigned_expire_s: int = 3600

    # Async task queue, SSE & worker decoupling
    load_models: bool = True
    queue_backend: str = "auto"  # "auto" | "redis" | "memory"
    redis_url: str = ""
    redis_stream_key: str = "dru:tasks:stream"
    redis_dlq_key: str = "dru:tasks:dlq"
    redis_consumer_group: str = "dru-workers"
    task_max_retries: int = 3
    task_ttl_s: int = 86400
    worker_mode: str = "embedded"  # "embedded" | "external"
    cors_origins: str = "*"
    frontend_dist_dir: Path = CODE_DIR.parent / "frontend" / "dist"

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        """Build PipelineConfig from environment variables with safe defaults."""
        d = cls()

        def _env_bool(name: str, default: bool) -> bool:
            raw = os.getenv(name)
            if raw is None:
                return default
            return raw.strip().lower() in {"1", "true", "yes", "on"}

        return cls(
            device=os.getenv("DRU_DEVICE", d.device),
            precision=os.getenv("DRU_PRECISION", d.precision).lower(),
            max_concurrency=max(1, int(os.getenv("DRU_MAX_CONCURRENCY", str(d.max_concurrency)))),
            inference_timeout_s=float(os.getenv("DRU_INFERENCE_TIMEOUT_S", str(d.inference_timeout_s))),
            max_file_size_mb=max(1, int(os.getenv("DRU_MAX_FILE_SIZE_MB", str(d.max_file_size_mb)))),
            max_batch_files=max(1, int(os.getenv("DRU_MAX_BATCH_FILES", str(d.max_batch_files)))),
            max_batch_size=max(1, int(os.getenv("DRU_MAX_BATCH_SIZE", str(d.max_batch_size)))),
            dynamic_batching=_env_bool("DRU_DYNAMIC_BATCHING", d.dynamic_batching),
            batch_max_size=max(1, int(os.getenv("DRU_BATCH_MAX_SIZE", str(d.batch_max_size)))),
            batch_max_wait_ms=max(1, int(os.getenv("DRU_BATCH_MAX_WAIT_MS", str(d.batch_max_wait_ms)))),
            batch_max_queue_size=max(
                1, int(os.getenv("DRU_BATCH_MAX_QUEUE_SIZE", str(d.batch_max_queue_size)))
            ),
            review_db_path=Path(os.getenv("DRU_REVIEW_DB_PATH", str(d.review_db_path))),
            vlm_api_base=os.getenv("VLM_API_BASE", d.vlm_api_base),
            vlm_api_key=os.getenv("VLM_API_KEY", d.vlm_api_key),
            vlm_model=os.getenv("VLM_MODEL", d.vlm_model),
            vlm_timeout_s=float(os.getenv("VLM_TIMEOUT_S", str(d.vlm_timeout_s))),
            media_backend=os.getenv("DRU_MEDIA_BACKEND", d.media_backend),
            media_dir=Path(os.getenv("DRU_MEDIA_DIR", str(d.media_dir))),
            media_url_prefix=os.getenv("DRU_MEDIA_URL_PREFIX", d.media_url_prefix),
            s3_endpoint=os.getenv("S3_ENDPOINT", os.getenv("MINIO_ENDPOINT", d.s3_endpoint)),
            s3_access_key=os.getenv("S3_ACCESS_KEY", os.getenv("MINIO_ACCESS_KEY", d.s3_access_key)),
            s3_secret_key=os.getenv("S3_SECRET_KEY", os.getenv("MINIO_SECRET_KEY", d.s3_secret_key)),
            s3_bucket=os.getenv("S3_BUCKET", os.getenv("MINIO_BUCKET", d.s3_bucket)),
            s3_region=os.getenv("S3_REGION", d.s3_region),
            s3_public_url=os.getenv("S3_PUBLIC_URL", d.s3_public_url),
            s3_use_presigned_url=_env_bool("S3_USE_PRESIGNED_URL", d.s3_use_presigned_url),
            load_models=_env_bool("DRU_LOAD_MODELS", d.load_models),
            queue_backend=os.getenv("DRU_QUEUE_BACKEND", d.queue_backend),
            redis_url=os.getenv("REDIS_URL", d.redis_url),
            redis_stream_key=os.getenv("DRU_REDIS_STREAM_KEY", d.redis_stream_key),
            redis_dlq_key=os.getenv("DRU_REDIS_DLQ_KEY", d.redis_dlq_key),
            redis_consumer_group=os.getenv("DRU_REDIS_CONSUMER_GROUP", d.redis_consumer_group),
            task_max_retries=max(1, int(os.getenv("DRU_TASK_MAX_RETRIES", str(d.task_max_retries)))),
            task_ttl_s=max(60, int(os.getenv("DRU_TASK_TTL_S", str(d.task_ttl_s)))),
            worker_mode=os.getenv("DRU_WORKER_MODE", d.worker_mode).lower(),
            cors_origins=os.getenv("DRU_CORS_ORIGINS", d.cors_origins),
            frontend_dist_dir=Path(os.getenv("DRU_FRONTEND_DIST", str(d.frontend_dist_dir))),
        )
