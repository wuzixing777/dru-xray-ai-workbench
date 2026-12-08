from pathlib import Path
from dataclasses import dataclass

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
