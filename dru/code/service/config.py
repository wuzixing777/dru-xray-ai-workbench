from pathlib import Path
from dataclasses import dataclass

CODE_DIR = Path(__file__).resolve().parent.parent


@dataclass
class PipelineConfig:
    """Centralized configuration for the in-memory DRU inference pipeline."""

    faster_rcnn_weights: Path = CODE_DIR / "faster_rcnn" / "model_epoch_49.pkl"
    nested_unet_weights: Path = CODE_DIR / "nested_unet" / "checkpoints" / "epoch_188.pth"
    radius_cls_weights: Path = (
        CODE_DIR / "densenet" / "result" / "5_11" / "radius_swin_b" / "2023-05-11-10-12" / "model_epoch_best.pkl"
    )
    ulna_cls_weights: Path = (
        CODE_DIR / "densenet" / "result" / "5_11" / "ulna_swin_b" / "2023-05-11-11-11" / "model_epoch_best.pkl"
    )

    onnx_dir: Path = Path(__file__).resolve().parent / "onnx_models"
    seg_input_size: int = 256
    seg_threshold: float = 0.8
    cls_input_size: int = 224
    device: str = "cuda:0"
