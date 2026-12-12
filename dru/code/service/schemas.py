from dataclasses import asdict, dataclass
from typing import Dict, List, Optional


@dataclass
class DRUPrediction:
    """Structured inference result for a single wrist X-ray image."""

    bbox: List[int]
    detection_score: float
    radius_label: int
    radius_probs: List[float]
    ulna_label: int
    ulna_probs: List[float]
    needs_review: bool
    warnings: List[str]
    timings_ms: Dict[str, float]
    roi_crop_b64: Optional[str] = None
    mask_overlay_b64: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)
