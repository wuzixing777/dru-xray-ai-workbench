import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Literal, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision.transforms import functional as TF

from .config import CODE_DIR, PipelineConfig


@dataclass
class DRUPrediction:
    """Structured inference result for a single wrist X-ray image."""

    bbox: List[int]
    detection_score: float
    radius_label: int
    radius_probs: List[float]
    ulna_label: int
    ulna_probs: List[float]
    timings_ms: Dict[str, float]

    def to_dict(self) -> Dict:
        return asdict(self)


def _patch_legacy_modules(model: torch.nn.Module) -> torch.nn.Module:
    """Patch pickled PyTorch 1.x modules (e.g. nn.GELU missing `approximate`) for PyTorch 2.x."""
    for mod in model.modules():
        if isinstance(mod, torch.nn.GELU) and not hasattr(mod, "approximate"):
            mod.approximate = "none"
    return model


def _ensure_module_paths() -> None:
    """Add legacy module roots so pickled Swin/UALD and NestedUNet models resolve."""
    for sub in ("densenet", "nested_unet"):
        path_str = str(CODE_DIR / sub)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along axis=1 for numpy arrays."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _prepare_uald_array(image: Image.Image) -> np.ndarray:
    """Match train_utils.dataset.my_dataset.get_uald_img preprocessing -> (1, 1, 368, 512) float32."""
    img_resized = image.convert("RGB").resize([368, 512])
    arr = np.array(img_resized)
    arr = np.mean(arr, 2, dtype=arr.dtype)
    arr = np.expand_dims(np.transpose(arr, (1, 0)), 0).astype(np.float32)
    arr[0] = (arr[0] - arr[0].mean()) / (arr[0].std() + 1e-20)
    return arr[None, ...]


def _extract_largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest 8-connected foreground component; return empty mask if none."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return np.zeros_like(mask, dtype=bool)
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest_label


class DRUPipeline:
    """In-memory three-stage DRU inference pipeline (Detection -> Segmentation -> Classification)."""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        backend: Literal["pytorch", "onnx"] = "pytorch",
    ) -> None:
        self.cfg = config or PipelineConfig()
        self.backend = backend
        self.device = torch.device(
            self.cfg.device if torch.cuda.is_available() else "cpu"
        )
        _ensure_module_paths()

        if backend == "pytorch":
            self._load_pytorch_models()
        elif backend == "onnx":
            self._load_onnx_sessions()
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def _load_pytorch_models(self) -> None:
        # Stage 1: Faster R-CNN
        det_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            pretrained=False,
            progress=False,
            num_classes=2,
            pretrained_backbone=False,
            trainable_backbone_layers=3,
        )
        det_ckpt = torch.load(self.cfg.faster_rcnn_weights, map_location=self.device)
        det_model.load_state_dict(det_ckpt["model"])
        det_model.to(self.device).eval()
        self.det_model = det_model

        # Stage 2: NestedUNet
        from unet.model import NestedUNet

        seg_cfg = SimpleNamespace(
            n_channels=3, n_classes=3, deepsupervision=True, bilinear=True
        )
        seg_model = NestedUNet(seg_cfg)
        seg_model.load_state_dict(
            torch.load(self.cfg.nested_unet_weights, map_location=self.device)
        )
        seg_model.to(self.device).eval()
        self.seg_model = seg_model

        # Stage 3: Radius & Ulna classifiers (supports portable state_dict .pth & legacy .pkl)
        from models.factory import load_classifier_checkpoint

        self.radius_model = load_classifier_checkpoint(
            str(self.cfg.radius_cls_weights), self.device
        )
        self.radius_model.eval()

        self.ulna_model = load_classifier_checkpoint(
            str(self.cfg.ulna_cls_weights), self.device
        )
        self.ulna_model.eval()

    def _load_onnx_sessions(self) -> None:
        import onnxruntime as ort

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if torch.cuda.is_available()
            else ["CPUExecutionProvider"]
        )
        onnx_dir = self.cfg.onnx_dir

        def _make_session(name: str) -> ort.InferenceSession:
            model_path = onnx_dir / f"{name}.onnx"
            if not model_path.exists():
                raise FileNotFoundError(
                    f"ONNX model not found: {model_path}. Run `python -m service.export_onnx` first."
                )
            return ort.InferenceSession(str(model_path), providers=providers)

        self.seg_sess = _make_session("nested_unet")
        self.radius_sess = _make_session("radius_swin_b")
        self.ulna_sess = _make_session("ulna_swin_b")

        det_onnx = onnx_dir / "faster_rcnn.onnx"
        if det_onnx.exists():
            self.det_sess = ort.InferenceSession(str(det_onnx), providers=providers)
            self.det_model = None
        else:
            # Fallback to PyTorch Faster R-CNN if ONNX export was skipped
            self.det_sess = None
            det_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
                pretrained=False,
                progress=False,
                num_classes=2,
                pretrained_backbone=False,
                trainable_backbone_layers=3,
            )
            det_ckpt = torch.load(self.cfg.faster_rcnn_weights, map_location=self.device)
            det_model.load_state_dict(det_ckpt["model"])
            det_model.to(self.device).eval()
            self.det_model = det_model

    def _detect_roi(self, img_rgb: np.ndarray) -> Tuple[np.ndarray, List[int], float]:
        """Stage 1: Detect DRU bounding box and crop RGB ROI in memory."""
        h, w = img_rgb.shape[:2]
        img_tensor = TF.to_tensor(img_rgb)

        if self.backend == "onnx" and self.det_sess is not None:
            input_name = self.det_sess.get_inputs()[0].name
            boxes, labels, scores = self.det_sess.run(
                None, {input_name: img_tensor.numpy()}
            )
            if len(scores) == 0:
                return img_rgb, [0, 0, w, h], 0.0
            best_idx = int(np.argmax(scores))
            box = boxes[best_idx]
            best_score = float(scores[best_idx])
        else:
            with torch.no_grad():
                pred = self.det_model([img_tensor.to(self.device)])[0]
            if len(pred["scores"]) == 0:
                return img_rgb, [0, 0, w, h], 0.0
            best_score_t, best_idx_t = pred["scores"].max(0)
            box = pred["boxes"][int(best_idx_t)].detach().cpu().numpy()
            best_score = float(best_score_t.item())

        xmin = max(0, min(w - 1, round(float(box[0]))))
        ymin = max(0, min(h - 1, round(float(box[1]))))
        xmax = max(xmin + 1, min(w, round(float(box[2]))))
        ymax = max(ymin + 1, min(h, round(float(box[3]))))

        roi = img_rgb[ymin:ymax, xmin:xmax].copy()
        return roi, [xmin, ymin, xmax, ymax], best_score

    def _segment_bones(self, roi_rgb: np.ndarray) -> Dict[str, np.ndarray]:
        """Stage 2: Segment ulna (class 1) and radius (class 2) and mask out background."""
        roi_h, roi_w = roi_rgb.shape[:2]
        resized = cv2.resize(
            roi_rgb,
            (self.cfg.seg_input_size, self.cfg.seg_input_size),
            interpolation=cv2.INTER_LINEAR,
        )
        inp = (resized.astype(np.float32) / 255.0).transpose((2, 0, 1))[None, ...]

        if self.backend == "onnx":
            input_name = self.seg_sess.get_inputs()[0].name
            logits = self.seg_sess.run(None, {input_name: inp})[0]
            probs = _softmax_np(logits)[0]
        else:
            with torch.no_grad():
                inp_t = torch.from_numpy(inp).to(self.device)
                out = self.seg_model(inp_t)
                if isinstance(out, (list, tuple)):
                    out = out[-1]
                probs = F.softmax(out, dim=1).squeeze(0).cpu().numpy()

        # Matches nested_unet/make_img_lbl.py: ["Background", "Ulna", "Radius"]
        bone_class_map = {1: "ulna", 2: "radius"}
        masked_crops: Dict[str, np.ndarray] = {}
        for cls_idx, bone_name in bone_class_map.items():
            prob_up = cv2.resize(
                probs[cls_idx], (roi_w, roi_h), interpolation=cv2.INTER_LINEAR
            )
            mask = _extract_largest_component(prob_up > self.cfg.seg_threshold)
            masked_crops[bone_name] = roi_rgb * mask[..., None].astype(np.uint8)

        return masked_crops

    def _classify_bone(
        self,
        bone_rgb: np.ndarray,
        bone_type: Literal["radius", "ulna"],
        uald_arr: Optional[np.ndarray] = None,
    ) -> Tuple[int, List[float]]:
        """Stage 3: Classify maturity grade for radius or ulna."""
        if not np.any(bone_rgb):
            return -1, [0.0, 0.0]

        resized = cv2.resize(
            bone_rgb,
            (self.cfg.cls_input_size, self.cfg.cls_input_size),
            interpolation=cv2.INTER_LINEAR,
        )
        inp_t = TF.normalize(
            TF.to_tensor(resized), mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
        ).unsqueeze(0)

        if self.backend == "onnx":
            sess = self.radius_sess if bone_type == "radius" else self.ulna_sess
            inputs = sess.get_inputs()
            feed = {inputs[0].name: inp_t.numpy()}
            if len(inputs) > 1 and uald_arr is not None:
                feed[inputs[1].name] = uald_arr
            logits = sess.run(None, feed)[0]
            probs = _softmax_np(logits)[0]
        else:
            model = self.radius_model if bone_type == "radius" else self.ulna_model
            with torch.no_grad():
                if hasattr(model, "uald") and uald_arr is not None:
                    uald_t = torch.from_numpy(uald_arr).to(self.device)
                    logits = model(inp_t.to(self.device), uald_t)
                else:
                    logits = model(inp_t.to(self.device))
                probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        label = int(np.argmax(probs))
        return label, [round(float(p), 4) for p in probs]

    def predict(self, image: Image.Image) -> DRUPrediction:
        """Run full in-memory inference on a PIL Image."""
        t0 = time.perf_counter()
        rgb_img = image.convert("RGB")
        img_rgb = np.array(rgb_img)
        uald_arr = _prepare_uald_array(rgb_img)

        t_det0 = time.perf_counter()
        roi_rgb, bbox, det_score = self._detect_roi(img_rgb)
        t_det = (time.perf_counter() - t_det0) * 1000.0

        t_seg0 = time.perf_counter()
        bone_crops = self._segment_bones(roi_rgb)
        t_seg = (time.perf_counter() - t_seg0) * 1000.0

        t_cls0 = time.perf_counter()
        radius_label, radius_probs = self._classify_bone(
            bone_crops["radius"], "radius", uald_arr
        )
        ulna_label, ulna_probs = self._classify_bone(
            bone_crops["ulna"], "ulna", uald_arr
        )
        t_cls = (time.perf_counter() - t_cls0) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        return DRUPrediction(
            bbox=bbox,
            detection_score=round(det_score, 4),
            radius_label=radius_label,
            radius_probs=radius_probs,
            ulna_label=ulna_label,
            ulna_probs=ulna_probs,
            timings_ms={
                "detection": round(t_det, 2),
                "segmentation": round(t_seg, 2),
                "classification": round(t_cls, 2),
                "total": round(total_ms, 2),
            },
        )
