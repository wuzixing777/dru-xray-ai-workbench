import base64
import io
import sys
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision.transforms import functional as TF

from .config import CODE_DIR, PipelineConfig
from .schemas import DRUPrediction

__all__ = [
    "DRUPipeline",
    "DRUPrediction",
    "encode_rgb_to_png_bytes",
    "encode_rgb_to_png_b64",
    "encode_rgba_mask_png",
    "extract_svg_contours",
    "render_mask_overlay",
]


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


def _crop_roi_from_box(
    img_rgb: np.ndarray, box: np.ndarray, score: float
) -> Tuple[np.ndarray, List[int], float]:
    """Clamp bounding box to image bounds and slice RGB ROI."""
    h, w = img_rgb.shape[:2]
    xmin = max(0, min(w - 1, round(float(box[0]))))
    ymin = max(0, min(h - 1, round(float(box[1]))))
    xmax = max(xmin + 1, min(w, round(float(box[2]))))
    ymax = max(ymin + 1, min(h, round(float(box[3]))))
    return img_rgb[ymin:ymax, xmin:xmax].copy(), [xmin, ymin, xmax, ymax], score


def encode_rgb_to_png_bytes(img_rgb: np.ndarray) -> bytes:
    """Encode an RGB uint8 numpy array as raw PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(img_rgb.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def encode_rgb_to_png_b64(img_rgb: np.ndarray) -> str:
    """Encode an RGB uint8 numpy array as a base64 PNG string."""
    return base64.b64encode(encode_rgb_to_png_bytes(img_rgb)).decode("ascii")


def encode_rgba_mask_png(
    mask: np.ndarray, rgb: Tuple[int, int, int], alpha: int = 180
) -> bytes:
    """Encode a boolean mask as a transparent RGBA PNG with colored foreground."""
    h, w = mask.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    if np.any(mask):
        rgba[mask, 0] = rgb[0]
        rgba[mask, 1] = rgb[1]
        rgba[mask, 2] = rgb[2]
        rgba[mask, 3] = alpha
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def extract_svg_contours(
    mask: np.ndarray, epsilon_ratio: float = 0.008
) -> List[List[List[int]]]:
    """Extract simplified polygon contours in ROI pixel coordinates for SVG overlay."""
    if not np.any(mask):
        return []
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons: List[List[List[int]]] = []
    for cnt in contours:
        if len(cnt) < 3:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon_ratio * peri, True)
        pts = approx.reshape(-1, 2)
        if len(pts) >= 3:
            polygons.append([[int(x), int(y)] for x, y in pts])
    return polygons


def render_mask_overlay(
    roi_rgb: np.ndarray,
    ulna_mask: np.ndarray,
    radius_mask: np.ndarray,
    alpha: float = 0.35,
) -> np.ndarray:
    """Overlay Ulna (blue) and Radius (green) segmentation masks and contours onto the ROI."""
    canvas = roi_rgb.astype(np.float32).copy()
    palette = (
        ("Ulna", ulna_mask, np.array([66, 135, 245], dtype=np.float32), (66, 135, 245)),
        ("Radius", radius_mask, np.array([46, 204, 113], dtype=np.float32), (46, 204, 113)),
    )
    for _, mask, color_f, _ in palette:
        if np.any(mask):
            canvas[mask] = (1.0 - alpha) * canvas[mask] + alpha * color_f

    out = np.clip(canvas, 0, 255).astype(np.uint8)
    for _, mask, _, color_t in palette:
        if np.any(mask):
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(out, contours, -1, color_t, thickness=2)

    # Compact legend in top-left corner
    cv2.rectangle(out, (4, 4), (118, 42), (20, 20, 20), thickness=-1)
    cv2.putText(out, "Ulna", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (66, 135, 245), 1, cv2.LINE_AA)
    cv2.putText(out, "Radius", (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (46, 204, 113), 1, cv2.LINE_AA)
    return out


class DRUPipeline:
    """In-memory three-stage DRU inference pipeline (Detection -> Segmentation -> Classification)."""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        backend: Literal["pytorch", "onnx"] = "pytorch",
        precision: Literal["fp32", "fp16"] = "fp32",
    ) -> None:
        self.cfg = config or PipelineConfig()
        self.backend = backend
        self.precision = precision
        self.device = torch.device(
            self.cfg.device if torch.cuda.is_available() else "cpu"
        )
        self.active_providers: List[str] = []
        _ensure_module_paths()

        if backend == "pytorch":
            self._load_pytorch_models()
        elif backend == "onnx":
            self._load_onnx_sessions()
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def _load_pytorch_models(self) -> None:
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

        avail = ort.get_available_providers()
        if torch.cuda.is_available() and "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        onnx_dir = self.cfg.onnx_dir

        def _make_session(name: str) -> ort.InferenceSession:
            suffix = "_fp16" if self.precision == "fp16" else ""
            model_path = onnx_dir / f"{name}{suffix}.onnx"
            if not model_path.exists():
                raise FileNotFoundError(
                    f"ONNX model not found: {model_path}. Run `python -m service.export_onnx --fp16` first."
                )
            return ort.InferenceSession(str(model_path), providers=providers)

        self.seg_sess = _make_session("nested_unet")
        self.radius_sess = _make_session("radius_swin_b")
        self.ulna_sess = _make_session("ulna_swin_b")
        self.active_providers = self.seg_sess.get_providers()

        det_onnx = onnx_dir / "faster_rcnn.onnx"
        if det_onnx.exists():
            self.det_sess = ort.InferenceSession(str(det_onnx), providers=providers)
            self.det_model = None
        else:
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

    def _evaluate_warnings(
        self,
        det_score: float,
        radius_label: int,
        radius_probs: List[float],
        ulna_label: int,
        ulna_probs: List[float],
    ) -> Tuple[bool, List[str]]:
        """Evaluate clinical confidence thresholds and empty-mask conditions."""
        warnings: List[str] = []
        if det_score < self.cfg.det_score_warn_threshold:
            warnings.append(
                f"Low detection confidence ({det_score:.4f} < {self.cfg.det_score_warn_threshold})"
            )
        if radius_label == -1:
            warnings.append("Radius segmentation mask is empty")
        elif max(radius_probs) < self.cfg.cls_conf_warn_threshold:
            warnings.append(
                f"Low radius classification confidence ({max(radius_probs):.4f} < {self.cfg.cls_conf_warn_threshold})"
            )
        if ulna_label == -1:
            warnings.append("Ulna segmentation mask is empty")
        elif max(ulna_probs) < self.cfg.cls_conf_warn_threshold:
            warnings.append(
                f"Low ulna classification confidence ({max(ulna_probs):.4f} < {self.cfg.cls_conf_warn_threshold})"
            )
        return len(warnings) > 0, warnings

    def _detect_roi_batch(
        self, img_rgbs: List[np.ndarray]
    ) -> List[Tuple[np.ndarray, List[int], float]]:
        """Stage 1: Detect DRU bounding boxes and crop RGB ROIs in memory."""
        results: List[Tuple[np.ndarray, List[int], float]] = []

        if self.backend == "onnx" and self.det_sess is not None:
            input_name = self.det_sess.get_inputs()[0].name
            for img_rgb in img_rgbs:
                h, w = img_rgb.shape[:2]
                img_tensor = TF.to_tensor(img_rgb)
                boxes, _, scores = self.det_sess.run(
                    None, {input_name: img_tensor.numpy()}
                )
                if len(scores) == 0:
                    results.append((img_rgb, [0, 0, w, h], 0.0))
                    continue
                best_idx = int(np.argmax(scores))
                results.append(
                    _crop_roi_from_box(img_rgb, boxes[best_idx], float(scores[best_idx]))
                )
        else:
            tensors = [TF.to_tensor(img_rgb).to(self.device) for img_rgb in img_rgbs]
            with torch.no_grad():
                preds = self.det_model(tensors)
            for img_rgb, pred in zip(img_rgbs, preds):
                h, w = img_rgb.shape[:2]
                if len(pred["scores"]) == 0:
                    results.append((img_rgb, [0, 0, w, h], 0.0))
                    continue
                best_score_t, best_idx_t = pred["scores"].max(0)
                box = pred["boxes"][int(best_idx_t)].detach().cpu().numpy()
                results.append(
                    _crop_roi_from_box(img_rgb, box, float(best_score_t.item()))
                )

        return results

    def _segment_bones_batch(
        self, rois_rgb: List[np.ndarray]
    ) -> Tuple[List[Dict[str, np.ndarray]], List[Dict[str, np.ndarray]]]:
        """Stage 2: Batched segmentation returning masked bone crops and raw boolean masks."""
        batch_inp = np.stack(
            [
                (
                    cv2.resize(
                        roi,
                        (self.cfg.seg_input_size, self.cfg.seg_input_size),
                        interpolation=cv2.INTER_LINEAR,
                    ).astype(np.float32)
                    / 255.0
                ).transpose((2, 0, 1))
                for roi in rois_rgb
            ],
            axis=0,
        )

        if self.backend == "onnx":
            input_name = self.seg_sess.get_inputs()[0].name
            logits = self.seg_sess.run(None, {input_name: batch_inp})[0]
            probs_batch = _softmax_np(logits)
        else:
            with torch.no_grad():
                inp_t = torch.from_numpy(batch_inp).to(self.device)
                use_amp = self.precision == "fp16" and self.device.type == "cuda"
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    out = self.seg_model(inp_t)
                    if isinstance(out, (list, tuple)):
                        out = out[-1]
                    probs_batch = F.softmax(out.float(), dim=1).cpu().numpy()

        # Matches nested_unet/make_img_lbl.py: ["Background", "Ulna", "Radius"]
        bone_class_map = {1: "ulna", 2: "radius"}
        crops_list: List[Dict[str, np.ndarray]] = []
        masks_list: List[Dict[str, np.ndarray]] = []
        for roi_rgb, probs in zip(rois_rgb, probs_batch):
            roi_h, roi_w = roi_rgb.shape[:2]
            masked_crops: Dict[str, np.ndarray] = {}
            raw_masks: Dict[str, np.ndarray] = {}
            for cls_idx, bone_name in bone_class_map.items():
                prob_up = cv2.resize(
                    probs[cls_idx], (roi_w, roi_h), interpolation=cv2.INTER_LINEAR
                )
                mask = _extract_largest_component(prob_up > self.cfg.seg_threshold)
                raw_masks[bone_name] = mask
                masked_crops[bone_name] = roi_rgb * mask[..., None].astype(np.uint8)
            crops_list.append(masked_crops)
            masks_list.append(raw_masks)

        return crops_list, masks_list

    def _classify_bone_batch(
        self,
        bone_rgbs: List[np.ndarray],
        bone_type: Literal["radius", "ulna"],
        uald_arrs: List[np.ndarray],
    ) -> List[Tuple[int, List[float]]]:
        """Stage 3: Batched classification for radius or ulna."""
        outputs: List[Tuple[int, List[float]]] = [(-1, [0.0, 0.0])] * len(bone_rgbs)
        valid_indices = [i for i, b in enumerate(bone_rgbs) if np.any(b)]
        if not valid_indices:
            return outputs

        inp_batch = torch.stack(
            [
                TF.normalize(
                    TF.to_tensor(
                        cv2.resize(
                            bone_rgbs[i],
                            (self.cfg.cls_input_size, self.cfg.cls_input_size),
                            interpolation=cv2.INTER_LINEAR,
                        )
                    ),
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5],
                )
                for i in valid_indices
            ],
            dim=0,
        )
        uald_batch = np.concatenate([uald_arrs[i] for i in valid_indices], axis=0)

        if self.backend == "onnx":
            sess = self.radius_sess if bone_type == "radius" else self.ulna_sess
            inputs = sess.get_inputs()
            feed = {inputs[0].name: inp_batch.numpy()}
            if len(inputs) > 1:
                feed[inputs[1].name] = uald_batch
            logits = sess.run(None, feed)[0]
            probs_batch = _softmax_np(logits)
        else:
            model = self.radius_model if bone_type == "radius" else self.ulna_model
            with torch.no_grad():
                use_amp = self.precision == "fp16" and self.device.type == "cuda"
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    if hasattr(model, "uald"):
                        uald_t = torch.from_numpy(uald_batch).to(self.device)
                        logits = model(inp_batch.to(self.device), uald_t)
                    else:
                        logits = model(inp_batch.to(self.device))
                    probs_batch = F.softmax(logits.float(), dim=1).cpu().numpy()

        for idx, probs in zip(valid_indices, probs_batch):
            label = int(np.argmax(probs))
            outputs[idx] = (label, [round(float(p), 4) for p in probs])

        return outputs

    def predict_batch(
        self,
        images: List[Image.Image],
        max_batch_size: Optional[int] = None,
        return_visuals: Union[bool, List[bool]] = False,
    ) -> List[DRUPrediction]:
        """Run chunked, batched in-memory inference on a list of PIL Images."""
        if not images:
            return []
        if isinstance(return_visuals, bool):
            visual_flags = [return_visuals] * len(images)
        else:
            if len(return_visuals) != len(images):
                raise ValueError(
                    f"Length of return_visuals ({len(return_visuals)}) must match images ({len(images)})"
                )
            visual_flags = [bool(v) for v in return_visuals]

        chunk_size = max(1, max_batch_size or self.cfg.max_batch_size)
        all_predictions: List[DRUPrediction] = []

        for start in range(0, len(images), chunk_size):
            chunk = images[start : start + chunk_size]
            chunk_vis = visual_flags[start : start + chunk_size]
            n = len(chunk)
            t0 = time.perf_counter()

            rgb_imgs = [im.convert("RGB") for im in chunk]
            img_rgbs = [np.array(im) for im in rgb_imgs]
            uald_arrs = [_prepare_uald_array(im) for im in rgb_imgs]

            t_det0 = time.perf_counter()
            det_results = self._detect_roi_batch(img_rgbs)
            t_det = (time.perf_counter() - t_det0) * 1000.0 / n

            rois_rgb = [r[0] for r in det_results]
            t_seg0 = time.perf_counter()
            bone_crops_list, raw_masks_list = self._segment_bones_batch(rois_rgb)
            t_seg = (time.perf_counter() - t_seg0) * 1000.0 / n

            t_cls0 = time.perf_counter()
            radius_results = self._classify_bone_batch(
                [bc["radius"] for bc in bone_crops_list], "radius", uald_arrs
            )
            ulna_results = self._classify_bone_batch(
                [bc["ulna"] for bc in bone_crops_list], "ulna", uald_arrs
            )
            t_cls = (time.perf_counter() - t_cls0) * 1000.0 / n

            total_ms = (time.perf_counter() - t0) * 1000.0 / n
            timings = {
                "detection": round(t_det, 2),
                "segmentation": round(t_seg, 2),
                "classification": round(t_cls, 2),
                "total": round(total_ms, 2),
            }

            for (roi_rgb, bbox, det_score), raw_masks, (r_lbl, r_probs), (u_lbl, u_probs), need_vis in zip(
                det_results, raw_masks_list, radius_results, ulna_results, chunk_vis
            ):
                needs_review, warnings = self._evaluate_warnings(
                    det_score, r_lbl, r_probs, u_lbl, u_probs
                )
                roi_b64 = encode_rgb_to_png_b64(roi_rgb) if need_vis else None
                overlay_b64 = (
                    encode_rgb_to_png_b64(
                        render_mask_overlay(roi_rgb, raw_masks["ulna"], raw_masks["radius"])
                    )
                    if need_vis
                    else None
                )
                all_predictions.append(
                    DRUPrediction(
                        bbox=bbox,
                        detection_score=round(det_score, 4),
                        radius_label=r_lbl,
                        radius_probs=r_probs,
                        ulna_label=u_lbl,
                        ulna_probs=u_probs,
                        needs_review=needs_review,
                        warnings=warnings,
                        timings_ms=dict(timings),
                        roi_crop_b64=roi_b64,
                        mask_overlay_b64=overlay_b64,
                    )
                )

        return all_predictions

    def predict(
        self, image: Image.Image, return_visuals: bool = False
    ) -> DRUPrediction:
        """Run full in-memory inference on a single PIL Image."""
        return self.predict_batch([image], max_batch_size=1, return_visuals=return_visuals)[0]

    def predict_staged(
        self,
        image: Image.Image,
        on_stage: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> Tuple[DRUPrediction, Dict[str, Any]]:
        """Run single-image inference with per-stage callbacks and decoupled RGBA/SVG artifacts."""
        t0 = time.perf_counter()
        rgb_img = image.convert("RGB")
        img_rgb = np.array(rgb_img)
        img_h, img_w = img_rgb.shape[:2]
        uald_arr = _prepare_uald_array(rgb_img)

        t_det0 = time.perf_counter()
        roi_rgb, bbox, det_score = self._detect_roi_batch([img_rgb])[0]
        t_det = round((time.perf_counter() - t_det0) * 1000.0, 2)
        roi_h, roi_w = roi_rgb.shape[:2]
        roi_png = encode_rgb_to_png_bytes(roi_rgb)
        if on_stage is not None:
            on_stage(
                "DETECTING",
                {
                    "bbox": bbox,
                    "detection_score": round(det_score, 4),
                    "image_size": [img_w, img_h],
                    "roi_size": [roi_w, roi_h],
                    "detection_ms": t_det,
                },
            )

        t_seg0 = time.perf_counter()
        bone_crops_list, raw_masks_list = self._segment_bones_batch([roi_rgb])
        bone_crops = bone_crops_list[0]
        raw_masks = raw_masks_list[0]
        t_seg = round((time.perf_counter() - t_seg0) * 1000.0, 2)

        ulna_mask = raw_masks["ulna"]
        radius_mask = raw_masks["radius"]
        ulna_mask_png = encode_rgba_mask_png(ulna_mask, (66, 135, 245))
        radius_mask_png = encode_rgba_mask_png(radius_mask, (46, 204, 113))
        overlay_rgb = render_mask_overlay(roi_rgb, ulna_mask, radius_mask)
        overlay_png = encode_rgb_to_png_bytes(overlay_rgb)
        contours = {
            "ulna": extract_svg_contours(ulna_mask),
            "radius": extract_svg_contours(radius_mask),
        }
        if on_stage is not None:
            on_stage(
                "SEGMENTING",
                {
                    "ulna_has_mask": bool(np.any(ulna_mask)),
                    "radius_has_mask": bool(np.any(radius_mask)),
                    "contours": contours,
                    "segmentation_ms": t_seg,
                },
            )

        t_cls0 = time.perf_counter()
        r_lbl, r_probs = self._classify_bone_batch(
            [bone_crops["radius"]], "radius", [uald_arr]
        )[0]
        u_lbl, u_probs = self._classify_bone_batch(
            [bone_crops["ulna"]], "ulna", [uald_arr]
        )[0]
        t_cls = round((time.perf_counter() - t_cls0) * 1000.0, 2)
        needs_review, warnings = self._evaluate_warnings(
            det_score, r_lbl, r_probs, u_lbl, u_probs
        )
        if on_stage is not None:
            on_stage(
                "CLASSIFYING",
                {
                    "radius_label": r_lbl,
                    "radius_probs": r_probs,
                    "ulna_label": u_lbl,
                    "ulna_probs": u_probs,
                    "needs_review": needs_review,
                    "warnings": warnings,
                    "classification_ms": t_cls,
                },
            )

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        pred = DRUPrediction(
            bbox=bbox,
            detection_score=round(det_score, 4),
            radius_label=r_lbl,
            radius_probs=r_probs,
            ulna_label=u_lbl,
            ulna_probs=u_probs,
            needs_review=needs_review,
            warnings=warnings,
            timings_ms={
                "detection": t_det,
                "segmentation": t_seg,
                "classification": t_cls,
                "total": total_ms,
            },
            roi_crop_b64=base64.b64encode(roi_png).decode("ascii"),
            mask_overlay_b64=base64.b64encode(overlay_png).decode("ascii"),
        )
        artifacts: Dict[str, Any] = {
            "roi_png": roi_png,
            "ulna_mask_png": ulna_mask_png,
            "radius_mask_png": radius_mask_png,
            "overlay_png": overlay_png,
            "contours": contours,
            "image_meta": {
                "image_size": [img_w, img_h],
                "roi_size": [roi_w, roi_h],
                "bbox": bbox,
            },
        }
        return pred, artifacts

    def predict_from_bbox(
        self,
        image: Image.Image,
        bbox: List[int],
    ) -> Tuple[DRUPrediction, Dict[str, Any]]:
        """Run Stage 2 (segmentation) and Stage 3 (classification) using a manually provided ROI bbox."""
        t0 = time.perf_counter()
        rgb_img = image.convert("RGB")
        img_rgb = np.array(rgb_img)
        img_h, img_w = img_rgb.shape[:2]
        uald_arr = _prepare_uald_array(rgb_img)

        roi_rgb, clamped_bbox, det_score = _crop_roi_from_box(
            img_rgb, np.array(bbox, dtype=np.float32), score=1.0
        )
        roi_h, roi_w = roi_rgb.shape[:2]
        roi_png = encode_rgb_to_png_bytes(roi_rgb)

        t_seg0 = time.perf_counter()
        bone_crops_list, raw_masks_list = self._segment_bones_batch([roi_rgb])
        bone_crops = bone_crops_list[0]
        raw_masks = raw_masks_list[0]
        t_seg = round((time.perf_counter() - t_seg0) * 1000.0, 2)

        ulna_mask = raw_masks["ulna"]
        radius_mask = raw_masks["radius"]
        ulna_mask_png = encode_rgba_mask_png(ulna_mask, (66, 135, 245))
        radius_mask_png = encode_rgba_mask_png(radius_mask, (46, 204, 113))
        overlay_rgb = render_mask_overlay(roi_rgb, ulna_mask, radius_mask)
        overlay_png = encode_rgb_to_png_bytes(overlay_rgb)
        contours = {
            "ulna": extract_svg_contours(ulna_mask),
            "radius": extract_svg_contours(radius_mask),
        }

        t_cls0 = time.perf_counter()
        r_lbl, r_probs = self._classify_bone_batch(
            [bone_crops["radius"]], "radius", [uald_arr]
        )[0]
        u_lbl, u_probs = self._classify_bone_batch(
            [bone_crops["ulna"]], "ulna", [uald_arr]
        )[0]
        t_cls = round((time.perf_counter() - t_cls0) * 1000.0, 2)
        needs_review, warnings = self._evaluate_warnings(
            det_score, r_lbl, r_probs, u_lbl, u_probs
        )

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        pred = DRUPrediction(
            bbox=clamped_bbox,
            detection_score=round(det_score, 4),
            radius_label=r_lbl,
            radius_probs=r_probs,
            ulna_label=u_lbl,
            ulna_probs=u_probs,
            needs_review=needs_review,
            warnings=warnings,
            timings_ms={
                "detection": 0.0,
                "segmentation": t_seg,
                "classification": t_cls,
                "total": total_ms,
            },
            roi_crop_b64=base64.b64encode(roi_png).decode("ascii"),
            mask_overlay_b64=base64.b64encode(overlay_png).decode("ascii"),
        )
        artifacts: Dict[str, Any] = {
            "roi_png": roi_png,
            "ulna_mask_png": ulna_mask_png,
            "radius_mask_png": radius_mask_png,
            "overlay_png": overlay_png,
            "contours": contours,
            "image_meta": {
                "image_size": [img_w, img_h],
                "roi_size": [roi_w, roi_h],
                "bbox": clamped_bbox,
            },
        }
        return pred, artifacts
