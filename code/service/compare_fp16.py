import gc
import json
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from .config import CODE_DIR, PipelineConfig
from .pipeline import DRUPipeline, _softmax_np


def _file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024.0 * 1024.0), 2) if path.exists() else 0.0


def _compare_seg_fp32_vs_fp16(cfg: PipelineConfig, img_dir: Path, limit: int = 80) -> Dict:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess_32 = ort.InferenceSession(str(cfg.onnx_dir / "nested_unet.onnx"), providers=providers)
    sess_16 = ort.InferenceSession(str(cfg.onnx_dir / "nested_unet_fp16.onnx"), providers=providers)
    in_32 = sess_32.get_inputs()[0].name
    in_16 = sess_16.get_inputs()[0].name

    img_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:limit]
    stats = {c: {"inter": 0, "union": 0, "sum32": 0, "sum16": 0} for c in (0, 1, 2)}
    max_prob_diffs: List[float] = []

    for p in img_paths:
        with Image.open(p) as im:
            rgb = np.array(im.convert("RGB"))
        resized = cv2.resize(rgb, (cfg.seg_input_size, cfg.seg_input_size), interpolation=cv2.INTER_LINEAR)
        inp = (resized.astype(np.float32) / 255.0).transpose((2, 0, 1))[None, ...]
        p32 = _softmax_np(sess_32.run(None, {in_32: inp})[0])[0]
        p16 = _softmax_np(sess_16.run(None, {in_16: inp})[0])[0]
        max_prob_diffs.append(float(np.max(np.abs(p32 - p16))))
        m32 = np.argmax(p32, axis=0)
        m16 = np.argmax(p16, axis=0)
        for c in (0, 1, 2):
            a = m32 == c
            b = m16 == c
            stats[c]["inter"] += int(np.logical_and(a, b).sum())
            stats[c]["union"] += int(np.logical_or(a, b).sum())
            stats[c]["sum32"] += int(a.sum())
            stats[c]["sum16"] += int(b.sum())

    dices, ious = [], []
    for c in (1, 2):
        denom = stats[c]["sum32"] + stats[c]["sum16"]
        dice = (2.0 * stats[c]["inter"] / denom) if denom > 0 else 1.0
        iou = (stats[c]["inter"] / stats[c]["union"]) if stats[c]["union"] > 0 else 1.0
        dices.append(dice)
        ious.append(iou)

    return {
        "num_images": len(img_paths),
        "ulna_consistency_dice": round(dices[0], 6),
        "radius_consistency_dice": round(dices[1], 6),
        "mean_fg_consistency_dice": round(float(np.mean(dices)), 6),
        "mean_fg_consistency_iou": round(float(np.mean(ious)), 6),
        "max_prob_abs_diff": round(float(max(max_prob_diffs)), 6),
    }


def main() -> None:
    cfg = PipelineConfig()
    test_dir = CODE_DIR / "data" / "test_img" / "origin_img"
    data_root = CODE_DIR.parent / "data"
    if not data_root.exists():
        data_root = CODE_DIR.parent.parent / "data"
    unet_img_dir = data_root / "new_exper_2_20" / "unet_data" / "images"

    image_paths = sorted(
        p for p in test_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    loaded_images = []
    for p in image_paths:
        with Image.open(p) as im:
            loaded_images.append(im.convert("RGB"))

    size_report = {
        name: {
            "fp32_mb": _file_size_mb(cfg.onnx_dir / f"{name}.onnx"),
            "fp16_mb": _file_size_mb(cfg.onnx_dir / f"{name}_fp16.onnx"),
        }
        for name in ("nested_unet", "radius_swin_b", "ulna_swin_b")
    }

    seg_consistency = _compare_seg_fp32_vs_fp16(cfg, unet_img_dir, limit=80)

    configs = [
        ("pytorch", "fp32", 1),
        ("pytorch", "fp32", 4),
        ("pytorch", "fp16", 1),
        ("pytorch", "fp16", 4),
        ("onnx", "fp32", 1),
        ("onnx", "fp32", 4),
        ("onnx", "fp16", 1),
        ("onnx", "fp16", 4),
    ]

    rows = []
    baseline_labels = None

    for backend, precision, batch_size in configs:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        pipe = DRUPipeline(config=cfg, backend=backend, precision=precision)  # type: ignore[arg-type]
        pipe.predict_batch(loaded_images[:batch_size], max_batch_size=batch_size)

        t0 = time.perf_counter()
        preds = []
        for start in range(0, len(loaded_images), batch_size):
            preds.extend(
                pipe.predict_batch(
                    loaded_images[start : start + batch_size], max_batch_size=batch_size
                )
            )
        wall_s = time.perf_counter() - t0

        peak_mem_mb = (
            round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
            if torch.cuda.is_available()
            else 0.0
        )

        labels = [(p.radius_label, p.ulna_label) for p in preds]
        if baseline_labels is None:
            baseline_labels = labels
        agree = sum(a == b for a, b in zip(labels, baseline_labels))

        totals = np.array([p.timings_ms["total"] for p in preds])
        cls_t = np.array([p.timings_ms["classification"] for p in preds])
        seg_t = np.array([p.timings_ms["segmentation"] for p in preds])

        rows.append(
            {
                "backend": backend,
                "precision": precision,
                "batch_size": batch_size,
                "wall_s": round(wall_s, 3),
                "fps": round(len(loaded_images) / wall_s, 2),
                "mean_ms": round(float(totals.mean()), 2),
                "p50_ms": round(float(np.percentile(totals, 50)), 2),
                "p95_ms": round(float(np.percentile(totals, 95)), 2),
                "seg_mean_ms": round(float(seg_t.mean()), 2),
                "cls_mean_ms": round(float(cls_t.mean()), 2),
                "torch_peak_vram_mb": peak_mem_mb,
                "top1_agree_vs_pt_fp32": f"{agree}/{len(labels)} ({100.0 * agree / len(labels):.2f}%)",
            }
        )
        del pipe
        gc.collect()

    report = {
        "model_sizes_mb": size_report,
        "seg_fp32_vs_fp16_consistency": seg_consistency,
        "benchmarks": rows,
    }
    out_path = Path(__file__).resolve().parent / "fp16_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=== ONNX Model Size (MB) ===")
    for k, v in size_report.items():
        print(f"  {k:<15}: FP32={v['fp32_mb']} MB -> FP16={v['fp16_mb']} MB")
    print("\n=== NestedUNet FP32 vs FP16 Self-Consistency (80 images) ===")
    print(f"  {seg_consistency}")
    print("\n=== Precision & Latency Matrix (29 test images, RTX 4060) ===")
    print("| Backend | Precision | Batch | Wall(s) | FPS | Mean(ms) | P50(ms) | P95(ms) | Seg(ms) | Cls(ms) | Agree vs PT-FP32 |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        print(
            f"| {r['backend']} | {r['precision']} | {r['batch_size']} | {r['wall_s']} | {r['fps']} | "
            f"{r['mean_ms']} | {r['p50_ms']} | {r['p95_ms']} | {r['seg_mean_ms']} | {r['cls_mean_ms']} | {r['top1_agree_vs_pt_fp32']} |"
        )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
