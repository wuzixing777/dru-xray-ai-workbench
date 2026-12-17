import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from unet.model import NestedUNet  # noqa: E402
from utils.dataset_original import BasicDataset  # noqa: E402

CLASS_NAMES = {0: "Background", 1: "Ulna", 2: "Radius"}


def _largest_connected_component(mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return np.zeros_like(mask, dtype=bool)
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest_label


def _init_stats() -> Dict[int, Dict[str, int]]:
    return {c: {"inter": 0, "union": 0, "pred_sum": 0, "gt_sum": 0} for c in CLASS_NAMES}


def _update_stats(stats: Dict[int, Dict[str, int]], pred: np.ndarray, gt: np.ndarray) -> None:
    for c in CLASS_NAMES:
        p_c = pred == c
        g_c = gt == c
        inter = int(np.logical_and(p_c, g_c).sum())
        union = int(np.logical_or(p_c, g_c).sum())
        stats[c]["inter"] += inter
        stats[c]["union"] += union
        stats[c]["pred_sum"] += int(p_c.sum())
        stats[c]["gt_sum"] += int(g_c.sum())


def _finalize_metrics(stats: Dict[int, Dict[str, int]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    dices, ious = [], []
    fg_dices, fg_ious = [], []
    for c, name in CLASS_NAMES.items():
        inter = stats[c]["inter"]
        union = stats[c]["union"]
        denom = stats[c]["pred_sum"] + stats[c]["gt_sum"]
        dice = (2.0 * inter / denom) if denom > 0 else 1.0
        iou = (inter / union) if union > 0 else 1.0
        out[f"{name.lower()}_dice"] = round(dice, 4)
        out[f"{name.lower()}_iou"] = round(iou, 4)
        dices.append(dice)
        ious.append(iou)
        if c > 0:
            fg_dices.append(dice)
            fg_ious.append(iou)
    out["mean_fg_dice"] = round(float(np.mean(fg_dices)), 4)
    out["mean_fg_iou"] = round(float(np.mean(fg_ious)), 4)
    out["mean_dice_all"] = round(float(np.mean(dices)), 4)
    out["mIoU_all"] = round(float(np.mean(ious)), 4)
    return out


def _load_nested_unet(model_path: Path, device: torch.device) -> NestedUNet:
    seg_cfg = SimpleNamespace(
        n_channels=3, n_classes=3, deepsupervision=True, bilinear=True
    )
    net = NestedUNet(seg_cfg)
    net.load_state_dict(torch.load(str(model_path), map_location=device))
    net.to(device).eval()
    return net


def run_morphological_sanity_check(
    model_path: Path,
    images_dir: Path,
    threshold: float = 0.8,
    device_str: str = "cuda:0",
    output_json: Optional[Path] = None,
) -> Dict:
    """Unsupervised morphological & 8-CC denoising check when pixel-level GT masks are unavailable."""
    examples_dir = CURRENT_DIR.parent.parent / "examples"
    target_dir = images_dir if images_dir.is_dir() else examples_dir
    img_paths = sorted(
        p for p in target_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not img_paths:
        raise RuntimeError(f"No images found for sanity check in {target_dir}")

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    net = _load_nested_unet(model_path, device)

    ulna_hits = 0
    radius_hits = 0
    both_hits = 0
    ulna_areas = []
    radius_areas = []
    removed_noise_pixels = []
    latencies_ms = []

    with torch.no_grad():
        for p in img_paths:
            with Image.open(p) as im:
                rgb = np.array(im.convert("RGB"))
            resized = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
            inp = torch.from_numpy((resized.astype(np.float32) / 255.0).transpose((2, 0, 1))[None, ...]).to(device)
            t0 = time.perf_counter()
            out = net(inp)
            if isinstance(out, (list, tuple)):
                out = out[-1]
            probs = F.softmax(out, dim=1)[0].cpu().numpy()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            raw_u = probs[1] > threshold
            raw_r = probs[2] > threshold
            clean_u = _largest_connected_component(raw_u)
            clean_r = _largest_connected_component(raw_r)

            u_ok = bool(np.any(clean_u))
            r_ok = bool(np.any(clean_r))
            ulna_hits += int(u_ok)
            radius_hits += int(r_ok)
            both_hits += int(u_ok and r_ok)
            ulna_areas.append(float(np.mean(clean_u)))
            radius_areas.append(float(np.mean(clean_r)))
            removed_noise_pixels.append(
                int(np.sum(raw_u) - np.sum(clean_u)) + int(np.sum(raw_r) - np.sum(clean_r))
            )

    n = len(img_paths)
    report = {
        "mode": "morphological_sanity_check",
        "model": str(model_path),
        "images_dir": str(target_dir),
        "num_samples": n,
        "threshold": threshold,
        "ulna_detected_rate": round(ulna_hits / n, 4),
        "radius_detected_rate": round(radius_hits / n, 4),
        "both_bones_detected_rate": round(both_hits / n, 4),
        "avg_ulna_area_ratio": round(float(np.mean(ulna_areas)), 4),
        "avg_radius_area_ratio": round(float(np.mean(radius_areas)), 4),
        "avg_noise_pixels_removed_by_8cc": round(float(np.mean(removed_noise_pixels)), 2),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 2),
    }
    print(f"=== NestedUNet Morphological Sanity Check (n={n}, dir={target_dir}) ===")
    print(
        f"  Ulna detected: {ulna_hits}/{n} ({report['ulna_detected_rate']*100:.1f}%) | "
        f"Radius detected: {radius_hits}/{n} ({report['radius_detected_rate']*100:.1f}%) | "
        f"Both: {both_hits}/{n}"
    )
    print(
        f"  8-CC noise pixels removed (avg): {report['avg_noise_pixels_removed_by_8cc']} px | "
        f"Mean latency: {report['mean_latency_ms']} ms/img"
    )
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Saved report -> {output_json}")
    return report


def evaluate_segmentation(
    model_path: Path,
    images_dir: Path,
    masks_dir: Path,
    split: str = "val",
    seed: int = 888,
    val_ratio: float = 0.2,
    threshold: float = 0.8,
    device_str: str = "cuda:0",
    output_json: Optional[Path] = None,
) -> Dict:
    if not images_dir.is_dir() or not masks_dir.is_dir():
        print(
            "[INFO] Local segmentation GT directories not found; "
            "switching to unsupervised morphological sanity check."
        )
        return run_morphological_sanity_check(
            model_path=model_path,
            images_dir=images_dir,
            threshold=threshold,
            device_str=device_str,
            output_json=output_json,
        )

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    ds = BasicDataset(str(images_dir), str(masks_dir), scale=1)

    if split == "val":
        indices = torch.randperm(
            len(ds), generator=torch.Generator().manual_seed(seed)
        ).tolist()
        n_train = round(len(indices) * (1.0 - val_ratio))
        eval_ds = Subset(ds, indices[n_train:])
    elif split == "all":
        eval_ds = ds
    else:
        raise ValueError(f"Unsupported split: {split}")

    loader = DataLoader(eval_ds, batch_size=8, shuffle=False, num_workers=0)

    net = _load_nested_unet(model_path, device)

    raw_stats = _init_stats()
    post_stats = _init_stats()

    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device=device, dtype=torch.float32)
            gt_masks = batch["mask"].squeeze(1).cpu().numpy().astype(np.int64)
            out = net(imgs)
            if isinstance(out, (list, tuple)):
                out = out[-1]
            probs_batch = F.softmax(out, dim=1).cpu().numpy()

            for probs, gt in zip(probs_batch, gt_masks):
                # Mode 1: raw argmax
                pred_raw = np.argmax(probs, axis=0)
                _update_stats(raw_stats, pred_raw, gt)

                # Mode 2: threshold + 8-connected largest component (matches inference_crop.py)
                pred_post = np.zeros_like(gt, dtype=np.int64)
                for cls_idx in (1, 2):
                    comp = _largest_connected_component(probs[cls_idx] > threshold)
                    pred_post[comp] = cls_idx
                _update_stats(post_stats, pred_post, gt)

    gt_fg_pixels = raw_stats[1]["gt_sum"] + raw_stats[2]["gt_sum"]
    if gt_fg_pixels == 0:
        print(
            "[WARNING] All ground-truth masks are empty (no foreground polygon annotations in masks directory). "
            "Refusing to emit misleading Dice=0.0; switching to morphological sanity check."
        )
        return run_morphological_sanity_check(
            model_path=model_path,
            images_dir=images_dir,
            threshold=threshold,
            device_str=device_str,
            output_json=output_json,
        )

    report = {
        "model": str(model_path),
        "split": split,
        "num_samples": len(eval_ds),
        "threshold": threshold,
        "gt_foreground_pixels": gt_fg_pixels,
        "raw_argmax": _finalize_metrics(raw_stats),
        "postproc_8cc": _finalize_metrics(post_stats),
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Saved report -> {output_json}")

    print(f"=== NestedUNet Evaluation ({split}, n={len(eval_ds)}) ===")
    for mode in ("raw_argmax", "postproc_8cc"):
        m = report[mode]
        print(
            f"[{mode:<12}] mIoU(all)={m['mIoU_all']:.4f} | MeanFgDice={m['mean_fg_dice']:.4f} | "
            f"Ulna(Dice={m['ulna_dice']:.4f}, IoU={m['ulna_iou']:.4f}) | "
            f"Radius(Dice={m['radius_dice']:.4f}, IoU={m['radius_iou']:.4f}) | "
            f"Bg(Dice={m['background_dice']:.4f}, IoU={m['background_iou']:.4f})"
        )
    return report


def main() -> None:
    base_data = CURRENT_DIR.parent.parent / "data"
    if not base_data.exists():
        base_data = CURRENT_DIR.parent.parent / "data"
    root_data = base_data / "new_exper_2_20" / "unet_data"
    parser = argparse.ArgumentParser(description="Evaluate NestedUNet Dice/mIoU or run sanity check.")
    parser.add_argument("--model", type=Path, default=CURRENT_DIR / "checkpoints" / "epoch_188.pth")
    parser.add_argument("--images-dir", type=Path, default=root_data / "images")
    parser.add_argument("--masks-dir", type=Path, default=root_data / "masks")
    parser.add_argument("--split", choices=["val", "all"], default="val")
    parser.add_argument("--seed", type=int, default=888)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sanity-check", action="store_true", help="Run unsupervised morphological & 8-CC check.")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    if args.sanity_check:
        run_morphological_sanity_check(
            model_path=args.model,
            images_dir=args.images_dir,
            threshold=args.threshold,
            device_str=args.device,
            output_json=args.output_json,
        )
        return

    evaluate_segmentation(
        model_path=args.model,
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
        split=args.split,
        seed=args.seed,
        val_ratio=args.val_ratio,
        threshold=args.threshold,
        device_str=args.device,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
