import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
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


def evaluate_segmentation(
    model_path: Path,
    images_dir: Path,
    masks_dir: Path,
    split: str = "val",
    seed: int = 888,
    val_ratio: float = 0.2,
    threshold: float = 0.8,
    device_str: str = "cuda:0",
    output_json: Path = CURRENT_DIR / "eval_report.json",
) -> Dict:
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

    seg_cfg = SimpleNamespace(
        n_channels=3, n_classes=3, deepsupervision=True, bilinear=True
    )
    net = NestedUNet(seg_cfg)
    net.load_state_dict(torch.load(str(model_path), map_location=device))
    net.to(device).eval()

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
    report = {
        "model": str(model_path),
        "split": split,
        "num_samples": len(eval_ds),
        "threshold": threshold,
        "gt_foreground_pixels": gt_fg_pixels,
        "raw_argmax": _finalize_metrics(raw_stats),
        "postproc_8cc": _finalize_metrics(post_stats),
    }
    if gt_fg_pixels == 0:
        report["warning"] = (
            "All ground-truth masks are empty (no foreground polygon annotations in masks directory)"
        )
        print(f"[WARNING] {report['warning']}")

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"=== NestedUNet Evaluation ({split}, n={len(eval_ds)}) ===")
    for mode in ("raw_argmax", "postproc_8cc"):
        m = report[mode]
        print(
            f"[{mode:<12}] mIoU(all)={m['mIoU_all']:.4f} | MeanFgDice={m['mean_fg_dice']:.4f} | "
            f"Ulna(Dice={m['ulna_dice']:.4f}, IoU={m['ulna_iou']:.4f}) | "
            f"Radius(Dice={m['radius_dice']:.4f}, IoU={m['radius_iou']:.4f}) | "
            f"Bg(Dice={m['background_dice']:.4f}, IoU={m['background_iou']:.4f})"
        )
    print(f"Saved report -> {output_json}")
    return report


def main() -> None:
    base_data = CURRENT_DIR.parent.parent / "data"
    if not base_data.exists():
        base_data = CURRENT_DIR.parent.parent.parent / "data"
    root_data = base_data / "new_exper_2_20" / "unet_data"
    parser = argparse.ArgumentParser(description="Evaluate NestedUNet Dice and mIoU.")
    parser.add_argument("--model", type=Path, default=CURRENT_DIR / "checkpoints" / "epoch_188.pth")
    parser.add_argument("--images-dir", type=Path, default=root_data / "images")
    parser.add_argument("--masks-dir", type=Path, default=root_data / "masks")
    parser.add_argument("--split", choices=["val", "all"], default="val")
    parser.add_argument("--seed", type=int, default=888)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-json", type=Path, default=CURRENT_DIR / "eval_report.json")
    args = parser.parse_args()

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
