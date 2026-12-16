import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

from sklearn.model_selection import train_test_split

import sys

DENSENET_DIR = Path(__file__).resolve().parent.parent
if str(DENSENET_DIR) not in sys.path:
    sys.path.insert(0, str(DENSENET_DIR))

from train_utils.utils import GetLabel  # noqa: E402


def build_split_for_bone(
    bone_type: str,
    crop_root: Path,
    origin_root: Path,
    label_csv: Path,
    val_ratio: float = 0.2,
    seed: int = 888,
) -> Dict[str, List[str]]:
    getter = GetLabel(str(label_csv))
    suffix = "_1.png" if bone_type == "ulna" else "_2.png"

    valid_dirs: List[str] = []
    valid_labels: List[int] = []

    for entry in sorted(crop_root.iterdir()):
        if not entry.is_dir():
            continue
        name = entry.name
        crop_file = entry / f"{name}{suffix}"
        origin_file = origin_root / f"{name}.jpg"
        if not crop_file.is_file() or not origin_file.is_file():
            continue
        try:
            lbl = getter.get_label(f"{name}.jpg", bone_type)
        except Exception:
            lbl = None
        if lbl in (0, 1):
            valid_dirs.append(str(entry.resolve()))
            valid_labels.append(int(lbl))

    train_dirs, val_dirs = train_test_split(
        valid_dirs,
        test_size=val_ratio,
        random_state=seed,
        stratify=valid_labels,
    )
    return {
        "train": train_dirs,
        "val": val_dirs,
        "stats": {
            "total": len(valid_dirs),
            "train": len(train_dirs),
            "val": len(val_dirs),
            "class_0": valid_labels.count(0),
            "class_1": valid_labels.count(1),
        },
    }


def main() -> None:
    data_root = DENSENET_DIR.parent.parent / "data"
    if not data_root.exists():
        data_root = DENSENET_DIR.parent.parent.parent / "data"
    parser = argparse.ArgumentParser(description="Prepare stratified 80/20 ablation splits.")
    parser.add_argument(
        "--crop-root",
        type=Path,
        default=data_root / "new_exper_2_20" / "Unet_deal_data" / "label_crop",
    )
    parser.add_argument(
        "--origin-root",
        type=Path,
        default=data_root / "original_data" / "All_DRU_pic",
    )
    parser.add_argument(
        "--label-csv",
        type=Path,
        default=data_root / "original_data" / "all_data_2_20.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DENSENET_DIR / "data",
    )
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=888)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for bone in ("radius", "ulna"):
        split = build_split_for_bone(
            bone_type=bone,
            crop_root=args.crop_root,
            origin_root=args.origin_root,
            label_csv=args.label_csv,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        out_path = args.out_dir / f"trainval_{bone}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"train": split["train"], "val": split["val"]}, f, indent=2, ensure_ascii=False)
        print(f"[{bone}] {split['stats']} -> {out_path}")


if __name__ == "__main__":
    main()
