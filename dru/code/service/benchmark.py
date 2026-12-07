import argparse
import csv
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image

from .config import CODE_DIR, PipelineConfig
from .pipeline import DRUPipeline


def load_reference_csv(csv_path: Path) -> Dict[str, Tuple[int, int]]:
    ref: Dict[str, Tuple[int, int]] = {}
    if not csv_path.exists():
        return ref
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ref[row["name"]] = (int(row["radius"]), int(row["ulna"]))
    return ref


def run_benchmark(backend: str, device: str, img_dir: Path, ref_csv: Path) -> None:
    cfg = PipelineConfig(device=device)
    t_load0 = time.perf_counter()
    pipeline = DRUPipeline(config=cfg, backend=backend)  # type: ignore[arg-type]
    load_s = time.perf_counter() - t_load0

    images = sorted(
        p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not images:
        raise RuntimeError(f"No images found in {img_dir}")

    # Warmup
    with Image.open(images[0]) as warmup_img:
        pipeline.predict(warmup_img)

    ref = load_reference_csv(ref_csv)
    stage_times: Dict[str, list] = {
        "detection": [],
        "segmentation": [],
        "classification": [],
        "total": [],
    }
    matched = 0
    compared = 0

    t_all0 = time.perf_counter()
    for p in images:
        with Image.open(p) as img:
            res = pipeline.predict(img)
        for k in stage_times:
            stage_times[k].append(res.timings_ms[k])
        stem = p.stem
        if stem in ref:
            compared += 1
            if (res.radius_label, res.ulna_label) == ref[stem]:
                matched += 1
    total_wall_s = time.perf_counter() - t_all0

    print(f"=== Benchmark ({backend} on {pipeline.device}) ===")
    print(f"Model load time : {load_s:.3f} s")
    print(f"Images processed: {len(images)} | Wall time: {total_wall_s:.3f} s | FPS: {len(images)/total_wall_s:.2f}")
    for k, vals in stage_times.items():
        arr = np.array(vals)
        print(
            f"  {k:<15}: mean={arr.mean():.2f} ms, p50={np.percentile(arr, 50):.2f} ms, p95={np.percentile(arr, 95):.2f} ms"
        )
    if compared > 0:
        print(f"Consistency vs legacy predict.csv: {matched}/{compared} ({100.0 * matched / compared:.2f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark in-memory DRUPipeline.")
    parser.add_argument("--backend", choices=["pytorch", "onnx"], default="pytorch")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--img-dir",
        type=Path,
        default=CODE_DIR / "data" / "test_img" / "origin_img",
    )
    parser.add_argument(
        "--ref-csv",
        type=Path,
        default=CODE_DIR / "data" / "test_img" / "densenet" / "predict.csv",
    )
    args = parser.parse_args()
    run_benchmark(args.backend, args.device, args.img_dir, args.ref_csv)


if __name__ == "__main__":
    main()
