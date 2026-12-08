import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from .config import CODE_DIR, PipelineConfig
from .pipeline import DRUPipeline, DRUPrediction


def load_reference_csv(csv_path: Path) -> Dict[str, Tuple[int, int]]:
    ref: Dict[str, Tuple[int, int]] = {}
    if not csv_path.exists():
        return ref
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ref[row["name"]] = (int(row["radius"]), int(row["ulna"]))
    return ref


def run_benchmark(
    backend: str,
    device: str,
    img_dir: Path,
    ref_csv: Path,
    batch_size: int = 1,
    precision: str = "fp32",
) -> None:
    cfg = PipelineConfig(device=device, max_batch_size=max(1, batch_size))
    t_load0 = time.perf_counter()
    pipeline = DRUPipeline(config=cfg, backend=backend, precision=precision)  # type: ignore[arg-type]
    load_s = time.perf_counter() - t_load0

    image_paths = sorted(
        p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {img_dir}")

    # Pre-load PIL images so disk I/O doesn't skew GPU batch throughput
    loaded_images: List[Image.Image] = []
    for p in image_paths:
        with Image.open(p) as im:
            loaded_images.append(im.convert("RGB"))

    # Warmup
    warmup_imgs = loaded_images[: min(batch_size, len(loaded_images))]
    pipeline.predict_batch(warmup_imgs, max_batch_size=batch_size)

    ref = load_reference_csv(ref_csv)
    stage_times: Dict[str, list] = {
        "detection": [],
        "segmentation": [],
        "classification": [],
        "total": [],
    }
    all_preds: List[DRUPrediction] = []

    t_all0 = time.perf_counter()
    for start in range(0, len(loaded_images), batch_size):
        chunk = loaded_images[start : start + batch_size]
        preds = pipeline.predict_batch(chunk, max_batch_size=batch_size)
        all_preds.extend(preds)
    total_wall_s = time.perf_counter() - t_all0

    matched = 0
    compared = 0
    review_count = 0
    for p, res in zip(image_paths, all_preds):
        for k in stage_times:
            stage_times[k].append(res.timings_ms[k])
        if res.needs_review:
            review_count += 1
        stem = p.stem
        if stem in ref:
            compared += 1
            if (res.radius_label, res.ulna_label) == ref[stem]:
                matched += 1

    print(f"=== Benchmark ({backend} {precision} on {pipeline.device}, batch_size={batch_size}) ===")
    if pipeline.active_providers:
        print(f"ORT Providers   : {pipeline.active_providers}")
    print(f"Model load time : {load_s:.3f} s")
    print(
        f"Images processed: {len(loaded_images)} | Wall time: {total_wall_s:.3f} s | FPS: {len(loaded_images) / total_wall_s:.2f}"
    )
    for k, vals in stage_times.items():
        arr = np.array(vals)
        print(
            f"  {k:<15}: mean={arr.mean():.2f} ms, p50={np.percentile(arr, 50):.2f} ms, p95={np.percentile(arr, 95):.2f} ms"
        )
    print(f"Needs review    : {review_count}/{len(all_preds)}")
    if compared > 0:
        print(
            f"Consistency vs legacy predict.csv: {matched}/{compared} ({100.0 * matched / compared:.2f}%)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark in-memory DRUPipeline.")
    parser.add_argument("--backend", choices=["pytorch", "onnx"], default="pytorch")
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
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
    run_benchmark(
        args.backend, args.device, args.img_dir, args.ref_csv, args.batch_size, args.precision
    )


if __name__ == "__main__":
    main()
