import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

import httpx
import numpy as np

from .config import CODE_DIR


def _send_one(
    url: str, img_path: Path, timeout_s: float
) -> Tuple[int, float, str]:
    t0 = time.perf_counter()
    with open(img_path, "rb") as f:
        data = f.read()
    mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
    with httpx.Client(timeout=timeout_s) as client:
        resp = client.post(url, files={"file": (img_path.name, data, mime)})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    err = "" if resp.status_code == 200 else resp.text[:200]
    return resp.status_code, elapsed_ms, err


def run_load_test(
    url: str, img_dir: Path, concurrency: int, total_requests: int, timeout_s: float
) -> None:
    images = sorted(
        p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not images:
        raise RuntimeError(f"No images found in {img_dir}")

    targets = [images[i % len(images)] for i in range(total_requests)]
    latencies: List[float] = []
    ok = 0
    errors: List[str] = []

    t_wall0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_send_one, url, p, timeout_s) for p in targets]
        for fut in as_completed(futures):
            status, ms, err = fut.result()
            latencies.append(ms)
            if status == 200:
                ok += 1
            else:
                errors.append(f"status={status}: {err}")
    wall_s = time.perf_counter() - t_wall0

    arr = np.array(latencies)
    print(f"=== Load Test ({url}) ===")
    print(f"Concurrency : {concurrency} | Requests: {total_requests} | Success: {ok} | Failed: {len(errors)}")
    print(f"Wall time   : {wall_s:.3f} s | Throughput: {total_requests / wall_s:.2f} QPS")
    print(
        f"Latency (ms): mean={arr.mean():.2f}, p50={np.percentile(arr, 50):.2f}, "
        f"p95={np.percentile(arr, 95):.2f}, p99={np.percentile(arr, 99):.2f}"
    )
    if errors:
        print("Sample errors:", errors[:3])


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent load test for DRU /predict endpoint.")
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--img-dir", type=Path, default=CODE_DIR / "data" / "test_img" / "origin_img")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    run_load_test(args.url, args.img_dir, args.concurrency, args.requests, args.timeout)


if __name__ == "__main__":
    main()
