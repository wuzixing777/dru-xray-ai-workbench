#!/usr/bin/env python3
"""Download, verify, and extract DRU model weight bundles from GitHub Releases."""

import argparse
import hashlib
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent

BUNDLES: Dict[str, Dict[str, object]] = {
    "onnx-fp16": {
        "filename": "dru-weights-onnx-fp16-v1.0.zip",
        "sha256": "684c3ba4059ab9a72e73d018d64848f713b32c25cb3ac34b181e258ab3a9b637",
        "files": [
            "code/service/onnx_models/faster_rcnn.onnx",
            "code/service/onnx_models/nested_unet_fp16.onnx",
            "code/service/onnx_models/radius_swin_b_fp16.onnx",
            "code/service/onnx_models/ulna_swin_b_fp16.onnx",
        ],
    },
    "pytorch": {
        "filename": "dru-weights-pytorch-v1.0.zip",
        "sha256": "4d52dd1c0e45d20a37455386b0c6b18e4e71a80d029b36c6828e298d2d39e8ce",
        "files": [
            "code/faster_rcnn/model_epoch_49.pkl",
            "code/nested_unet/checkpoints/epoch_188.pth",
            "code/densenet/result/ablation/radius_swin_b/2026-12-08-19-1/model_epoch_best.pth",
            "code/densenet/result/ablation/ulna_swin_b/2026-12-08-21-14/model_epoch_best.pth",
        ],
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> List[str]:
    """Extract zip entries safely while preventing Zip Slip path traversal."""
    dest_resolved = dest_dir.resolve()
    extracted: List[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_resolved / member.filename).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise RuntimeError(f"Unsafe zip entry detected: {member.filename}")
        zf.extractall(dest_resolved)
        extracted = [m.filename for m in zf.infolist() if not m.is_dir()]
    return extracted


def check_weights(variants: List[str]) -> bool:
    all_ok = True
    for variant in variants:
        spec = BUNDLES[variant]
        print(f"[{variant}]")
        for rel in spec["files"]:  # type: ignore[index]
            p = REPO_ROOT / str(rel)
            if p.is_file():
                size_mb = p.stat().st_size / (1024 * 1024)
                print(f"  OK      {rel} ({size_mb:.2f} MB)")
            else:
                print(f"  MISSING {rel}")
                all_ok = False
    return all_ok


def download_file(url: str, dest: Path) -> None:
    print(f"Downloading {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "dru-weights-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        read_bytes = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            read_bytes += len(chunk)
            if total > 0:
                pct = min(100.0, read_bytes * 100.0 / total)
                print(f"\r  {read_bytes / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB ({pct:.1f}%)", end="", flush=True)
        print()


def verify_and_extract(zip_path: Path, expected_sha: str | None) -> None:
    actual_sha = sha256_file(zip_path)
    if expected_sha and actual_sha.lower() != expected_sha.lower():
        raise RuntimeError(
            f"SHA256 mismatch for {zip_path.name}: expected {expected_sha}, got {actual_sha}"
        )
    print(f"SHA256 verified: {actual_sha}")
    extracted = safe_extract_zip(zip_path, REPO_ROOT)
    print(f"Extracted {len(extracted)} file(s) into {REPO_ROOT}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download, verify, and check DRU inference model weights."
    )
    parser.add_argument(
        "--variant",
        choices=["onnx-fp16", "pytorch", "all"],
        default="onnx-fp16",
        help="Weight bundle variant (default: onnx-fp16).",
    )
    parser.add_argument(
        "--repo",
        default="wuzixing777/dru-xray-ai-workbench",
        help="GitHub repository in owner/name format.",
    )
    parser.add_argument(
        "--tag",
        default="v1.0.0",
        help="GitHub Release tag hosting the weight bundles (default: v1.0.0).",
    )
    parser.add_argument(
        "--local-zip",
        type=Path,
        default=None,
        help="Install from a local .zip archive instead of downloading from GitHub.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check whether required local weight files are present without downloading.",
    )
    args = parser.parse_args()

    variants = ["onnx-fp16", "pytorch"] if args.variant == "all" else [args.variant]

    if args.check:
        return 0 if check_weights(variants) else 1

    if args.local_zip is not None:
        zip_path = args.local_zip.resolve()
        if not zip_path.is_file():
            print(f"Local archive not found: {zip_path}", file=sys.stderr)
            return 1
        matched_sha = None
        for spec in BUNDLES.values():
            if spec["filename"] == zip_path.name:
                matched_sha = str(spec["sha256"])
                break
        verify_and_extract(zip_path, matched_sha)
        return 0

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        for variant in variants:
            spec = BUNDLES[variant]
            filename = str(spec["filename"])
            expected_sha = str(spec["sha256"])
            url = f"https://github.com/{args.repo}/releases/download/{args.tag}/{filename}"
            dest = tmp_root / filename
            download_file(url, dest)
            verify_and_extract(dest, expected_sha)

    return 0 if check_weights(variants) else 1


if __name__ == "__main__":
    raise SystemExit(main())
