import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torchvision

from .config import PipelineConfig
from .pipeline import _ensure_module_paths, _patch_legacy_modules


class _NestedUNetExportWrapper(nn.Module):
    """Unwraps NestedUNet deep-supervision list output to a single tensor for ONNX."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        return out[-1] if isinstance(out, (list, tuple)) else out


def _verify_onnx(onnx_path: Path, dummy_inputs: list, pt_output: np.ndarray) -> float:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {
        inp.name: tensor.numpy()
        for inp, tensor in zip(sess.get_inputs(), dummy_inputs)
    }
    ort_out = sess.run(None, feed)[0]
    return float(np.max(np.abs(pt_output - ort_out)))


def export_all(cfg: PipelineConfig, opset: int = 13, verify: bool = True) -> None:
    _ensure_module_paths()
    cfg.onnx_dir.mkdir(parents=True, exist_ok=True)
    cpu = torch.device("cpu")

    # 1. NestedUNet
    from unet.model import NestedUNet

    seg_cfg = SimpleNamespace(
        n_channels=3, n_classes=3, deepsupervision=True, bilinear=True
    )
    seg_model = NestedUNet(seg_cfg)
    seg_model.load_state_dict(torch.load(cfg.nested_unet_weights, map_location=cpu))
    seg_wrapper = _NestedUNetExportWrapper(seg_model).eval()

    seg_dummy = torch.randn(1, 3, cfg.seg_input_size, cfg.seg_input_size)
    seg_onnx = cfg.onnx_dir / "nested_unet.onnx"
    torch.onnx.export(
        seg_wrapper,
        seg_dummy,
        str(seg_onnx),
        opset_version=opset,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
    )
    print(f"[Exported] {seg_onnx}")
    if verify:
        with torch.no_grad():
            pt_out = seg_wrapper(seg_dummy).numpy()
        print(f"  -> Max abs diff vs PyTorch: {_verify_onnx(seg_onnx, [seg_dummy], pt_out):.6e}")

    # 2. Radius & Ulna classifiers (supports dual-input FeatureFusion & single-input backbones)
    cls_dummy = torch.randn(1, 3, cfg.cls_input_size, cfg.cls_input_size)
    uald_dummy = torch.randn(1, 1, 368, 512)
    for name, weight_path in (
        ("radius_swin_b", cfg.radius_cls_weights),
        ("ulna_swin_b", cfg.ulna_cls_weights),
    ):
        cls_model = _patch_legacy_modules(
            torch.load(weight_path, map_location=cpu)
        ).eval()
        cls_onnx = cfg.onnx_dir / f"{name}.onnx"
        is_fusion = hasattr(cls_model, "uald")
        if is_fusion:
            export_inputs = (cls_dummy, uald_dummy)
            input_names = ["image", "uald_image"]
            dynamic_axes = {
                "image": {0: "batch"},
                "uald_image": {0: "batch"},
                "logits": {0: "batch"},
            }
        else:
            export_inputs = cls_dummy
            input_names = ["image"]
            dynamic_axes = {"image": {0: "batch"}, "logits": {0: "batch"}}

        torch.onnx.export(
            cls_model,
            export_inputs,
            str(cls_onnx),
            opset_version=opset,
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
        )
        print(f"[Exported] {cls_onnx} (dual_input={is_fusion})")
        if verify:
            with torch.no_grad():
                pt_out = (
                    cls_model(cls_dummy, uald_dummy).numpy()
                    if is_fusion
                    else cls_model(cls_dummy).numpy()
                )
            dummy_list = [cls_dummy, uald_dummy] if is_fusion else [cls_dummy]
            print(f"  -> Max abs diff vs PyTorch: {_verify_onnx(cls_onnx, dummy_list, pt_out):.6e}")

    # 3. Faster R-CNN (best-effort; dynamic ROI ops may require newer opset/PyTorch)
    det_onnx = cfg.onnx_dir / "faster_rcnn.onnx"
    try:
        det_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            pretrained=False,
            progress=False,
            num_classes=2,
            pretrained_backbone=False,
            trainable_backbone_layers=3,
        )
        det_ckpt = torch.load(cfg.faster_rcnn_weights, map_location=cpu)
        det_model.load_state_dict(det_ckpt["model"])
        det_model.eval()

        det_dummy = torch.randn(3, 512, 512)
        torch.onnx.export(
            det_model,
            ([det_dummy],),
            str(det_onnx),
            opset_version=opset,
            input_names=["image"],
            output_names=["boxes", "labels", "scores"],
            dynamic_axes={
                "image": {1: "height", 2: "width"},
                "boxes": {0: "num_dets"},
                "labels": {0: "num_dets"},
                "scores": {0: "num_dets"},
            },
        )
        print(f"[Exported] {det_onnx}")
    except Exception as exc:
        if det_onnx.exists():
            det_onnx.unlink()
        print(
            f"[Skipped] faster_rcnn.onnx export failed ({exc}). "
            "DRUPipeline(backend='onnx') will automatically use PyTorch for Stage 1."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export DRU models to ONNX format.")
    parser.add_argument("--opset", type=int, default=13, help="ONNX opset version")
    parser.add_argument("--no-verify", action="store_true", help="Skip ORT parity check")
    args = parser.parse_args()

    export_all(PipelineConfig(), opset=args.opset, verify=not args.no_verify)


if __name__ == "__main__":
    main()
