import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple

import numpy as np
import onnx
import torch
import torch.nn as nn
import torchvision

from .config import PipelineConfig
from .pipeline import _ensure_module_paths

FP16_OP_BLOCK_LIST = [
    "LayerNormalization",
    "Softmax",
    "NonMaxSuppression",
    "RoiAlign",
    "TopK",
    "Cast",
    "Shape",
    "Gather",
    "Range",
]


class _NestedUNetExportWrapper(nn.Module):
    """Unwraps NestedUNet deep-supervision list output to a single tensor for ONNX."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        return out[-1] if isinstance(out, (list, tuple)) else out


class _FP16SingleWrapper(nn.Module):
    """Wraps a half-precision single-input model with FP32 I/O for ONNX export."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model.half()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x.half())
        if isinstance(out, (list, tuple)):
            out = out[-1]
        return out.float()


class _FP16DualWrapper(nn.Module):
    """Wraps a half-precision dual-input FeatureFusion model with FP32 I/O for ONNX export."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model.half()

    def forward(self, x: torch.Tensor, uald_x: torch.Tensor) -> torch.Tensor:
        return self.model(x.half(), uald_x.half()).float()


def _verify_onnx(onnx_path: Path, dummy_inputs: list, pt_output: np.ndarray) -> Tuple[float, float]:
    import onnxruntime as ort

    avail = ort.get_available_providers()
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if torch.cuda.is_available() and "CUDAExecutionProvider" in avail
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    feed = {
        inp.name: tensor.numpy()
        for inp, tensor in zip(sess.get_inputs(), dummy_inputs)
    }
    ort_out = sess.run(None, feed)[0]
    if not np.all(np.isfinite(ort_out)):
        raise RuntimeError(f"Non-finite output detected in {onnx_path}")
    max_diff = float(np.max(np.abs(pt_output - ort_out)))
    pt_flat = pt_output.reshape(-1).astype(np.float64)
    ort_flat = ort_out.reshape(-1).astype(np.float64)
    cos_sim = float(
        np.dot(pt_flat, ort_flat)
        / ((np.linalg.norm(pt_flat) * np.linalg.norm(ort_flat)) + 1e-12)
    )
    return max_diff, cos_sim


def convert_onnx_fp16(src_path: Path, dst_path: Path) -> None:
    from onnxconverter_common import float16

    model = onnx.load(str(src_path))
    resize_aux_inputs = set()
    for node in model.graph.node:
        if node.op_type == "Resize":
            for idx in (1, 2):
                if len(node.input) > idx and node.input[idx]:
                    resize_aux_inputs.add(node.input[idx])

    block_nodes = [
        node.name
        for node in model.graph.node
        if node.op_type == "Constant" and any(o in resize_aux_inputs for o in node.output)
    ]

    model_fp16 = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=FP16_OP_BLOCK_LIST,
        node_block_list=block_nodes,
        disable_shape_infer=True,
    )
    onnx.save(model_fp16, str(dst_path))


def _export_fp16_model(
    model: nn.Module,
    dummy_inputs: tuple,
    src_fp32: Path,
    dst_fp16: Path,
    opset: int,
    input_names: list,
    dynamic_axes: dict,
) -> None:
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        if len(dummy_inputs) == 2:
            wrapped: nn.Module = _FP16DualWrapper(model).to(device).eval()
            cuda_arg = tuple(t.to(device) for t in dummy_inputs)
        else:
            wrapped = _FP16SingleWrapper(model).to(device).eval()
            cuda_arg = dummy_inputs[0].to(device)
        torch.onnx.export(
            wrapped,
            cuda_arg,
            str(dst_fp16),
            opset_version=opset,
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
        )
    else:
        convert_onnx_fp16(src_fp32, dst_fp16)


def export_all(
    cfg: PipelineConfig, opset: int = 13, verify: bool = True, export_fp16: bool = False
) -> None:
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
    with torch.no_grad():
        seg_pt_out = seg_wrapper(seg_dummy).numpy()
    if verify:
        diff, cos = _verify_onnx(seg_onnx, [seg_dummy], seg_pt_out)
        print(f"  -> FP32 vs PyTorch: max_diff={diff:.6e}, cos_sim={cos:.6f}")
    if export_fp16:
        seg_fp16 = cfg.onnx_dir / "nested_unet_fp16.onnx"
        _export_fp16_model(
            seg_wrapper,
            (seg_dummy,),
            seg_onnx,
            seg_fp16,
            opset,
            ["image"],
            {"image": {0: "batch"}, "logits": {0: "batch"}},
        )
        diff16, cos16 = _verify_onnx(seg_fp16, [seg_dummy], seg_pt_out)
        print(f"[Exported] {seg_fp16} -> FP16 vs PyTorch: max_diff={diff16:.6e}, cos_sim={cos16:.6f}")

    # 2. Radius & Ulna classifiers (supports dual-input FeatureFusion & single-input backbones)
    from models.factory import load_classifier_checkpoint

    cls_dummy = torch.randn(1, 3, cfg.cls_input_size, cfg.cls_input_size)
    uald_dummy = torch.randn(1, 1, 368, 512)
    for name, weight_path in (
        ("radius_swin_b", cfg.radius_cls_weights),
        ("ulna_swin_b", cfg.ulna_cls_weights),
    ):
        cls_model = load_classifier_checkpoint(str(weight_path), cpu).eval()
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
        with torch.no_grad():
            pt_out = (
                cls_model(cls_dummy, uald_dummy).numpy()
                if is_fusion
                else cls_model(cls_dummy).numpy()
            )
        dummy_list = [cls_dummy, uald_dummy] if is_fusion else [cls_dummy]
        if verify:
            diff, cos = _verify_onnx(cls_onnx, dummy_list, pt_out)
            print(f"  -> FP32 vs PyTorch: max_diff={diff:.6e}, cos_sim={cos:.6f}")
        if export_fp16:
            cls_fp16 = cfg.onnx_dir / f"{name}_fp16.onnx"
            _export_fp16_model(
                cls_model,
                tuple(dummy_list),
                cls_onnx,
                cls_fp16,
                opset,
                input_names,
                dynamic_axes,
            )
            diff16, cos16 = _verify_onnx(cls_fp16, dummy_list, pt_out)
            print(f"[Exported] {cls_fp16} -> FP16 vs PyTorch: max_diff={diff16:.6e}, cos_sim={cos16:.6f}")

    # 3. Faster R-CNN (kept in FP32 due to dynamic ROI/NMS ops)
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
        print(f"[Exported] {det_onnx} (kept FP32 for dynamic ROI/NMS stability)")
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
    parser.add_argument("--fp16", action="store_true", help="Also convert Stage 2/3 ONNX models to FP16")
    args = parser.parse_args()

    export_all(
        PipelineConfig(),
        opset=args.opset,
        verify=not args.no_verify,
        export_fp16=args.fp16,
    )


if __name__ == "__main__":
    main()
