import os
from typing import Any, Dict, Optional

import torch

from models import densenet, resnet
from models.feature_fusion import FeatureFusion
from models.transformer.models import swin_transformer, vision_transformer


def patch_legacy_modules(model: torch.nn.Module) -> torch.nn.Module:
    """Patch pickled PyTorch 1.x modules (e.g. nn.GELU missing `approximate`) for PyTorch 2.x."""
    for mod in model.modules():
        if isinstance(mod, torch.nn.GELU) and not hasattr(mod, "approximate"):
            mod.approximate = "none"
    return model


def build_classifier(
    model_type: str, num_classes: int, pretrained: bool = True
) -> torch.nn.Module:
    """Factory function for DRU bone-grading classifiers."""
    if model_type == "feature_fusion":
        return FeatureFusion(num_classes)
    if model_type == "swin_b":
        weights = "Swin_B_Weights.IMAGENET1K_V1" if pretrained else None
        model = swin_transformer.swin_b(weights=weights)
        model.head = torch.nn.Linear(model.head.in_features, num_classes)
        return model
    if model_type == "vit_b_32":
        weights = "ViT_B_32_Weights.IMAGENET1K_V1" if pretrained else None
        model = vision_transformer.vit_b_32(weights=weights)
        model.heads.head = torch.nn.Linear(model.heads.head.in_features, num_classes)
        return model
    if model_type.startswith("resnet"):
        model = resnet.load_model(model_type)()
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_type.startswith("densenet"):
        model = densenet.load_model(model_type)()
        model.classifier = torch.nn.Linear(model.classifier.in_features, num_classes)
        return model
    raise ValueError(f"Unsupported model_type: {model_type}")


def save_classifier_checkpoint(
    path: str,
    model: torch.nn.Module,
    model_type: str,
    num_classes: int,
    epoch: Optional[int] = None,
    best_acc: Optional[float] = None,
) -> None:
    """Save portable state_dict checkpoint with architecture metadata."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload: Dict[str, Any] = {
        "model_type": model_type,
        "num_classes": num_classes,
        "state_dict": model.state_dict(),
    }
    if epoch is not None:
        payload["epoch"] = epoch
    if best_acc is not None:
        payload["best_acc"] = best_acc
    torch.save(payload, path)


def load_classifier_checkpoint(
    path: str, device: torch.device
) -> torch.nn.Module:
    """Load either a portable state_dict checkpoint (.pth) or a legacy pickled model (.pkl)."""
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        model = build_classifier(
            model_type=ckpt["model_type"],
            num_classes=int(ckpt["num_classes"]),
            pretrained=False,
        )
        model.load_state_dict(ckpt["state_dict"])
        return model.to(device)
    if isinstance(ckpt, torch.nn.Module):
        return patch_legacy_modules(ckpt).to(device)
    raise ValueError(f"Unrecognized checkpoint format at {path}: {type(ckpt)}")
