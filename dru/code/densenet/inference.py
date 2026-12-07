import os
import json
import warnings
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as F

from models.feature_fusion import FeatureFusion


def _patch_legacy_modules(model: torch.nn.Module) -> torch.nn.Module:
    for mod in model.modules():
        if isinstance(mod, torch.nn.GELU) and not hasattr(mod, "approximate"):
            mod.approximate = "none"
    return model


def prepare_uald_tensor(image: Image.Image) -> torch.Tensor:
    """Match train_utils.dataset.my_dataset.get_uald_img preprocessing."""
    img_resized = image.convert("RGB").resize([368, 512])
    arr = np.array(img_resized)
    arr = np.mean(arr, 2, dtype=arr.dtype)
    arr = np.expand_dims(np.transpose(arr, (1, 0)), 0).astype(np.float32)
    arr[0] = (arr[0] - arr[0].mean()) / (arr[0].std() + 1e-20)
    return torch.from_numpy(arr).unsqueeze(0)


def _find_origin_image(origin_dir: str, sample_id: str) -> str:
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        candidate = os.path.join(origin_dir, sample_id + ext)
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"Original image for '{sample_id}' not found in '{origin_dir}'")


def load_data(path):
    dataset = list(sorted(os.listdir(path)))
    radius_dataset = []
    ulna_dataset = []
    for data_dir in dataset:
        dir_path = os.path.join(path, data_dir)
        if not os.path.isdir(dir_path):
            continue
        for name in os.listdir(dir_path):
            label = int(name.split('.png')[0].split('_')[-1])
            assert label in [1, 2]
            if label == 1:
                ulna_dataset.append(os.path.join(dir_path, name))
            elif label == 2:
                radius_dataset.append(os.path.join(dir_path, name))
    return radius_dataset, ulna_dataset


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print('Using {} device.'.format(device.type))

    radius_dataset, ulna_dataset = load_data(args.data_path)
    dataloader_val = radius_dataset if args.bone_type == 'radius' else ulna_dataset

    model = _patch_legacy_modules(torch.load(args.resume_pth, map_location=device))
    model.to(device).eval()

    is_fusion = isinstance(model, FeatureFusion)
    if is_fusion and not args.origin_img_path:
        warnings.warn(
            "Loaded FeatureFusion model without --origin-img-path; "
            "falling back to single-branch inference (x_=None)."
        )

    prediction_dict = {}
    with torch.no_grad():
        for img_path in dataloader_val:
            sample_id = os.path.basename(os.path.dirname(img_path))
            data = np.array(Image.open(img_path).convert("RGB"))
            data = cv2.resize(data, (224, 224), interpolation=cv2.INTER_LINEAR)
            data = F.to_tensor(data)
            data = F.normalize(data, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]).unsqueeze(dim=0).to(device)

            if is_fusion and args.origin_img_path:
                origin_path = _find_origin_image(args.origin_img_path, sample_id)
                with Image.open(origin_path) as origin_img:
                    uald_data = prepare_uald_tensor(origin_img).to(device)
                output = model(data, uald_data)
            else:
                output = model(data)

            output = torch.nn.functional.softmax(output, dim=1)
            prediction = torch.max(output, 1)[1]
            prediction_dict[sample_id] = prediction.item()

    with open(os.path.join(args.output_dir, '{}.json'.format(args.bone_type)), 'w') as f:
        json.dump(prediction_dict, f)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument('--device', default='cuda:0', help='device')
    parser.add_argument("--data-path", default="", help="dataset of test (segmentation crops)")
    parser.add_argument("--origin-img-path", default="", help="optional original full-hand X-ray dir for FeatureFusion UALD branch")
    parser.add_argument('--bone-type', default='radius', help='the type of bone: radius or ulna')
    parser.add_argument('--resume-pth', help='the path of trained model')
    parser.add_argument('--output-dir', default='radius_train_result', help='path where to save')

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    main(args)
