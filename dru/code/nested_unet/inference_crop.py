# -*- coding: utf-8 -*-
# @Time    : 2020-02-26 17:53
# @Author  : Zonas
# @Email   : zonas.wang@gmail.com
# @File    : inference.py
"""

"""
import argparse
import logging
import os
import os.path as osp
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import cv2
from tqdm import tqdm

from unet import NestedUNet
from unet import UNet
from utils.dataset_original import BasicDataset
from config import UNetConfig

cfg = UNetConfig()


def frequent_label(labels):
    (values,counts) = np.unique(labels,return_counts=True)
    ind = np.argmax(counts)
    return values[ind]

def inference_one(net, image, device):
    net.eval()

    image_copy = image.copy()
    image_copy = np.array(image_copy)
    image_copy = image_copy.transpose((2, 0, 1))
    img = torch.from_numpy(BasicDataset.preprocess(image, cfg.scale))

    img = img.unsqueeze(0)
    img = img.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        output = net(img)
        if cfg.deepsupervision:
            output = output[-1]

        if cfg.n_classes > 1:
            probs = F.softmax(output, dim=1)
        else:
            probs = torch.sigmoid(output)

        probs = probs.squeeze(0)

        tf = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((image.size[1], image.size[0])),
                transforms.ToTensor()
            ]
        )
        
        if cfg.n_classes == 1:
            probs = tf(probs.cpu())
            mask = probs.squeeze().cpu().numpy()
            return mask > cfg.out_threshold
        else:
            # masks = []
            # for prob in probs:
            #     prob = tf(prob.cpu())
            #     mask = prob.squeeze().cpu().numpy()
            #     mask = mask > cfg.out_threshold
            #     masks.append(mask)

            # return masks
            crop_images = []
            masks = []
            for idx, prob in  enumerate(probs):
                if idx > 0:
                    prob = tf(prob.cpu())
                    mask = prob.squeeze().cpu().numpy()
                    mask = mask > cfg.out_threshold
                    _, labels, _, _ = cv2.connectedComponentsWithStats(mask.astype(np.int8), connectivity=8)
                    area_max = frequent_label(labels[labels > 0])
                    mask[labels != area_max] = False
                    image_copy_ = image_copy.copy()
                    image_copy_ = image_copy_ * mask
                    image_copy_ = image_copy_.transpose((1, 2, 0))
                    masks.append(mask)
                    crop_images.append(image_copy_)

            return masks, crop_images
  
  
def get_args():
    parser = argparse.ArgumentParser(description='Predict masks from input images',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--model', '-m', default='MODEL.pth',
                        metavar='FILE',
                        help="Specify the file in which the model is stored")
    parser.add_argument('--input', '-i', dest='input', type=str, default='',
                        help='Directory of input images')
    parser.add_argument('--output', '-o', dest='output', type=str, default='',
                        help='Directory of ouput images')
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()

    input_imgs = os.listdir(args.input)

    net = eval(cfg.model)(cfg)
    logging.info("Loading model {}".format(args.model))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')
    net.to(device=device)
    net.load_state_dict(torch.load(args.model, map_location=device))

    logging.info("Model loaded !")

    for i, img_name in tqdm(enumerate(input_imgs)):
        logging.info("\nPredicting image {} ...".format(img_name))

        img_path = osp.join(args.input, img_name)
        img = Image.open(img_path)

        mask, crop_image = inference_one(net=net,
                             image=img,
                             device=device)
        img_name_no_ext = osp.splitext(img_name)[0]
        output_img_dir = osp.join(args.output, img_name_no_ext)
        os.makedirs(output_img_dir, exist_ok=True)

        if cfg.n_classes == 1:
            image_idx = Image.fromarray((mask * 255).astype(np.uint8))
            image_idx.save(osp.join(output_img_dir, img_name))
        else:
            for idx in range(0, len(mask)):

                img_name_idx_ = img_name_no_ext + "_" + str(idx+1) + ".png"
                image_idx_ = Image.fromarray((crop_image[idx]))
                image_idx_.save(osp.join(output_img_dir, img_name_idx_))
