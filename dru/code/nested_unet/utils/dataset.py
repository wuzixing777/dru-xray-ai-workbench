# -*- coding: utf-8 -*-
# @Time    : 2020-02-26 17:55
# @Author  : Zonas
# @Email   : zonas.wang@gmail.com
# @File    : dataset.py
"""

"""
import os
import os.path as osp
import logging

import numpy as np
from PIL import Image
import cv2
import torch
from torch.utils.data import Dataset


class BasicDataset(Dataset):
    def __init__(self, imgs_dir, masks_dir, scale=1, aug=None):
        self.imgs_dir   = imgs_dir
        self.masks_dir  = masks_dir
        self.scale      = scale
        self.aug        = aug
        assert 0 < scale <= 1, 'Scale must be between 0 and 1'

        self.img_names = list(sorted(os.listdir(imgs_dir)))

    def __len__(self):
        return len(self.img_names)

    @classmethod
    def preprocess(cls, img_nd, scale=0):
        if scale == 0:
            if len(img_nd.shape) == 2:
                # mask target image
                img_nd = np.expand_dims(img_nd, axis=2)
            else:
                # grayscale input image
                # scale between 0 and 1
                img_nd = img_nd / 255
            # HWC to CHW
            img_trans = img_nd.transpose((2, 0, 1))
            return img_trans

    def __getitem__(self, i):
        img_name = self.img_names[i]
        img_path = osp.join(self.imgs_dir, img_name)
        mask_path = osp.join(self.masks_dir, img_name.split(".")[0] + ".png")

        img = np.array(Image.open(img_path), dtype=np.uint8)
        mask = np.array(Image.open(mask_path), dtype=np.uint8)

        assert img.shape[:2] == mask.shape, \
            f'Image and mask {img_name} should be the same size, but are {img.size} and {mask.size}'
        
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)

        if self.aug is not None:
            aug_result = self.aug(image=img, mask=mask)
            img = aug_result["image"]
            mask = aug_result["mask"]

        img = self.preprocess(img)
        mask = self.preprocess(mask)


        return {'image': torch.from_numpy(img), 'mask': torch.from_numpy(mask)}
