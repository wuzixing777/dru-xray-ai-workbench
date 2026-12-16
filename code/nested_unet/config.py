# -*- coding: utf-8 -*-
# @Time    : 2020-02-26 17:54
# @Author  : Zonas
# @Email   : zonas.wang@gmail.com
# @File    : config.py
"""

"""
import os


class UNetConfig:

    def __init__(self,
                 seed = 888, #random seed
                 epochs = 200,  # Number of epochs
                 batch_size = 12,    # Batch size
                 validation = 20.0,   # Percent of the data that is used as validation (0-100)
                 out_threshold = 0.8,

                 optimizer='SGD',
                 lr = 0.1,     # learning rate
                 lr_decay_milestones = [50, 100, 150, 180],
                 lr_decay_gamma = 0.3,
                 weight_decay=1e-6,
                 momentum=0.9,
                 nesterov=True,

                 n_channels = 3, # Number of channels in input images
                 n_classes = 3,  # Number of classes in the segmentation
                 scale = 1,    # Downscaling factor of the images

                 load = False,   # Load model from a .pth file
                 save_cp = True,

                 model='NestedUNet',
                 bilinear = True,
                 deepsupervision = True,
                 ):
        super(UNetConfig, self).__init__()

        self.images_dir = '../data/unet_data_2/images'
        self.masks_dir = '../data/unet_data_2/masks'
        self.checkpoints_dir = '../data/unet_data_2/checkpoints_3'
        self.log_path = "../data/unet_data_2/checkpoints/log.txt"
        # self.images_dir = '../data/unet_demo_data/images'
        # self.masks_dir = '../data/unet_demo_data/masks'
        # self.checkpoints_dir = '../data/unet_demo_data/checkpoints'

        self.seed = seed

        self.epochs = epochs
        self.batch_size = batch_size
        self.validation = validation
        self.out_threshold = out_threshold

        self.optimizer = optimizer
        self.lr = lr
        self.lr_decay_milestones = lr_decay_milestones
        self.lr_decay_gamma = lr_decay_gamma
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.nesterov = nesterov

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.scale = scale

        self.load = load
        self.save_cp = save_cp

        self.model = model
        self.bilinear = bilinear
        self.deepsupervision = deepsupervision

        os.makedirs(self.checkpoints_dir, exist_ok=True)
