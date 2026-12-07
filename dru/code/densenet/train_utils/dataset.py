import os
import torch
from torchvision.transforms import functional as F
import numpy as np
from PIL import Image
import cv2
from train_utils.utils import GetLabel
from train_utils.transform import transformer

class my_dataset(torch.utils.data.Dataset):
    def __init__(self, bone_type, img_names, aug=None, img_origin_path=None, label_path='data/all_data_2_20.csv'):
        self.get_labels = GetLabel(label_path)
        if bone_type not in ['radius', 'ulna']:
            raise ValueError('bone_type should be radius or ulna')
        self.bone_type = bone_type
        self.img_names = img_names
        self.aug = aug
        self.uald_transform_params = {'rotate_rate': 0.1, 'angle': 2, 'flip_rate': 0, 'axis': 1, \
                                      'translate_rate': 0.1, 'offsets': [10,10] }
        self.transform = transformer(self.uald_transform_params)
        self.img_origin_path = img_origin_path
        
    # def __getitem__(self, x):
    #     img_path = self.img_names[x]
    #     img_name = os.path.basename(img_path)
    #     label = self.get_labels.get_label(img_name + '.jpg', self.bone_type)
    #     label = torch.as_tensor(label, dtype=torch.int64)
    #     img_path = img_path + '.jpg'
    #     img = Image.open(img_path).convert('RGB')
    #     img = np.array(img)        
    #     img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)
        
    #     if self.aug is not None:
    #         aug_result = self.aug(image=img)
    #         img = aug_result['image']

    #     return img, label

    def __getitem__(self, x):
        img_path = self.img_names[x]
        img_name = os.path.basename(img_path)
        ret = {}
            
        # orignal image
        if self.img_origin_path is not None:
            img_origin = Image.open(os.path.join(self.img_origin_path, img_name + '.jpg')).convert('RGB')

        if self.img_origin_path is not None:
            # uald img
            img_uald = self.get_uald_img(img_origin)
            # img_uald = self.get_uald_img(img)
            img_uald, _ = self.transform(img_uald, img_uald.copy())
            ret['uald_img'] = torch.FloatTensor(img_uald)

        # label
        label = self.get_labels.get_label(img_name + '.jpg', self.bone_type)
        label = torch.as_tensor(label, dtype=torch.int64)
        if self.bone_type == 'ulna':
            img_name = img_name + '_1.png'
        else:
            img_name = img_name + '_2.png'

        # crop image
        img = Image.open(os.path.join(img_path, img_name)).convert('RGB')
        img = np.array(img)
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)

        if self.aug is not None:
            aug_result = self.aug(image=img)
            img = aug_result['image']
        
        ret['img'] = img

        #img = F.to_tensor(img)

        return ret, label

    def __len__(self):
        return len(self.img_names)

    def get_uald_img(self, img):
        # resize, width x height,  channel=1
        img = img.copy().resize([368, 512])
        arr = np.array(img)
        arr = np.mean(arr, 2, dtype=arr.dtype)
        # channel x width x height: 1 x width x height
        arr = np.expand_dims(np.transpose(arr, (1, 0)), 0).astype(np.float32)
        # conveting to float is important, otherwise big bug occurs
        for i in range(arr.shape[0]):
            arr[i] = (arr[i]-arr[i].mean())/(arr[i].std()+1e-20)

        return arr