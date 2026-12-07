from cProfile import label
import os
import json
import torch
import torchvision
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2
import logging
from models import densenet, resnet
from models.transformer.models import swin_transformer, vision_transformer
from models.feature_fusion import FeatureFusion
from train_utils import utils
from train_utils.dataset import my_dataset
import numpy as np
import cv2
from torchvision.transforms import functional as F
from torch.utils.data.sampler import  WeightedRandomSampler


def train_one_epoch(model, criterion, optimizer, dataloader_train, device, epoch, print_freq, log, writer, num_classes, resample=None):
    model.train()
    total_loss = 0
    total_correct = 0
    conf_matrix = torch.zeros(num_classes, num_classes)
    for idx, (data, target) in enumerate(dataloader_train):
        img = data['img']
        img_uald = data['uald_img']
        img, img_uald, target = img.to(device), img_uald.to(device), target.to(device)
        if isinstance(model, FeatureFusion):
            output = model(img, img_uald)
        else:
            output = model(img)
        correct = utils.accuracy(output, target)
        loss = criterion(output, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        prediction = torch.max(output, 1)[1]
        total_loss = total_loss + loss.item()
        total_correct = total_correct + float(correct[0]) * target.size(0)
        # 更新混淆矩阵
        conf_matrix = utils.confusion_matrix(prediction, labels=target, conf_matrix=conf_matrix)
        if idx % print_freq == 0 or idx == len(dataloader_train)-1:
            log.info('Train Epoch: {}, iteration: {}, Acc:{}, Loss: {}'.format(epoch, idx, float(correct[0]), loss.item()))
    if(resample == None):
        total_loss /= len(dataloader_train.dataset)
        total_correct /= len(dataloader_train.dataset)
    else:
        total_loss /= resample
        total_correct /= resample
    log.info('Train Epoch: {}, Loss: {:0.4f}, Accuracy:{:0.2f}'.format(epoch, total_loss, total_correct))
    writer.add_scalar('train/loss', total_loss, epoch)
    writer.add_scalar('train/accuracy', total_correct, epoch)
    for i in range((num_classes)):
        sensitivity, precision, specificity = utils.compute_metrics_2(i, conf_matrix)
        log.info('Label: {}, sensitivity: {:0.2f}, precision: {:0.2f}, specificity: {:0.2f}'.format(i, sensitivity, precision, specificity))
        # recall, precision, F1score = utils.compute_metrics_2(i, conf_matrix)
        # log.info('Label: {}, recall: {:0.2f}, precision: {:0.2f}, F1score: {:0.2f}'.format(i, recall, precision, F1score))
            

def evaluate(model, criterion, dataloader_val, device, epoch, log, writer, num_classes):
    model.eval()
    total_loss = 0
    total_correct = 0
    conf_matrix = torch.zeros(num_classes, num_classes)
    with torch.no_grad():
        for idx, (data, target) in enumerate(dataloader_val):
            img = data['img']
            img_uald = data['uald_img']
            img, img_uald, target = img.to(device), img_uald.to(device), target.to(device)
            if isinstance(model, FeatureFusion):
                output = model(img, img_uald)
            else:
                output = model(img)
            prediction = torch.max(output, 1)[1]
            correct = utils.accuracy(output, target)
            loss = criterion(output, target)
            total_correct = total_correct + float(correct[0]) * target.size(0)
            total_loss = total_loss + loss.item()
            # 更新混淆矩阵
            conf_matrix = utils.confusion_matrix(prediction, labels=target, conf_matrix=conf_matrix)

    total_loss /= len(dataloader_val.dataset)
    total_correct /= len(dataloader_val.dataset)
    log.info('Test loss: {:0.4f}, Accuracy:{:0.2f}'.format(total_loss, total_correct))
    writer.add_scalar('val/loss', total_loss, epoch)
    writer.add_scalar('val/accuracy', total_correct, epoch)
    for i in range((num_classes)):
        sensitivity, precision, specificity = utils.compute_metrics_2(i, conf_matrix)
        log.info('Label: {}, sensitivity: {:0.2f}, precision: {:0.2f}, specificity: {:0.2f}'.format(i, sensitivity, precision, specificity))
    return total_correct, conf_matrix
   

def build_model(model_type: str, num_classes: int):
    if model_type == 'feature_fusion':
        return FeatureFusion(num_classes)
    if model_type == 'swin_b':
        model = swin_transformer.swin_b(weights="Swin_B_Weights.IMAGENET1K_V1")
        model.head = torch.nn.Linear(model.head.in_features, num_classes)
        return model
    if model_type == 'vit_b_32':
        model = vision_transformer.vit_b_32(weights='ViT_B_32_Weights.IMAGENET1K_V1')
        model.heads.head = torch.nn.Linear(model.heads.head.in_features, num_classes)
        return model
    if model_type.startswith('resnet'):
        model = resnet.load_model(model_type)()
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_type.startswith('densenet'):
        model = densenet.load_model(model_type)()
        model.classifier = torch.nn.Linear(model.classifier.in_features, num_classes)
        return model
    raise ValueError(f"Unsupported model_type: {model_type}")


def main(args):
    img_origin_path = args.origin_img_path
    import datetime
    datetime_now = datetime.datetime.now()
    date_now = str(datetime_now.date()) + '-' + str(datetime_now.time().hour) + '-' + str(datetime_now.time().minute)
    # 加载训练集和验证集json文件
    with open(args.trainval_data_path,'r') as load_f:
        trainval_json = json.load(load_f)
    # 在 GPU or CPU 上训练
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print('Using {} device training.'.format(device.type))


    data_aug = A.Compose([A.Rotate(30, border_mode=1, p=0.5),
                          A.RandomScale(scale_limit=(0.8, 1.2), p=1.0),
                          A.Resize(height=224, width=224, p=1.0),
                          A.HorizontalFlip(p=0.5),
                          A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                          A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                          ToTensorV2()
                        ])

    data_aug_test = A.Compose([A.Resize(height=224, width=224, p=1.0),
                               A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                               ToTensorV2()
                        ])

    if args.bone_type == 'radius':
        num_classes = 2
        attack_types = ['R0', 'R1']
    else:
        num_classes = 2
        attack_types = ['U0', 'U1']


    # if args.bone_type == 'radius':
    #     num_classes = 3
    #     attack_types = ['R0', 'R1', 'R2']
    # else:
    #     num_classes = 3
    #     attack_types = ['U0', 'U1', 'U2']

    # 固定随机种子
    utils.seed_everything(888)
    dataset_train = my_dataset(args.bone_type, trainval_json['train'], data_aug, img_origin_path)
    dataset_val = my_dataset(args.bone_type, trainval_json['val'], data_aug_test, img_origin_path)

    label_fre = [0] * num_classes
    for data, label in dataset_train:
        label_fre[label] += 1
    weights = [sum(label_fre)/label_fre[label] for data, label in dataset_train]

    weights_loss = torch.ones(num_classes, dtype=torch.float32).to(device)
    for i in range(num_classes):
        if(i == 1 and args.bone_type == 'radius'):
            weights_loss[i] = 5

    sampler = WeightedRandomSampler(weights,
                                    num_samples=500,
                                    replacement=True)

    dataloader_train = torch.utils.data.DataLoader(dataset=dataset_train, 
                                                            batch_size=args.batch_size, 
                                                            shuffle=True)
    dataloader_val = torch.utils.data.DataLoader(dataset=dataset_val, 
                                                            batch_size=1, 
                                                            shuffle=False)
    epochs = args.epochs
    path = os.path.join(args.output_dir, date_now)
    os.makedirs(path, exist_ok=True)
    model = build_model(args.model_type, num_classes)

    model.to(device)

    #define optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0005)
    #optimizer = torch.optim.SGD(params, lr=0.01, momentum=0.9, weight_decay=0.0005)
    #criterion = torch.nn.CrossEntropyLoss(weight=weights_loss)
    criterion = torch.nn.CrossEntropyLoss()

    #log
    os.makedirs('{}/tensorboard'.format(path), exist_ok=True)
    log, writer = utils.init_logger_and_writer('{}/log.txt'.format(path), '{}/tensorboard'.format(path))
    log.info(args)
    log.info("epochs:", epochs)
    log.info(optimizer)
    # lr cos学习率
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=(epochs), T_mult=1)
    best_auc = 0
    for epoch in range(epochs):
        train_one_epoch(model, criterion, optimizer, dataloader_train, device, epoch, 10, log, writer, num_classes)
        lr_scheduler.step()
        auc, conf_matrix = evaluate(model, criterion, dataloader_val, device, epoch, log, writer, num_classes)
        if(best_auc < auc):
            utils.plot_confusion_matrix(conf_matrix, attack_types, path + "/conf_matrix.png", log)
            torch.save(model, path + "/model_epoch_best.pkl")
            best_auc = auc
        if(epoch == epochs//2):
            torch.save(model, path + "/model_epoch_mid.pkl")
        if(epoch == epochs-1):
            torch.save(model, path + "/model_epoch_last.pkl")  
        log.info("-------------------------------------")
        

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    
    # 训练设备类型
    parser.add_argument('--device', default='cuda:0', help='device')
    # 训练验证数据集的json文件路径
    parser.add_argument('--trainval-data-path', default='data/trainval_radius.json', help='trainval_dataset json path')
    # 训练的类型
    parser.add_argument('--bone-type', default='radius', help='the type of bone')
    # 原始全手图像路径（FeatureFusion 使用）
    parser.add_argument('--origin-img-path', default='../../data/original_data/All_DRU_pic', help='original full-hand image dir')
    # 模型类型
    parser.add_argument('--model-type', default='feature_fusion', help='model type: feature_fusion, swin_b, vit_b_32, resnet*, densenet*')
    # 文件保存地址
    parser.add_argument('--output-dir', default='radius_train_result', help='path where to save')
    # 
    parser.add_argument('--lr', default=0.0001, type=float, help='train learning rate')
    parser.add_argument('--epochs', default=50, type=int, metavar='N', help='number of total epochs to run')
    parser.add_argument('--batch-size', default=32, type=int)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    main(args)
