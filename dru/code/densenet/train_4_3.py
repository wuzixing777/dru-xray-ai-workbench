import os
import json
import time
import torch
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2
from sklearn.metrics import f1_score, roc_auc_score
from models.factory import build_classifier, save_classifier_checkpoint
from models.feature_fusion import FeatureFusion
from train_utils import utils
from train_utils.dataset import my_dataset
from torch.utils.data.sampler import WeightedRandomSampler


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
    y_true, y_pred, y_prob = [], [], []
    t_val0 = time.perf_counter()
    with torch.no_grad():
        for idx, (data, target) in enumerate(dataloader_val):
            img = data['img']
            img_uald = data['uald_img']
            img, img_uald, target = img.to(device), img_uald.to(device), target.to(device)
            if isinstance(model, FeatureFusion):
                output = model(img, img_uald)
            else:
                output = model(img)
            probs = torch.softmax(output, dim=1)
            prediction = torch.max(probs, 1)[1]
            correct = utils.accuracy(output, target)
            loss = criterion(output, target)
            total_correct = total_correct + float(correct[0]) * target.size(0)
            total_loss = total_loss + loss.item()
            conf_matrix = utils.confusion_matrix(prediction, labels=target, conf_matrix=conf_matrix)
            y_true.extend(target.cpu().tolist())
            y_pred.extend(prediction.cpu().tolist())
            if num_classes == 2:
                y_prob.extend(probs[:, 1].cpu().tolist())

    avg_val_ms = (time.perf_counter() - t_val0) * 1000.0 / max(len(dataloader_val.dataset), 1)
    total_loss /= len(dataloader_val.dataset)
    total_correct /= len(dataloader_val.dataset)
    macro_f1 = float(f1_score(y_true, y_pred, average='macro')) * 100.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if (num_classes == 2 and len(set(y_true)) > 1) else 0.0
    log.info(
        'Test loss: {:0.4f}, Accuracy:{:0.2f}, Macro-F1:{:0.2f}, AUC:{:0.4f}, AvgValMs:{:0.2f}'.format(
            total_loss, total_correct, macro_f1, roc_auc, avg_val_ms
        )
    )
    writer.add_scalar('val/loss', total_loss, epoch)
    writer.add_scalar('val/accuracy', total_correct, epoch)
    writer.add_scalar('val/macro_f1', macro_f1, epoch)
    writer.add_scalar('val/roc_auc', roc_auc, epoch)
    per_class = {}
    for i in range(num_classes):
        sensitivity, precision, specificity = utils.compute_metrics_2(i, conf_matrix)
        log.info('Label: {}, sensitivity: {:0.2f}, precision: {:0.2f}, specificity: {:0.2f}'.format(i, sensitivity, precision, specificity))
        per_class[f'label_{i}'] = {
            'sensitivity': round(float(sensitivity), 4),
            'precision': round(float(precision), 4),
            'specificity': round(float(specificity), 4),
        }
    return total_correct, macro_f1, roc_auc, conf_matrix, per_class, avg_val_ms
   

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
    dataset_train = my_dataset(args.bone_type, trainval_json['train'], data_aug, img_origin_path, label_path=args.label_path)
    dataset_val = my_dataset(args.bone_type, trainval_json['val'], data_aug_test, img_origin_path, label_path=args.label_path)

    sampler = None
    resample = None
    weights_loss = None
    if args.use_weighted_sampler or args.use_class_weights:
        label_fre = [0] * num_classes
        for _, lbl in dataset_train:
            label_fre[int(lbl)] += 1
        if args.use_weighted_sampler:
            sample_weights = [sum(label_fre) / max(label_fre[int(lbl)], 1) for _, lbl in dataset_train]
            sampler = WeightedRandomSampler(
                sample_weights,
                num_samples=args.sampler_num_samples,
                replacement=True,
            )
            resample = args.sampler_num_samples
        if args.use_class_weights:
            weights_loss = torch.ones(num_classes, dtype=torch.float32).to(device)
            for i in range(num_classes):
                if i == 1 and args.bone_type == 'radius':
                    weights_loss[i] = 5.0

    dataloader_train = torch.utils.data.DataLoader(
        dataset=dataset_train,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
    )
    dataloader_val = torch.utils.data.DataLoader(
        dataset=dataset_val,
        batch_size=1,
        shuffle=False,
    )
    epochs = args.epochs
    path = os.path.join(args.output_dir, date_now)
    os.makedirs(path, exist_ok=True)
    model = build_classifier(args.model_type, num_classes, pretrained=True)

    model.to(device)

    # define optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0005)
    criterion = torch.nn.CrossEntropyLoss(weight=weights_loss)

    # log
    os.makedirs('{}/tensorboard'.format(path), exist_ok=True)
    log, writer = utils.init_logger_and_writer('{}/log.txt'.format(path), '{}/tensorboard'.format(path))
    log.info(args)
    log.info("epochs: %d", epochs)
    log.info(optimizer)
    # lr cos学习率
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=(epochs), T_mult=1)
    best_acc = 0.0
    best_summary = {}
    for epoch in range(epochs):
        train_one_epoch(
            model, criterion, optimizer, dataloader_train, device, epoch, 10, log, writer, num_classes, resample=resample
        )
        lr_scheduler.step()
        acc, macro_f1, roc_auc, conf_matrix, per_class, avg_val_ms = evaluate(
            model, criterion, dataloader_val, device, epoch, log, writer, num_classes
        )
        if best_acc < acc:
            utils.plot_confusion_matrix(conf_matrix, attack_types, path + "/conf_matrix.png", log)
            best_acc = acc
            best_ckpt = os.path.join(path, "model_epoch_best.pth")
            save_classifier_checkpoint(
                best_ckpt,
                model,
                args.model_type,
                num_classes,
                epoch=epoch,
                best_acc=best_acc,
            )
            best_summary = {
                "bone_type": args.bone_type,
                "model_type": args.model_type,
                "epochs": epochs,
                "batch_size": args.batch_size,
                "train_samples": len(dataset_train),
                "val_samples": len(dataset_val),
                "best_epoch": epoch,
                "best_acc": round(float(best_acc), 2),
                "best_macro_f1": round(float(macro_f1), 2),
                "best_auc": round(float(roc_auc), 4),
                "per_class": per_class,
                "avg_val_latency_ms": round(float(avg_val_ms), 2),
                "checkpoint_path": os.path.abspath(best_ckpt),
            }
        if epoch == epochs // 2:
            save_classifier_checkpoint(
                os.path.join(path, "model_epoch_mid.pth"),
                model,
                args.model_type,
                num_classes,
                epoch=epoch,
                best_acc=best_acc,
            )
        if epoch == epochs - 1:
            save_classifier_checkpoint(
                os.path.join(path, "model_epoch_last.pth"),
                model,
                args.model_type,
                num_classes,
                epoch=epoch,
                best_acc=best_acc,
            )
        log.info("-------------------------------------")

    summary_path = os.path.join(path, "metrics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(best_summary, f, indent=2, ensure_ascii=False)
    log.info("Saved metrics summary -> %s", summary_path)
        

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
    # 标签 CSV 路径
    parser.add_argument('--label-path', default='../../data/original_data/all_data_2_20.csv', help='label csv path')
    # 模型类型
    parser.add_argument('--model-type', default='feature_fusion', help='model type: feature_fusion, swin_b, vit_b_32, resnet*, densenet*')
    # 文件保存地址
    parser.add_argument('--output-dir', default='radius_train_result', help='path where to save')
    # 
    parser.add_argument('--lr', default=0.0001, type=float, help='train learning rate')
    parser.add_argument('--epochs', default=50, type=int, metavar='N', help='number of total epochs to run')
    parser.add_argument('--batch-size', default=32, type=int)
    parser.add_argument('--use-weighted-sampler', action='store_true', help='enable WeightedRandomSampler for class imbalance')
    parser.add_argument('--sampler-num-samples', default=500, type=int, help='num_samples when --use-weighted-sampler is enabled')
    parser.add_argument('--use-class-weights', action='store_true', help='enable class-weighted CrossEntropyLoss')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    main(args)
