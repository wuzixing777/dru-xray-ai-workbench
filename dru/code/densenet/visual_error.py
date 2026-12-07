import os
import shutil
import datetime
import json
import cv2
import torch
from torchvision.transforms import functional as F

from train_utils.dataset import my_dataset



def collate_fn_test(batch):
    data = torch.stack([F.to_tensor(cv2.resize(item[0], (224, 224), interpolation=cv2.INTER_LINEAR)) for item in batch])   #torch.stack增加一个维度拼接batch_size个数据
    target = [item[1] for item in batch]
    target = torch.LongTensor(target)          #标签64位int
    return [data, target] 


def main(args):
    datetime_now = datetime.datetime.now()
    date_now = str(datetime_now.date()) + '-' + str(datetime_now.time().hour) + '-' + str(datetime_now.time().minute)
    path = os.path.join(args.output_dir, date_now)
    os.makedirs(path, exist_ok=True)
    # 加载训练集和验证集json文件
    with open(args.trainval_data_path,'r') as load_f:
        trainval_json = json.load(load_f)
    # 在 GPU or CPU 上训练
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print('Using {} device.'.format(device.type))
    # 类别
    if args.bone_type == 'radius':
        num_classes = 2
        attack_types = ['R0', 'R1']
    else:
        num_classes = 2
        attack_types = ['U0', 'U1']
    # 加载测试集
    dataset_val = my_dataset(args.bone_type, trainval_json['val'])
    dataloader_val = torch.utils.data.DataLoader(dataset=dataset_val,   
                                                            batch_size=1, 
                                                            shuffle=False,
                                                            collate_fn=collate_fn_test)

    model = torch.load(args.resume_pth)
    model.eval()
    with torch.no_grad():
        for idx, (data, target) in enumerate(dataloader_val):
            data, target = data.to(device), target.to(device)
            output = model(data)
            output = torch.nn.functional.softmax(output, dim=1)
            prediction = torch.max(output, 1)[1]
            if prediction.item() != target.item():
                print(dataset_val.img_names[idx])
                # src_path = '/root/DRU/data/original_data/All_DRU_pic/' \
                #             + dataset_val.img_names[idx].split('/')[-1] + '.jpg'
                # tgt_path =  os.path.join(path, 
                #                          dataset_val.img_names[idx].split('/')[-1] \
                #                          + 'p_{}_l_{}'.format(prediction.item(), target.item()) + '.jpg')
                # shutil.copy(src_path, tgt_path)
                src_path = '/root/DRU/data/new_exper_2_20/Unet_deal_data/label_crop/' \
                            + dataset_val.img_names[idx].split('/')[-1] + '/' \
                            + dataset_val.img_names[idx].split('/')[-1] + '_2.png'
                tgt_path = os.path.join(path, 
                                        dataset_val.img_names[idx].split('/')[-1] \
                                        + '_l_{}_p_{}_{:0.3f}'.format(target.item(), prediction.item(), output[0][prediction].item()) + '.jpg')
                shutil.copy(src_path, tgt_path)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    
    # 训练设备类型
    parser.add_argument('--device', default='cuda:0', help='device')
    # 训练验证数据集的json文件路径
    parser.add_argument('--trainval-data-path', default='data/trainval_radius.json', help='trainval_dataset json path')
    # 训练的类型
    parser.add_argument('--bone-type', default='radius', help='the type of bone')
    # 模型权重路径
    parser.add_argument('--resume-pth', help='the path of trained model')
    # 文件保存地址
    parser.add_argument('--output-dir', default='radius_train_result', help='path where to save')

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    main(args)
