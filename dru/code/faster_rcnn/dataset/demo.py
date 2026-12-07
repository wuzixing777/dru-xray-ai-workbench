import os
import torch
import torchvision
from torchvision.transforms import functional as F
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt



def load_data(path):
    dataset = list(sorted(os.listdir(path)))
    return dataset

def save_img_lbl(img, path):
    img_ = Image.fromarray(img)
    img_.save(path)


def showbbox(model, img, device, save_path, json_path):
    # 输入的img是0-1范围的tensor        
    model.eval()
    with torch.no_grad():
        '''
        prediction形如：
        [{'boxes': tensor([[1492.6672,  238.4670, 1765.5385,  315.0320],
        [ 887.1390,  256.8106, 1154.6687,  330.2953]], device='cuda:0'), 
        'labels': tensor([1, 1], device='cuda:0'), 
        'scores': tensor([1.0000, 1.0000], device='cuda:0')}]
        '''
        prediction = model([img.to(device)])
       
    best_score, best_dst = prediction[0]['scores'].max(0)

    img = img.permute(1,2,0)  # C,H,W → H,W,C，用来画图
    img = (img * 255).byte().data.cpu()  # * 255，float转0-255
    img = np.array(img)  # tensor → ndarray
    img_ = img.copy()
    xmin = round(prediction[0]['boxes'][int(best_dst)][0].item())
    ymin = round(prediction[0]['boxes'][int(best_dst)][1].item())
    xmax = round(prediction[0]['boxes'][int(best_dst)][2].item())
    ymax = round(prediction[0]['boxes'][int(best_dst)][3].item())
        
    label = prediction[0]['labels'][int(best_dst)].item()
    # 生成预测框，并保存相应图片    
    if label == 1:
        cv2.rectangle(img_, (xmin, ymin), (xmax, ymax), (255, 255, 0), thickness=2)
        cv2.putText(img_, "score:{:0.3f}".format(float(best_score)), (xmin, ymin), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), thickness=2)
        if float(best_score) < 0.9:
            print("{} is low score,{:0.3f}".format(save_path, float(best_score)))
    else:
         print(save_path,"label:0")

    if save_path != "":
        save_img_lbl(img_, save_path)

    # 生成json文件并保存
    img__ = img.copy()
    img__region = img__[ymin:ymax, xmin:xmax]
    if json_path != "":
        save_img_lbl(img__region, json_path)

def main(args):
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    # load model weights
    # https://qiita.com/Seo-4d696b75/items/b231d45e7cca11bf80cf
    # model = torch.load(args.model_path)
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=False, progress=True, num_classes=2, pretrained_backbone=True, trainable_backbone_layers=3)
    # in_features = model.roi_heads.box_predictor.cls_score.in_features
    # model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    model.load_state_dict(torch.load(args.model_path, map_location=device)['model'])
    model.to(device)

    # 检查保存权重文件夹是否存在，不存在则创建（前提需要保存）
    if args.save_path != "":
        if not os.path.exists(args.save_path):
            os.makedirs(args.save_path)
    if args.json_path != "":
        if not os.path.exists(args.json_path):
            os.makedirs(args.json_path)

    # load dataset
    dataset = load_data(args.data_test_path)
    for i in dataset:
        path = os.path.join(args.data_test_path, i)
        save_path = ""
        json_path = ""
        if args.save_path != "":
            save_path = os.path.join(args.save_path, i)
        if args.json_path != "":
            json_path = os.path.join(args.json_path, i)
        img = Image.open(path).convert("RGB")
        img = F.to_tensor(img)
        showbbox(model, img, device, save_path, json_path)



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)

    # 加载模型参数的位置
    parser.add_argument("--model-path", default="", help="model weights path")
    # 测试数据目录
    parser.add_argument("--data-test-path", default="", help="dataset of test")
    # 测试数据集预测完标签后的保存路径
    parser.add_argument("--save-path", default="", help="the path of img_label")
    # 测试数据集生成的 crop img 文件路径
    parser.add_argument("--json-path", default="", help="the path of json_label")

    args = parser.parse_args()
    
    main(args)