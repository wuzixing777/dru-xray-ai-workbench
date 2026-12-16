import os
import json
import collections
import random
import numpy as np

# 固定好随机种子
seed = 888
# 划分的个数
num = 5
# 训练集占训练验证集的比例
train_ratio = 0.875
# 原始数据集路径
data_path = '/root/DRU/data/dru_data/unet_data/label_crop'
# 划分好数据集后的json文件保存路径
save_path = '/root/DRU/densenet/data'
train_json_path = os.path.join(save_path, 'train.json')
val_json_path = os.path.join(save_path, 'val.json')
test_json_path = os.path.join(save_path, 'test.json')


# 将数据集划分为五等份
def divide(path, n):
    img_names = list(sorted(os.listdir(path)))
    random.shuffle(img_names)

    n_list = [[] for i in range(n)]
    for i, e in enumerate(img_names):
        n_list[i%n].append(e)

    return n_list

# 将数据集写入对应json文件
def f_write(json_path, data, idx, num):
    with open(json_path, 'a+', encoding='utf-8') as f:
        if idx == 0:
            f.write('{\n')
        f.write('\t"fold_' + str(idx) + '": [\n')
        for i_test in data:
            if i_test != data[-1]:
                f.write('\t\t"' + os.path.join(data_path, i_test) + '",\n')
            else:
                f.write('\t\t"' + os.path.join(data_path, i_test) + '"\n')
        if idx != num-1:
            f.write('\t],\n')
        else:
            f.write('\t]\n')
            f.write('}')



if __name__ == '__main__':
    random.seed(seed)
    n_list = divide(data_path, num)
    for idx in range(num):
        # 划分好训练和验证集数据
        train_val_list = []
        for i in range(num):
            if i != idx:
                for ii in n_list[i]:
                    train_val_list.append(ii)
        random.shuffle(train_val_list)
        train_list = train_val_list[:round(len(train_val_list)*train_ratio)]
        val_list = train_val_list[round(len(train_val_list)*train_ratio):]
        # 将训练、验证、测试集数据集写入对应json文件中
        f_write(train_json_path, train_list, idx, num)
        f_write(val_json_path, val_list, idx, num)
        f_write(test_json_path, n_list[idx], idx, num)



