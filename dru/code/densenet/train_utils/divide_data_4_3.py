import os
import json
import random
import shutil

# radius、ulna的json文件路径
radius_path = '/root/DRU/densenet/data/radius_after.json'
ulna_path = '/root/DRU/densenet/data/ulna_after.json'

# 生成的训练集和验证集json路径
trainval_radius_path = '/root/DRU/densenet/data/json/trainval_radius_after_add3.json'
trainval_ulna_path = '/root/DRU/densenet/data/json/trainval_ulna_after_add3.json'

# 图像路径
train_img = '/root/DRU/densenet/data/img/train_after'
val_img = '/root/DRU/densenet/data/img/test_after'

# 加载json文件
with open(radius_path,'r') as load_r:
    r_load_dict = json.load(load_r)
with open(ulna_path,'r') as load_u:
    u_load_dict = json.load(load_u)

# 统计各类验证集的数量
radius_num = len(r_load_dict['3'] + r_load_dict['4'] + r_load_dict['5'] + r_load_dict['6'] + r_load_dict['8'] + r_load_dict['10'])
ulna_num = len(u_load_dict['3'] + u_load_dict['4'] + u_load_dict['6'] + u_load_dict['8'])
r_per_num = round(radius_num * 0.25) // 4
u_per_num = round(ulna_num * 0.25) // 3

# 读取出符合类的图片
radius = []
radius.append(r_load_dict['3'] + r_load_dict['4'] + r_load_dict['5']) #r1
radius.append(r_load_dict['6'])                    #r2
radius.append(r_load_dict['8'])                    #r3
radius.append(r_load_dict['10'])                   #r4
ulna = []
ulna.append(u_load_dict['3'] + u_load_dict['4'])   #u1
ulna.append(u_load_dict['6'])                      #u2
ulna.append(u_load_dict['8'])                      #u3


# 选出两中bone训练集和验证集
# 固定住随机种子，方便复现
random.seed(888)
data_val_r = []
data_train_r = []
data_val_u = []
data_train_u = []
for i in range(len(radius)):
    r_i = radius[i]
    random.shuffle(r_i)
    data_val_r = data_val_r + r_i[0:r_per_num]
    data_train_r =data_train_r + r_i[r_per_num:]
    # CP图片
    # os.makedirs(os.path.join(train_img, 'R'+str(i)), exist_ok=True)
    # os.makedirs(os.path.join(val_img, 'R'+str(i)), exist_ok=True)
    # for i_val in r_i[0:r_per_num]:
    #     shutil.copy(i_val+'.jpg', os.path.join(val_img, 'R'+str(i)))
    # for i_train in  r_i[r_per_num:]:
    #     shutil.copy(i_train+'.jpg', os.path.join(train_img, 'R'+str(i)))
for i in range(len(ulna)):
    u_i = ulna[i]
    random.shuffle(u_i)
    data_val_u = data_val_u + u_i[0:u_per_num]
    data_train_u = data_train_u + u_i[u_per_num:]
    # CP图片
    # os.makedirs(os.path.join(train_img, 'U'+str(i)), exist_ok=True)
    # os.makedirs(os.path.join(val_img, 'U'+str(i)), exist_ok=True)
    # for i_val in u_i[0:u_per_num]:
    #     shutil.copy(i_val+'.jpg', os.path.join(val_img, 'U'+str(i)))
    # for i_train in  u_i[u_per_num:]:
    #     shutil.copy(i_train+'.jpg', os.path.join(train_img, 'U'+str(i)))

# 将数据集写入对应json文件
def f_write(json_path, data, idx):
    with open(json_path, 'a+', encoding='utf-8') as f:
        if idx == 0:
            f.write('{\n')
            f.write('\t"train'+ '": [\n')
        else:
            f.write('\t"val'+ '": [\n')
        for i_test in data:
            if i_test != data[-1]:
                f.write('\t\t"' + i_test + '",\n')
            else:
                f.write('\t\t"' + i_test + '"\n')
        if idx == 0:
            f.write('\t],\n')
        else:
            f.write('\t]\n')
            f.write('}')
f_write(trainval_radius_path, data_train_r, 0)
f_write(trainval_radius_path, data_val_r, 1)
f_write(trainval_ulna_path, data_train_u, 0)
f_write(trainval_ulna_path, data_val_u, 1)











