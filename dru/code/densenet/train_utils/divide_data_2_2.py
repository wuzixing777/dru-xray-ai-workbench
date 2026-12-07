import os
import json
import random
import shutil

# radius、ulna的json文件路径
radius_path = '../data_139/radius_all_data.json'
ulna_path = '../data_139/ulna_all_data.json'

# 生成的训练集和验证集json路径
trainval_radius_path = '../data_139/json_2_2/trainval_radius_seed0_all_data.json'
trainval_ulna_path = '../data_139/json_2_2/trainval_ulna_seed0_all_data.json'

# 加载json文件
with open(radius_path,'r') as load_r:
    r_load_dict = json.load(load_r)
with open(ulna_path,'r') as load_u:
    u_load_dict = json.load(load_u)

# 统计各类验证集的数量
radius_num = 0
for i in range(len(r_load_dict)):
    radius_num += len(r_load_dict[str(i)])
ulna_num = 0
for i in range(len(u_load_dict)):
    ulna_num += len(u_load_dict[str(i)])
r_per_num = round(radius_num * 0.25) // 2
u_per_num = round(ulna_num * 0.25) // 2

# 读取出符合类的图片
radius = []
radius.append(r_load_dict['0'] + r_load_dict['1'] + r_load_dict['2'] +  \
              r_load_dict['3'] + r_load_dict['4'] + r_load_dict['5'] +  \
              r_load_dict['6'] + r_load_dict['7'])                            #r0
radius.append(r_load_dict['8'] + r_load_dict['9'] + r_load_dict['10'])        #r1

ulna = []
ulna.append(u_load_dict['0'] + u_load_dict['1'] + u_load_dict['2'] +    \
            u_load_dict['3'] + u_load_dict['4'] + u_load_dict['5'] +    \
            u_load_dict['6'])                                                 #u0
ulna.append(u_load_dict['7'] + u_load_dict['8'])                              #u1

# 选出两中bone训练集和验证集
# 固定住随机种子，方便复现
random.seed(0)
data_val_r = []
data_train_r = []
data_val_u = []
data_train_u = []
for i in range(len(radius)):
    r_i = radius[i]
    random.shuffle(r_i)
    data_val_r = data_val_r + r_i[0:r_per_num]
    data_train_r =data_train_r + r_i[r_per_num:]
for i in range(len(ulna)):
    u_i = ulna[i]
    random.shuffle(u_i)
    data_val_u = data_val_u + u_i[0:u_per_num]
    data_train_u = data_train_u + u_i[u_per_num:]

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











