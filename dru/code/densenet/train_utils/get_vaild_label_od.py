# -*- coding: utf-8 -*-
from PIL import Image
import os
import re
class_path = '/root/DRU/data/original_data/All_DRU_pic/'
# after_path = './label6_pic/'
f = open("/root/DRU/data/original_data/all_data_2_20.csv")
#对csv文件建列表索引
lenth = 0
name = []
radius = []
ulna = []
for line in f.readlines():
    strofline = line.strip().split(',')
    if len(strofline) ==3 :
        try:
            ulna.append(int(strofline[2]))
            name.append(strofline[0].replace(' ',''))
            radius.append(int(strofline[1]))
            lenth = lenth + 1
        except ValueError:
   	        pass   
print(len(name),len(radius),len(ulna),lenth)

order = 0
radius_names = [[] for i in range(11)]
ulna_names = [[] for i in range(9)]
#将图片名与csv中对应
for img_name in os.listdir(class_path):
    temp = img_name.replace(' ','').split('-')
    if(len(temp[2]) < 7):
        after_name = temp[0]+'-'+temp[1]+'-20'+temp[2]
    else:
        after_name = temp[0]+'-'+temp[1]+'-'+temp[2]       
    #根据文件名匹配标签        
    tmp = after_name.split('.')
    picname = tmp[0]+'.'+tmp[1]
    num = 0
    index = 0
    for i in range(0,lenth - 1):
        if(picname == name[i]):
            num = num + 1
            index = i
    if(num == 1):
        radius_names[radius[index] - 1].append(img_name.split('.jpg')[0])
        ulna_names[ulna[index] - 1].append(img_name.split('.jpg')[0])
print(radius_names)
print(ulna_names)

#将分类信息写入json中
import json
data_path = '/root/DRU/data/new_exper_2_20/Rcnn_deal_data/label_crop'
radius_json_path = '/root/DRU/code/densenet/data/radius_od_all_data.json'
ulna_json_path = '/root/DRU/code/densenet/data/ulna_od_all_data.json'
# 将数据集写入对应json文件
def f_write(json_path, data, idx, num):
    with open(json_path, 'a+', encoding='utf-8') as f:
        if idx == 0:
            f.write('{\n')
        f.write('\t"' + str(idx) + '": [\n')
        for i_name in data:
            if i_name != data[-1]:
                f.write('\t\t"' + os.path.join(data_path, i_name) + '",\n')
            else:
                f.write('\t\t"' + os.path.join(data_path, i_name) + '"\n')
        if idx != num-1:
            f.write('\t],\n')
        else:
            f.write('\t]\n')
            f.write('}')
for i in range(11):
    f_write(radius_json_path, radius_names[i], i, 11)
for i in range(9):
    f_write(ulna_json_path, ulna_names[i], i, 9)
