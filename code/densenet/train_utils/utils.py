import os
import numpy as np
import random
import torch
import logging
import matplotlib.pyplot as plt
import itertools
from tensorboardX import SummaryWriter

# 初始化随机种子
def seed_everything(seed=888):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def init_logger(log_path):
    logging.basicConfig(format='[%(asctime)s-%(levelname)s]: %(message)s',
                        filename=log_path,
                        filemode='a',  # append mode
                        level=logging.INFO)
    logger = logging.getLogger('fold')
    logger.addHandler(logging.StreamHandler())

    return logger

# 初始化log和tensorboard
def init_logger_and_writer(log_path, tensorboard_dir_path):
    logging.basicConfig(format='[%(asctime)s-%(levelname)s]: %(message)s',
                        filename=log_path,
                        filemode='a',  # append mode
                        level=logging.INFO)
    logger = logging.getLogger("DRU")
    logger.addHandler(logging.StreamHandler())

    writer = SummaryWriter(tensorboard_dir_path, flush_secs=10)

    return logger, writer


# 计算准确率
def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()#求矩阵转置
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].float().sum(0, keepdim=True).sum(1, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


# 混淆矩阵
def confusion_matrix(preds, labels, conf_matrix):
    for p, t in zip(preds, labels):
        conf_matrix[p, t] += 1
    return conf_matrix

# 绘制混淆矩阵
def plot_confusion_matrix(cm, classes, path, log, normalize=False, title='Confusion matrix', cmap=plt.cm.Blues):
    """
        This function prints and plots the confusion matrix.
        Normalization can be applied by setting `normalize=True`.
        Input
        - cm : 计算出的混淆矩阵的值
        - classes : 混淆矩阵中每一行每一列对应的列
        - normalize : True:显示百分比, False:显示个数
    """    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        log.info("Normalized confusion matrix")
    else:
        log.info('Confusion matrix, without normalization')
    log.info(cm)
    plt.figure()
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=90)
    plt.yticks(tick_marks, classes)
    
	# 。。。。。。。。。。。。新增代码开始处。。。。。。。。。。。。。。。。
	# x,y轴长度一致(问题1解决办法）
    plt.axis("equal")
    # x轴处理一下，如果x轴或者y轴两边有空白的话(问题2解决办法）
    ax = plt.gca()  # 获得当前axis
    left, right = plt.xlim()  # 获得x轴最大最小值
    ax.spines['left'].set_position(('data', left))
    ax.spines['right'].set_position(('data', right))
    for edge_i in ['top', 'bottom', 'right', 'left']:
        ax.spines[edge_i].set_edgecolor("white")
	# 。。。。。。。。。。。。新增代码结束处。。。。。。。。。。。。。。。。
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        num = '{:.2f}'.format(cm[i, j]) if normalize else int(cm[i, j])
        plt.text(i, j, num,
                 verticalalignment='center',
                 horizontalalignment="center",
                 color="white" if num > thresh else "black")
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig(path)
    plt.close()


# 计算Recall、Precision、F1-score
def compute_metrics_1(label, conf_matrix):
    recall = conf_matrix[label,label] / np.sum(conf_matrix[:, label].numpy())
    precision = conf_matrix[label,label] / np.sum(conf_matrix[label, :].numpy())
    F1score = 2 * precision * recall / (precision + recall)
    return recall, precision, F1score

# 计算Sen、Pre、Spe
def compute_metrics_2(label, conf_matrix):
    tp = conf_matrix[label,label]
    fn = np.sum(conf_matrix[:, label].numpy()) - tp
    fp = np.sum(conf_matrix[label, :].numpy()) - tp
    tn = np.sum(conf_matrix[:, :].numpy()) - tp - fn - fp
    Sen = tp / max(fn + tp, 1e-12)
    Pre = tp / max(fp + tp, 1e-12)
    Spe = tn / max(tn + fp, 1e-12)
    return Sen, Pre, Spe


# 获取对应标签
class GetLabel():
    def __init__(self, label_path):
        self.f = open(label_path)
        #对csv文件建列表索引
        self.length = 0
        self.name = []
        self.radius = []
        self.ulna = []
        for line in self.f.readlines():
            strofline = line.strip().split(',')
            if len(strofline) == 3:
                try:
                    self.ulna.append(int(strofline[2]))
                    self.name.append(strofline[0].replace(' ',''))
                    self.radius.append(int(strofline[1]))
                    self.length = self.length + 1
                except ValueError:
                    pass

    def get_label(self, img_name, bone_type):
        temp = img_name.replace(' ','').split('-')
        if(len(temp[2]) < 7):
            after_name = temp[0]+'-'+temp[1]+'-20'+temp[2]
        else:
            after_name = temp[0]+'-'+temp[1]+'-'+temp[2]       
        #根据文件名匹配标签        
        tmp = after_name.split('.')
        picname = tmp[0]+'.'+tmp[1]
        # 2-2
        for i in range(0,self.length):
            if(picname == self.name[i]):
                if(bone_type == 'radius'):
                    if(self.radius[i] <= 8):
                        radius_label = 0
                    elif(self.radius[i] <= 11):
                        radius_label = 1
                    else:
                        print(picname)
                        radius_label = -1
                    return radius_label
                else:
                    if(self.ulna[i] <= 7):
                        ulna_label = 0
                    elif(self.ulna[i] <= 9):
                        ulna_label = 1
                    else:
                        print(picname)
                        ulna_label = -1
                    return ulna_label
        # 3-3
        # for i in range(0,self.length - 1):
        #     if(picname == self.name[i]):
        #         if(bone_type == 'radius'):
        #             if(self.radius[i] <= 5):
        #                 radius_label = 0
        #             elif(self.radius[i] <= 8):
        #                 radius_label = 1
        #             elif(self.radius[i] <= 11):
        #                 radius_label = 2
        #             else:
        #                 print(picname)
        #                 radius_label = -1
        #             return radius_label
        #         else:
        #             if(self.ulna[i] <= 4):
        #                 ulna_label = 0
        #             elif(self.ulna[i] <= 6):
        #                 ulna_label = 1
        #             elif(self.ulna[i] <= 9):
        #                 ulna_label = 2
        #             else:
        #                 print(picname)
        #                 ulna_label = -1
        #             return ulna_label

    # def get_label(self, img_name):
    #     temp = img_name.replace(' ','').split('-')
    #     if(len(temp[2]) < 7):
    #         after_name = temp[0]+'-'+temp[1]+'-20'+temp[2]
    #     else:
    #         after_name = temp[0]+'-'+temp[1]+'-'+temp[2]       
    #     #根据文件名匹配标签        
    #     tmp = after_name.split('.')
    #     picname = tmp[0]+'.'+tmp[1]

    #     for i in range(0,self.length - 1):
    #         if(picname == self.name[i]):
    #             labels = {'radius': self.radius[i]-1, 'ulna': self.ulna[i]-1}
    #             return labels