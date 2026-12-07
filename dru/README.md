## 一、安装依赖

```
1. torch==1.10.0 
    需要先看自己的环境是 cuda10 还是 cuda11，如果是 3090 则是 cuda11，别的需要检查一下
    cuda10:  pip install torch==1.10.0+cu102 torchvision==0.11.0+cu102 torchaudio==0.10.0 -f https://download.pytorch.org/whl/torch_stable.html
    cuda11:  pip install torch==1.10.0+cu111 torchvision==0.11.0+cu111 torchaudio==0.10.0 -f https://download.pytorch.org/whl/torch_stable.html

    参考：https://pytorch.org/get-started/previous-versions/

2. requirments.txt
    pip install -r requirements.txt

3. pycocotools 
    pip install -U git+https://github.com/cocodataset/cocoapi.git#subdirectory=PythonAPI

```

## 二、测试数据说明

测试的新数据放在 ./code/data/ 下，例如 ./code/data/test_img/origin_img 目录，可以再创建一个类似于 ./code/data/A/B 的目录，所有测试图像放到 B 目录下，之后所有的生成的中间结果以及最终结果都会在A目录下

## 三、测试推理

```
1. 进入 code 文件夹
    cd ./code
2. 修改 inference.sh 文件中 DATA 变量，改为第二步创建的数据路径
3. 执行 inference.sh 文件
    bash inferece.sh
4. ./code/data/A/densenet 下的 predict.csv 下为最终预测结果
```
