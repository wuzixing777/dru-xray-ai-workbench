# DRU 尺桡骨 X 光片三阶段自动分级系统

针对手腕部 X 光片中的尺骨（Ulna）与桡骨（Radius）成熟度分级任务，采用 **Faster R-CNN（ROI 定位）→ NestedUNet（像素级分割与 8-连通域去噪）→ FeatureFusion（UALD + Swin-B 双分支分级）** 三阶段级联架构。

## 一、 环境安装（推荐 Conda）

```bash
conda create -n dru python=3.10 -y
conda activate dru

# 安装适配 GPU 的 PyTorch（示例为 CUDA 12.1，可根据 nvidia-smi 调整）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 安装项目及服务化核心依赖
pip install -r requirements.txt
```

## 二、 单进程内存级推理服务（推荐）

进入 `code/` 目录：

```bash
cd ./code

# 1. 导出 ONNX 模型并校验数值精度
python -m service.export_onnx

# 2. 运行端到端 Benchmark（支持 pytorch / onnx 后端）
python -m service.benchmark --backend pytorch --device cuda:0

# 3. 启动 FastAPI 推理服务（可通过环境变量 DRU_BACKEND=pytorch|onnx 切换）
uvicorn service.app:app --host 0.0.0.0 --port 8000
```

服务启动后可访问 `http://localhost:8000/docs` 测试 `GET /health`、`POST /predict` 与 `POST /predict/batch` 接口。

## 三、 离线脚本批处理（兼容模式）

1. 将待测试原始 X 光片放入 `./code/data/A/B`（例如 `./code/data/test_img/origin_img`）。
2. 修改 `./code/inference.sh` 中的 `DATA` 变量为对应路径。
3. 在 `./code` 目录下执行：
   ```bash
   bash inference.sh
   ```
4. 最终聚合分级结果位于 `./code/data/A/densenet/predict.csv`。

## 四、 分类模型训练（支持 `state_dict` 权重保存）

```bash
cd ./code/densenet
python train_4_3.py \
    --trainval-data-path <trainval_json_path> \
    --origin-img-path ../../data/original_data/All_DRU_pic \
    --bone-type radius \
    --model-type feature_fusion \
    --output-dir result/exp_radius \
    --lr 0.0001 \
    --epochs 30 \
    --batch-size 16
# 可选类别不平衡开关：--use-weighted-sampler / --use-class-weights
```
