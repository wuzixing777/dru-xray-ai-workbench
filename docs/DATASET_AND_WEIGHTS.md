# 模型权重与数据集配置指南

为保障医疗数据隐私合规并控制 Git 仓库体积（保持秒级 `git clone`），模型权重文件（`*.pkl`、`*.pth`、`*.onnx`）与临床影像数据集（`data/`）均通过 `.gitignore` 隔离在仓库之外。

---

## 一、 推理模型权重清单与一键安装

推理权重打包发布于 GitHub Releases（Tag: `v1.0.0`），提供两个压缩包按需下载：

| 发行包文件名 | 适用场景 | 体积 | SHA256 |
| :--- | :--- | :---: | :--- |
| `dru-weights-onnx-fp16-v1.0.zip` | **线上默认推荐**（ONNX GPU FP16 混合精度推理） | `473.11 MB` | `684c3ba4059ab9a72e73d018d64848f713b32c25cb3ac34b181e258ab3a9b637` |
| `dru-weights-pytorch-v1.0.zip` | PyTorch 原生推理 / 重新导出 ONNX | `799.45 MB` | `4d52dd1c0e45d20a37455386b0c6b18e4e71a80d029b36c6828e298d2d39e8ce` |

### 使用内置脚本自动校验并解压（推荐）

```bash
# 1. 下载并安装线上默认的 ONNX FP16 权重包
python scripts/download_weights.py --variant onnx-fp16

# 2. 若需同时安装 PyTorch 权重包
python scripts/download_weights.py --variant all

# 3. 离线手动下载 Release 压缩包后校验解压
python scripts/download_weights.py --local-zip path/to/dru-weights-onnx-fp16-v1.0.zip

# 4. 检查本地权重完整性
python scripts/download_weights.py --check --variant all
```

### 权重期望存放路径

| 阶段 | 用途 | 期望存放路径 |
| :--- | :--- | :--- |
| Stage 1 (Detection) | Faster R-CNN DRU 腕部定位 | `code/faster_rcnn/model_epoch_49.pkl` |
| Stage 2 (Segmentation) | NestedUNet 尺/桡骨 3 类分割 | `code/nested_unet/checkpoints/epoch_188.pth` |
| Stage 3 (Radius Cls) | Swin-B 桡骨二分类 (`R0/R1`) | `code/densenet/result/ablation/radius_swin_b/2026-12-08-19-1/model_epoch_best.pth` |
| Stage 3 (Ulna Cls) | Swin-B 尺骨二分类 (`U0/U1`) | `code/densenet/result/ablation/ulna_swin_b/2026-12-08-21-14/model_epoch_best.pth` |
| ONNX FP16 部署包 | 线上混合精度加速推理 | `code/service/onnx_models/`（`faster_rcnn.onnx`, `nested_unet_fp16.onnx`, `radius_swin_b_fp16.onnx`, `ulna_swin_b_fp16.onnx`） |

> 若仅体验全栈工作台接口逻辑、前端 Canvas/SVG 交互与 CI 测试，**无需任何权重文件**，直接运行 `pytest -v tests/test_service.py`（内置 `_FakePipeline` Mock）即可验证完整链路。

---

## 二、 临床数据集目录契约与合规说明

### 1. 隐私与合规声明
* 原始儿科腕部 X 光片属于受保护的临床医学影像，**严禁将未经脱敏和公开授权的医院数据集上传至公开 GitHub 仓库**。
* 如需公开测试样本体验工作台上传流程，请参阅 [examples/README.md](../examples/README.md)，使用 Kaggle 公开的 **RSNA Pediatric Bone Age Challenge** 手腕正位 X 光片。

### 2. 训练与消融复现目录结构（本地 `data/`）

```text
data/
├── original_data/
│   ├── All_DRU_pic/               # 原始腕部 X 光片 (.jpg / .png)
│   └── all_data_2_20.csv          # 病例级临床分期标签（含 radius / ulna 分级列）
└── new_exper_2_20/
    ├── Unet_deal_data/label_crop/ # Stage 2 输出的掩码裁剪图像目录
    └── unet_data/
        ├── images/                # NestedUNet 训练/验证输入图像
        └── masks/                 # 3 类像素级分割掩码（0=背景, 1=尺骨, 2=桡骨）
```

复现 80/20 分层消融切分与训练：

```bash
cd code/densenet
python train_utils/prepare_ablation_split.py --seed 888 --val-ratio 0.2
python train_4_3.py --bone-type radius --model-type swin_b --epochs 30 --batch-size 16
```
