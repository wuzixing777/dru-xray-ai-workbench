# DRU 算法评估、ONNX FP16 量化与消融实验报告

实验硬件：NVIDIA GeForce RTX 4060（8 GB 显存）｜软件环境：`dru` Conda（Python 3.10、PyTorch 2.5.1+cu121、ONNX Runtime GPU 1.23.2）

---

## 一、 NestedUNet 验证集分割评估（Phase 1）

* **评估脚本**：`dru/code/nested_unet/eval_seg.py`（结果输出至 `dru/code/nested_unet/eval_report.json`）
* **核查发现（数据缺口说明）**：
  * 工作区 `data/new_exper_2_20/unet_data/masks`（400 张）像素全为 `0`（`gt_foreground_pixels = 0`），对应原始标注 `data/original_data/Unet_label_json`（400 份）仅包含 1 个 `rectangle` 检测框，缺失尺骨/桡骨像素级多边形标注。
  * 因此无法基于当前工作区数据计算真实 Ground-Truth 的 Dice / mIoU（严禁编造数据）。`eval_seg.py` 已内置 `raw_argmax` 与 `postproc_8cc`（8-连通域最大区域滤波）双模式评估及空掩码校验，后续补齐真实多边形掩码后执行 `python eval_seg.py --split val` 即可自动出数。
* **替代验证（FP32 vs FP16 掩码自一致性，80 张图像）**：见下文第二部分。

---

## 二、 ONNX Runtime GPU 与 FP16 量化对比（Phase 2）

### 1. 模型体积与精度无损校验
* 采用 PyTorch 原生 `.half()` 封装 FP32 I/O 导出 `*_fp16.onnx`（`Faster R-CNN` 含动态 NMS/RoiAlign 保持 FP32 构成混合精度管线）：
  * `nested_unet.onnx`：`34.95 MB` → **`17.48 MB`**（`-50.0%`，`cos_sim = 1.000000`）
  * `radius_swin_b.onnx`：`343.02 MB` → **`173.15 MB`**（`-49.5%`，`cos_sim = 1.000000`）
  * `ulna_swin_b.onnx`：`343.02 MB` → **`173.15 MB`**（`-49.5%`，`cos_sim = 1.000000`）
* **80 张分割图像 FP32 vs FP16 掩码一致性**：
  * `Ulna Consistency Dice = 0.999912`，`Radius Consistency Dice = 0.999932`
  * `Mean Foreground Consistency Dice = 0.999922`，`Mean Foreground Consistency IoU = 0.999845`

### 2. 端到端 29 张测试集性能与延迟矩阵（RTX 4060）

| Backend | Precision | Batch | Wall (s) | FPS | Mean (ms) | P50 (ms) | P95 (ms) | Seg (ms) | Cls (ms) | Top-1 Agree vs PT-FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| pytorch | fp32 | 1 | 7.440 | 3.90 | 255.64 | 254.52 | 271.31 | 23.48 | 120.39 | 29/29 (100.00%) |
| pytorch | fp32 | 4 | 6.310 | 4.60 | 217.10 | 214.23 | 220.95 | 18.32 | 89.62 | 29/29 (100.00%) |
| pytorch | fp16 (AMP) | 1 | 8.171 | 3.55 | 281.01 | 278.99 | 299.03 | 16.90 | 153.65 | 29/29 (100.00%) |
| pytorch | fp16 (AMP) | 4 | 5.320 | 5.45 | 182.83 | 179.87 | 194.88 | 12.53 | 59.14 | 29/29 (100.00%) |
| onnx (GPU) | fp32 | 1 | 7.624 | 3.80 | 262.21 | 259.30 | 279.90 | 18.45 | 132.45 | 29/29 (100.00%) |
| onnx (GPU) | fp32 | 4 | 5.291 | 5.48 | 181.96 | 178.03 | 181.04 | 18.17 | 56.42 | 29/29 (100.00%) |
| onnx (GPU) | fp16 | 1 | 6.981 | 4.15 | 239.92 | 239.97 | 249.05 | 12.65 | 118.58 | 29/29 (100.00%) |
| **onnx (GPU)** | **fp16** | **4** | **4.840** | **5.99** | **166.41** | **158.41** | **166.28** | **13.87** | **44.34** | **29/29 (100.00%)** |

* **核心结论**：`ONNX GPU FP16 (batch=4)` 相比 `PyTorch FP32 (batch=1)` 端到端吞吐提升 **53.6%**（`3.90 → 5.99 FPS`），`P95` 延迟降低 **38.7%**（`271.31 → 166.28 ms`），分类阶段耗时降低 **63.2%**（`120.39 → 44.34 ms`），模型体积减半且端到端 Top-1 预测一致率 **100%**。

---

## 三、 Swin-B vs FeatureFusion 30-Epoch 受控消融实验（Phase 3）

* **数据集与超参**：`1511` 例有效样本按 `seed=888` 分层 80/20 切分（`train=1208`、`val=303`），4 组均采用修复后的 `train_4_3.py`（`lr=1e-4`、`batch_size=16`、`epochs=30`、Adam + CosineAnnealingWarmRestarts、二分类），并保存为可移植 `state_dict` 权重（`.pth`）。
* **工程优化插曲**：训练过程中定位 `FeatureFusion` 冻结分支 `UALD` 未加 `torch.no_grad()` 且大分辨率全手图同时输入 16 张导致 8 GB 显存溢出触发 WDDM 换页；通过补充 `torch.no_grad()` + `eval()` 锁定 + 4 张微批切分（`x_.split(4)`），显存由 `7855 MiB` 降至 `6290 MiB`，训练速度提升超 **10×** 且梯度完全等价。

| 骨骼 | 模型架构 | Best Epoch | Accuracy (%) | Macro-F1 (%) | ROC-AUC | Label 1 Sen / Pre | 平均单图验证延迟 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Radius** | `swin_b`（基线） | 18 | **89.44** | 89.35 | 0.9495 | 0.8714 / 0.8971 | **48.08** |
| **Radius** | `feature_fusion`（UALD+Swin-B） | 24 | **89.44** (+0.00) | **89.37** (+0.02) | **0.9497** (+0.0002) | 0.8786 / 0.8913 | 68.13 (+41.7%) |
| **Ulna** | `swin_b`（基线） | 2 | **87.46** | **86.54** | 0.9341 | 0.9029 / 0.7686 | **40.28** |
| **Ulna** | `feature_fusion`（UALD+Swin-B） | 9 | 86.80 (-0.66) | 85.67 (-0.87) | **0.9396** (+0.0055) | 0.8641 / 0.7739 | 79.65 (+97.7%) |

* **消融结论与工程权衡**：
  1. 修复训练/推理预处理与增强顺序 Bug 后，验证集最高准确率较历史日志（Radius `88.56%`、Ulna `85.90%`）分别提升至 **`89.44%`**（`+0.88%`）与 **`87.46%`**（`+1.56%`）。
  2. 引入冻结 `UALD` 局部关键点特征后，`ROC-AUC` 在双骨上均略有提升（Ulna `+0.0055`），但 Accuracy / Macro-F1 收益有限，同时带来 **+41.7%～+97.7%** 的单图延迟开销。因此在线上低延迟部署场景下，纯 `Swin-B`（搭配 ONNX GPU FP16）处于更优的精度-延迟帕累托前沿。
