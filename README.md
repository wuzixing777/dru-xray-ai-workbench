# DRU 尺桡骨 X 光片多阶段推理与 AI 全栈审阅系统

[![CI](https://img.shields.io/badge/CI-36_Tests_Passing-2ea44f?logo=github-actions&logoColor=white)](.github/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-0.95+-009688?logo=fastapi&logoColor=white) ![Vue](https://img.shields.io/badge/Vue-3.5_+_TypeScript-4FC08D?logo=vuedotjs&logoColor=white) ![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-GPU_FP16-005CED)

面向儿科腕部 X 光片 **DRU（Distal Radius and Ulna）** 骨龄成熟度分级场景，构建集 **三阶段级联视觉推理（Faster R-CNN → NestedUNet → Swin-B）**、**ONNX Runtime GPU FP16 混合精度加速与跨请求动态微批**、**Redis Streams + SSE 异步任务编排**、**S3/MinIO 媒体资产解耦**、**多模态 VLM 临床报告与流式追问助手** 及 **Vue 3 + TypeScript Canvas/SVG 人机协同（HITL）审阅工作台** 于一体的医疗 AI 全栈工程系统。

> 详细实验与消融分析见 [docs/ablation_report.md](docs/ablation_report.md)；数据集规范与权重获取见 [docs/DATASET_AND_WEIGHTS.md](docs/DATASET_AND_WEIGHTS.md)。

## 在线工作台演示

![DRU Workbench Demo](docs/demo.gif)

---

## 一、 系统架构

```mermaid
flowchart LR
    UI["Vue 3 + TypeScript 工作台<br/>Canvas/SVG 叠加 · 卷帘对比 · 手动 ROI 微调 · 流式 AI 助手"]
    Nginx["Nginx 反向代理 (:8080)"]
    GW["FastAPI 轻量网关 (0-PyTorch, :8000)<br/>/tasks · /reviews · /chat/stream · /reevaluate"]
    Redis["Redis Streams<br/>dru:tasks:stream / XAUTOCLAIM / DLQ"]
    Worker["GPU Inference Worker<br/>Faster R-CNN + NestedUNet(FP16) + Swin-B(FP16)"]
    Store["S3 / MinIO & 本地静态存储<br/>原图 / ROI / 分离 RGBA 掩码 / 叠加图"]
    DB["SQLite WAL 复核状态机 (HITL)<br/>BEGIN IMMEDIATE + CAS 乐观锁 + 审计日志"]
    VLM["OpenAI 兼容多模态 VLM<br/>结构化 JSON + 流式追问 + Rule Fallback"]

    UI --> Nginx --> GW
    GW -->|入列 & 订阅 SSE| Redis
    Redis -->|XREADGROUP / XACK| Worker
    Worker -->|写入 5 层影像资产| Store
    Worker -->|写入初始病例 & 报告| DB
    GW -->|读取/CAS 更新| DB
    GW -->|流式对话 / AbortController 止损| VLM
    Worker -->|生成临床报告| VLM
```

---

## 二、 核心工程亮点与实测基线（RTX 4060 8GB）

### 1. ONNX Runtime GPU + FP16 混合精度加速（29 张测试集端到端）

保留 `Faster R-CNN` 为 FP32 避免动态框坐标抖动，将 `NestedUNet` 与 `Swin-B` 导出为 FP16 ONNX（FP32 I/O）：

| 推理后端 | 精度 | Batch | Wall (s) | FPS | Mean (ms) | P50 (ms) | P95 (ms) | 分类均值 (ms) | Top-1 一致率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch | FP32 | 1 | 7.440 | 3.90 | 255.64 | 254.52 | 271.31 | 120.39 | 29/29 (100%) |
| PyTorch | FP32 | 4 | 6.310 | 4.60 | 217.10 | 214.23 | 220.95 | 89.62 | 29/29 (100%) |
| ONNX (GPU) | FP32 | 4 | 5.291 | 5.48 | 181.96 | 178.03 | 181.04 | 56.42 | 29/29 (100%) |
| **ONNX (GPU)** | **FP16** | **4** | **4.840** | **5.99** | **166.41** | **158.41** | **166.28** | **44.34** | **29/29 (100%)** |

* **体积与一致性**：`nested_unet` `34.95 → 17.48 MB`（`-50.0%`），`swin_b` `343.02 → 173.15 MB`（`-49.5%`），80 张分割掩码 FP32 vs FP16 一致性 `Dice = 0.999922`。
* **端到端收益**：相比 `PyTorch FP32 (batch=1)`，吞吐提升 **53.6%**，`P95` 延迟降低 **38.7%**，分类耗时降低 **63.2%**。

### 2. 跨请求动态微批聚合（Dynamic Micro-Batcher）HTTP 并发压测

基于 `asyncio.Queue` 实现 `20ms` 时间窗请求聚合、取消请求过滤、按需视觉渲染与 `503 + Retry-After` 背压保护（`DRU_BACKEND=onnx`, `DRU_PRECISION=fp16`, `24` 并发请求）：

| 并发数 | 动态微批 | QPS | 平均延迟 (ms) | P50 (ms) | P95 (ms) | 平均批大小 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 | 关闭 (`false`) | 4.09 | 1688.02 | 1872.75 | 2054.74 | 1.00 |
| **8** | **开启 (`true`)** | **5.93 (+45.0%)** | **1187.05 (-29.7%)** | **1195.46 (-36.2%)** | **1710.33 (-16.8%)** | **2.67** |

### 3. 30-Epoch 受控消融实验（1,511 例样本 80/20 切分）

| 骨骼 | 模型架构 | Best Epoch | Accuracy (%) | Macro-F1 (%) | ROC-AUC | 单图验证延迟 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Radius** | `swin_b`（线上默认） | 18 | **89.44** | 89.35 | 0.9495 | **48.08** |
| Radius | `feature_fusion`（UALD+Swin-B） | 24 | 89.44 | 89.37 | 0.9497 | 68.13 (+41.7%) |
| **Ulna** | `swin_b`（线上默认） | 2 | **87.46** | **86.54** | 0.9341 | **40.28** |
| Ulna | `feature_fusion`（UALD+Swin-B） | 9 | 86.80 | 85.67 | 0.9396 | 79.65 (+97.7%) |

---

## 三、 快速启动

### 1. 本地单机一体化启动（内置异步队列 + `/workbench` 静态托管）

```bash
# 0) 拉取 ONNX FP16 推理权重（首次运行前从 GitHub Releases 下载并校验 SHA256）
python scripts/download_weights.py --variant onnx-fp16

# 1) 构建前端工作台
cd frontend
npm ci && npm run build

# 2) 启动 FastAPI 服务（无 VLM Key 时自动启用 Rule Fallback）
cd ../code
cp ../.env.example .env  # 按需修改环境变量
DRU_BACKEND=onnx DRU_PRECISION=fp16 uvicorn service.app:app --host 0.0.0.0 --port 8000
```

浏览器访问 `http://localhost:8000/workbench` 即可体验：
* 多图批量上传与 **4 阶段 SSE 渐进式画布渲染**（原图 → ROI 定位框 → 尺桡骨 SVG 轮廓 → 分级结果，断连自动降级轮询）
* **Canvas/SVG 审阅台**：独立图层开关、像素级对齐卷帘对比、窗宽窗位调节（亮度/对比度/反色）、**全图手动拖拽微调 ROI 框并触发局部重评**
* **AI 影像审阅助手（SSE 流式）**：基于当前病例 ROI/概率的流式追问，支持 `AbortController` 主动中止生成止损 Token
* **人工复核状态机（HITL）**：`BEGIN IMMEDIATE` + CAS 乐观锁防并发抢单，支持审计日志与纠偏反馈 JSON 导出

### 2. 分布式容器化部署（Gateway + Redis Streams + GPU Worker + Nginx + 可选 MinIO）

`Dockerfile` 采用多阶段构建拆分为轻量 `gateway`（`0-PyTorch`）与 GPU `worker` 两个 target：

```bash
# 默认启用 Redis Streams + 轻量网关 + GPU Worker + Nginx 前端 (http://localhost:8080)
docker compose up --build

# 如需启用 MinIO S3 对象存储
DRU_MEDIA_BACKEND=s3 S3_ENDPOINT=http://minio:9000 S3_ACCESS_KEY=minioadmin S3_SECRET_KEY=minioadmin \
  docker compose --profile s3 up --build
```

---

## 四、 核心 API 接口

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /health` | 服务健康状态、队列长度 / DLQ、动态微批统计 |
| `POST /predict` / `POST /predict/batch` / `POST /predict/report` | 同步单图（走动态微批）、批量推理、推理+VLM 报告落库 |
| `POST /tasks/analyze` & `GET /tasks/{task_id}/events` | 异步入列与 SSE 分阶段事件流（支持 `Last-Event-ID` 断线续传） |
| `POST /reviews/{case_id}/claim` & `POST /reviews/{case_id}/decision` | CAS 乐观锁认领复核与提交终审结论（`APPROVE`/`CORRECT`/`REJECT`） |
| `POST /reviews/{case_id}/reevaluate` | 根据手动调整后的 `[xmin, ymin, xmax, ymax]` ROI 框重跑分割与分级（单机 `200` 同步返回，网关模式 `202` 自动入列并推送 SSE）并生成版本化媒体 URL |
| `POST /reviews/{case_id}/chat/stream` | 单病例流式临床问答（`meta`/`delta`/`done` SSE 帧，自动加载最新版本化 ROI/叠加图，支持客户端断连取消） |
| `GET /reviews/export/feedback` | 导出人工纠偏样本集用于后续微调闭环 |

---

## 五、 自动化测试与目录结构

```bash
# 后端单元测试（29 项：FastAPI / 并发乐观锁 / 幂等重试 / 队列淘汰 / SSE 流式问答 / 网关异步 ROI 重评）
cd code
pytest -v tests/test_service.py

# 前端单元测试与构建检查（Vitest 7 项 + vue-tsc + Vite）
cd ../frontend
npm ci && npm test && npm run build
```

```text
.
├── .github/workflows/ci.yml      # GitHub Actions 自动化测试流水线
├── docs/
│   ├── ablation_report.md        # 算法评估、ONNX FP16 量化与 30-Epoch 消融报告
│   ├── DATASET_AND_WEIGHTS.md    # 权重 Release 校验、数据集 Schema 与隐私合规说明
│   └── demo.gif                  # 工作台全流程演示动图
├── examples/                     # 公开 RSNA 腕部 X 光片样例 (sample_wrist_01~03.png)
├── scripts/
│   └── download_weights.py       # GitHub Releases 权重自动下载与 SHA256 校验脚本
├── code/
│   ├── service/                  # FastAPI 网关、DynamicMicroBatcher、Redis Streams、Worker、VLM、ReviewStore
│   ├── tests/                    # pytest 29 项全量服务与并发测试套件
│   ├── faster_rcnn/              # Stage 1: DRU ROI 检测
│   ├── nested_unet/              # Stage 2: 尺桡骨分割与连通域去噪
│   └── densenet/                 # Stage 3: Swin-B / FeatureFusion 分级与消融脚本
├── frontend/                     # Vue 3 + TypeScript + Canvas/SVG 审阅工作台与 Vitest 单测
├── .env.example                  # 环境变量配置模板
├── Dockerfile                    # 多阶段构建（gateway / worker）
├── docker-compose.yml            # Redis Streams + Gateway + Worker + Nginx + MinIO
└── requirements.txt
```
