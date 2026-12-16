# DRU 尺桡骨 X 光片多阶段推理与 AI 全栈审阅系统

![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=github-actions&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.95+-009688?logo=fastapi&logoColor=white)
![Vue](https://img.shields.io/badge/Vue-3.5_+_TypeScript-4FC08D?logo=vuedotjs&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-GPU_FP16-005CED)

面向儿科腕部 X 光片 **DRU（Distal Radius and Ulna）** 骨龄成熟度分级场景，构建集 **三阶段级联视觉推理（Faster R-CNN → NestedUNet → Swin-B）**、**ONNX Runtime GPU FP16 混合精度加速与跨请求动态微批**、**Redis Streams + SSE 异步任务编排**、**S3/MinIO 媒体资产解耦**、**多模态 VLM 临床报告与流式追问助手** 及 **Vue 3 + TypeScript Canvas/SVG 人机协同（HITL）审阅工作台** 于一体的医疗 AI 全栈工程系统。

> 详细部署与接口文档请参阅 [dru/README.md](dru/README.md)，完整消融与量化实验数据请参阅 [dru/code/ablation_report.md](dru/code/ablation_report.md)。

---

## 系统架构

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

## 核心工程亮点与实测基线（RTX 4060 8GB）

1. **混合精度 ONNX Runtime GPU 加速**：保留 `Faster R-CNN` 为 FP32 避免动态框坐标抖动，将 `NestedUNet` 与 `Swin-B` 导出为 FP16 ONNX（FP32 I/O）。模型体积减半（`343.02 → 173.15 MB`），29 张端到端吞吐提升 **53.6%**（`3.90 → 5.99 FPS`），`P95` 延迟降低 **38.7%**（`271.31 → 166.28 ms`），Top-1 一致率 **100%**。
2. **30-Epoch 受控消融与工程权衡**：基于 1,511 例样本 80/20 切分对比 `Swin-B` 与 `FeatureFusion (UALD+Swin-B)`，纯 `Swin-B` 取得 Radius `89.44% Acc / 0.9495 AUC`、Ulna `87.46% Acc / 0.9341 AUC`，单图推理快 **41.7%～97.7%**，处于更优的精度-延迟帕累托前沿。
3. **跨请求动态微批（Dynamic Micro-Batcher）**：基于 `asyncio.Queue` 实现 20ms 时间窗请求聚合、取消剔除、按需视觉编码与 `503 + Retry-After` 背压保护；8 并发 HTTP 压测吞吐达 **`5.93 QPS`（+45.0%，达 GPU 离线上限的 99.0%）**。
4. **Redis Streams + SSE + 0-PyTorch 网关解耦**：支持 Consumer Group、`XACK`、`XAUTOCLAIM` 故障回收、DLQ 死信队列及 `Last-Event-ID` 断点续传；Docker 多阶段构建将网关与 GPU Worker 彻底解耦。
5. **人机协同（HITL）审阅工作台**：SQLite `WAL + BEGIN IMMEDIATE` CAS 乐观锁防并发抢单覆盖；前端 Vue 3 Canvas/SVG 支持独立尺/桡骨图层控制、卷帘对比、窗宽窗位调节、**手动拖拽 ROI 框触发异步局部重评**及 **SSE 流式临床问答（支持 `AbortController` 中止）**。

---

## 快速开始

### 1. 本地单机启动（内置异步队列 + `/workbench`）

```bash
# 1) 构建前端工作台
cd dru/frontend
npm ci && npm run build

# 2) 启动 FastAPI 服务（无 VLM Key 时自动启用 Rule Fallback）
cd ../code
cp ../.env.example .env  # 按需修改环境变量
DRU_BACKEND=onnx DRU_PRECISION=fp16 uvicorn service.app:app --host 0.0.0.0 --port 8000
```

访问 `http://localhost:8000/workbench` 进入工作台，或访问 `http://localhost:8000/docs` 查看 OpenAPI 文档。

### 2. 分布式容器化部署（Gateway + Redis Streams + GPU Worker + Nginx）

```bash
cd dru
docker compose up --build
# 访问 http://localhost:8080
```

---

## 自动化测试

```bash
# 后端单元测试（29 项，Mock 管线无需 GPU 即可运行）
cd dru/code
pytest -v tests/test_service.py

# 前端单元测试与构建检查（Vitest 7 项 + vue-tsc + Vite）
cd ../frontend
npm ci && npm test && npm run build
```

---

## 目录结构

```text
.
├── .github/workflows/ci.yml   # GitHub Actions 自动化测试流水线
├── README.md                  # 仓库总览（本文件）
└── dru/
    ├── .env.example           # 环境变量配置模板
    ├── Dockerfile             # 多阶段构建（gateway / worker）
    ├── docker-compose.yml     # Redis Streams + Gateway + Worker + Nginx + MinIO
    ├── README.md              # 详细工程与接口文档
    ├── code/
    │   ├── service/           # FastAPI 网关、DynamicMicroBatcher、Redis Streams Broker、Worker、VLM、ReviewStore
    │   ├── tests/             # pytest 服务层与并发测试套件
    │   ├── faster_rcnn/       # Stage 1: DRU ROI 检测
    │   ├── nested_unet/       # Stage 2: 尺桡骨分割与连通域去噪
    │   └── densenet/          # Stage 3: Swin-B / FeatureFusion 分级与消融脚本
    └── frontend/              # Vue 3 + TypeScript + Canvas/SVG 审阅工作台与 Vitest 单测
```
