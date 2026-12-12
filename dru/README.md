# DRU 尺桡骨 X 光片多阶段推理与 AI 全栈审阅系统

面向儿科腕部 X 光片尺骨（Ulna）与桡骨（Radius）成熟度分级任务，构建集 **三阶段级联 CV 推理（Faster R-CNN → NestedUNet → Swin-B）**、**ONNX Runtime GPU FP16 混合精度加速**、**Redis Streams + SSE 异步编排**、**S3/MinIO 媒体资产解耦**、**多模态 VLM 临床报告与流式追问助手** 及 **Vue 3 + TypeScript Canvas/SVG 人机协同审阅工作台** 于一体的全栈 AI 工程系统。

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

## 二、 核心性能与消融实验基线（RTX 4060 8GB）

> 详细实验记录见 [code/ablation_report.md](code/ablation_report.md) 与 [code/service/fp16_report.json](code/service/fp16_report.json)。

### 1. ONNX Runtime GPU + FP16 混合精度加速（29 张测试集端到端）

| 推理后端 | 精度 | Batch | Wall (s) | FPS | Mean (ms) | P50 (ms) | P95 (ms) | 分类均值 (ms) | Top-1 一致率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch | FP32 | 1 | 7.440 | 3.90 | 255.64 | 254.52 | 271.31 | 120.39 | 29/29 (100%) |
| PyTorch | FP32 | 4 | 6.310 | 4.60 | 217.10 | 214.23 | 220.95 | 89.62 | 29/29 (100%) |
| ONNX (GPU) | FP32 | 4 | 5.291 | 5.48 | 181.96 | 178.03 | 181.04 | 56.42 | 29/29 (100%) |
| **ONNX (GPU)** | **FP16** | **4** | **4.840** | **5.99** | **166.41** | **158.41** | **166.28** | **44.34** | **29/29 (100%)** |

* **模型权重体积压缩**：`nested_unet` `34.95 → 17.48 MB`（`-50.0%`），`radius_swin_b` / `ulna_swin_b` `343.02 → 173.15 MB`（`-49.5%`），`cos_sim = 1.000000`，80 张分割掩码 FP32 vs FP16 一致性 `Dice = 0.999922`。
* **端到端收益**：相比 `PyTorch FP32 (batch=1)`，吞吐提升 **53.6%**（`3.90 → 5.99 FPS`），`P95` 延迟降低 **38.7%**（`271.31 → 166.28 ms`）。

### 2. 30-Epoch 受控消融实验（1,511 例样本 80/20 切分）

| 骨骼 | 模型架构 | Best Epoch | Accuracy (%) | Macro-F1 (%) | ROC-AUC | 单图验证延迟 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Radius** | `swin_b`（基线） | 18 | **89.44** | 89.35 | 0.9495 | **48.08** |
| Radius | `feature_fusion`（UALD+Swin-B） | 24 | 89.44 | 89.37 | 0.9497 | 68.13 (+41.7%) |
| **Ulna** | `swin_b`（基线） | 2 | **87.46** | **86.54** | 0.9341 | **40.28** |
| Ulna | `feature_fusion`（UALD+Swin-B） | 9 | 86.80 | 85.67 | 0.9396 | 79.65 (+97.7%) |

---

## 三、 快速启动

### 1. 本地 Conda 单机一体化启动（推荐开发调试）

```bash
# 构建前端工作台
cd frontend
npm ci && npm run build

# 启动 FastAPI 服务（内置异步队列 + 动态微批 + /workbench 静态托管）
cd ../code
DRU_BACKEND=onnx DRU_PRECISION=fp16 uvicorn service.app:app --host 0.0.0.0 --port 8000
```

浏览器访问 `http://localhost:8000/workbench` 即可体验：
* 多图批量上传与 **4 阶段 SSE 渐进式画布渲染**（原图 → ROI 定位框 → 尺桡骨 SVG 轮廓 → 分级结果，断连自动降级轮询）
* **Canvas/SVG 审阅台**：独立图层开关、像素级对齐卷帘对比、窗宽窗位调节（亮度/对比度/反色）、**全图手动拖拽微调 ROI 框并触发局部重评**
* **AI 影像审阅助手（SSE 流式）**：基于当前病例 ROI/概率的流式追问，支持 `AbortController` 主动中止生成止损 Token（无 VLM Key 时自动降级规则引擎）
* **人工复核状态机（HITL）**：`BEGIN IMMEDIATE` + CAS 乐观锁防并发抢单，支持审计日志与纠偏反馈 JSON 导出

### 2. 分布式容器化部署（Gateway + Redis Streams + GPU Worker + Nginx + 可选 MinIO）

`Dockerfile` 采用多阶段构建拆分为轻量 `gateway`（0-PyTorch）与 GPU `worker` 两个 target：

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

## 五、 自动化测试

```bash
# 后端单元测试（29 项：FastAPI / 并发乐观锁 / 幂等重试 / 队列淘汰 / SSE 流式问答 / 网关异步 ROI 重评）
cd code
pytest -v tests/test_service.py

# 前端单元测试与类型构建检查（Vitest 7 项 + vue-tsc + Vite）
cd ../frontend
npm test
npm run build
```
