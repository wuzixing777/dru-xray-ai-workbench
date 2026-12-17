# DRU 骨龄智能影像审阅系统 — 启动、测试与面试演示保姆级操作指南

> **适用环境**：Windows 10/11（Windows PowerShell 5.1 / 7+）  
> **仓库根目录**：`c:\Users\15423\Desktop\实验`  
> **Conda 解释器**：`C:\Users\15423\.conda\envs\dru\python.exe`

---

## 1. 【启动前检查清单（Pre-flight Check）】

### 1.1 必备软件与版本检查命令

在 PowerShell 中逐条复制以下命令，确认本机环境就绪：

| 软件 / 环境 | 最低要求 | Windows PowerShell 检查命令 | 预期结果 |
| :--- | :--- | :--- | :--- |
| **Python (Conda `dru` 环境)** | Python `3.10+` + PyTorch CUDA + ONNX Runtime GPU | `C:\Users\15423\.conda\envs\dru\python.exe -c "import sys, torch, onnxruntime as ort; print(sys.version.split()[0], torch.__version__, 'cuda:', torch.cuda.is_available(), ort.get_available_providers())"` | 输出 `3.10.22 2.5.1+cu121 cuda: True ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']`（若面试现场为无独显笔记本，`cuda` 为 `False`，需改用 CPU 模式见第 5 节） |
| **Node.js & npm** | Node `>= 18`（本机为 `v26.13.1` / `npm 11.20.0`） | `node -v; npm -v` | 输出版本号且无报错 |
| **模型权重文件** | ONNX FP16（线上默认）或 PyTorch | `C:\Users\15423\.conda\envs\dru\python.exe c:\Users\15423\Desktop\实验\scripts\download_weights.py --check --variant all` | 8 个权重全部显示 `OK`（若缺失可执行 `python scripts\download_weights.py --variant onnx-fp16` 拉取） |
| **Docker Desktop** *(可选)* | `>= 24.0`（仅启动 Redis Streams 或 `docker compose` 分布式模式时需要） | `docker --version; docker info --format "{{.ServerVersion}}"` | 输出版本号；若报 `open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified`，说明未启动 Docker Desktop，可先打开 Docker Desktop 或改用**免 Redis 单机内置队列模式** |

---

### 1.2 敏感信息与环境变量配置清单

1. **账号密码说明**：
   - 本系统为免登录医疗审阅工作台，**没有用户表或登录密码**。工作台右侧复核区的审阅医师输入框在 `frontend\src\components\ReviewReportPanel.vue` **第 27 行**默认预填为 `Dr. Zhang`，演示时可直接认领或改为任意医师姓名。
   - 复核状态机使用本地嵌入式数据库 **SQLite（WAL 模式）**，默认路径为 `code\service\review_cases.db`，**无需配置数据库账号密码**。
2. **配置文件修改位置**：
   - 本地根目录已为您生成私有 `.env`（且已写入 `.gitignore` 严格隔离，不会被提交到 GitHub）。如需重建可随时复制模板：
     ```powershell
     Set-Location "c:\Users\15423\Desktop\实验"
     if (-not (Test-Path ".env")) { Copy-Item ".env.example" ".env" }
     ```
   - 各关键配置在 `.env`（对应 `.env.example`）的精确行号如下：

| 配置项 | `.env.example` 行号 | 默认值 | 说明与修改建议 |
| :--- | :---: | :--- | :--- |
| `DRU_BACKEND` / `DRU_PRECISION` / `DRU_DEVICE` | **第 4～6 行** | `onnx` / `fp16` / `cuda:0` | 线上默认推荐组合；无 NVIDIA GPU 的电脑需改为 `pytorch` / `fp32` / `cpu` |
| `DRU_QUEUE_BACKEND` / `REDIS_URL` | **第 23～24 行** | `auto` / 空 | 留空时自动降级为内存异步队列（单机可直接跑通全部 SSE）；若启动了【终端 1】Redis，则在终端注入 `REDIS_URL=redis://127.0.0.1:6379/0` |
| `S3_ENDPOINT` / `S3_ACCESS_KEY` / `S3_SECRET_KEY` / `S3_BUCKET` | **第 40～43 行** | 空 / `dru-media` | 留空时使用本地静态目录 `code\service\media`；仅启用 `docker compose --profile s3`（MinIO）时填写，MinIO 默认账号密码位于 `docker-compose.yml` **第 96～97 行**（`minioadmin` / `minioadmin`） |
| `VLM_API_BASE` / `VLM_API_KEY` / `VLM_MODEL` | **第 52～54 行** | 均为空 | **【需人工确认】**：不填时系统自动启用内置临床规则降级引擎（`rule_fallback`），可零成本跑通全部报告生成与流式对话；如面试现场需演示真实云端多模态大模型（如 GPT-4o / Qwen-VL），请在第 52～54 行填入您自己的 OpenAI 兼容接口地址、Key 与模型名 |

> **重要提示（PowerShell 读取 `.env` 机制）**：后端 `PipelineConfig.from_env()` 读取的是**当前终端进程环境变量**，不会自动解析 `.env` 文件；请按第 2 节命令使用 `uvicorn --env-file ..\.env` 或 `$env:...` 注入（`docker compose` 会自动读取 `.env`）。

---

### 1.3 项目端口占用总表

| 端口号 | 所属服务 | 用途说明 |
| :---: | :--- | :--- |
| **`6379`** | Redis Streams（可选中间件） | 异步任务流 `dru:tasks:stream` 与 SSE 事件重放存储 |
| **`8000`** | FastAPI 后端服务 | 提供 REST API、SSE 流（`/tasks/{id}/events`、`/reviews/{id}/chat/stream`）、静态媒体（`/media/*`）、OpenAPI 文档（`/docs`）及编译版工作台（`/workbench/`） |
| **`5173`** | Vite 前端开发服务器 | 本地开发调试模式前端工作台，通过 `frontend\vite.config.ts` 自动反向代理 `/health`、`/tasks`、`/reviews`、`/media`、`/predict` 到 `127.0.0.1:8000` |
| **`8080`** | Nginx 前端容器 *(仅 Docker Compose 模式)* | 容器化部署时的统一入口 |
| **`9000` / `9001`** | MinIO 对象存储 *(仅 `--profile s3` 可选)* | S3 API 端口（`9000`）与控制台端口（`9001`） |

---

## 2. 【分终端一键启动步骤（严格按先后顺序）】

本指南提供 **标准 3 终端开发演示架构**（Redis Streams + FastAPI GPU 服务 + Vue 3 热更新前端）。
> **极简免 Docker 说明**：如果面试电脑未安装或未启动 Docker Desktop，可直接**跳过【终端 1】**，并在【终端 2】中删掉 `$env:REDIS_URL="redis://127.0.0.1:6379/0"` 这一句，系统会自动使用 `InMemoryTaskBroker` 跑通完全相同的 SSE 进度推送与工作台演示。

---

### 【终端 1：中间件（Redis Streams）】*(使用 Redis 模式时必开)*

1. **切换目录**：
   ```powershell
   Set-Location "c:\Users\15423\Desktop\实验"
   ```
2. **启动命令**（先确保桌面的 Docker Desktop 已启动运行）：
   ```powershell
   docker run --rm --name dru-redis -p 6379:6379 redis:7-alpine redis-server --appendonly yes
   ```
3. **【成功标志】**：终端最后打印出类似以下日志：
   ```text
   * Ready to accept connections tcp
   ```
4. **【等待时机】**：**必须**看到 `Ready to accept connections tcp` 后，再启动【终端 2】。

---

### 【终端 2：后端（FastAPI + ONNX GPU FP16 推理服务）】

1. **切换目录**：
   ```powershell
   Set-Location "c:\Users\15423\Desktop\实验\code"
   ```
2. **启动命令**（如需跳过 Redis，删去 `$env:REDIS_URL` 行并将 `DRU_QUEUE_BACKEND` 改为 `"memory"`）：
   ```powershell
   $env:DRU_BACKEND="onnx"
   $env:DRU_PRECISION="fp16"
   $env:DRU_DEVICE="cuda:0"
   $env:DRU_WORKER_MODE="embedded"
   $env:DRU_QUEUE_BACKEND="redis"
   $env:REDIS_URL="redis://127.0.0.1:6379/0"
   C:\Users\15423\.conda\envs\dru\python.exe -m uvicorn service.app:app --host 0.0.0.0 --port 8000 --env-file ..\.env
   ```
   *(若使用真实 VLM Key 且已写入 `.env`，`--env-file ..\.env` 会自动加载；若未配置则自动走 `rule_fallback`。)*
3. **【成功标志】**：
   - 终端依次打印模型加载与启动日志：
     ```text
     INFO:     DRU service started (load_models=True, backend=onnx, precision=fp16, queue=redis, worker_mode=embedded, media=local, vlm=False)
     INFO:     Application startup complete.
     INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
     ```
   - 浏览器打开 `http://127.0.0.1:8000/health`，看到 `"status": "ok"`、`"models_loaded": true`、`"backend": "onnx"`、`"precision": "fp16"`。
4. **【等待时机】**：**必须**看到 `Application startup complete.` 后，再操作【终端 3】或开始上传图片。

---

### 【终端 3：前端（Vue 3 + TypeScript + Canvas/SVG 工作台）】

1. **切换目录**：
   ```powershell
   Set-Location "c:\Users\15423\Desktop\实验\frontend"
   ```
2. **启动命令**（若首次运行尚未安装 `node_modules`，先执行一次 `npm ci`）：
   ```powershell
   npm run dev
   ```
   *(提示：如果不启动终端 3，也可以在执行一次 `npm run build` 后直接访问后端托管地址 `http://127.0.0.1:8000/workbench/`。)*
3. **【成功标志】**：
   - 终端打印：
     ```text
     VITE v6.4.6  ready in ... ms
     ➜  Local:   http://localhost:5173/
     ```
   - 浏览器访问 `http://localhost:5173/`，页面顶部状态栏正常显示 `推理: onnx / fp16`、`队列: redis (embedded)`、`存储: local`、`Rule Fallback`（无红色报错横幅）。
4. **【等待时机】**：终端出现 `Local: http://localhost:5173/` 后即可在浏览器开始演示。

---

## 3. 【自动化测试与接口验证命令】

### 3.1 后端单元测试（FastAPI + 动态微批 + Redis 契约 + CAS 乐观锁 + 流式对话）
* **前置条件**：**无需启动后端、无需 Redis、无需 GPU、无需权重文件、无需 VLM API Key**（内部使用 `_FakePipeline` Mock）。
* **运行命令**：
  ```powershell
  Set-Location "c:\Users\15423\Desktop\实验\code"
  C:\Users\15423\.conda\envs\dru\python.exe -m pytest -v tests\test_service.py
  ```
* **预期输出**：`29 passed`（约 8～15 秒）。

### 3.2 前端单元测试与 TypeScript 生产构建检查
* **前置条件**：已在 `frontend` 目录执行过 `npm ci`（或已有 `node_modules`），**无需启动后端**。
* **运行命令**：
  ```powershell
  Set-Location "c:\Users\15423\Desktop\实验\frontend"
  npm test; if ($LASTEXITCODE -eq 0) { npm run build }
  ```
* **预期输出**：
  - `npm test`：3 个测试文件（`viewport.spec.ts`、`taskStream.spec.ts`、`chatStream.spec.ts`）共 **7 个用例全部 `passed`**；
  - `npm run build`：`vue-tsc --noEmit && vite build` 零报错完成，生成 `frontend\dist\`。

### 3.3 权重文件完整性检查
* **前置条件**：已下载或放置权重文件。
* **运行命令**：
  ```powershell
  Set-Location "c:\Users\15423\Desktop\实验"
  C:\Users\15423\.conda\envs\dru\python.exe scripts\download_weights.py --check --variant all
  ```
* **预期输出**：`[onnx-fp16]` 与 `[pytorch]` 下共 8 个权重全部打印 `OK`（退出码 `0`）。

### 3.4 HTTP 并发动态微批压测（真实接口吞吐验证）
* **前置条件**：**【终端 2】后端必须已启动**，且存在测试图片目录（可用自带 `..\examples`）。
* **运行命令**：
  ```powershell
  Set-Location "c:\Users\15423\Desktop\实验\code"
  C:\Users\15423\.conda\envs\dru\python.exe -m service.load_test --url http://127.0.0.1:8000/predict --img-dir ..\examples --concurrency 8 --requests 24
  ```
* **预期输出**：`Success: 24 | Failed: 0`，在 RTX 4060 开启 `ONNX FP16 + 动态微批` 下可观测到约 `5.5～6.0 QPS`（注：使用 29 张原始测试片 `code\data\test_img\origin_img` 实测为 `5.93 QPS`；`..\examples` 包含 2K 分辨率大图时单张前处理略慢属正常现象）。

### 3.5 离线 GPU 流水线性能 Benchmark
* **前置条件**：无需启动 HTTP 服务，需本机已就绪 `ONNX FP16` 权重与 NVIDIA GPU。
* **运行命令**：
  ```powershell
  Set-Location "c:\Users\15423\Desktop\实验\code"
  C:\Users\15423\.conda\envs\dru\python.exe -m service.benchmark --backend onnx --precision fp16 --device cuda:0 --batch-size 4 --img-dir ..\examples
  ```
* **预期输出**：打印 `ORT Providers : ['CUDAExecutionProvider', 'CPUExecutionProvider']`、端到端 FPS 与各阶段 `mean / p50 / p95` 耗时（ms）。

### 3.6 ONNX 导出、FP16 精度对比与分割评估脚本
* **ONNX 导出（含 FP16）**：
  ```powershell
  Set-Location "c:\Users\15423\Desktop\实验\code"
  C:\Users\15423\.conda\envs\dru\python.exe -m service.export_onnx --fp16
  ```
  *(需 PyTorch 权重就绪；预期输出 `nested_unet_fp16.onnx`、`radius_swin_b_fp16.onnx`、`ulna_swin_b_fp16.onnx` 的 `cos_sim ≈ 1.000000`。)*
* **FP16 量化对比与 NestedUNet 形态学质检（支持无 `data/` 自动回退 `examples/`）**：
  ```powershell
  Set-Location "c:\Users\15423\Desktop\实验\code"
  C:\Users\15423\.conda\envs\dru\python.exe -m service.compare_fp16 --img-dir ..\examples --output-json $env:TEMP\fp16_demo.json
  C:\Users\15423\.conda\envs\dru\python.exe nested_unet\eval_seg.py --sanity-check --images-dir ..\examples
  ```
  *(说明：当本地存在有效多边形掩码时 `eval_seg.py` 自动计算真实 Dice / mIoU；缺失多边形 GT 时自动切换为无监督形态学与 8-连通域噪点滤除质检，不输出误导性 `0.0` 分数。)*

---

## 4. 【面试现场演示动线（Demo Playbook）】

* **演示入口**：`http://localhost:5173/`（【终端 3】Vite 开发服务）或 `http://127.0.0.1:8000/workbench/`（需先 `npm run build`）
* **测试账号**：免登录直接进入；默认审阅医师为 `Dr. Zhang`（可在右侧栏自由修改）。
* **推荐演示图片**：`c:\Users\15423\Desktop\实验\examples\sample_wrist_01.png` ～ `sample_wrist_03.png`

| 步骤 | 页面操作 | 输入 / 选择内容 | 预期看到的效果 | 向面试官讲解的技术亮点 |
| :---: | :--- | :--- | :--- | :--- |
| **1** | 点击顶部右侧 **`系统监控`** 按钮 | 无 | 展开监控抽屉，显示 `队列后端 (redis/memory)`、`待消费队列长度`、`死信队列 (DLQ)`、`动态微批`、`累计微批 / 平均批大小`、`背压拒绝数` | 网关与推理可观测性设计：跨请求 `20ms` 时间窗动态微批（8 并发 QPS 提升 **45%**）与 `503 + Retry-After` 背压保护 |
| **2** | 批量拖入或点击左侧 **`上传腕部 X 光片（支持多图）`** | 同时选中 `examples\sample_wrist_01.png` 和 `sample_wrist_02.png` | `POST /tasks/analyze` 秒级返回 `202`，左侧 `实时队列` 出现两张卡片，5 阶段进度条（排队 → Faster R-CNN → NestedUNet → Swin-B → VLM）通过 **SSE** 逐级推进并实时显示每阶段耗时（ms） | **Redis Streams + SSE 异步编排**：大图像落对象/静态存储，队列只传 `case_id`；SSE 支持 `Last-Event-ID` 断线续传，断流自动退化为短轮询 |
| **3** | 点击中间画布工具栏 **`全图定位 (ROI)`** → **`图层叠加`** → **`卷帘对比`** | 勾选/取消 `尺骨 Ulna`、`桡骨 Radius`、`SVG 轮廓`，拖动 `透明度` 滑块、`卷帘中轴` 及顶部 `亮度/对比度/反色` | 原图、ROI 框、尺骨（蓝）/桡骨（绿）独立透明 RGBA 掩码与矢量轮廓**像素级对齐**；滚轮缩放至 300% 时 SVG 轮廓依然锐利，悬停骨骼高亮并显示置信度 | **视觉资产解耦与 Canvas+SVG 双层渲染**：后端不再把掩码死焊进一张图，而是导出 5 份独立资产与 `approxPolyDP` 抽稀矢量坐标，响应体积减小 **98%+** |
| **4** | 点击 **`微调 ROI 框`**，拖动蓝色定位框四角后点击 **`按新 ROI 重新推理`** | 轻微框选扩大/收缩尺桡骨远端区域 | 触发 `POST /reviews/{case_id}/reevaluate`，更新版本化 ROI/掩码 URL，中间画布自动刷新为新分割结果，右下角审计日志新增一条 `REEVALUATE` 记录 | **人机协同局部重评闭环**：单机直接重算，网关模式自动返回 `202` 并经 Redis Streams 调度 Worker 重算后通过 SSE 通知前端刷新 |
| **5** | 在右侧 **`AI 影像审阅助手（SSE 流式）`** 点击快捷按钮或提问，输出途中点 **`停止生成`** | 点击 **`解释复核告警原因`** 或输入 `请通俗解释尺骨和桡骨融合状态` | 气泡逐字流式吐出回复（标注 `Rule Fallback` 或 `VLM`）；点击 **`停止生成`** 后立即中断请求 | **多模态上下文感知与止损控制**：后端自动加载最新版本化 ROI/叠加图送入 VLM，前端通过 `AbortController` 配合服务端断连检测及时止损 Token |
| **6** | 若当前病例为 `PENDING_REVIEW`：在 **`人工复核状态机 (HITL)`** 点击 **`认领复核`** → **`人工纠偏`** → **`提交终审结论`** | 医师填 `Dr. Zhang`，选择 `R0/R1`、`U0/U1`，填备注 `确认骨骺线未闭合` | 状态流转 `PENDING_REVIEW → IN_REVIEW → CORRECTED`，底部 `状态流转审计日志` 实时记录操作者与前后状态 | **SQLite WAL + CAS 乐观锁**：使用 `BEGIN IMMEDIATE` + `WHERE status=?` 条件更新防多人并发抢单覆盖（`409 Conflict` 保护） |
| **7** | 点击 **`导出纠偏反馈 JSON`** | 无 | 浏览器自动下载 `dru_feedback_YYYY-MM-DD.json` | 完整的数据飞轮闭环：医生纠偏数据直接沉淀为下一轮 `Swin-B` 微调的难例样本集 |

---

## 5. 【常见启动报错急救箱】

| 常见报错 / 现象 | 排查与解决命令（Windows PowerShell） |
| :--- | :--- |
| **1. 端口被占用**<br>`error while attempting to bind on address ('0.0.0.0', 8000): only one usage of each socket address` | 查出占用进程 PID 并强制结束（以 `8000` 为例，换成 `5173`/`6379` 同理）：<br>`Get-NetTCPConnection -LocalPort 8000 -State Listen \| ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }` |
| **2. 修改了 `.env` 但服务没生效**<br>例如填了 `VLM_API_KEY` 却仍显示 `Rule Fallback` | `uvicorn` 默认不自动读 `.env`。启动命令必须带 `--env-file ..\.env`，或在启动前直接在当前 PowerShell 执行：<br>`$env:VLM_API_BASE="..."; $env:VLM_API_KEY="..."; $env:VLM_MODEL="..."` |
| **3. PowerShell 禁止运行 `npm` 脚本**<br>`无法加载文件 ...\npm.ps1，因为在此系统上禁止运行脚本` | 在当前终端临时放行执行策略后重跑：<br>`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass; npm run dev` |
| **4. 演示电脑没有 NVIDIA GPU 或未下载权重**<br>报 `CUDAExecutionProvider` 不可用或 `ONNX model not found` | 切换为 PyTorch CPU 模式（需有 PyTorch 权重）：<br>`$env:DRU_BACKEND="pytorch"; $env:DRU_PRECISION="fp32"; $env:DRU_DEVICE="cpu"`<br>若连权重都没下，先回根目录运行：`C:\Users\15423\.conda\envs\dru\python.exe scripts\download_weights.py --variant onnx-fp16` |
| **5. 后端报错 `ConnectionRefusedError`（连不上 Redis 6379）**<br>之前设置了 `REDIS_URL` 但没开 Docker Redis | 清理当前终端的 Redis 环境变量改为内存队列模式即可：<br>`Remove-Item Env:REDIS_URL -ErrorAction SilentlyContinue; $env:DRU_QUEUE_BACKEND="memory"` |

---

## 6. 【安全关闭与清理】

### 6.1 按正确顺序停止服务（先停前端，再停后端，最后停中间件）

1. 在 **【终端 3（前端）】** 按 `Ctrl + C`（若提示 `终止批处理操作吗(Y/N)?` 输入 `Y` 回车）。
2. 在 **【终端 2（后端）】** 按 `Ctrl + C`，等待 `Uvicorn` 打印 `Application shutdown complete.` 优雅释放 GPU 显存与异步队列。
3. 在 **【终端 1（Redis）】** 按 `Ctrl + C`；若容器仍在后台运行，执行：
   ```powershell
   docker rm -f dru-redis
   ```
   *(若是通过 `docker compose up` 启动的整套容器，在根目录执行 `docker compose down` 即可。)*

### 6.2 确认端口已全部释放

```powershell
Get-NetTCPConnection -LocalPort 8000,5173,6379 -State Listen -ErrorAction SilentlyContinue | Select-Object LocalPort, OwningProcess
```
无任何输出即表示端口已彻底释放。

### 6.3 *(可选)* 重置演示数据，恢复干净初始状态

如果演练时往数据库和媒体目录写入了大量测试病例，想在正式面试前清空重建：

```powershell
Set-Location "c:\Users\15423\Desktop\实验\code\service"
Remove-Item -Force -ErrorAction SilentlyContinue review_cases.db, review_cases.db-wal, review_cases.db-shm
Remove-Item -Recurse -Force -ErrorAction SilentlyContinue media
```
下次启动后端时会自动重建空库与目录。
