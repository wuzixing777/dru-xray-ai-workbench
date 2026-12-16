# 示例测试影像说明（Examples）

为严格遵守临床医学影像数据隐私与合规规范，本仓库**不包含任何医院原始儿科腕部 X 光片**。

---

## 一、 获取公开合规的测试影像

如需在本地或工作台中端到端体验完整推理流程，可从公开学术数据集下载 1～2 张腕部正位 X 光片放置于本目录（例如 `examples/sample_wrist_01.jpg`）：

* **推荐公开数据源**：[RSNA Pediatric Bone Age Challenge (Kaggle)](https://www.kaggle.com/datasets/kmader/rsna-bone-age)
* 支持格式：`PNG`、`JPEG`、`BMP`、`TIFF`（单文件建议 `<= 10 MB`）。

---

## 二、 快速测试方式

1. **通过 Web 工作台**：启动服务后访问 `http://localhost:8000/workbench`（或容器模式 `http://localhost:8080`），将图片直接拖入左侧上传区，即可实时观察 SSE 4 阶段推送、Canvas/SVG 图层叠加与人工复核流程。
2. **通过命令行接口**：
   ```bash
   curl -X POST http://127.0.0.1:8000/tasks/analyze \
     -F "file=@examples/sample_wrist_01.jpg"
   ```
