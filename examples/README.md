# 示例测试影像说明（Examples）

为严格遵守临床医学影像数据隐私与合规规范，本仓库**不包含任何医院原始儿科腕部 X 光片**。

---

## 一、 内置公开合规测试影像

本目录已内置 3 张来自公开学术数据集的腕部正位 X 光片样例，可直接用于工作台端到端体验：

* `examples/sample_wrist_01.png`
* `examples/sample_wrist_02.png`
* `examples/sample_wrist_03.png`

* **公开数据来源**：[RSNA Pediatric Bone Age Challenge (Kaggle)](https://www.kaggle.com/datasets/kmader/rsna-bone-age)
* 支持扩展格式：`PNG`、`JPEG`、`BMP`、`TIFF`（单文件建议 `<= 10 MB`）。

---

## 二、 快速测试方式

1. **通过 Web 工作台**：启动服务后访问 `http://localhost:8000/workbench`（或容器模式 `http://localhost:8080`），将图片直接拖入左侧上传区，即可实时观察 SSE 4 阶段推送、Canvas/SVG 图层叠加与人工复核流程。
2. **通过命令行接口**：
   ```bash
   curl -X POST http://127.0.0.1:8000/tasks/analyze \
     -F "file=@examples/sample_wrist_01.png"
   ```
