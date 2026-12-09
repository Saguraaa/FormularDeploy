# 资源与运行环境复用记录

部署使用已有的本地模型和样本。资源准备脚本只读取来源工程，校验后将需要的资源复制到本仓库。应用运行时只使用这些副本，不导入来源工程的 Python 代码，不下载替代模型。

| 项目 | 来源工程内相对路径 | 部署位置 |
| --- | --- | --- |
| ModelAdjust | `models/yolo/best.pt` | `assets/models/yolo.pt`（Y2-geometry-2） |
| ModelCompression | `experiments/baseline/baseline-fp32/model.onnx` | `assets/models/ocr_fp32.onnx` |
| ModelCompression | `experiments/quantization/int8-weights/model.onnx` | `assets/models/ocr_int8.onnx` |
| ModelCompression | `data/inference.yml` | `assets/models/inference.yml` |
| ModelAdjust | `datasets_oriented/yolo/images/test/10.jpg` | `assets/examples/10.jpg` |
| ModelAdjust | `datasets_oriented/yolo/images/test/103.jpg` | `assets/examples/103.jpg` |

默认来源根目录为 `E:/impfile/imp/DeepLearning/exp3/ModelAdjust` 和 `E:/impfile/imp/DeepLearning/ModelCompression`，可用准备脚本的 `--adjust-root` 与 `--compression-root` 覆写。准备脚本记录文件大小、SHA-256 与可匹配的来源清单条目，见 [部署资源清单](../assets/manifest.json)。三个模型通过 Git LFS 分发，字典和两张示例图随 Git 提交。`scripts/verify_assets.py` 根据清单校验检出的副本，无需访问来源工程。维护者也可以重新运行准备脚本，从来源重建副本。

OCR 沿用导出配置中的字符字典和原模型的 BGR 缩放、归一化、右侧补零及 CTC 解码方式。部署新增共享检测、逐题判定、界面、反馈和导出。YOLO 推理明确选择 CPU；两个 OCR 模型使用 `CPUExecutionProvider`。

以下版本是本项目本地验收所观察到的运行环境，`requirements.txt` 保留各依赖的兼容版本范围。这次验收使用的 `.venv` 设置了 `include-system-site-packages = true`，可读取既有训练环境中的库；未改动既有训练环境。

| 组件 | 本地验收版本 |
| --- | --- |
| Python | 3.12.14 |
| Streamlit | 1.68.0 |
| PyTorch | 2.14.0+cu130 |
| Ultralytics | 8.4.163 |
| ONNX Runtime | 1.32.0 |
| OpenCV | 5.0.0.93 |
| NumPy | 2.2.6 |
| Pillow | 13.0.0（最终浏览器验收） |
| PyYAML | 6.0.2 |
| pytest | 9.2.0 |

PyTorch 的安装版本包含 CUDA 支持，部署仍按 CPU 配置运行。

首次浏览器验收时，Ultralytics 自动在本项目 `.venv` 中安装了 `pi-heif 1.4.0` 和 `Pillow 13.0.0`。原训练环境的 Pillow 仍为 12.3.0，路径为 `D:/conda/envs/labelstudioml/Lib/site-packages/PIL/`。随后已在检测器首次导入 Ultralytics 前设置 `YOLO_AUTOINSTALL=false`，重启并确认实际 `AUTOINSTALL` 为 False。最终行为测试和浏览器验收均在该修复后通过；将来依赖应显式安装，不由推理过程自动安装。
