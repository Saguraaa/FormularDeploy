# 算式识别模型部署

这个项目用 Streamlit 提供算式识别界面。YOLO 负责定位图像中的算式，ONNX OCR 负责识别裁切后的内容。OCR 使用本地的 FP32 或 INT8 模型，默认在 CPU 上推理。检测置信度阈值默认为 `0.5`，输入尺寸为 `640`；单张上传图片的上限为 20 MiB（20,971,520 字节）和 2,500 万像素。

## Python 环境

在仓库根目录运行。已有 `.venv` 时可以直接使用其中的 Python：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
```

新环境可以先运行 `python -m venv .venv`。资源准备脚本只使用 Python 标准库，可在安装应用依赖之前运行。

## 准备模型和示例

```powershell
.\.venv\Scripts\python.exe scripts/prepare_assets.py
```

脚本默认从 `E:/impfile/imp/DeepLearning/exp3/ModelAdjust` 和 `E:/impfile/imp/DeepLearning/ModelCompression` 读取资源。更换源项目位置时，在同一条命令中指定两个根目录：

```powershell
.\.venv\Scripts\python.exe scripts/prepare_assets.py --adjust-root "D:/work/ModelAdjust" --compression-root "D:/work/ModelCompression"
```

准备完成后，`assets/models/` 包含 `yolo.pt`、`ocr_fp32.onnx`、`ocr_int8.onnx` 和 `inference.yml`，`assets/examples/` 包含 `10.jpg` 和 `103.jpg`。脚本使用已知 SHA-256 校验模型与字典；源清单有对应条目时也会核对。它会在复制后复核每个文件，并生成 `assets/manifest.json`，记录仓库相对路径、来源、字节数和 SHA-256。清单可以提交到 Git；复制的模型和示例保留在本地。

准备脚本只读取源工程。缺少文件或哈希不匹配时会退出并指出问题文件，需检查源目录或恢复正确的原始资源。脚本不会下载替代模型。

## 目录

| 路径 | 用途 |
| --- | --- |
| `src/formula_deployment/` | 部署包和默认配置 |
| `scripts/` | 本地资源准备和运行辅助脚本 |
| `tests/` | 验证部署行为的测试 |
| `assets/` | 模型、示例与资源清单 |
| `outputs/` | 本地生成的输出 |
| `reports/` | 验证和实验报告 |

设计与实施计划位于 `docs/`。
