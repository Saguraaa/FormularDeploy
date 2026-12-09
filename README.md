# 算式识别模型部署

这个项目用 Streamlit 提供算式识别界面。YOLO 负责定位图像中的算式，ONNX OCR 负责识别裁切后的内容。OCR 使用本地的 FP32 或 INT8 模型，默认在 CPU 上推理。检测置信度阈值默认为 `0.5`，输入尺寸为 `640`；单张上传图片的上限为 20 MiB（20,971,520 字节）和 2,500 万像素。

## 从 Git 获取并校验资源

安装 Git 和 Git LFS 后克隆仓库。三个部署模型通过 Git LFS 分发，字典和两张示例图随仓库检出。

```powershell
git clone https://github.com/Saguraaa/FormularDeploy.git
cd FormularDeploy
git lfs install --local
git lfs pull
python scripts/verify_assets.py
```

校验脚本只使用 Python 标准库，从仓库的 `assets/manifest.json` 核对六个资源的大小和 SHA-256，不需要原工程或 E 盘。若校验报告 LFS 指针或缺少模型，先确认可以读取远程仓库，再运行 `git lfs pull`。

## Python 环境

在 Windows 本地运行时，如果还没有 `.venv`，先运行 `python -m venv .venv`；已有 `.venv` 时可以直接使用其中的 Python：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
```

在 CloudStudio 中，请按[部署说明](docs/cloudstudio.md)准备 Linux 环境：

```bash
bash scripts/setup_cloudstudio.sh
bash scripts/start_cloudstudio.sh
```

准备脚本创建独立环境并安装 PyTorch CPU 版本；启动后预览 8501 端口。CloudStudio 工作空间内的安装和预览尚未实测。

## 从源工程重建资源（维护用）

```powershell
.\.venv\Scripts\python.exe scripts/prepare_assets.py
```

脚本默认从 `E:/impfile/imp/DeepLearning/exp3/ModelAdjust` 和 `E:/impfile/imp/DeepLearning/ModelCompression` 读取资源。更换源项目位置时，在同一条命令中指定两个根目录：

```powershell
.\.venv\Scripts\python.exe scripts/prepare_assets.py --adjust-root "D:/work/ModelAdjust" --compression-root "D:/work/ModelCompression"
```

准备完成后，`assets/models/` 包含 `yolo.pt`、`ocr_fp32.onnx`、`ocr_int8.onnx` 和 `inference.yml`，`assets/examples/` 包含 `10.jpg` 和 `103.jpg`。脚本使用已知 SHA-256 校验模型与字典；源清单有对应条目时也会核对。它会在复制后复核每个文件，并生成 `assets/manifest.json`，记录仓库相对路径、来源、字节数和 SHA-256。维护者可以用 `scripts/verify_assets.py` 复核重建结果。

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

## 启动和使用

准备好依赖和本地资源后，在仓库根目录运行：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

也可以运行 `.\scripts\start_local.ps1`，用 `-Port 8502` 指定其他端口。在浏览器打开 `http://127.0.0.1:8501`。程序从本仓库运行，不导入任何源工程的代码。

1. 在侧栏上传一张图片，或选择示例 `10.jpg`、`103.jpg`。
2. 选择 FP32、INT8 或「对比」，确认阈值后点击「开始识别」。对比模式复用同一次检测和同一组裁图。
3. 在「识别结果」查看彩框、逐题判定、原始裁图和置信度。在「模型对比」查看模型大小和本次实际耗时。
4. 在「反馈与下载」下载 JSON、适用于电子表格的 CSV，或生成包含标注图的 ZIP。人工反馈单独写入 `outputs/feedback/`，不会覆盖原预测；原预测记录保存在 `outputs/jobs/`。

单次耗时不能作为性能基准。OCR 置信度不等于识别准确率；判题只依据识别到的文字。首次运行会加载并预热本地模型，后续识别复用这些模型。界面检查所需文件是否存在；完整性由 `scripts/verify_assets.py` 校验。CloudStudio 准备和启动脚本都会运行校验。资源变更后，请重新校验并重启应用。

## 本地验收

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts/smoke_inference.py
```

第二条命令用两个示例运行真实的 CPU 检测与 OCR，将结果写入 `outputs/smoke_results.json`。启动界面后，可以用示例检验对比结果、逐题裁图、下载和人工反馈；切换示例、模型或阈值后，界面应清除上一次结果。应用异常可查阅 `outputs/logs/app.log`。资源和运行环境的复用来源见 [资源与运行环境复用记录](docs/reuse-provenance.md)。
