# 实验 5：算式识别与模型部署设计

日期：2026-12-08。用户已同意 Streamlit + 现有 YOLO/O3 + 压缩对比方案。

## 目标与分工

将实验 3 的算式检测、OCR 与安全判题流程，以及实验 4 的 ONNX 压缩成果部署为本地 Streamlit 应用。主 Agent 负责规划、检查和验收；所有程序实现与修复由 GPT-6.2-Sol 子 Agent 完成。只做本地 Git 分阶段提交，不推送远程。不修改原始 Word 报告，交付带截图位置的纯文本报告。

## 范围

- 上传 JPG/PNG/WEBP 或选择本地示例，预览输入并运行整页检测。
- 固定 Y2-geometry-2 检测器，OCR 可选择 O3 FP32 或仅权重 INT8，并支持二者对比。
- 检测框、裁图、文字、检测及 OCR 置信度、正确/错误/待确认状态。
- 安全复用原项目的受限算术解析器，不使用 eval；漏检不能计作正确；置信度不能写成准确率。
- 展示模型大小、实际 CPU 提供程序与阶段耗时；对比模式只做一次检测，两模型处理同一组裁图。模型初始化与预热单列或排除并明确说明；单次耗时仅供参考。
- 结果下载（JSON、CSV、标注图片或 ZIP），保存用户反馈和人工修正文案。
- 初期仅本机服务，不训练、不部署公网、不要求云端账号。

## 资源与复用

源工程只读：
- `E:/impfile/imp/DeepLearning/exp3/ModelAdjust/models/yolo/best.pt`
- `E:/impfile/imp/DeepLearning/exp3/ModelAdjust/predict.py`：检测裁图流程。
- `E:/impfile/imp/DeepLearning/exp3/ModelAdjust/arithmetic.py`：安全算式判题。
- `E:/impfile/imp/DeepLearning/ModelCompression/experiments/baseline/baseline-fp32/model.onnx`
- `E:/impfile/imp/DeepLearning/ModelCompression/experiments/quantization/int8-weights/model.onnx`
- `E:/impfile/imp/DeepLearning/ModelCompression/data/inference.yml`
- `E:/impfile/imp/DeepLearning/ModelCompression/src/evaluation.py`：BGR 图像、48 高度预处理、CTC 字典及解码。
- 两项目模型 manifest 提供来源与 SHA-256。

在本工程复制必要模型到被 Git 忽略的 assets/models，通过准备脚本完成并验证来源哈希；保存轻量 manifest 和复用来源说明。不得将模型二进制、训练集、虚拟环境或用户上传内容提交到普通 Git。应用运行时不得依赖源项目 Python import 路径。沿用实验 4 ONNX 推理，避免引入 Paddle 运行时。依赖在本项目独立环境或本项目依赖目录安装，不改原训练环境。

## 项目组织

`app.py` 仅入口；`src/formula_deployment/` 为业务包，按配置、输入、检测、OCR、判题、流水线、导出反馈、界面职责拆分。模块/函数 snake_case，类 PascalCase，常量 UPPER_SNAKE_CASE，公共边界有类型提示与 docstring。`scripts/` 放准备、启动与真实推理检查入口；`tests/` 放行为测试；`docs/` 放方案和验收；`reports/` 放报告文本及截图；`outputs/` 放被忽略的运行结果。优先简单清晰，避免无需求的插件框架。

## 页面

中文界面，主标题“算式识别与模型部署实验”。侧栏模型、检测阈值、示例与资源状态；主区域输入预览及运行按钮；结果页或标签页组织标注图、逐题明细、模型对比、反馈与下载。反馈操作不应触发重新推理。切换输入后不得将旧结果误认为新输入结果。未就绪或失败时给出可执行的中文提示。

## 验收

1. 程序可启动，示例和实际上传可运行两个真实 OCR 模型。
2. 对比结果使用相同检测框与顺序，显示真实模型名、设备及明确的耗时口径。
3. 单元/集成测试覆盖解码、判题、输入错误、对比共享裁图、反馈持久化、导出；有真实模型检查证据。
4. 页面浏览器截图和关键代码位置可用于报告；若截图受限则如实提供占位符，不伪造截图。
5. 原 Word 文件保持原样；报告仅根据本次实测填写，不将历史验证准确率冒充本次网页性能。
6. Git 历史反映阶段进度，无权重和运行数据进入普通提交。
