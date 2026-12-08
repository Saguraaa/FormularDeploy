# 算式识别部署 Implementation Plan

> For agentic workers: 按本计划执行；用户指定 GPT-6.2-Sol 实现，主 Agent 检查与验收。子 Agent 不再分派子任务。

**Goal:** 完成可运行的 Streamlit 算式检测、OCR 对比、判题和反馈应用。

**Architecture:** 使用原 YOLO 权重定位，使用 FP32/INT8 ONNX OCR 识别相同裁图，复用受限判题，界面调用独立业务包。模型和示例通过本项目脚本准备，运行不依赖原工程代码。

**Tech Stack:** Python、Streamlit、Ultralytics/PyTorch、ONNX Runtime CPU、NumPy、OpenCV、Pillow、PyYAML。

**Spec:** `docs/design.md`

## Global Constraints

- 只写 ModelDeployment，不修改源项目或原 Word 报告。
- 所有实现和修复由 GPT-6.2-Sol 完成，主 Agent 只规划、审查、执行验证及编写验收/报告材料。
- 仅本地 Git 提交，禁止自动推送；提交前检查暂存文件，不提交权重、环境、上传和运行结果。
- 不重新训练；仅使用已验证来源的模型，记录哈希。
- 计时不能混入模型加载却标为纯推理；置信度不等于准确率；历史验证指标与本次结果必须分开。
- 默认 CPU，避免 CUDA 环境成为启动前置条件；如无 GPU 支持不展示假的 GPU 选项。
- 不使用 eval，不自动下载不同权重替代缺失模型。

## Task 1：实现并验证完整部署应用

本任务包含以下可单独提交的阶段。阶段间持续执行，主 Agent 可在提交后审查。

### A. 工程与资源准备

Files: `.gitignore`, `pyproject.toml`, `requirements.txt`, `README.md`, `scripts/prepare_assets.py`, `assets/manifest.json`, `src/formula_deployment/config.py`。

- [ ] 检查现有 Python 环境可用包；优先在工程内创建环境并复用已有运行库，新增依赖只安装到本项目环境，不重装原训练框架。
- [ ] Git 仓库由实现者初始化在 `feat/streamlit-deployment` 分支，先提交方案文档与工程结构，保留原 Word 不动。
- [ ] 准备脚本支持传入源目录，默认上述已发现目录；复制 YOLO、两份 ONNX、字典及少量示例，核验已知 SHA-256，记录文件来源。不存在或哈希不一致时报错，不下载替代品。
- [ ] 编写 README 环境和准备命令；运行前验证必要资源。

### B. 推理与数据流

Files: `src/formula_deployment/{images,detector,ocr,arithmetic,pipeline,results}.py`；`tests/` 中对应行为测试；`scripts/smoke_inference.py`。

- [ ] 先给核心行为写有意义的失败测试：错误图片被拒绝；CTC blank 与重复字符被正确折叠；如 `1+1=2`、`1+1=3`、空答案、除零、恶意表达式产生预期判题状态。
- [ ] 复用原 arithmetic 并记录来源；尽量原样保留已验证逻辑，可添加输入复杂度保护。
- [ ] 检测器创建后复用；裁图坐标限制在图像范围内；OCR 采用原工程 BGR/48 高度归一化与原字典顺序，绝不改成 RGB OCR 或自己猜字符集。
- [ ] 流水线接收已验证图像及参数，返回可序列化结果；对比模式只检测一次，两个 OCR 共用裁图和顺序。每个结果包含模型标识、框、OCR 文本、置信度和判题状态。
- [ ] 初始化、预热和测量口径明确；真实单图/整页计时与历史基准分开。CPU 两 OCR 串行运行以便对比。
- [ ] 空检测返回正常空结果；模型不存在、图像损坏、推理失败给出清晰错误。
- [ ] 单元测试通过后用真实模型和至少两张示例执行 smoke；记录设备、版本、识别数量、结果及计时到 outputs，轻量验收摘要放 docs。
- [ ] 提交阶段成果。

### C. Streamlit、反馈和下载

Files: `app.py`, `src/formula_deployment/ui.py`（过大则拆分）, `src/formula_deployment/storage.py`, `scripts/start_local.ps1`, `.streamlit/config.toml`；界面和存储行为测试。

- [ ] 实现中文页面，上传/示例、预览、阈值、OCR 模型选择、比较按钮。
- [ ] 缓存模型资源并保证共享推理对象的线程安全；推理结果存 session_state，不因填写反馈反复运行模型。
- [ ] 展示标注图、逐题结果、状态统计、模型体积和实际耗时口径；低置信度、识别错误、漏检等限制提示简短清楚。
- [ ] 结果导出 JSON/CSV/标注图 ZIP，列名和中文编码可读；CSV 文本需要防公式注入；不泄露无关本机路径。
- [ ] 反馈至少包含任务 ID、模型、题号、纠正文字、备注及时间；本地保存且提示成功，反馈不自动重新训练模型。跨会话不得串结果。
- [ ] 测试保存反馈、导出、空输入、坏输入、切换输入与模型后的结果状态；Streamlit AppTest 可用时用其验证页面。
- [ ] 启动本地服务器并保存日志位置；报告主 Agent 可访问地址和进程标识。
- [ ] 提交阶段成果。

### D. 交付与自查

Files: `README.md`, `docs/implementation-report.md`, `docs/reuse-provenance.md`, `reports/screenshots/`（可选真实截图）。

- [ ] README 包括首次安装、资源准备、启动、测试命令、目录说明、限制、历史成果来源和移机步骤。
- [ ] 记录真实测试命令、输出统计、CPU实测、已知限制及关键代码文件位置到 implementation-report。不要写最终实验报告，不修改 Word。
- [ ] 能截图时采集真实页面（首页、识别结果、模型对比、反馈成功）；不得生成假的界面截图。
- [ ] 审查 git diff/status、权重忽略规则和模型 manifest；提交代码、测试与文档，保持工作目录清楚。

## Controller acceptance

- 主 Agent 阅读完整变更并检查规范命名、模块边界、原流程兼容、计时口径和反馈隐私。
- 主 Agent 独立运行行为测试和真实模型检查，实际浏览页面及下载、反馈流程。
- 问题交回原实现子 Agent 修复，主 Agent 不代写代码。
- 验收后主 Agent 创建纯文本报告，插入截图占位符、真实截图路径和关键代码行位置，保留 Word 不变。
