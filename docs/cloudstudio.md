# 从 Git 导入 CloudStudio

在 CloudStudio 新建工作空间，选择从 Git 仓库导入，填写 `https://github.com/Saguraaa/FormularDeploy.git`。如果仓库要求登录，使用具有读取权限的 GitHub 账号。导入后，在仓库根目录打开终端。仓库通过 Git LFS 分发三个模型，字典和两张示例图随 Git 一起检出，无需访问原训练工程。

建议选择 x86-64 的 Ubuntu 24.04 和 Python 3.12。准备脚本接受 Python 3.10 至 3.12。可先按 2 核 CPU、8 GB 内存和足够安装 PyTorch CPU 依赖的磁盘空间选择规格，再按工作负载调整。上述规格是建议，尚未在 CloudStudio 实测，不能当作实测最低要求。

如果镜像缺少前置工具和库，可在 Ubuntu 24.04 上安装：

```bash
sudo apt-get update
sudo apt-get install -y git git-lfs python3 python3-venv libgl1 libglib2.0-0t64
```

Ubuntu 22.04 使用 `libglib2.0-0` 代替 `libglib2.0-0t64`。没有 `sudo` 权限时，选择已提供这些工具和库的镜像，或请工作空间管理员安装。项目脚本不会自动调用 `sudo`。本项目使用 `opencv-python`，不再额外安装 `opencv-python-headless`。

在仓库根目录运行：

```bash
bash scripts/setup_cloudstudio.sh
bash scripts/start_cloudstudio.sh
```

第一条命令为当前仓库配置 Git LFS、拉取并校验资源，在独立的 `.venv` 中安装 PyTorch CPU 版本和项目依赖，并检查已安装依赖。第二条命令只检查已准备的环境和资源，然后在 `0.0.0.0:8501` 启动 Streamlit。它不会安装依赖或拉取模型。如果校验显示模型仍是 LFS 指针，在根目录运行 `git lfs pull`，再运行 `python3 scripts/verify_assets.py`。

服务启动后，在 CloudStudio 中打开 **8501** 端口预览。仓库的 `.vscode/preview.yml` 指定了同一个端口；首次使用预览启动前需先完成准备。若预览已经启动该服务，无需再手动启动第二个进程。本地 Windows 启动仍默认绑定 `127.0.0.1`。CloudStudio 的启动命令没有关闭 Streamlit 的跨源请求和跨站请求伪造防护。

识别结果、反馈和日志保存在工作空间的 `outputs/`，不纳入 Git。是否能跨工作空间重建保留取决于所用存储；删除或重建前请下载需要保留的结果。应用没有自己的登录、账号隔离或面向公网的反馈管理。如果分享预览，能访问页面的人可以运行识别并写入同一工作空间的反馈目录；建议只在受控的课程演示或测试环境使用。

CloudStudio 的工作空间导入、依赖安装和端口预览尚未在实际工作空间验证。完成首次部署后，可先用 `10.jpg` 运行 FP32 与 INT8 对比，再检查下载和反馈。
