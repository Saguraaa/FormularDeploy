# CloudStudio 导入适配

日期：2026-12-09。

## 已确认范围

用户计划从 `https://github.com/Saguraaa/FormularDeploy.git` 导入创建工作空间，选择 Git LFS 管理模型，授权修改后推送。遇到新的问题立即停止并询问。工作空间尚未创建，本轮不能声称已在 CloudStudio 实测。

主 Agent 负责方案、检查、验收及 Git 同步，GPT-6.2-Sol 负责程序与脚本实现。原报告与 Word 不在本轮修改范围。保留用户本地 IDE 目录及 Word 临时文件，新增忽略规则。

## 实施范围

1. 三个模型采用精确路径的 Git LFS 规则；字典与两张示例正常提交。原模型历史未纳入 Git，不迁移或重写历史。
2. 校验脚本使用仓库内 manifest 检查六个资源，包括识别未拉取的 LFS 指针，云端不依赖 Windows 源工程目录。
3. Linux 安装脚本创建独立虚拟环境，安装 CPU PyTorch 及应用依赖。缺少系统依赖时提示明确的准备命令，不自动执行 sudo。
4. 云端启动脚本校验资源并监听 0.0.0.0:8501；本地启动保持127.0.0.1。保留 Streamlit 默认 CORS/XSRF 保护。
5. `.vscode/preview.yml` 定义预览命令和端口，文档说明从 Git 导入后的操作。

## 验收与同步

- 主 Agent 检查补丁，运行现有及新增行为测试、资源校验和 Bash 语法检查。
- 检查暂存区确实是 LFS 指针，模型哈希与原 manifest 一致，无 IDE/临时文件或凭据被提交。
- 新增提交后向空远程仓库创建 main，保留本地既有分支和历史，不强制推送。
- 推送后比较远程 main 与本地提交，并在独立目录验证 Git LFS 拉取的模型哈希。
- Linux 完整安装和 CloudStudio 代理预览需工作空间创建后验证；本轮本机检查不能替代云端实测。

## 依据

- CloudStudio preview.yml：https://cloud.tencent.com/document/product/1039/131807
- CloudStudio 监听与预览地址：https://cloud.tencent.com/document/product/1039/131818
- Git LFS：https://docs.github.com/en/repositories/working-with-files/managing-large-files/configuring-git-large-file-storage
- Streamlit 配置覆盖：https://docs.streamlit.io/develop/api-reference/configuration/config.toml

## 进度

- 检查：Git LFS 3.7.1可用，远程 ls-remote 返回0且无引用，当前仅.idea/及Word临时文件未跟踪。
- 实现：GPT-6.2-Sol 已提供补丁，主 Agent 应用并审查。用户分别批准修复缺失示例提示和字典换行保护。
- 验收：55项测试通过；六个资源大小和SHA-256通过；两条Bash脚本通过语法检查。
- Git：暂存的三个模型均为LFS指针，普通Git中的字典及示例字节与manifest一致；IDE目录与Word临时文件已忽略。
- 同步：部署提交 e497071 已推送到远程 main，远程提交与本地一致。首次推送遇到 GitHub 连接超时，用户批准重试后成功，未强制推送。
- 克隆验收：从远程独立克隆，随后通过 Git LFS 下载三个模型；六个资源的大小和 SHA-256 全部通过校验，克隆工作区无修改。
- 待验证：CloudStudio 工作空间尚未创建，Linux 依赖安装和云端预览未实测。
