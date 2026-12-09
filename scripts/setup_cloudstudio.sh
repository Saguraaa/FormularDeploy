#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$project_root"

if ! command -v python3 >/dev/null 2>&1; then
    printf '%s\n' '找不到 python3；请按 docs/cloudstudio.md 准备 Python 3.10–3.12（推荐 3.12）。' >&2
    exit 1
fi

check_python_version() {
    "$1" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else "CloudStudio 脚本需要 Python 3.10–3.12，推荐 3.12。")'
}

check_python_version python3
if ! command -v git >/dev/null 2>&1 || ! git lfs version >/dev/null 2>&1; then
    printf '%s\n' '找不到 Git 或 Git LFS；请按 docs/cloudstudio.md 安装前置工具。' >&2
    exit 1
fi

venv_python="$project_root/.venv/bin/python"
if [[ -e .venv || -L .venv ]]; then
    if [[ ! -x "$venv_python" ]]; then
        printf '%s\n' '现有 .venv 不是可用的 Linux 虚拟环境。请使用一个全新的 Linux 检出，或先移走现有 .venv。' >&2
        exit 1
    fi
    check_python_version "$venv_python"
fi

check_isolation() {
    "$venv_python" - <<'PY'
import sys
from pathlib import Path

expected = Path.cwd() / ".venv"
prefix = Path(sys.prefix)
if sys.prefix == sys.base_prefix or expected.is_symlink() or prefix.resolve() != expected.resolve():
    sys.exit("需要当前仓库自己的 .venv；不能使用系统或其他工程的 Python 环境。")
config = dict(
    (key.strip().lower(), value.strip().lower())
    for line in (prefix / "pyvenv.cfg").read_text(encoding="utf-8").splitlines()
    for key, sep, value in [line.partition("=")]
    if sep
)
if config.get("include-system-site-packages") != "false":
    sys.exit("现有 .venv 共享系统库。请使用一个全新的 Linux 检出，或先移走现有 .venv。")
PY
}

if [[ -x "$venv_python" ]]; then
    check_isolation
fi

git lfs install --local
git lfs pull
python3 scripts/verify_assets.py

if [[ ! -x "$venv_python" ]]; then
    python3 -m venv .venv
    check_isolation
fi

"$venv_python" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.2' torchvision

# Keep the CPU wheels selected above when resolving the project's dependencies.
constraints_file="$(mktemp)"
trap 'rm -f -- "$constraints_file"' EXIT
"$venv_python" - <<'PY' > "$constraints_file"
from importlib.metadata import version

import torch

if torch.version.cuda is not None or torch.version.hip is not None:
    raise SystemExit("已有的 PyTorch 不是 CPU 构建。请先使用独立、空白的 Linux .venv。")
for package in ("torch", "torchvision"):
    print(f"{package}=={version(package)}")
PY

"$venv_python" -m pip install --constraint "$constraints_file" -e '.[test]'
"$venv_python" -m pip check
if ! "$venv_python" -c 'import cv2'; then
    printf '%s\n' 'OpenCV 无法加载。请检查 docs/cloudstudio.md 中的 libGL 和 GLib 系统库。' >&2
    exit 1
fi
"$venv_python" scripts/verify_assets.py
printf '%s\n' '准备完成。运行 bash scripts/start_cloudstudio.sh，或使用 CloudStudio 的 8501 端口预览。'
