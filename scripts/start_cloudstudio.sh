#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$project_root"

venv_python="$project_root/.venv/bin/python"
if [[ ! -x "$venv_python" ]] || ! "$venv_python" -c 'import streamlit' >/dev/null 2>&1; then
    printf '%s\n' '缺少已准备的 Linux 运行环境。请先运行 bash scripts/setup_cloudstudio.sh。' >&2
    exit 1
fi
"$venv_python" scripts/verify_assets.py
exec "$venv_python" -m streamlit run app.py \
    --server.address 0.0.0.0 --server.port 8501 --server.headless true
