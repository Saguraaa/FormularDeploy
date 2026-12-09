"""Verify the six deployment assets against the repository manifest."""

import hashlib
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = "assets/manifest.json"
REQUIRED_ASSETS = frozenset(
    {
        "assets/models/yolo.pt",
        "assets/models/ocr_fp32.onnx",
        "assets/models/ocr_int8.onnx",
        "assets/models/inference.yml",
        "assets/examples/10.jpg",
        "assets/examples/103.jpg",
    }
)
_LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"


def _inside_project(root: Path, relative_path: str) -> Path:
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"资源路径超出仓库：{relative_path}")
    return path


def _read_manifest(root: Path) -> dict[str, tuple[int, str]]:
    path = _inside_project(root, MANIFEST_PATH)
    if not path.is_file():
        raise ValueError(f"缺少资源清单：{MANIFEST_PATH}。请检查 Git 检出是否完整。")
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1
        or not isinstance(manifest.get("assets"), list)
    ):
        raise ValueError("资源清单格式无效，需要 schema_version 为 1 的 assets 列表。")

    entries: dict[str, tuple[int, str]] = {}
    for entry in manifest["assets"]:
        if not isinstance(entry, dict):
            raise ValueError("资源清单含无效条目。")
        relative_path = entry.get("path")
        if not isinstance(relative_path, str) or relative_path not in REQUIRED_ASSETS:
            raise ValueError("资源清单包含不允许的路径，只能引用仓库内的六个部署资源。")
        if relative_path in entries:
            raise ValueError(f"资源清单含重复路径：{relative_path}")
        size, digest = entry.get("bytes"), entry.get("sha256")
        if (
            type(size) is not int
            or size <= 0
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-fA-F]{64}", digest)
        ):
            raise ValueError(f"资源清单的文件大小或 SHA-256 无效：{relative_path}")
        entries[relative_path] = (size, digest.lower())
    if missing := REQUIRED_ASSETS - entries.keys():
        raise ValueError("资源清单缺少条目：" + "、".join(sorted(missing)))
    return entries


def _verify_file(path: Path, label: str, expected_size: int, expected_sha256: str) -> None:
    try:
        file = path.open("rb")
    except FileNotFoundError as error:
        raise ValueError(
            f"缺少资源：{label}。请在仓库根目录运行 git lfs pull，并确认 Git 检出完整。"
        ) from error
    with file:
        header = file.read(len(_LFS_POINTER_HEADER) + 2)
        if header.startswith((_LFS_POINTER_HEADER + b"\n", _LFS_POINTER_HEADER + b"\r\n")):
            raise ValueError(f"资源仍是 Git LFS 指针：{label}。请在仓库根目录运行 git lfs pull。")

        digest = hashlib.sha256(header)
        actual_size = len(header)
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            actual_size += len(chunk)
            digest.update(chunk)
    if actual_size != expected_size:
        raise ValueError(f"资源大小不符：{label}（期望 {expected_size} 字节，实际 {actual_size} 字节）。")
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f"资源 SHA-256 不符：{label}。请核对资源清单和 Git LFS 下载。")


def verify_assets(project_root: Path) -> int:
    """Return the number of checked files, or raise with the failing resource."""
    root = project_root.resolve()
    entries = _read_manifest(root)
    for relative_path, (expected_size, expected_sha256) in entries.items():
        path = _inside_project(root, relative_path)
        _verify_file(path, relative_path, expected_size, expected_sha256)
    return len(entries)


def main() -> int:
    try:
        count = verify_assets(PROJECT_ROOT)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"资源校验失败：{error}", file=sys.stderr)
        return 1
    print(f"资源校验通过：{count} 个文件。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
