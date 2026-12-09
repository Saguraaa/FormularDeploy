import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SOURCE_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_assets.py"
MODEL = "assets/models/yolo.pt"
DEPLOYMENT_PATHS = (
    MODEL,
    "assets/models/ocr_fp32.onnx",
    "assets/models/ocr_int8.onnx",
    "assets/models/inference.yml",
    "assets/examples/10.jpg",
    "assets/examples/103.jpg",
)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    root = tmp_path / "checkout"
    script = root / "scripts" / SOURCE_SCRIPT.name
    script.parent.mkdir(parents=True)
    shutil.copyfile(SOURCE_SCRIPT, script)
    entries = []
    for path in DEPLOYMENT_PATHS:
        data = f"fixture bytes for {path}\n".encode()
        resource = root / path
        resource.parent.mkdir(parents=True, exist_ok=True)
        resource.write_bytes(data)
        entries.append(
            {"path": path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        )
    (root / "assets" / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "assets": entries}), encoding="utf-8"
    )
    return root


def _verify(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-X", "utf8", str(root / "scripts" / SOURCE_SCRIPT.name)],
        cwd=root.parent,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )


def test_verifies_all_six_assets_from_another_working_directory(checkout: Path) -> None:
    result = _verify(checkout)
    assert result.returncode == 0, result.stderr
    assert "6 个文件" in result.stdout


def test_lfs_pointer_is_reported_before_size_mismatch(checkout: Path) -> None:
    (checkout / MODEL).write_bytes(
        b"version https://git-lfs.github.com/spec/v1\n"
        b"oid sha256:" + b"1" * 64 + b"\nsize 123456\n"
    )
    result = _verify(checkout)
    assert result.returncode == 1
    assert "Git LFS 指针" in result.stderr
    assert "git lfs pull" in result.stderr


def test_missing_asset_suggests_git_lfs_pull(checkout: Path) -> None:
    (checkout / MODEL).unlink()
    result = _verify(checkout)
    assert result.returncode == 1
    assert MODEL in result.stderr
    assert "git lfs pull" in result.stderr


def test_same_size_modified_asset_fails_sha256(checkout: Path) -> None:
    model = checkout / MODEL
    original = model.read_bytes()
    model.write_bytes(b"!" + original[1:])
    result = _verify(checkout)
    assert result.returncode == 1
    assert MODEL in result.stderr
    assert "SHA-256 不符" in result.stderr


def test_modified_asset_size_is_reported(checkout: Path) -> None:
    (checkout / MODEL).write_bytes(b"wrong size")
    result = _verify(checkout)
    assert result.returncode == 1
    assert MODEL in result.stderr
    assert "资源大小不符" in result.stderr


def test_manifest_cannot_reference_files_outside_checkout(checkout: Path) -> None:
    path = checkout / "assets" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["assets"][0]["path"] = "../outside.pt"
    (checkout.parent / "outside.pt").write_bytes((checkout / MODEL).read_bytes())
    path.write_text(json.dumps(manifest), encoding="utf-8")
    result = _verify(checkout)
    assert result.returncode == 1
    assert "不允许的路径" in result.stderr


def test_tracked_path_cannot_symlink_to_an_external_file(checkout: Path) -> None:
    model = checkout / MODEL
    external = checkout.parent / "external.pt"
    model.replace(external)
    try:
        model.symlink_to(external)
    except OSError:
        pytest.skip("The test environment does not permit creating symlinks.")
    result = _verify(checkout)
    assert result.returncode == 1
    assert "路径超出仓库" in result.stderr
