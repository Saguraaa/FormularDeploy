"""Copy and verify the local model and example files used for deployment."""

import argparse
import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ADJUST_ROOT = Path("E:/impfile/imp/DeepLearning/exp3/ModelAdjust")
DEFAULT_COMPRESSION_ROOT = Path("E:/impfile/imp/DeepLearning/ModelCompression")


@dataclass(frozen=True)
class Asset:
    root_name: str
    source: str
    target: str
    sha256: str | None = None


ASSETS = (
    Asset(
        "adjust",
        "models/yolo/best.pt",
        "assets/models/yolo.pt",
        "231f4cf814235b2fdaeefe393b755722b1482945c2ff151e57d05f849a7f933b",
    ),
    Asset(
        "compression",
        "experiments/baseline/baseline-fp32/model.onnx",
        "assets/models/ocr_fp32.onnx",
        "d683a7f29266c523073f249ba2ee1814cbeea2360dac37eb6ab4c8beaf7b8d4c",
    ),
    Asset(
        "compression",
        "experiments/quantization/int8-weights/model.onnx",
        "assets/models/ocr_int8.onnx",
        "8dc81875ad9f9d7e59ded77c638b92965f5bfb1736834dff66374a8691d417f1",
    ),
    Asset(
        "compression",
        "data/inference.yml",
        "assets/models/inference.yml",
        "9beddce74c8863aa08a341c9becf7f35d994df987a67601d8401309e5c9c313b",
    ),
    Asset(
        "adjust",
        "datasets_oriented/yolo/images/test/10.jpg",
        "assets/examples/10.jpg",
    ),
    Asset(
        "adjust",
        "datasets_oriented/yolo/images/test/103.jpg",
        "assets/examples/103.jpg",
    ),
)

PATH_KEYS = ("path", "file", "filename", "name", "relative_path", "model_path", "model")
DIGEST_KEYS = ("sha256", "hash", "checksum", "file_sha256", "model_sha256", "onnx_sha256")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_digest(value: object) -> str | None:
    if isinstance(value, str):
        digest = value.strip().lower().removeprefix("sha256:")
        if re.fullmatch(r"[0-9a-f]{64}", digest):
            return digest
    return None


def find_digests(
    data: object,
    paths: set[str],
    root_relative_path: str,
) -> set[str]:
    def matches(value: object) -> bool:
        if not isinstance(value, str):
            return False
        path = value.replace("\\", "/").removeprefix("./").casefold()
        return path in paths or path.endswith(f"/{root_relative_path}")

    result: set[str] = set()
    if isinstance(data, dict):
        if any(matches(data.get(key)) for key in PATH_KEYS):
            for key in DIGEST_KEYS:
                digest = normalized_digest(data.get(key))
                if digest is not None:
                    result.add(digest)
        for key, value in data.items():
            if matches(key):
                digest = normalized_digest(value)
                if digest is not None:
                    result.add(digest)
                if isinstance(value, dict):
                    for digest_key in DIGEST_KEYS:
                        digest = normalized_digest(value.get(digest_key))
                        if digest is not None:
                            result.add(digest)
            result.update(find_digests(value, paths, root_relative_path))
    elif isinstance(data, list):
        for item in data:
            result.update(find_digests(item, paths, root_relative_path))
    return result


def source_manifests(source: Path, root: Path):
    sidecars = (source.with_suffix(f"{source.suffix}.manifest.json"),
                source.with_suffix(".manifest.json"))
    seen = set(sidecars)
    yield from (path for path in sidecars if path.is_file())
    for directory in source.parents:
        for path in sorted(directory.glob("*manifest*.json")):
            if path not in seen and path.is_file():
                seen.add(path)
                yield path
        if directory == root:
            break


def check_source(
    asset: Asset,
    source: Path,
    root: Path,
    manifest_cache: dict[Path, object],
) -> tuple[str, list[str]]:
    if not source.is_file():
        raise FileNotFoundError(f"Missing source file: {source}")
    digest = sha256_file(source)
    if asset.sha256 is not None and digest != asset.sha256:
        raise ValueError(f"SHA-256 mismatch for {source}: expected {asset.sha256}, got {digest}")

    checked_manifests = []
    for manifest in source_manifests(source, root):
        if manifest not in manifest_cache:
            try:
                manifest_cache[manifest] = json.loads(manifest.read_text(encoding="utf-8-sig"))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid source manifest {manifest}: {error}") from error

        data = manifest_cache[manifest]
        relative_path = asset.source.casefold()
        paths = {relative_path, source.relative_to(manifest.parent).as_posix().casefold()}
        declared = find_digests(data, paths, relative_path)
        if isinstance(data, dict) and manifest in {
            source.with_suffix(f"{source.suffix}.manifest.json"),
            source.with_suffix(".manifest.json"),
        }:
            for key in DIGEST_KEYS:
                value = normalized_digest(data.get(key))
                if value is not None:
                    declared.add(value)
        if not declared:
            continue
        if declared != {digest}:
            expected = ", ".join(sorted(declared))
            raise ValueError(
                f"SHA-256 mismatch for {source} in {manifest}: expected {expected}, got {digest}"
            )
        checked_manifests.append(manifest.relative_to(root).as_posix())
    return digest, checked_manifests


def prepare_assets(project_root: Path, adjust_root: Path, compression_root: Path) -> Path:
    project_root = project_root.resolve()
    roots = {"adjust": adjust_root.resolve(), "compression": compression_root.resolve()}
    assets_dir = project_root / "assets"
    manifest_path = assets_dir / "manifest.json"
    if assets_dir.resolve() != assets_dir:
        raise ValueError(f"Asset directory must resolve inside the deployment checkout: {assets_dir}")

    manifest_cache: dict[Path, object] = {}
    checked = []
    for asset in ASSETS:
        source_root = roots[asset.root_name]
        source = source_root / asset.source
        target = project_root / asset.target
        if not target.parent.resolve().is_relative_to(assets_dir):
            raise ValueError(f"Asset destination is outside the deployment checkout: {target}")
        if target.resolve() == source.resolve():
            raise ValueError(f"Asset destination refers to its source file: {target}")
        digest, manifests = check_source(asset, source, source_root, manifest_cache)
        checked.append((asset, source, target, digest, manifests))

    assets_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=assets_dir) as temporary_dir:
        staging = Path(temporary_dir)
        entries = []
        copies = []
        for asset, source, target, digest, manifests in checked:
            staged = staging / target.name
            shutil.copyfile(source, staged)
            if sha256_file(staged) != digest:
                raise ValueError(f"SHA-256 changed while copying {source}")
            entries.append(
                {
                    "path": asset.target,
                    "source": {"root": asset.root_name, "path": asset.source},
                    "bytes": staged.stat().st_size,
                    "sha256": digest,
                    "source_manifests": manifests,
                }
            )
            copies.append((staged, target))

        staged_manifest = staging / manifest_path.name
        staged_manifest.write_text(
            json.dumps({"schema_version": 1, "assets": entries}, indent=2) + "\n",
            encoding="utf-8",
        )
        for staged, target in copies:
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.replace(target)
        staged_manifest.replace(manifest_path)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adjust-root", type=Path, default=DEFAULT_ADJUST_ROOT)
    parser.add_argument("--compression-root", type=Path, default=DEFAULT_COMPRESSION_ROOT)
    args = parser.parse_args()
    try:
        manifest = prepare_assets(PROJECT_ROOT, args.adjust_root, args.compression_root)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Asset preparation failed: {error}\n")
    print(f"Prepared {len(ASSETS)} assets. Manifest: {manifest}")


if __name__ == "__main__":
    main()
