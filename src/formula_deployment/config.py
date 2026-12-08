"""Default asset paths, inference settings, and image limits."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = PROJECT_ROOT / "assets"
MODELS_DIR = ASSETS_DIR / "models"
EXAMPLES_DIR = ASSETS_DIR / "examples"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

MANIFEST_PATH = ASSETS_DIR / "manifest.json"
YOLO_MODEL_PATH = MODELS_DIR / "yolo.pt"
OCR_FP32_MODEL_PATH = MODELS_DIR / "ocr_fp32.onnx"
OCR_INT8_MODEL_PATH = MODELS_DIR / "ocr_int8.onnx"
OCR_INFERENCE_YAML_PATH = MODELS_DIR / "inference.yml"

DEFAULT_DEVICE = "cpu"
DEFAULT_CONF = 0.5
DEFAULT_IMGSZ = 640
MAX_UPLOAD_MB = 20
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
