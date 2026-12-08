"""Preprocess text crops, run CPU ONNX inference, and decode CTC output."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray

from .config import OCR_INFERENCE_YAML_PATH
from .images import BgrImage, validate_bgr

IMAGE_HEIGHT = 48
MIN_IMAGE_WIDTH = 320
MAX_IMAGE_WIDTH = 3200
MAX_BATCH_SIZE = 16
FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class Recognition:
    text: str
    confidence: float


def load_characters(path: Path) -> tuple[str, ...]:
    """Load the exported character dictionary with CTC blank and trailing space."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        dictionary = data["PostProcess"]["character_dict"]
    except (KeyError, TypeError, yaml.YAMLError) as error:
        raise ValueError(f"OCR 字典格式无效：{path}") from error
    if not isinstance(dictionary, list) or not dictionary or not all(
        isinstance(character, str) and character for character in dictionary
    ):
        raise ValueError(f"OCR 字典必须包含非空字符列表：{path}")
    return ("blank", *dictionary, " ")


def preprocess_crop(image: BgrImage) -> FloatArray:
    """Resize a crop and match the original Paddle OCR normalization."""
    validate_bgr(image)
    height, width = image.shape[:2]
    ratio = width / height
    padded_width = min(MAX_IMAGE_WIDTH, int(IMAGE_HEIGHT * max(MIN_IMAGE_WIDTH / IMAGE_HEIGHT, ratio)))
    active_width = min(padded_width, math.ceil(IMAGE_HEIGHT * ratio))
    output = np.zeros((3, IMAGE_HEIGHT, padded_width), dtype=np.float32)
    pixels = cv2.resize(image, (active_width, IMAGE_HEIGHT)).astype(np.float32)
    pixels = pixels.transpose(2, 0, 1) / 255.0
    output[:, :, :active_width] = (pixels - 0.5) / 0.5
    return output


def make_batch(images: Sequence[BgrImage]) -> FloatArray:
    """Assemble a contiguous NCHW batch with zero padding on the right."""
    if not images:
        raise ValueError("OCR 批次不能为空。")
    crops = [preprocess_crop(image) for image in images]
    width = max(crop.shape[2] for crop in crops)
    batch = np.zeros((len(crops), 3, IMAGE_HEIGHT, width), dtype=np.float32)
    for index, crop in enumerate(crops):
        batch[index, :, :, : crop.shape[2]] = crop
    return batch


def decode_ctc(output: NDArray[np.floating], characters: Sequence[str]) -> list[Recognition]:
    """Collapse consecutive IDs, remove blanks, and average retained scores."""
    if (
        not isinstance(output, np.ndarray)
        or output.ndim != 3
        or min(output.shape) == 0
        or not np.issubdtype(output.dtype, np.floating)
    ):
        raise ValueError("OCR 输出必须是非空的浮点 B×T×C 张量。")
    if not characters or characters[0] != "blank" or output.shape[-1] != len(characters):
        raise ValueError("OCR 输出类别数与字符字典不一致。")
    if not np.isfinite(output).all():
        raise ValueError("OCR 输出包含非有限数值。")

    ids = output.argmax(axis=-1)
    scores = output.max(axis=-1)
    repeated = np.zeros_like(ids, dtype=bool)
    repeated[:, 1:] = ids[:, 1:] == ids[:, :-1]
    keep = (ids != 0) & ~repeated
    return [
        Recognition(
            "".join(characters[int(index)] for index in row_ids[mask]),
            float(row_scores[mask].mean(dtype=np.float64)) if mask.any() else 0.0,
        )
        for row_ids, row_scores, mask in zip(ids, scores, keep, strict=True)
    ]


class OnnxOcr:
    def __init__(self, model_path: Path, dictionary_path: Path = OCR_INFERENCE_YAML_PATH) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"缺少 OCR 模型：{model_path}。请先运行资源准备脚本。")

        import onnxruntime as ort

        self._characters = load_characters(dictionary_path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("OCR 模型应有一个输入和一个 CTC 输出。")
        self._input_name = inputs[0].name
        self._output_name = outputs[0].name
        self.model_bytes = model_path.stat().st_size
        self.provider = self._session.get_providers()[0]

    def recognize(self, images: Sequence[BgrImage]) -> list[Recognition]:
        """Recognize crops in their original order."""
        recognized: list[Recognition] = []
        for start in range(0, len(images), MAX_BATCH_SIZE):
            crops = images[start : start + MAX_BATCH_SIZE]
            batch = make_batch(crops)
            (output,) = self._session.run([self._output_name], {self._input_name: batch})
            decoded = decode_ctc(output, self._characters)
            if len(decoded) != len(crops):
                raise ValueError("OCR 输出批次大小与输入图片数不一致。")
            recognized.extend(decoded)
        return recognized
