"""Coordinate cached detection, OCR, grading, and per-job timing."""

import math
import threading
from collections.abc import Mapping, Sequence
from time import perf_counter
from typing import Any, Protocol
from uuid import uuid4

import numpy as np

from .arithmetic import judge_formula
from .config import (
    DEFAULT_CONF,
    DEFAULT_DEVICE,
    DEFAULT_IMGSZ,
    OCR_FP32_MODEL_PATH,
    OCR_INT8_MODEL_PATH,
    YOLO_MODEL_PATH,
)
from .detector import Detection, YoloDetector
from .images import BgrImage, validate_bgr
from .ocr import OnnxOcr, Recognition

MODEL_IDS = ("fp32", "int8")
MODEL_LABELS = {"fp32": "FP32", "int8": "INT8"}
_MODEL_PATHS = {"fp32": OCR_FP32_MODEL_PATH, "int8": OCR_INT8_MODEL_PATH}


class DetectorBackend(Protocol):
    def detect(self, image: BgrImage, conf: float) -> list[Detection]: ...


class OcrBackend(Protocol):
    model_bytes: int
    provider: str

    def recognize(self, images: Sequence[BgrImage]) -> list[Recognition]: ...


def _elapsed_ms(start: float) -> float:
    return (perf_counter() - start) * 1000.0


class FormulaPipeline:
    """Share model instances, and serialize their inference across callers."""

    def __init__(
        self,
        *,
        detector: DetectorBackend | None = None,
        ocr_models: Mapping[str, OcrBackend] | None = None,
    ) -> None:
        self._detector = detector
        self._ocr_models = dict(ocr_models) if ocr_models is not None else {}
        if self._ocr_models.keys() - _MODEL_PATHS.keys():
            raise ValueError("包含未知的 OCR 模型。")
        self._lock = threading.Lock()
        self._ready = False

    def _prepare_locked(self) -> dict[str, float]:
        if self._ready:
            return {"load_ms": 0.0, "warmup_ms": 0.0}

        started = perf_counter()
        if self._detector is None:
            self._detector = YoloDetector()
        for model_id, path in _MODEL_PATHS.items():
            if model_id not in self._ocr_models:
                self._ocr_models[model_id] = OnnxOcr(path)
        load_ms = _elapsed_ms(started)

        started = perf_counter()
        self._detector.detect(np.zeros((DEFAULT_IMGSZ, DEFAULT_IMGSZ, 3), dtype=np.uint8), DEFAULT_CONF)
        sample_crop = np.zeros((48, 320, 3), dtype=np.uint8)
        for model_id in MODEL_IDS:
            self._ocr_models[model_id].recognize([sample_crop])
        warmup_ms = _elapsed_ms(started)
        self._ready = True
        return {"load_ms": load_ms, "warmup_ms": warmup_ms}

    def prepare(self) -> dict[str, float]:
        """Initialize and run a real warmup inference once per pipeline."""
        with self._lock:
            return self._prepare_locked()

    def predict(
        self,
        image: BgrImage,
        model_ids: Sequence[str] = MODEL_IDS,
        conf: float = DEFAULT_CONF,
    ) -> dict[str, Any]:
        """Detect once and return JSON-ready results for the selected OCR models."""
        validate_bgr(image)
        if not math.isfinite(conf) or not 0.0 <= conf <= 1.0:
            raise ValueError("检测置信度必须在 0 到 1 之间。")
        selected = tuple(dict.fromkeys(model_ids))
        if not selected or any(model_id not in MODEL_IDS for model_id in selected):
            raise ValueError("请至少选择一个有效的 OCR 模型：fp32、int8。")

        height, width = image.shape[:2]
        with self._lock:
            setup = self._prepare_locked()
            detector = self._detector
            assert detector is not None
            processing_started = perf_counter()
            started = perf_counter()
            detections = detector.detect(image, conf)
            detection_ms = _elapsed_ms(started)
            crops = [image[top:bottom, left:right] for left, top, right, bottom in (
                detection.bbox for detection in detections
            )]

            models: list[dict[str, Any]] = []
            ocr_ms: dict[str, float] = {}
            for model_id in selected:
                ocr = self._ocr_models[model_id]
                if crops:
                    started = perf_counter()
                    recognized = ocr.recognize(crops)
                    ocr_ms[model_id] = _elapsed_ms(started)
                else:
                    recognized = []
                    ocr_ms[model_id] = 0.0
                if len(recognized) != len(detections):
                    raise ValueError("OCR 结果数与检测框数不一致。")
                formulas = [
                    {
                        "id": detection.id,
                        "bbox": list(detection.bbox),
                        "detection_confidence": detection.confidence,
                        "ocr_confidence": recognition.confidence,
                        **judge_formula(recognition.text),
                    }
                    for detection, recognition in zip(detections, recognized, strict=True)
                ]
                models.append(
                    {
                        "id": model_id,
                        "label": MODEL_LABELS[model_id],
                        "model_bytes": ocr.model_bytes,
                        "provider": ocr.provider,
                        "formulas": formulas,
                    }
                )
            processing_ms = _elapsed_ms(processing_started)

        return {
            "job_id": str(uuid4()),
            "image": {"width": width, "height": height},
            "detector": {
                "model": "Y2-geometry-2",
                "filename": YOLO_MODEL_PATH.name,
                "device": DEFAULT_DEVICE,
                "conf": float(conf),
                "imgsz": DEFAULT_IMGSZ,
                "count": len(detections),
            },
            "models": models,
            "timings": {
                **setup,
                "detection_ms": detection_ms,
                "ocr_ms": ocr_ms,
                "processing_ms": processing_ms,
                "description": (
                    "耗时单位为毫秒。加载和预热仅记录本次调用发生的操作；"
                    "检测和 OCR 各自计时，OCR 包含预处理、推理与解码。"
                    "处理总耗时包含检测、裁切、OCR 和判题，不包含加载、预热或等待推理锁。"
                ),
            },
        }
