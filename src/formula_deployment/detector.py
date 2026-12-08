"""Detect and order arithmetic regions using the local YOLO model."""

import math
import os
from dataclasses import dataclass
from pathlib import Path

from .config import DEFAULT_CONF, DEFAULT_DEVICE, DEFAULT_IMGSZ, YOLO_MODEL_PATH
from .images import BgrImage, validate_bgr


@dataclass(frozen=True)
class Detection:
    """One detection with a one-based ID and a half-open pixel box."""

    id: int
    bbox: tuple[int, int, int, int]
    confidence: float


class YoloDetector:
    def __init__(self, model_path: Path = YOLO_MODEL_PATH) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"缺少 YOLO 模型：{model_path}。请先运行资源准备脚本。")

        # Ultralytics reads this during import; dependencies are managed locally.
        os.environ["YOLO_AUTOINSTALL"] = "false"
        from ultralytics import YOLO

        self._model = YOLO(str(model_path))

    def detect(self, image: BgrImage, conf: float = DEFAULT_CONF) -> list[Detection]:
        """Return valid clipped boxes in top-to-bottom, left-to-right order."""
        validate_bgr(image)
        height, width = image.shape[:2]
        prediction = self._model.predict(
            source=image,
            conf=conf,
            imgsz=DEFAULT_IMGSZ,
            device=DEFAULT_DEVICE,
            verbose=False,
        )[0]
        boxes = prediction.boxes
        if boxes is None or len(boxes) == 0:
            return []

        coordinates = boxes.xyxy.detach().cpu().numpy()
        scores = boxes.conf.detach().cpu().numpy()
        candidates: list[tuple[tuple[int, int, int, int], float]] = []
        for coordinates_row, score in zip(coordinates, scores, strict=True):
            x0, y0, x1, y1 = (float(value) for value in coordinates_row)
            confidence = float(score)
            if not all(math.isfinite(value) for value in (x0, y0, x1, y1, confidence)):
                continue
            left = max(0, min(width, math.floor(x0)))
            top = max(0, min(height, math.floor(y0)))
            right = max(0, min(width, math.ceil(x1)))
            bottom = max(0, min(height, math.ceil(y1)))
            if right > left and bottom > top:
                candidates.append(((left, top, right, bottom), confidence))

        candidates.sort(key=lambda candidate: -candidate[1])
        candidates.sort(key=lambda candidate: (candidate[0][1], candidate[0][0]))
        return [
            Detection(index, bbox, confidence)
            for index, (bbox, confidence) in enumerate(candidates, start=1)
        ]
