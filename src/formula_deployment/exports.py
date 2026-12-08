"""Build JSON, spreadsheet-safe CSV, and annotated ZIP downloads in memory."""

import csv
import io
import json
import unicodedata
from collections.abc import Mapping
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import cv2

from .images import BgrImage
from .results import draw_annotations

_CSV_FIELDS = (
    "job_id",
    "model_id",
    "model_label",
    "formula_id",
    "left",
    "top",
    "right",
    "bottom",
    "detection_confidence",
    "ocr_confidence",
    "raw_text",
    "normalized_text",
    "status",
    "is_correct",
    "left_value",
    "right_value",
    "reason",
)
_IMAGE_NAMES = {"fp32": "annotated_fp32.png", "int8": "annotated_int8.png"}


def _spreadsheet_cell(value: Any) -> Any:
    if isinstance(value, str) and value:
        first = value[0]
        compatibility = unicodedata.normalize("NFKC", first)
        if (
            first.isspace()
            or unicodedata.category(first) in {"Cc", "Cf"}
            or compatibility.startswith(("=", "+", "-", "@"))
        ):
            return "'" + value
    return value


def export_json(result: Mapping[str, Any]) -> bytes:
    """Return the original recognition data as UTF-8 JSON."""
    return (json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def export_csv(result: Mapping[str, Any]) -> bytes:
    """Flatten formulas to a UTF-8 BOM CSV and protect spreadsheet cells."""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(_CSV_FIELDS)
    for model in result["models"]:
        for formula in model["formulas"]:
            left, top, right, bottom = formula["bbox"]
            row = (
                result["job_id"],
                model["id"],
                model["label"],
                formula["id"],
                left,
                top,
                right,
                bottom,
                formula["detection_confidence"],
                formula["ocr_confidence"],
                formula["raw_text"],
                formula["normalized_text"],
                formula["status"],
                formula["is_correct"],
                formula["left_value"],
                formula["right_value"],
                formula["reason"],
            )
            writer.writerow([_spreadsheet_cell(value) for value in row])
    return stream.getvalue().encode("utf-8-sig")


def export_zip(result: Mapping[str, Any], image: BgrImage) -> bytes:
    """Bundle data and an annotated PNG for each OCR model included in the job."""
    stream = io.BytesIO()
    with ZipFile(stream, mode="w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("result.json", export_json(result))
        archive.writestr("result.csv", export_csv(result))
        for model in result["models"]:
            filename = _IMAGE_NAMES.get(model["id"])
            if filename is None:
                raise ValueError("无法导出未知 OCR 模型的标注图。")
            annotated = draw_annotations(image, model["formulas"])
            encoded, pixels = cv2.imencode(".png", annotated)
            if not encoded:
                raise ValueError("无法编码标注图。")
            archive.writestr(filename, pixels.tobytes())
    return stream.getvalue()
