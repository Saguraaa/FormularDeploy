import codecs
import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from formula_deployment.exports import export_csv, export_json, export_zip
from formula_deployment.storage import MAX_CORRECTED_TEXT, MAX_NOTES, save_feedback, save_job_result


@pytest.fixture
def result() -> dict:
    formula = {
        "id": 1,
        "bbox": [3, 4, 26, 27],
        "detection_confidence": 0.9,
        "ocr_confidence": 0.8,
        "raw_text": "1+1=2",
        "normalized_text": "1+1=2",
        "status": "correct",
        "is_correct": True,
        "left_value": "2",
        "right_value": "2",
        "reason": None,
    }
    return {
        "job_id": str(uuid4()),
        "models": [
            {"id": "fp32", "label": "FP32", "formulas": [dict(formula)]},
            {"id": "int8", "label": "INT8", "formulas": [dict(formula, id=2, status="uncertain")]},
        ],
    }


def _feedback_args(result: dict) -> dict:
    return {
        "job_id": result["job_id"],
        "model_id": "fp32",
        "formula_id": 1,
        "corrected_text": "1+1=2",
        "verdict": "correct",
        "notes": "人工核对",
    }


def test_concurrent_feedback_is_separate_from_the_original_job(tmp_path: Path, result: dict) -> None:
    job = save_job_result(result, outputs_dir=tmp_path)
    with ThreadPoolExecutor(max_workers=4) as executor:
        paths = list(
            executor.map(
                lambda index: save_feedback(
                    result,
                    outputs_dir=tmp_path,
                    **(_feedback_args(result) | {"notes": f"人工核对 {index}"}),
                ),
                range(8),
            )
        )
    assert len(set(paths)) == 8
    for index, path in enumerate(paths):
        assert path.parent == tmp_path / "feedback"
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record == (
            _feedback_args(result)
            | {
                "original_text": "1+1=2",
                "notes": f"人工核对 {index}",
                "timestamp": record["timestamp"],
            }
        )
        assert datetime.fromisoformat(record["timestamp"]).utcoffset() is not None
    assert job == tmp_path / "jobs" / result["job_id"] / "result.json"
    assert json.loads(job.read_text(encoding="utf-8")) == result


@pytest.mark.parametrize(
    "changes",
    [
        {"job_id": "../elsewhere"},
        {"job_id": str(uuid4())},
        {"model_id": "unknown"},
        {"model_id": "int8"},
        {"formula_id": True},
        {"formula_id": 99},
        {"corrected_text": "x" * (MAX_CORRECTED_TEXT + 1)},
        {"notes": "x" * (MAX_NOTES + 1)},
        {"verdict": "unknown"},
    ],
)
def test_feedback_rejects_invalid_data(tmp_path: Path, result: dict, changes: dict) -> None:
    with pytest.raises(ValueError):
        save_feedback(result, outputs_dir=tmp_path, **(_feedback_args(result) | changes))
    assert not list(tmp_path.iterdir())


def test_job_rejects_invalid_id_and_non_json_values(tmp_path: Path, result: dict) -> None:
    with pytest.raises(ValueError, match="任务编号"):
        save_job_result(result | {"job_id": "../../other"}, outputs_dir=tmp_path)
    with pytest.raises(ValueError):
        save_job_result(result | {"invalid": float("nan")}, outputs_dir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("value", ("=1+2", "+3", "-4", "@abc", " =1+2", "\ttext", "\x01text", "＝1"))
def test_csv_protects_formula_and_control_prefixes(result: dict, value: str) -> None:
    result["models"][0]["formulas"][0]["raw_text"] = value
    encoded = export_csv(result)
    rows = list(csv.DictReader(io.StringIO(encoded.decode("utf-8-sig"), newline="")))
    assert encoded.startswith(codecs.BOM_UTF8)
    assert rows[0]["raw_text"] == "'" + value
    assert rows[1]["raw_text"] == "1+1=2"
    assert json.loads(export_json(result))["models"][0]["formulas"][0]["raw_text"] == value


def test_zip_contains_model_annotations_without_modifying_the_image(result: dict) -> None:
    image = np.zeros((48, 48, 3), dtype=np.uint8)
    with ZipFile(io.BytesIO(export_zip(result, image))) as archive:
        assert set(archive.namelist()) == {
            "result.json",
            "result.csv",
            "annotated_fp32.png",
            "annotated_int8.png",
        }
        assert json.loads(archive.read("result.json")) == result
        assert archive.read("result.csv") == export_csv(result)
        for name in ("annotated_fp32.png", "annotated_int8.png"):
            annotated = cv2.imdecode(np.frombuffer(archive.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)
            assert annotated.shape == image.shape
            assert annotated.any()
    assert not image.any()
