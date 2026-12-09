import json
from pathlib import Path
from uuid import uuid4

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from formula_deployment import ui

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class FakePipeline:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], float]] = []
        self.error: RuntimeError | None = None

    def predict(self, image, model_ids, conf):
        self.calls.append((model_ids, conf))
        if self.error is not None:
            raise self.error
        height, width = image.shape[:2]
        formula = {
            "id": 1,
            "bbox": [1, 1, width - 1, height - 1],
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
            "image": {"width": width, "height": height},
            "detector": {"model": "Y2-geometry-2", "count": 1},
            "models": [
                {
                    "id": model_id,
                    "label": model_id.upper(),
                    "model_bytes": 10_000,
                    "provider": "CPUExecutionProvider",
                    "formulas": [dict(formula)],
                }
                for model_id in model_ids
            ],
            "timings": {
                "load_ms": 1.0,
                "warmup_ms": 1.0,
                "processing_ms": 5.0,
                "detection_ms": 1.0,
                "ocr_ms": {model_id: 2.0 for model_id in model_ids},
                "description": "测试耗时。",
            },
        }


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    examples = tmp_path / "examples"
    outputs = tmp_path / "outputs"
    examples.mkdir()
    Image.new("RGB", (32, 16), "white").save(examples / "10.jpg")
    Image.new("RGB", (48, 24), "gray").save(examples / "103.jpg")
    pipeline = FakePipeline()
    monkeypatch.setattr(ui, "EXAMPLES_DIR", examples)
    monkeypatch.setattr(ui, "OUTPUTS_DIR", outputs)
    monkeypatch.setattr(ui, "missing_model_files", lambda: [])
    monkeypatch.setattr(ui, "get_pipeline", lambda: pipeline)
    return AppTest.from_file(str(APP_PATH)), pipeline, outputs


def _click(at: AppTest, label: str) -> AppTest:
    return next(button for button in at.button if button.label == label).click().run()


def test_example_inference_feedback_and_config_changes(app) -> None:
    at, pipeline, outputs = app
    at.run()
    assert not at.exception
    assert at.title[0].value == "算式识别与模型部署实验"
    assert pipeline.calls == []

    at.radio(key="formula_mode").set_value("对比").run()
    _click(at, "开始识别")
    assert not at.exception
    assert [tab.label for tab in at.tabs] == ["识别结果", "模型对比", "反馈与下载"]
    assert pipeline.calls == [(("fp32", "int8"), 0.5)]
    (job_file,) = (outputs / "jobs").glob("*/result.json")
    original = job_file.read_bytes()

    next(field for field in at.text_input if field.label == "修正后的算式（选填）").set_value("1+1=2")
    _click(at, "保存反馈")
    assert not at.exception
    assert any("已保存 FP32 第 1 题" in item.value for item in at.success)
    (feedback,) = (outputs / "feedback").glob("*.json")
    assert json.loads(feedback.read_text(encoding="utf-8"))["corrected_text"] == "1+1=2"
    assert job_file.read_bytes() == original
    _click(at, "生成 ZIP")
    assert not at.exception
    assert pipeline.calls == [(("fp32", "int8"), 0.5)]

    at.radio(key="formula_mode").set_value("INT8").run()
    assert not at.tabs
    assert len(pipeline.calls) == 1
    _click(at, "开始识别")
    assert pipeline.calls[-1] == (("int8",), 0.5)
    assert at.tabs

    at.selectbox(key="formula_example").set_value("103.jpg").run()
    assert not at.exception
    assert not at.tabs
    assert len(pipeline.calls) == 2


def test_missing_example_disables_inference_when_models_are_present(
    app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    at, pipeline, outputs = app
    monkeypatch.setattr(ui, "EXAMPLES_DIR", tmp_path / "missing_examples")

    at.run()

    assert not at.exception
    assert any("无法读取示例 10.jpg" in item.value for item in at.error)
    assert next(button for button in at.button if button.label == "开始识别").disabled
    assert not pipeline.calls
    assert not outputs.exists()


def test_reports_model_absence_and_inference_errors(app, monkeypatch: pytest.MonkeyPatch) -> None:
    at, pipeline, outputs = app
    monkeypatch.setattr(ui, "missing_model_files", lambda: ["yolo.pt"])
    at.run()
    assert not at.exception
    assert any("缺少本地资源" in item.value for item in at.error)
    assert next(button for button in at.button if button.label == "开始识别").disabled
    assert not pipeline.calls

    monkeypatch.setattr(ui, "missing_model_files", lambda: [])
    pipeline.error = RuntimeError("mock inference error")
    at.run()
    _click(at, "开始识别")
    assert not at.exception
    assert not at.tabs
    assert any("识别失败" in item.value for item in at.error)
    assert "mock inference error" in (outputs / "logs" / "app.log").read_text(encoding="utf-8")
    assert not (outputs / "jobs").exists()
