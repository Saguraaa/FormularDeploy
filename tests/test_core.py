import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from formula_deployment.arithmetic import judge_formula, normalize_formula
from formula_deployment.detector import Detection
from formula_deployment.images import BgrImage, load_image
from formula_deployment.ocr import OnnxOcr, Recognition, decode_ctc, make_batch, preprocess_crop
from formula_deployment.pipeline import FormulaPipeline
from formula_deployment.results import draw_annotations


def test_ctc_removes_blank_and_repeats_but_keeps_repeat_after_blank() -> None:
    ids = [0, 1, 1, 0, 1, 2, 2, 0]
    maxima = [0.9, 0.8, 0.99, 0.97, 0.7, 0.6, 0.98, 0.92]
    output = np.zeros((2, len(ids), 4), dtype=np.float32)
    output[0, np.arange(len(ids)), ids] = maxima
    output[1, :, 0] = 1.0

    decoded = decode_ctc(output, ("blank", "1", "+", " "))

    assert decoded[0].text == "11+"
    assert decoded[0].confidence == pytest.approx(0.7)
    assert decoded[1] == Recognition("", 0.0)


def test_ctc_rejects_invalid_output() -> None:
    characters = ("blank", "1", " ")
    with pytest.raises(ValueError, match="张量"):
        decode_ctc(np.zeros((2, 3), dtype=np.float32), characters)
    with pytest.raises(ValueError, match="字典"):
        decode_ctc(np.zeros((2, 2, 2), dtype=np.float32), characters)
    with pytest.raises(ValueError, match="非有限"):
        decode_ctc(np.full((1, 2, 3), np.nan, dtype=np.float32), characters)


def test_ocr_normalizes_bgr_and_right_pads_to_batch_width() -> None:
    small = np.full((48, 2, 3), [0, 127, 255], dtype=np.uint8)
    wide = np.full((48, 380, 3), 255, dtype=np.uint8)
    crop = preprocess_crop(small)
    assert crop.shape == (3, 48, 320)
    assert crop.dtype == np.float32
    assert crop[:, 0, 1] == pytest.approx([-1.0, (127 / 255 - 0.5) / 0.5, 1.0])
    assert not crop[:, :, 2:].any()

    batch = make_batch([small, wide])
    assert batch.shape == (2, 3, 48, 380)
    np.testing.assert_array_equal(batch[0, :, :, :320], crop)
    assert not batch[0, :, :, 320:].any()
    assert (batch[1] == 1.0).all()
    assert preprocess_crop(np.zeros((1, 5000, 3), dtype=np.uint8)).shape == (3, 48, 3200)


def test_onnx_session_uses_cpu_and_matches_inputs_to_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model.onnx"
    model.write_bytes(b"local model")
    dictionary = tmp_path / "inference.yml"
    dictionary.write_text('PostProcess:\n  character_dict: ["7"]\n', encoding="utf-8")
    run_batches: list[tuple[int, ...]] = []

    class FakeSession:
        def __init__(self, path, *, sess_options, providers) -> None:
            assert path == str(model)
            assert sess_options.intra_op_num_threads == 4
            assert sess_options.log_severity_level == 3
            assert providers == ["CPUExecutionProvider"]

        def get_inputs(self):
            return [SimpleNamespace(name="x")]

        def get_outputs(self):
            return [SimpleNamespace(name="scores")]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, names, inputs):
            assert names == ["scores"]
            batch = inputs["x"]
            run_batches.append(batch.shape)
            return [np.tile(np.array([[[0, 1, 0], [1, 0, 0]]], dtype=np.float32),
                            (batch.shape[0], 1, 1))]

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=FakeSession),
    )
    ocr = OnnxOcr(model, dictionary)
    images = [np.zeros((20, 20, 3), dtype=np.uint8)] * 2

    assert ocr.recognize(images) == [Recognition("7", 1.0), Recognition("7", 1.0)]
    assert run_batches == [(2, 3, 48, 320)]
    assert ocr.model_bytes == len(b"local model")
    assert ocr.provider == "CPUExecutionProvider"


def test_ocr_limits_batch_size_and_retains_recognition_order() -> None:
    sizes: list[int] = []

    def run(names, inputs):
        batch = inputs["x"]
        sizes.append(batch.shape[0])
        output = np.zeros((batch.shape[0], 1, 3), dtype=np.float32)
        output[:, 0, 1] = (batch[:, 0, 0, 0] + 1.0) / 2.0
        return [output]

    ocr = OnnxOcr.__new__(OnnxOcr)
    ocr._characters = ("blank", "7", " ")
    ocr._input_name = "x"
    ocr._output_name = "scores"
    ocr._session = SimpleNamespace(run=run)
    crops = [np.full((10, 10, 3), value, dtype=np.uint8) for value in range(1, 36)]

    recognized = ocr.recognize(crops)

    assert sizes == [16, 16, 3]
    assert [item.text for item in recognized] == ["7"] * 35
    assert [item.confidence for item in recognized] == pytest.approx(np.arange(1, 36) / 255)


def _oriented_image() -> bytes:
    image = Image.new("RGB", (2, 1))
    image.putdata([(255, 0, 0), (0, 0, 255)])
    exif = image.getexif()
    exif[274] = 6
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", exif=exif)
    return buffer.getvalue()


def test_upload_decodes_exif_orientation_and_bgr() -> None:
    image = load_image(_oriented_image())
    assert image.shape == (2, 1, 3)
    assert image.flags.c_contiguous
    assert image[:, 0].tolist() == [[0, 0, 255], [255, 0, 0]]


def test_upload_rejects_bad_images_and_limits() -> None:
    with pytest.raises(ValueError, match="无法读取图片"):
        load_image(b"not an image")
    with pytest.raises(ValueError, match="文件为空"):
        load_image(b"")
    data = _oriented_image()
    with pytest.raises(ValueError, match="文件过大"):
        load_image(data, max_bytes=len(data) - 1)
    with pytest.raises(ValueError, match="像素过多"):
        load_image(data, max_pixels=1)


def test_normalizes_symbols_and_only_removes_valid_grouping() -> None:
    assert normalize_formula("（１，２００．５ − ０．５） ÷ ２ ∗ １ ＝ ６００") == "(1200.5-0.5)/2*1=600"
    assert normalize_formula("1,5×2＝30") == "1,5*2=30"
    assert normalize_formula("12,345,67=1234567") == "12,345,67=1234567"


@pytest.mark.parametrize(
    ("text", "status", "correct"),
    [
        ("0.1+0.2=0.3", "correct", True),
        ("−(+2)×3=−6", "correct", True),
        ("1/3=2/6", "correct", True),
        ("1,234.50+0.50=1235", "correct", True),
        ("1+2=4", "incorrect", False),
        ("", "uncertain", None),
        ("1+2=", "uncertain", None),
        ("1/0=0", "uncertain", None),
        ("1,5=15", "uncertain", None),
        ("1e2=100", "uncertain", None),
        ("2**8=256", "uncertain", None),
        ("6//2=3", "uncertain", None),
        ("1=1=1", "uncertain", None),
        ("__import__('os').getcwd()=0", "uncertain", None),
        ("1+" * 100 + "1=101", "uncertain", None),
    ],
)
def test_judge_formula(text: str, status: str, correct: bool | None) -> None:
    result = judge_formula(text)
    assert result["raw_text"] == text
    assert result["status"] == status
    assert result["is_correct"] is correct
    if correct is None:
        assert result["reason"]
        assert result["left_value"] is None
        assert result["right_value"] is None
    else:
        assert result["reason"] is None
        assert result["left_value"] is not None
        assert result["right_value"] is not None


def test_pipeline_detects_once_and_shares_crops_across_models() -> None:
    class FakeDetector:
        def __init__(self) -> None:
            self.calls: list[tuple[tuple[int, ...], float]] = []

        def detect(self, image: BgrImage, conf: float) -> list[Detection]:
            self.calls.append((image.shape, conf))
            if image.shape[0] == 640:
                return []
            return [Detection(1, (1, 0, 3, 2), 0.9), Detection(2, (3, 2, 5, 4), 0.8)]

    class FakeOcr:
        model_bytes = 20
        provider = "CPUExecutionProvider"

        def __init__(self, text: str) -> None:
            self.text = text
            self.calls: list[list[BgrImage]] = []

        def recognize(self, images) -> list[Recognition]:
            self.calls.append(list(images))
            return [Recognition(self.text, 0.75) for _ in images]

    detector = FakeDetector()
    fp32, int8 = FakeOcr("1+1=2"), FakeOcr("1+1=3")
    pipeline = FormulaPipeline(detector=detector, ocr_models={"fp32": fp32, "int8": int8})
    startup = pipeline.prepare()
    assert startup["warmup_ms"] > 0
    assert len(detector.calls) == len(fp32.calls) == len(int8.calls) == 1

    image = np.arange(6 * 8 * 3, dtype=np.uint8).reshape((6, 8, 3))
    result = pipeline.predict(image, ("fp32", "int8"), conf=0.6)

    assert len(detector.calls) == 2  # One warmup, one detection for both OCR models.
    assert detector.calls[-1] == ((6, 8, 3), 0.6)
    assert len(fp32.calls) == len(int8.calls) == 2
    assert fp32.calls[-1][0] is int8.calls[-1][0]
    np.testing.assert_array_equal(fp32.calls[-1][0], image[0:2, 1:3])
    expected = [[1, 0, 3, 2], [3, 2, 5, 4]]
    assert [[entry["bbox"] for entry in model["formulas"]] for model in result["models"]] == [
        expected,
        expected,
    ]
    assert [model["formulas"][0]["status"] for model in result["models"]] == ["correct", "incorrect"]
    assert result["timings"]["load_ms"] == result["timings"]["warmup_ms"] == 0
    assert result["image"] == {"width": 8, "height": 6}
    json.dumps(result, allow_nan=False)


def test_draw_annotations_preserves_input_and_uses_status_color() -> None:
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    formulas = [{"id": 1, "bbox": [32, 32, 64, 64], "status": "correct"}]
    annotated = draw_annotations(image, formulas)
    assert not image.any()
    assert int(annotated[63, 48, 1]) > int(annotated[63, 48, 2])
