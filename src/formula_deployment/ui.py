"""Input selection, session state, and inference for the local Streamlit app."""

import hashlib
from pathlib import Path

import streamlit as st

from .config import (
    DEFAULT_CONF,
    DEFAULT_IMGSZ,
    EXAMPLES_DIR,
    MAX_UPLOAD_MB,
    OCR_FP32_MODEL_PATH,
    OCR_INFERENCE_YAML_PATH,
    OCR_INT8_MODEL_PATH,
    OUTPUTS_DIR,
    YOLO_MODEL_PATH,
)
from .images import load_image
from .pipeline import FormulaPipeline
from .storage import log_local_error, save_job_result
from .ui_results import render_result

_MODES = {"FP32": ("fp32",), "INT8": ("int8",), "对比": ("fp32", "int8")}
_EXAMPLES = ("10.jpg", "103.jpg")
_PREPARE_COMMAND = r".\.venv\Scripts\python.exe scripts/prepare_assets.py"
_FINGERPRINT_KEY = "formula_input_fingerprint"
_RESULT_KEY = "formula_run"


@st.cache_resource(show_spinner=False)
def get_pipeline() -> FormulaPipeline:
    """Reuse the same locked pipeline across reruns and sessions."""
    return FormulaPipeline()


def missing_model_files() -> list[str]:
    """Return names of absent local model or dictionary files."""
    return [
        path.name
        for path in (YOLO_MODEL_PATH, OCR_FP32_MODEL_PATH, OCR_INT8_MODEL_PATH, OCR_INFERENCE_YAML_PATH)
        if not path.is_file()
    ]


def _read_example(filename: str) -> bytes:
    path: Path = EXAMPLES_DIR / filename
    try:
        return path.read_bytes()
    except OSError as error:
        raise ValueError(f"无法读取示例 {filename}，请先运行资源准备命令。") from error


def _update_input(
    data: bytes | None,
    selected: tuple[str, ...],
    conf: float,
) -> None:
    fingerprint = (hashlib.sha256(data).hexdigest(), selected, conf) if data is not None else None
    if fingerprint != st.session_state.get(_FINGERPRINT_KEY):
        st.session_state[_FINGERPRINT_KEY] = fingerprint
        st.session_state.pop(_RESULT_KEY, None)


def main() -> None:
    """Render the input, inference action, and results for the current session."""
    st.set_page_config(page_title="算式识别与模型部署实验", layout="wide")
    st.title("算式识别与模型部署实验")
    st.write("选择一张含算式的图片，在同一组检测框上查看 FP32 或 INT8 的识别与判题结果。")
    st.caption(f"本地 CPU 推理 · YOLO Y2-geometry-2 检测尺寸 {DEFAULT_IMGSZ} · ONNX OCR")

    data = None
    source_error = None
    missing = missing_model_files()
    with st.sidebar:
        st.header("识别设置")
        source = st.radio("图片来源", ("使用示例", "上传图片"), key="formula_source")
        if source == "使用示例":
            filename = st.selectbox("选择示例", _EXAMPLES, key="formula_example")
            try:
                data = _read_example(filename)
            except ValueError as error:
                source_error = str(error)
        else:
            upload = st.file_uploader(
                "上传图片",
                type=("png", "jpg", "jpeg", "bmp", "webp", "tiff", "tif"),
                help=f"单张图片上限为 {MAX_UPLOAD_MB} MiB 和 2,500 万像素。",
                key="formula_upload",
            )
            if upload is not None:
                data = upload.getvalue()
        mode = st.radio("OCR 模型", tuple(_MODES), horizontal=True, key="formula_mode")
        conf = st.slider("检测置信度阈值", 0.0, 1.0, DEFAULT_CONF, 0.05, key="formula_conf")
        st.subheader("本地模型")
        if missing:
            st.error("缺少本地资源：" + "、".join(missing))
            st.code(_PREPARE_COMMAND, language="powershell")
        else:
            st.success("YOLO、FP32、INT8 和 OCR 字典已就绪。")

    selected = _MODES[mode]
    _update_input(data, selected, conf)
    state = st.session_state.get(_RESULT_KEY)
    image = state["image"] if state is not None else None
    if source_error is not None:
        st.error(source_error)
        if not missing:
            st.code(_PREPARE_COMMAND, language="powershell")
    elif data is None:
        st.info("请上传一张图片，或在侧栏切换到示例。")
    elif image is None:
        try:
            image = load_image(data)
        except ValueError as error:
            st.error(str(error))

    preview, controls = st.columns((3, 2))
    with preview:
        st.subheader("输入预览")
        if image is not None:
            height, width = image.shape[:2]
            st.image(image, channels="BGR", width=min(width, 720))
            st.caption(f"{width:,} × {height:,} 像素")
        else:
            st.caption("图片通过检查后将在这里显示。")
    with controls:
        st.subheader("运行识别")
        st.write(f"当前模型：**{mode}**　检测阈值：**{conf:.2f}**")
        if state is None:
            st.caption("修改图片、模型或阈值后，需重新运行识别。")
        if st.button("开始识别", type="primary", disabled=image is None or bool(missing)):
            st.session_state.pop(_RESULT_KEY, None)
            state = None
            try:
                with st.spinner("正在使用 CPU 检测、识别并判题……"):
                    result = get_pipeline().predict(image, selected, conf)
            except Exception as error:
                log_local_error("inference_failed", error, outputs_dir=OUTPUTS_DIR)
                st.error("识别失败。请检查本地模型和运行环境，详细错误已写入本地日志。")
            else:
                state = {"result": result, "image": image}
                st.session_state[_RESULT_KEY] = state
                try:
                    save_job_result(result, outputs_dir=OUTPUTS_DIR)
                except (OSError, ValueError, TypeError) as error:
                    log_local_error("job_save_failed", error, outputs_dir=OUTPUTS_DIR)
                    state["save_warning"] = "识别已完成，但本地识别记录保存失败；仍可以下载当前结果。"

    if state is not None:
        if state.get("save_warning"):
            st.warning(state["save_warning"])
        render_result(state, outputs_dir=OUTPUTS_DIR)
