"""Render results, comparison, downloads, and feedback for one recognition job."""

from pathlib import Path
from typing import Any

import streamlit as st

from .exports import export_csv, export_json, export_zip
from .images import BgrImage
from .results import draw_annotations
from .storage import (
    FEEDBACK_VERDICTS,
    MAX_CORRECTED_TEXT,
    MAX_NOTES,
    log_local_error,
    save_feedback,
)

_STATUS = {"correct": "正确", "incorrect": "错误", "uncertain": "无法判定"}


def _render_formulas(result: dict[str, Any], image: BgrImage) -> None:
    models = {model["id"]: model for model in result["models"]}
    if len(models) == 1:
        model = next(iter(models.values()))
        st.caption(f"OCR 模型：{model['label']}")
    else:
        model_id = st.selectbox(
            "查看模型",
            tuple(models),
            format_func=lambda model_id: models[model_id]["label"],
            key=f"view_model_{result['job_id']}",
        )
        model = models[model_id]
    formulas = model["formulas"]
    counts = dict.fromkeys(_STATUS, 0)
    for formula in formulas:
        counts[formula["status"]] += 1
    for column, (status, label) in zip(st.columns(3), _STATUS.items(), strict=True):
        column.metric(label, counts[status])
    if not formulas:
        st.info("没有检测到算式，可以调整检测置信度阈值后重新识别。")
        return

    st.caption("框色：绿色为正确，红色为错误，黄色为无法判定。")
    annotated = draw_annotations(image, formulas)
    st.image(annotated, channels="BGR", width=min(image.shape[1], 850))
    st.dataframe(
        [
            {
                "题号": formula["id"],
                "OCR 文字": formula["raw_text"],
                "判题": _STATUS[formula["status"]],
                "检测置信度": f"{formula['detection_confidence']:.3f}",
                "OCR 置信度": f"{formula['ocr_confidence']:.3f}",
                "说明": formula["reason"] or "",
            }
            for formula in formulas
        ],
        hide_index=True,
    )

    by_id = {formula["id"]: formula for formula in formulas}
    formula_id = st.selectbox(
        "查看题号",
        tuple(by_id),
        key=f"view_formula_{result['job_id']}_{model['id']}",
    )
    formula = by_id[formula_id]
    left, top, right, bottom = formula["bbox"]
    crop_column, detail_column = st.columns(2)
    crop_column.image(
        image[top:bottom, left:right],
        channels="BGR",
        width=min(right - left, 460),
    )
    with detail_column:
        st.text(formula["raw_text"] or "未识别到文字")
        st.write(
            f"检测置信度：{formula['detection_confidence']:.3f}　"
            f"OCR 置信度：{formula['ocr_confidence']:.3f}"
        )
        st.caption(formula["reason"] or f"判题：{_STATUS[formula['status']]}")


def _render_comparison(result: dict[str, Any]) -> None:
    timing = result["timings"]
    detector = result["detector"]
    if len(result["models"]) == 1:
        st.info("在侧栏选择「对比」并重新识别，可并排查看 FP32 与 INT8。")

    st.dataframe(
        [
            {
                "OCR 模型": model["label"],
                "模型大小（MB）": round(model["model_bytes"] / 1_000_000, 2),
                "OCR 耗时（ms）": round(timing["ocr_ms"][model["id"]], 2),
                "运行后端": model["provider"],
                "题数": len(model["formulas"]),
            }
            for model in result["models"]
        ],
        hide_index=True,
    )
    st.write(
        f"共享检测：{detector['model']} · CPU · {detector['count']} 个框 · "
        f"{timing['detection_ms']:.2f} ms"
    )
    st.caption(
        f"加载 {timing['load_ms']:.2f} ms · 预热 {timing['warmup_ms']:.2f} ms · "
        f"处理 {timing['processing_ms']:.2f} ms。{timing['description']}"
    )
    st.caption(
        "MB 按 1,000,000 字节计算。表格记录的是当前图片的单次耗时，不能作为性能基准。"
        "置信度不等于准确率。判题只依据 OCR 识别到的算式，识别有误时判题也可能受影响。"
    )


def _render_downloads(state: dict[str, Any], outputs_dir: Path) -> None:
    result = state["result"]
    job_id = result["job_id"]
    st.subheader("下载当前结果")
    json_column, csv_column, zip_column = st.columns(3)
    json_column.download_button(
        "下载 JSON",
        export_json(result),
        file_name=f"{job_id}.json",
        mime="application/json",
        key=f"json_{job_id}",
    )
    csv_column.download_button(
        "下载 CSV",
        export_csv(result),
        file_name=f"{job_id}.csv",
        mime="text/csv",
        key=f"csv_{job_id}",
    )
    with zip_column:
        if "zip" not in state and st.button("生成 ZIP", key=f"create_zip_{job_id}"):
            try:
                with st.spinner("正在生成带标注图的压缩包……"):
                    state["zip"] = export_zip(result, state["image"])
            except (OSError, ValueError, TypeError) as error:
                log_local_error("zip_export_failed", error, outputs_dir=outputs_dir)
                st.error("ZIP 生成失败，详细错误已写入本地日志。")
        if "zip" in state:
            st.download_button(
                "下载 ZIP",
                state["zip"],
                file_name=f"{job_id}.zip",
                mime="application/zip",
                key=f"zip_{job_id}",
            )
    st.caption("ZIP 包含当前任务的 JSON、CSV 和各 OCR 模型的标注图。")


def _render_feedback(state: dict[str, Any], outputs_dir: Path) -> None:
    result = state["result"]
    job_id = result["job_id"]
    st.subheader("记录人工反馈")
    st.caption("反馈单独保存，只显示当前会话的提交提示，不会修改原预测。")
    models = {model["id"]: model for model in result["models"] if model["formulas"]}
    if not models:
        st.info("本次没有检测到题目，无需填写逐题反馈。")
        return
    if len(models) == 1:
        model_id = next(iter(models))
        st.caption(f"反馈模型：{models[model_id]['label']}")
    else:
        model_id = st.selectbox(
            "反馈模型",
            tuple(models),
            format_func=lambda model_id: models[model_id]["label"],
            key=f"feedback_model_{job_id}",
        )
    formulas = {formula["id"]: formula for formula in models[model_id]["formulas"]}
    with st.form(f"feedback_{job_id}_{model_id}", clear_on_submit=True):
        formula_id = st.selectbox(
            "反馈题号",
            tuple(formulas),
            format_func=lambda formula_id: f"{formula_id} · {formulas[formula_id]['raw_text'] or '空'}",
        )
        corrected_text = st.text_input("修正后的算式（选填）", max_chars=MAX_CORRECTED_TEXT)
        verdict = st.selectbox(
            "人工判题",
            ("uncertain", "correct", "incorrect"),
            format_func=FEEDBACK_VERDICTS.__getitem__,
        )
        notes = st.text_area("备注（选填）", max_chars=MAX_NOTES)
        submitted = st.form_submit_button("保存反馈")

    if submitted:
        state.pop("feedback_message", None)
        try:
            save_feedback(
                result,
                job_id=job_id,
                model_id=model_id,
                formula_id=formula_id,
                corrected_text=corrected_text,
                verdict=verdict,
                notes=notes,
                outputs_dir=outputs_dir,
            )
        except ValueError as error:
            st.error(str(error))
        except OSError as error:
            log_local_error("feedback_save_failed", error, outputs_dir=outputs_dir)
            st.error("反馈未能保存，详细错误已写入本地日志。")
        else:
            state["feedback_message"] = f"已保存 {models[model_id]['label']} 第 {formula_id} 题的反馈。"
    if "feedback_message" in state:
        st.success(state["feedback_message"])


def render_result(state: dict[str, Any], *, outputs_dir: Path) -> None:
    """Render the current job without invoking any inference again."""
    result = state["result"]
    st.divider()
    st.subheader("识别完成")
    st.caption(f"本次检测到 {result['detector']['count']} 道算式。")
    formulas, comparison, downloads = st.tabs(("识别结果", "模型对比", "反馈与下载"))
    with formulas:
        _render_formulas(result, state["image"])
    with comparison:
        _render_comparison(result)
    with downloads:
        _render_downloads(state, outputs_dir)
        _render_feedback(state, outputs_dir)
