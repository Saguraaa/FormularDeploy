"""Store job evidence, feedback, and error logs inside the local output directory."""

import json
import logging
import threading
import traceback
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import UUID, uuid4

from .config import OUTPUTS_DIR

MAX_CORRECTED_TEXT = 500
MAX_NOTES = 1000
FEEDBACK_VERDICTS = {"correct": "正确", "incorrect": "错误", "uncertain": "无法判定"}
_LOG_LOCK = threading.Lock()
_LOGGER = logging.getLogger(__name__)


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _job_id(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("识别任务编号无效。")
    try:
        parsed = UUID(value)
    except ValueError as error:
        raise ValueError("识别任务编号无效。") from error
    if str(parsed) != value:
        raise ValueError("识别任务编号无效。")
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as file:
            temporary = Path(file.name)
            file.write(text)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_job_result(result: Mapping[str, Any], *, outputs_dir: Path = OUTPUTS_DIR) -> Path:
    """Write the original, JSON-ready prediction as local job evidence."""
    job_id = _job_id(result.get("job_id"))
    path = outputs_dir / "jobs" / job_id / "result.json"
    _write_json(path, result)
    return path


def save_feedback(
    result: Mapping[str, Any],
    *,
    job_id: str,
    model_id: str,
    formula_id: int,
    corrected_text: str,
    verdict: str,
    notes: str,
    outputs_dir: Path = OUTPUTS_DIR,
) -> Path:
    """Validate feedback against this job and add an independent record."""
    if _job_id(job_id) != _job_id(result.get("job_id")):
        raise ValueError("反馈的任务编号与当前识别结果不一致。")
    model = next((item for item in result["models"] if item["id"] == model_id), None)
    if model is None:
        raise ValueError("该 OCR 模型不属于当前识别任务。")
    if type(formula_id) is not int or formula_id <= 0:
        raise ValueError("题号无效。")
    formula = next((item for item in model["formulas"] if item["id"] == formula_id), None)
    if formula is None:
        raise ValueError("该题号不属于所选 OCR 模型的结果。")
    if verdict not in FEEDBACK_VERDICTS:
        raise ValueError("请选择有效的人工判题结果。")
    if not isinstance(corrected_text, str) or len(corrected_text) > MAX_CORRECTED_TEXT:
        raise ValueError(f"修正后的文字最多 {MAX_CORRECTED_TEXT} 个字符。")
    if not isinstance(notes, str) or len(notes) > MAX_NOTES:
        raise ValueError(f"备注最多 {MAX_NOTES} 个字符。")

    path = outputs_dir / "feedback" / f"{uuid4()}.json"
    _write_json(
        path,
        {
            "job_id": job_id,
            "model_id": model_id,
            "formula_id": formula_id,
            "original_text": formula["raw_text"],
            "corrected_text": corrected_text.strip(),
            "verdict": verdict,
            "notes": notes.strip(),
            "timestamp": _timestamp(),
        },
    )
    return path


def log_local_error(event: str, error: Exception, *, outputs_dir: Path = OUTPUTS_DIR) -> None:
    """Append a traceback to the local log, with a console fallback."""
    path = outputs_dir / "logs" / "app.log"
    try:
        with _LOG_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as file:
                file.write(f"{_timestamp()} {event}\n")
                file.writelines(traceback.format_exception(type(error), error, error.__traceback__))
                file.write("\n")
    except OSError:
        _LOGGER.error(event, exc_info=(type(error), error, error.__traceback__))
