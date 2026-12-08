"""Judge equality with exact rational arithmetic and a small syntax allowlist."""

import ast
import operator
import re
import unicodedata
from fractions import Fraction
from typing import Literal, TypedDict

Status = Literal["correct", "incorrect", "uncertain"]

_TRANSLATION = str.maketrans({"×": "*", "∗": "*", "÷": "/", "−": "-", "–": "-"})
_NUMBER_RUN = re.compile(r"[0-9.,]+")
_GROUPED_NUMBER = re.compile(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?")
_ALLOWED_TEXT = re.compile(r"[0-9.+*/()=\-]+")
_DECIMAL = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


class Judgement(TypedDict):
    raw_text: str
    normalized_text: str
    status: Status
    is_correct: bool | None
    left_value: str | None
    right_value: str | None
    reason: str | None


def normalize_formula(text: str) -> str:
    """Normalize symbols and remove commas only from complete grouped numbers."""
    normalized = "".join(unicodedata.normalize("NFKC", text).translate(_TRANSLATION).split())
    return _NUMBER_RUN.sub(
        lambda run: run[0].replace(",", "") if _GROUPED_NUMBER.fullmatch(run[0]) else run[0],
        normalized,
    )


def _rational(node: ast.AST, source: str) -> Fraction:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        token = ast.get_source_segment(source, node)
        if token is not None and _DECIMAL.fullmatch(token):
            return Fraction(token)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _rational(node.operand, source)
        return -operand if isinstance(node.op, ast.USub) else operand
    elif isinstance(node, ast.BinOp):
        operation = _BINARY_OPERATORS.get(type(node.op))
        if operation is not None:
            return operation(_rational(node.left, source), _rational(node.right, source))
    raise ValueError("仅支持数字和加减乘除。")


def _parse_rational(text: str) -> Fraction:
    return _rational(ast.parse(text, mode="eval").body, text)


def judge_formula(raw_text: str) -> Judgement:
    """Compare an equation's two sides, or explain why it cannot be judged."""
    normalized = normalize_formula(raw_text)
    result: Judgement = {
        "raw_text": raw_text,
        "normalized_text": normalized,
        "status": "uncertain",
        "is_correct": None,
        "left_value": None,
        "right_value": None,
        "reason": None,
    }
    if not normalized:
        result["reason"] = "未识别到算式。"
    elif len(normalized) > 200:
        result["reason"] = "算式超过 200 个字符。"
    elif not _ALLOWED_TEXT.fullmatch(normalized):
        result["reason"] = "含不支持的字符或无效的千分位分组。"
    elif normalized.count("=") != 1:
        result["reason"] = "算式必须有且只有一个等号。"
    else:
        left, right = normalized.split("=")
        if not left or not right:
            result["reason"] = "等号两侧都需要有数值或算式。"
            return result
        try:
            left_value = _parse_rational(left)
            right_value = _parse_rational(right)
        except ZeroDivisionError:
            result["reason"] = "算式含除以零，无法判定。"
        except (SyntaxError, ValueError, RecursionError):
            result["reason"] = "算式格式无效，或含不支持的运算。"
        else:
            equal = left_value == right_value
            result.update(
                status="correct" if equal else "incorrect",
                is_correct=equal,
                left_value=str(left_value),
                right_value=str(right_value),
            )
    return result
