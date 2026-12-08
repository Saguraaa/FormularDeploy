"""Draw detection IDs and judgment status on a copy of the input image."""

from collections.abc import Mapping, Sequence
from typing import Any

import cv2

from .images import BgrImage, validate_bgr

_STATUS_COLORS = {
    "correct": (46, 159, 49),
    "incorrect": (44, 44, 221),
    "uncertain": (0, 204, 255),
}


def draw_annotations(image: BgrImage, formulas: Sequence[Mapping[str, Any]]) -> BgrImage:
    """Return a BGR image with colored boxes and numeric formula IDs."""
    validate_bgr(image)
    annotated = image.copy()
    height, width = annotated.shape[:2]
    thickness = max(1, round(min(width, height) / 350))
    scale = max(0.45, thickness * 0.33)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for formula in formulas:
        left, top, right, bottom = (int(value) for value in formula["bbox"])
        left, right = max(0, left), min(width, right)
        top, bottom = max(0, top), min(height, bottom)
        if right <= left or bottom <= top:
            continue
        color = _STATUS_COLORS.get(formula["status"], _STATUS_COLORS["uncertain"])
        cv2.rectangle(annotated, (left, top), (right - 1, bottom - 1), color, thickness)
        label = str(formula["id"])
        (label_width, label_height), baseline = cv2.getTextSize(label, font, scale, thickness)
        badge_height = label_height + baseline + 4
        badge_top = max(0, top - badge_height)
        badge_left = min(left, max(0, width - label_width - 6))
        cv2.rectangle(
            annotated,
            (badge_left, badge_top),
            (min(width - 1, badge_left + label_width + 6), min(height - 1, badge_top + badge_height)),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            annotated,
            label,
            (badge_left + 3, badge_top + label_height + 2),
            font,
            scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )
    return annotated
