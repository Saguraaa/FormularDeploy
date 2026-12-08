"""Decode uploads and present images to inference as BGR uint8 arrays."""

from io import BytesIO

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

from .config import MAX_IMAGE_PIXELS, MAX_UPLOAD_BYTES

BgrImage = NDArray[np.uint8]


def load_image(
    data: bytes,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> BgrImage:
    """Validate an encoded image, apply its EXIF orientation, and return BGR."""
    if not data:
        raise ValueError("图片文件为空。")
    if len(data) > max_bytes:
        raise ValueError(f"图片文件过大，最多允许 {max_bytes:,} 字节。")

    try:
        image = Image.open(BytesIO(data))
    except Image.DecompressionBombError as error:
        raise ValueError(f"图片像素过多，最多允许 {max_pixels:,} 像素。") from error
    except (OSError, SyntaxError, ValueError) as error:
        raise ValueError("无法读取图片，请选择有效的图片文件。") from error

    with image:
        if image.width * image.height > max_pixels:
            raise ValueError(f"图片像素过多，最多允许 {max_pixels:,} 像素。")
        try:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)
        except (OSError, SyntaxError, ValueError) as error:
            raise ValueError("无法解码图片，文件可能已损坏。") from error
    return np.ascontiguousarray(rgb[:, :, ::-1])


def validate_bgr(image: BgrImage) -> None:
    """Reject unsupported arrays supplied directly to the inference API."""
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or image.shape[0] == 0
        or image.shape[1] == 0
    ):
        raise ValueError("图片必须是非空的三通道 BGR 图像。")
    if image.shape[0] * image.shape[1] > MAX_IMAGE_PIXELS:
        raise ValueError(f"图片像素过多，最多允许 {MAX_IMAGE_PIXELS:,} 像素。")
