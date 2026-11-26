"""Image loading / encoding for chat-completions payloads."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from PIL import Image


def load_scaled_frame(path: str | Path, longest_side: int | None) -> Image.Image:
    """Open an RGB frame, optionally downscaling so ``max(w, h) == longest_side``.

    Frames are big (OpenEQA HM3D/ScanNet episodes ship 1920x1080 PNGs), so a
    handful of them per question is what bounds payload size and prefill cost.
    """
    image = Image.open(path).convert("RGB")
    if longest_side:
        factor = longest_side / max(image.size)
        if factor < 1:
            image = image.resize(
                (max(1, round(image.width * factor)), max(1, round(image.height * factor))),
                Image.BILINEAR,
            )
    return image


def to_data_url(image: Image.Image, fmt: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    mime = "image/png" if fmt.upper() == "PNG" else f"image/{fmt.lower()}"
    payload = base64.b64encode(buffer.getvalue()).decode()
    return f"data:{mime};base64,{payload}"
