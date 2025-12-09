# src/geoloc_eval/image_utils.py

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

from PIL import Image


def image_to_data_url(
    image_path: Path,
) -> str:
    """
    Convert an image file to a data: URL with EXIF stripped.

    WHY:
        The experiment claims to measure visual reasoning from pixels, not EXIF.
        Sending raw bytes would leak GPS and device metadata. Re-encoding via
        Pillow (without passing EXIF back) removes that metadata while keeping
        the visual content intact.

    Design:
        - Always re-encode to JPEG in-memory.
        - Normalizes formats (e.g., HEIC → JPEG if the opener supports it).
        - Local CPU cost is negligible compared to LLM latency.

    Returns
    -------
    str
        data:image/jpeg;base64,... string suitable for image_url content.
    """
    image = Image.open(image_path).convert("RGB")

    buffer = BytesIO()
    image.save(
        buffer,
        format="JPEG",
        quality=95,
    )
    buffer.seek(0)

    jpeg_bytes = buffer.read()
    base64_bytes = base64.b64encode(jpeg_bytes)
    base64_text = base64_bytes.decode("ascii")

    return f"data:image/jpeg;base64,{base64_text}"
