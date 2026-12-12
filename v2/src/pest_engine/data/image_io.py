"""Image decoding shared by data preparation, training and inference (PIL only, no torch import,
so the data-preparation worker processes start quickly)."""
from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 200_000_000  # large field photos are fine; decompression bombs are not


def load_image(path: str | Path | BinaryIO) -> Image.Image:
    """Open an image the same way everywhere: apply EXIF orientation, convert to RGB.

    exif_transpose returns a new, fully decoded image (detached from the file); it is only converted
    again when it is not RGB already (convert('RGB') of an RGB image is a pixel-identical full copy)."""
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im)
    return img if img.mode == "RGB" else img.convert("RGB")
