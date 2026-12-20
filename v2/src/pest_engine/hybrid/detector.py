"""Optional pest detector in front of the encoder (phase 3 of the combined architecture).

The recogniser works on whole photos without it. When a detector exists, the predictor crops the
best box (plus a margin) and encodes the crop; with no box above `min_score` the whole photo is used.
No detector is trained yet: `load_detector` returns NullDetector unless detector.enabled is true.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from PIL import Image


@dataclass
class Box:
    x0: float   # pixel coordinates in the original image
    y0: float
    x1: float
    y1: float
    score: float
    label: str = "pest"


class PestDetector(Protocol):
    def detect(self, image: Image.Image) -> list[Box]:
        ...


class NullDetector:
    """No detection: the predictor always encodes the whole photo."""

    def detect(self, image: Image.Image) -> list[Box]:
        return []


def crop_with_margin(image: Image.Image, box: Box, margin: float = 0.15) -> Image.Image:
    w, h = image.size
    bw, bh = box.x1 - box.x0, box.y1 - box.y0
    x0 = max(0, int(round(box.x0 - margin * bw)))
    y0 = max(0, int(round(box.y0 - margin * bh)))
    x1 = min(w, int(round(box.x1 + margin * bw)))
    y1 = min(h, int(round(box.y1 + margin * bh)))
    if x1 <= x0 or y1 <= y0:
        return image
    return image.crop((x0, y0, x1, y1))


def best_crop(detector: PestDetector, image: Image.Image, dcfg: dict) -> tuple[Image.Image, Box | None]:
    boxes = [b for b in detector.detect(image) if b.score >= float(dcfg.get("min_score", 0.0))]
    if not boxes:
        return image, None
    box = max(boxes, key=lambda b: b.score)
    return crop_with_margin(image, box, float(dcfg.get("margin", 0.15))), box


def load_detector(dcfg: dict | None) -> PestDetector:
    if not dcfg or not dcfg.get("enabled"):
        return NullDetector()
    raise NotImplementedError("detector.enabled is true but no detector is implemented yet (phase 3). "
                              "Implement PestDetector.detect and load it here.")
