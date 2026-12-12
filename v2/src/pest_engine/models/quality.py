"""Heuristic image-quality gate (pure numpy / PIL): size, blur, exposure, clipping and contrast.

Used at inference time to ask the farmer for a retake and by the data audit to describe the
dataset. Thresholds live in the `quality` section of configs/base.yaml.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

QUALITY_ISSUES = ("too_small", "blurry", "too_dark", "too_bright", "clipped", "low_contrast")

# issue code, metric, config key, True = fails below the threshold / False = fails above it
_RULES = (
    ("too_small", "min_side", "min_side", True),
    ("blurry", "laplacian_var", "min_laplacian_var", True),
    ("too_dark", "brightness", "min_brightness", True),
    ("too_bright", "brightness", "max_brightness", False),
    ("clipped", "clipped_fraction", "max_clipped_fraction", False),
    ("low_contrast", "contrast", "min_contrast", True),
)


def quality_metrics(img: Image.Image, analysis_max_side: int = 512) -> dict:
    """Size of the original plus blur / exposure statistics of a grey copy downscaled so that its
    longer side is at most `analysis_max_side` (makes the blur measure resolution-independent)."""
    width, height = img.size
    grey = img.convert("L")
    scale = analysis_max_side / max(width, height, 1)
    if scale < 1:
        grey = grey.resize((max(1, round(width * scale)), max(1, round(height * scale))),
                           Image.Resampling.BILINEAR)
    g = np.asarray(grey, dtype=np.float64)
    # 3x3 Laplacian [[0, 1, 0], [1, -4, 1], [0, 1, 0]] on the valid region
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return {
        "width": int(width),
        "height": int(height),
        "min_side": int(min(width, height)),
        "laplacian_var": float(lap.var()) if lap.size else 0.0,
        "brightness": float(g.mean() / 255.0),
        "contrast": float(g.std() / 255.0),
        "clipped_fraction": float(np.mean((g <= 2) | (g >= 253))),
    }


def assess_quality(img_or_metrics: Image.Image | dict, qcfg: dict) -> dict:
    """Return {ok, issues, metrics}. A threshold set to null disables that check. Whether the gate is
    applied at all is decided by the caller (decision.quality_check)."""
    if isinstance(img_or_metrics, dict):
        metrics = img_or_metrics
    else:
        metrics = quality_metrics(img_or_metrics, int(qcfg.get("analysis_max_side") or 512))
    issues = []
    for issue, metric, key, below in _RULES:
        threshold = qcfg.get(key)
        if threshold is None:
            continue
        value = metrics[metric]
        if (value < threshold) if below else (value > threshold):
            issues.append(issue)
    return {"ok": not issues, "issues": issues, "metrics": metrics}
