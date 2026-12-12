"""Image-quality heuristics (pest_engine.models.quality)."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageFilter

from pest_engine.config import PROJECT_ROOT, load_config
from pest_engine.models.quality import QUALITY_ISSUES, assess_quality, quality_metrics


@pytest.fixture(scope="module")
def qcfg() -> dict:
    return load_config(PROJECT_ROOT / "configs" / "base.yaml")["quality"]


def textured(size=(320, 240), seed=0, mean=128.0, std=40.0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.clip(rng.normal(mean, std, size=(size[1], size[0], 3)), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def test_metrics_keys_and_ranges():
    m = quality_metrics(textured())
    assert set(m) == {"width", "height", "min_side", "laplacian_var", "brightness", "contrast", "clipped_fraction"}
    assert (m["width"], m["height"], m["min_side"]) == (320, 240, 240)
    assert 0.4 < m["brightness"] < 0.6
    assert 0 <= m["clipped_fraction"] <= 1 and 0 < m["contrast"] < 1


def test_sharp_vs_blurred_ordering(qcfg):
    sharp = textured()
    values = [quality_metrics(sharp.filter(ImageFilter.GaussianBlur(r)))["laplacian_var"] if r else
              quality_metrics(sharp)["laplacian_var"] for r in (0, 1, 2, 4)]
    assert values == sorted(values, reverse=True) and values[0] > 10 * values[-1]
    assert assess_quality(sharp, qcfg)["ok"]
    blurred = assess_quality(sharp.filter(ImageFilter.GaussianBlur(6)), qcfg)
    assert "blurry" in blurred["issues"] and not blurred["ok"]


def test_dark_bright_tiny_flagged(qcfg):
    dark = assess_quality(textured(mean=10, std=5), qcfg)
    assert "too_dark" in dark["issues"]
    bright = assess_quality(textured(mean=253, std=5), qcfg)
    assert "too_bright" in bright["issues"] and "clipped" in bright["issues"]
    tiny = assess_quality(textured(size=(64, 48)), qcfg)
    assert tiny["issues"] == ["too_small"]
    flat = assess_quality(Image.new("RGB", (300, 300), (120, 120, 120)), qcfg)
    assert {"low_contrast", "blurry"} <= set(flat["issues"])
    assert set(dark["issues"] + bright["issues"] + flat["issues"]) <= set(QUALITY_ISSUES)


def test_downscaling_keeps_original_size():
    big = textured(size=(2000, 1000))
    m = quality_metrics(big, analysis_max_side=256)
    assert (m["width"], m["height"], m["min_side"]) == (2000, 1000, 1000)
    # analysis at a fixed size: an upscaled copy of a sharp image looks blurrier than the original
    small = textured(size=(256, 128))
    up = small.resize((2048, 1024), Image.Resampling.BICUBIC)
    assert quality_metrics(up, 512)["laplacian_var"] < quality_metrics(small, 512)["laplacian_var"]


def test_metrics_dict_input_and_null_thresholds(qcfg):
    m = quality_metrics(textured(mean=10, std=5))
    assert assess_quality(m, qcfg)["metrics"] is m
    relaxed = {**qcfg, "min_brightness": None, "max_clipped_fraction": None, "min_contrast": None,
               "min_laplacian_var": None}
    assert assess_quality(m, relaxed)["ok"]
    assert "enabled" not in qcfg  # one switch for the gate: decision.quality_check
    assert assess_quality(textured(), {})["ok"]  # no thresholds -> nothing to fail


def test_grey_and_rgba_inputs(qcfg):
    grey = textured().convert("L")
    rgba = textured().convert("RGBA")
    assert quality_metrics(grey)["brightness"] == pytest.approx(quality_metrics(rgba)["brightness"], abs=1e-6)
