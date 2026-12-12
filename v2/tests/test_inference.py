"""Predictor (pest_engine.inference) on the session's tiny calibrated ViT run (tests/conftest.py).

Random-init model and synthetic images: these tests check the inference contract (bad inputs,
quality gate, batching, JSON output), not recognition quality.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from pest_engine.data.manifest import load_prepared
from pest_engine.inference import Predictor

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def predictor(vit_run) -> Predictor:
    return Predictor(vit_run, device="cpu")


@pytest.fixture(scope="module")
def test_images(synthetic_prepared) -> list:
    prepared = load_prepared(synthetic_prepared)
    return [prepared.image_path(s) for s in prepared.select("test")[:6]]


def test_unreadable_files_give_retake_without_aborting(predictor, test_images, tmp_path):
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"\xff\xd8 definitely not a complete jpeg")
    missing = tmp_path / "missing.jpg"
    results = predictor.predict_batch([test_images[0], broken, missing, test_images[1]], batch_size=2)
    assert [r["image"] for r in results] == [str(test_images[0]), str(broken), str(missing), str(test_images[1])]
    for r in results[1:3]:
        assert r["decision"] == "retake" and r["error"] and r["reasons"][0].startswith("unreadable image:")
        assert r["species"] is None and r["candidate_species"] is None
    assert "error" not in results[0] and "error" not in results[3]
    json.dumps(results)


def test_tiny_image_is_retake_via_quality_gate(predictor):
    rng = np.random.default_rng(0)
    tiny = Image.fromarray(rng.integers(0, 255, (20, 24, 3), dtype=np.uint8))
    res = predictor.predict(tiny)
    assert res["image"] == "<PIL image>" and res["decision"] == "retake"
    assert "quality:too_small" in res["reasons"] and res["quality"]["ok"] is False
    assert res["candidate_species"] in predictor.class_names  # the model still ran
    json.dumps(res)


def test_predict_matches_predict_batch(predictor, test_images):
    single = [predictor.predict(p) for p in test_images]
    batch = predictor.predict_batch(test_images, batch_size=4)
    assert len(batch) == len(test_images)
    for a, b in zip(single, batch):
        assert a["image"] == b["image"] and a["decision"] == b["decision"]
        assert a["candidate_species"] == b["candidate_species"]
        assert a["confidence"] == pytest.approx(b["confidence"], abs=1e-6)
        assert a["ood"]["score"] == pytest.approx(b["ood"]["score"], abs=1e-6)
        assert a["quality"]["ok"] is True  # synthetic 128 x 96 images pass the lowered min_side


def test_results_are_json_serializable_with_expected_fields(predictor, test_images):
    with Image.open(test_images[0]) as im:
        pil = im.copy()
    results = predictor.predict_batch([pil, test_images[0]])
    text = json.dumps(results)  # no default= needed: plain Python types only
    assert json.loads(text)[0]["image"] == "<PIL image>"
    a, b = results
    assert a["decision"] == b["decision"] and a["confidence"] == pytest.approx(b["confidence"], abs=1e-6)
    for key in ("decision", "species", "candidate_species", "confidence", "top_k", "presence_probability", "ood",
                "quality", "reasons"):
        assert key in a, key
    assert a["decision"] in ("known_pest", "unknown_organism", "no_pest", "uncertain", "retake")
    assert (a["species"] is not None) == (a["decision"] == "known_pest")
    assert len(a["top_k"]) == min(3, len(predictor.class_names))
