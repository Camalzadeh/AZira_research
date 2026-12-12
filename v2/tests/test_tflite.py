"""TFLite / LiteRT export (pest_engine.export.tflite) and scripts/investigate_tflite.py.

Conversion tests need the separate TFLite environment (d:/azira-pest/.venv-tflite: onnx2tf,
ai-edge-litert, litert-quantizer); they are skipped cleanly in the main environment.
"""
from __future__ import annotations

import importlib.util
import json
import os
import random
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from pest_engine.config import PROJECT_ROOT, load_config
from pest_engine.export import tflite
from pest_engine.models.recognizer import build_model

AVAILABLE = tflite.tflite_converters_available()
HAS_RUNTIME = AVAILABLE["interpreter"] is not None
needs_onnx2tf = pytest.mark.skipif(not (AVAILABLE["methods"]["onnx2tf"] and HAS_RUNTIME),
                                   reason="onnx2tf + LiteRT runtime not installed in this interpreter")
needs_quantizer = pytest.mark.skipif(not AVAILABLE["quantizer"], reason="litert-quantizer not installed")

TINY = {
    "vit": ("configs/dinov3_vits16.yaml", "model.backbone.kwargs={depth: 2, embed_dim: 48, num_heads: 2}"),
    "convnext": ("configs/dinov3_convnext_tiny.yaml", "model.backbone.kwargs={depths: [1,1,1,1], dims: [16,32,48,64]}"),
}
SIZE, NUM_SPECIES = 64, 5


def _overrides(arch: str) -> list[str]:
    return ["model.backbone.pretrained=false", "model.backbone.allow_random_init=true", TINY[arch][1],
            f"data.input_size={SIZE}"]


def _tiny(arch: str):
    torch.manual_seed(0)
    cfg = load_config(PROJECT_ROOT / TINY[arch][0], _overrides(arch))
    model, _ = build_model(cfg["model"], cfg["data"], num_species=NUM_SPECIES)
    protos = np.random.default_rng(0).standard_normal((NUM_SPECIES, model.embedding_dim)).astype(np.float32)
    return model.eval(), protos


def _images(n: int = 3) -> torch.Tensor:
    return torch.randn(n, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(1))


def _global_state() -> tuple:
    """Process-wide state the converters must not change (see tflite._isolated_process_state)."""
    np_state = np.random.get_state()
    return dict(os.environ), list(warnings.filters), random.getstate(), (np_state[0], np_state[1].tobytes(), *np_state[2:])


# ---------------------------------------------------------------- environment-independent checks
def test_converters_available_structure():
    info = tflite.tflite_converters_available()
    assert set(info) == {"packages", "methods", "quantizer", "interpreter"}
    assert set(info["methods"]) == set(tflite.METHODS)
    assert set(info["packages"]) == set(tflite.PACKAGES)
    assert all(v is None or isinstance(v, str) for v in info["packages"].values())


def test_import_is_lazy():
    """Importing the module and probing the converters imports no converter / TF (fresh interpreter, so
    this is meaningful in the TFLite environment too, where they are installed)."""
    heavy = ("tensorflow", "tf_keras", "onnx2tf", "ai_edge_litert", "litert_quantizer", "ai_edge_quantizer",
             "litert_torch", "ai_edge_torch")
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from pest_engine.export import tflite; "
            f"tflite.tflite_converters_available(); print(','.join(m for m in {heavy!r} if m in sys.modules))")
    proc = subprocess.run([sys.executable, "-c", code, str(PROJECT_ROOT / "src")], capture_output=True, text=True,
                          timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip() == "", f"imported eagerly: {proc.stdout.strip()}"


def test_isolated_process_state_restores_globals(monkeypatch):
    monkeypatch.setenv("PEST_ENGINE_KEEP", "1")
    before = _global_state()
    with tflite._isolated_process_state(scripts_on_path=True):
        assert os.environ["PATH"].startswith(str(Path(sys.executable).parent))
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # what onnx2tf does
        os.environ["PEST_ENGINE_KEEP"] = "changed"
        del os.environ["PEST_ENGINE_KEEP"]
        warnings.simplefilter("ignore", Warning)
        random.seed(0)
        np.random.seed(0)
    assert _global_state() == before
    with pytest.raises(RuntimeError), tflite._isolated_process_state():
        np.random.seed(1)
        raise RuntimeError("conversion failed")
    assert _global_state() == before


def test_bad_arguments_raise(tmp_path):
    model, _ = _tiny("convnext")
    with pytest.raises(ValueError, match="method"):
        tflite.export_tflite(model, SIZE, tmp_path / "m.tflite", method="coreml")
    with pytest.raises(ValueError, match="quantization"):
        tflite.export_tflite(model, SIZE, tmp_path / "m.tflite", method="onnx2tf", quantization="int4")


@pytest.mark.skipif(AVAILABLE["methods"]["litert_torch"], reason="litert-torch is installed")
def test_missing_litert_torch_is_informative(tmp_path):
    model, _ = _tiny("convnext")
    with pytest.raises(ImportError, match="litert"):
        tflite.export_tflite(model, SIZE, tmp_path / "m.tflite", method="litert_torch")


def test_output_name_mapping():
    names = lambda *n: [{"name": x} for x in n]  # noqa: E731
    assert tflite.output_names(names("embedding", "presence_logit", "prototype_similarity", "species_logits")) == (
        ["embedding", "presence_logit", "prototype_similarity", "species_logits"], "by_name")
    assert tflite.output_names(names("output_2", "output_0", "output_1")) == (
        ["species_logits", "embedding", "presence_logit"], "by_index")
    assert tflite.output_names(names("Identity", "Identity_1", "Identity_2"))[1] == "by_index"
    assert tflite.output_names(names("a", "b", "c"))[1] == "positional"


# ---------------------------------------------------------------- conversions (TFLite environment)
@pytest.fixture(scope="module")
def onnx2tf_fp32(tmp_path_factory):
    """Tiny models converted once per module (onnx2tf takes ~10 s per model): arch -> (model, protos, path)."""
    cache = {}

    def get(arch: str):
        if arch not in cache:
            model, protos = _tiny(arch)
            random.seed(123)
            np.random.seed(123)
            before = _global_state()
            path = tflite.export_tflite(model, SIZE, tmp_path_factory.mktemp(arch) / "model.tflite", protos,
                                        method="onnx2tf")
            # onnx2tf sets CUDA_VISIBLE_DEVICES=-1, seeds random / numpy and silences all warnings
            assert _global_state() == before
            cache[arch] = model, protos, path
        return cache[arch]
    return get


@needs_onnx2tf
@pytest.mark.parametrize("arch", ["vit", "convnext"])
def test_onnx2tf_fp32_matches_pytorch(arch, onnx2tf_fp32):
    model, protos, path = onnx2tf_fp32(arch)
    report = tflite.validate_tflite(path, model, _images(), protos, atol=1e-3)
    assert report["passed"], report
    assert report["input"]["shape"] == [1, SIZE, SIZE, 3] and report["input"]["layout"] == "NHWC"
    assert report["output_mapping"] == "by_name"
    shapes = {o["maps_to"]: o["shape"] for o in report["output_tensors"]}
    assert shapes == {"embedding": [1, model.embedding_dim], "presence_logit": [1],
                      "species_logits": [1, NUM_SPECIES], "prototype_similarity": [1, NUM_SPECIES]}
    assert all(o["dtype"] == "float32" and o["name"] == o["maps_to"] for o in report["output_tensors"])
    assert set(report["outputs"]) == set(tflite.OUTPUT_NAMES)
    assert report["top1_agreement"] == 1.0 and report["embedding_cosine_min"] > 0.9999
    assert model.training is False  # export works on a copy


@needs_onnx2tf
def test_analyze_tflite(onnx2tf_fp32):
    _, _, path = onnx2tf_fp32("convnext")
    before = _global_state()
    report = tflite.analyze_tflite(path)  # imports TensorFlow, which touches warnings filters and `random`
    assert _global_state() == before
    assert report["ops"].get("CONV_2D", 0) >= 1 and all(n > 0 for n in report["ops"].values())
    assert "DELEGATE" not in report["ops"]  # original graph, not the XNNPACK-delegated one
    if AVAILABLE["packages"]["tensorflow"]:
        assert isinstance(report["gpu_delegate_check"]["compatible"], bool)


@needs_onnx2tf
@needs_quantizer
def test_onnx2tf_fp16_nchw_without_prototypes(tmp_path):
    model, _ = _tiny("convnext")
    path = tflite.export_tflite(model, SIZE, tmp_path / "model.tflite", method="onnx2tf", quantization="fp16",
                                nhwc=False)
    report = tflite.validate_tflite(path, model, _images(2), atol=5e-2)
    assert report["passed"], report
    assert report["input"]["layout"] == "NCHW" and report["input"]["dtype"] == "float32"
    assert "prototype_similarity" not in report["outputs"]


@needs_onnx2tf
@needs_quantizer
@pytest.mark.parametrize("quantization", ["fp16", "dynamic_int8"])
def test_onnx2tf_quantized_runs(quantization, onnx2tf_fp32, tmp_path):
    model, protos, fp32 = onnx2tf_fp32("vit")
    q = tflite.quantize_tflite(fp32, tmp_path / f"{quantization}.tflite", quantization)
    assert q.stat().st_size < fp32.stat().st_size
    report = tflite.validate_tflite(q, model, _images(), protos)
    assert report["passed"] and report["input"]["dtype"] == "float32", report
    assert all(np.isfinite(o["max_abs_diff"]) for o in report["outputs"].values())
    bench = tflite.benchmark_tflite(q, warmup=1, iters=3, threads=1, precision=quantization)
    assert bench["backend"] == "tflite" and bench["batch_size"] == 1 and bench["median_ms"] > 0
    assert bench["iters"] == 3 and bench["precision"] == quantization


@needs_onnx2tf
def test_investigation_script_smoke(tmp_path):
    spec = importlib.util.spec_from_file_location("investigate_tflite", PROJECT_ROOT / "scripts/investigate_tflite.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out = tmp_path / "report.json"
    argv = ["--config", "configs/dinov3_convnext_tiny.yaml", "--methods", "litert_torch", "onnx2tf",
            "--precisions", "fp32", "fp16", "--num-images", "2", "--num-species", str(NUM_SPECIES),
            "--warmup", "1", "--iters", "2", "--threads", "1", "--work-dir", str(tmp_path / "work"),
            "--out", str(out)]
    for item in _overrides("convnext"):
        argv += ["--set", item]
    report = script.main(argv)
    assert json.loads(out.read_text(encoding="utf-8"))["generated_by"] == "scripts/investigate_tflite.py"
    results = report["results"]
    by_key = {(r["method"], r["precision"], r["quantizer"]): r for r in results}
    fp32 = by_key[("onnx2tf", "fp32", None)]
    assert fp32["status"] == "ok" and fp32["size_mb"] > 0 and fp32["latency"]["median_ms"] > 0
    assert fp32["top1_agreement"] == 1.0 and fp32["all_finite"] and fp32["input"]["layout"] == "NHWC"
    assert set(fp32["max_abs_diff"]) == set(tflite.OUTPUT_NAMES)
    assert {o["maps_to"] for o in fp32["outputs"]} == set(tflite.OUTPUT_NAMES)
    env = report["environment"]
    assert env["packages"]["onnx2tf"] == AVAILABLE["packages"]["onnx2tf"] and "returncode" in env["pip_check"]
    assert any(r.startswith("onnx") for r in env["requirements"]["onnx2tf"])
    if not AVAILABLE["methods"]["litert_torch"]:  # recorded as failed, onnx2tf used as the fallback
        assert by_key[("litert_torch", "fp32", None)]["status"] == "failed"
        assert by_key[("litert_torch", "fp32", None)]["error"]
    statuses = {r["status"] for r in results}
    assert statuses <= {"ok", "failed", "skipped"}
    assert report["backbones"]["convnext_tiny.dinov3_lvd1689m"]["pretrained"] is False
    work_files = [p.name for p in (tmp_path / "work").rglob("*")]
    assert not [n for n in work_files if "onnx2tf_onnxsim" in n or n.startswith("schema")]  # by-products removed
