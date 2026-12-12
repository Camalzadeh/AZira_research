"""Size / latency benchmarking on a tiny random-init model (CPU only, tiny iteration counts)."""
from __future__ import annotations

import onnxruntime
import pytest
import torch

from pest_engine.config import PROJECT_ROOT, load_config
from pest_engine.evaluation.benchmark import (benchmark_onnx, benchmark_torch, file_size_mb, parameter_counts,
                                              run_benchmark, state_dict_size_mb)
from pest_engine.export.onnx_export import export_onnx
from pest_engine.export.quantize import quantize_dynamic_int8
from pest_engine.models.recognizer import build_model
from pest_engine.utils import load_json, save_json

SIZE = 64
LATENCY_KEYS = {"backend", "device", "batch_size", "precision", "median_ms", "p90_ms", "mean_ms", "images_per_s"}


@pytest.fixture(scope="module")
def model():
    cfg = load_config(PROJECT_ROOT / "configs" / "dinov3_vits16.yaml", [
        "model.backbone.pretrained=false", "model.backbone.allow_random_init=true",
        "model.backbone.kwargs={depth: 2, embed_dim: 48, num_heads: 2}", f"data.input_size={SIZE}"])
    torch.manual_seed(0)
    return build_model(cfg["model"], cfg["data"], 3)[0].eval()


@pytest.fixture(scope="module")
def onnx_files(model, tmp_path_factory):
    out = tmp_path_factory.mktemp("export")
    fp32 = export_onnx(model, out / "model.onnx", SIZE)
    return {"fp32": fp32, "int8": quantize_dynamic_int8(fp32, out / "model_int8.onnx")}


def _check_latency(res: dict, backend: str, batch_size: int, precision: str) -> None:
    assert LATENCY_KEYS <= set(res)
    assert (res["backend"], res["device"], res["batch_size"], res["precision"]) == (backend, "cpu", batch_size, precision)
    assert 0 < res["median_ms"] <= res["p90_ms"] and res["mean_ms"] > 0
    assert res["images_per_s"] == pytest.approx(batch_size * 1000.0 / res["median_ms"])


def test_parameter_counts(model):
    counts = parameter_counts(model)
    assert counts["total"] == counts["backbone"] + counts["heads"] == counts["trainable"]
    assert counts["heads"] == sum(p.numel() for m in model.head_modules() for p in m.parameters())
    for p in model.backbone.parameters():
        p.requires_grad_(False)
    try:
        assert parameter_counts(model)["trainable"] == counts["heads"]
    finally:
        for p in model.backbone.parameters():
            p.requires_grad_(True)


def test_sizes(model, tmp_path):
    f = tmp_path / "blob.bin"
    f.write_bytes(b"\0" * 2**20)
    assert file_size_mb(f) == 1.0
    assert file_size_mb(tmp_path / "missing.bin") is None and file_size_mb(None) is None
    size = state_dict_size_mb(model)
    assert size >= parameter_counts(model)["total"] * 4 / 2**20
    torch.save(model.state_dict(), tmp_path / "sd.pt")
    assert size == pytest.approx(file_size_mb(tmp_path / "sd.pt"), rel=0.05)


def test_benchmark_torch_restores_state(model):
    threads = torch.get_num_threads()
    model.train()
    model.backbone.eval()  # per-module modes (e.g. frozen backbone) must survive the benchmark
    res = benchmark_torch(model, SIZE, "cpu", batch_size=2, warmup=1, iters=3, threads=1)
    _check_latency(res, "pytorch", 2, "fp32")
    assert res["iters"] == 3 and res["threads"] == 1
    assert model.training and not model.backbone.training and torch.get_num_threads() == threads
    model.eval()
    _check_latency(benchmark_torch(model, SIZE, "cpu", 1, 1, 2, amp_dtype="bfloat16"), "pytorch", 1, "amp_bf16")


def test_benchmark_onnx(onnx_files, model, tmp_path):
    _check_latency(benchmark_onnx(onnx_files["fp32"], SIZE, 2, warmup=1, iters=3, threads=1), "onnxruntime", 2, "fp32")
    # precision label defaults to the quantization metadata written by export.quantize
    _check_latency(benchmark_onnx(onnx_files["int8"], SIZE, 1, warmup=1, iters=2), "onnxruntime", 1, "dynamic_int8")
    fixed = export_onnx(model, tmp_path / "bs1.onnx", SIZE, dynamic_batch=False)
    with pytest.raises(ValueError, match="fixed batch"):
        benchmark_onnx(fixed, SIZE, 2, warmup=0, iters=1)


def test_run_benchmark_structure(model, onnx_files, tmp_path, monkeypatch):
    # keep the test on CPU on any machine (also with onnxruntime-gpu installed) and exercise the skip paths
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: ["CPUExecutionProvider"])
    ckpt = tmp_path / "model.pt"
    torch.save(model.state_dict(), ckpt)
    cfg = {"devices": ["cpu", "cuda"], "batch_sizes": [1, 2], "warmup": 1, "iters": 2, "cpu_threads": 1}
    result = run_benchmark(model, SIZE, cfg, checkpoint_path=ckpt, onnx_paths=onnx_files)

    assert set(result) >= {"params", "size_mb", "latency", "environment"}
    assert set(result["params"]) >= {"total", "backbone", "heads"}
    sizes = result["size_mb"]
    assert set(sizes) == {"checkpoint", "state_dict_fp32", "onnx", "onnx_int8"}
    assert all(v > 0 for v in sizes.values())
    combos = {(r["backend"], r["device"], r["batch_size"], r["precision"]) for r in result["latency"]}
    assert combos == {("pytorch", "cpu", b, "fp32") for b in (1, 2)} | {
        ("onnxruntime", "cpu", b, p) for b in (1, 2) for p in ("fp32", "int8")}
    assert all(LATENCY_KEYS <= set(r) for r in result["latency"])
    assert {(s["backend"], s["device"]) for s in result["skipped"]} == {("pytorch", "cuda"), ("onnxruntime", "cuda")}
    assert result["environment"]["onnxruntime"] and "torch" in result["environment"]
    save_json(result, tmp_path / "benchmark.json")
    assert load_json(tmp_path / "benchmark.json")["size_mb"]["onnx_int8"] == pytest.approx(sizes["onnx_int8"])
