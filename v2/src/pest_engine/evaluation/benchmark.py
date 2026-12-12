"""Model size and inference latency (PyTorch eager, ONNX Runtime) in the benchmark.json structure.

Latency is wall-clock time of one forward pass on a fixed random batch (preprocessing excluded),
measured with time.perf_counter after `warmup` untimed passes; CUDA is synchronized around every
timed pass. images_per_s = batch_size / median latency. Sizes are in MiB (2**20 bytes).
"""
from __future__ import annotations

import io
import os
import platform
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import torch
import torch.nn as nn

from ..export.onnx_export import image_hw, onnx_session, restore_train_flags, train_flags
from ..utils import count_parameters, environment_info, get_logger

log = get_logger("benchmark")

_AMP_DTYPES = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "float16": torch.float16, "fp16": torch.float16}
_PRECISION = {torch.bfloat16: "amp_bf16", torch.float16: "amp_fp16"}


def parameter_counts(model: nn.Module) -> dict:
    """Parameters of the whole recognizer, its backbone, its heads (neck + presence + species)."""
    return {
        "total": count_parameters(model),
        "backbone": count_parameters(model.backbone),
        "heads": sum(count_parameters(m) for m in model.head_modules()),
        "trainable": count_parameters(model, trainable_only=True),
    }


def file_size_mb(path: str | Path | None) -> float | None:
    return Path(path).stat().st_size / 2**20 if path and Path(path).is_file() else None


def state_dict_size_mb(model: nn.Module) -> float:
    """Size of torch.save(model.state_dict()) without writing to disk."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 2**20


def _time_ms(fn: Callable[[], object], warmup: int, iters: int, sync: Callable[[], None] = lambda: None) -> list[float]:
    for _ in range(warmup):
        fn()
    sync()
    times = []
    for _ in range(max(int(iters), 1)):
        t0 = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - t0) * 1e3)
    return times


def _result(backend: str, device: str, batch_size: int, precision: str, times_ms: list[float], **extra) -> dict:
    t = np.asarray(times_ms)
    median = float(np.median(t))
    res = {"backend": backend, "device": device, "batch_size": int(batch_size), "precision": precision,
           "median_ms": median, "p90_ms": float(np.percentile(t, 90)), "mean_ms": float(t.mean()),
           "images_per_s": batch_size * 1e3 / median if median > 0 else None, "iters": len(t), **extra}
    log.info("%s %s bs=%d %s: median %.2f ms, p90 %.2f ms, %.1f img/s", backend, device, batch_size, precision,
             median, res["p90_ms"], res["images_per_s"] or 0.0)
    return res


@contextmanager
def _bench_mode(model: nn.Module, device: torch.device, threads: int | None) -> Iterator[None]:
    """Model in eval mode on `device` (and torch CPU threads) for the duration; restored afterwards."""
    orig_device, flags, orig_threads = next(model.parameters()).device, train_flags(model), torch.get_num_threads()
    if threads:
        torch.set_num_threads(int(threads))
    model.to(device).eval()
    try:
        yield
    finally:
        model.to(orig_device)
        restore_train_flags(flags)
        torch.set_num_threads(orig_threads)


def benchmark_torch(model: nn.Module, input_size: int | tuple[int, int], device: str | torch.device = "cpu",
                    batch_size: int = 1, warmup: int = 10, iters: int = 50,
                    amp_dtype: str | torch.dtype | None = None, threads: int | None = None) -> dict:
    """Latency of model(images) in eager PyTorch; amp_dtype (bfloat16 / float16) enables autocast."""
    device = torch.device(device)
    dtype = _AMP_DTYPES[amp_dtype] if isinstance(amp_dtype, str) else amp_dtype
    h, w = image_hw(input_size)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    with _bench_mode(model, device, threads):
        x = torch.randn(batch_size, 3, h, w, generator=torch.Generator().manual_seed(0)).to(device)
        with torch.inference_mode(), torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            times = _time_ms(lambda: model(x), warmup, iters, sync)
        used_threads = torch.get_num_threads() if device.type == "cpu" else None
    return _result("pytorch", device.type, batch_size, _PRECISION.get(dtype, "fp32"), times, threads=used_threads)


def benchmark_onnx(onnx_path: str | Path, input_size: int | tuple[int, int], batch_size: int = 1,
                   warmup: int = 10, iters: int = 50, threads: int | None = None,
                   providers: list[str] | None = None, precision: str | None = None) -> dict:
    """Latency of an ONNX Runtime session (CPU unless `providers` says otherwise).

    precision defaults to the model's `quantization` metadata (written by export.quantize) or fp32.
    """
    session = onnx_session(onnx_path, providers, threads)
    inp = session.get_inputs()[0]
    if isinstance(inp.shape[0], int) and inp.shape[0] != batch_size:
        raise ValueError(f"{onnx_path} has a fixed batch size {inp.shape[0]}, cannot run batch {batch_size}")
    h, w = image_hw(input_size)
    x = np.random.default_rng(0).standard_normal((batch_size, 3, h, w), dtype=np.float32)
    times = _time_ms(lambda: session.run(None, {inp.name: x}), warmup, iters)
    device = "cuda" if session.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
    precision = precision or session.get_modelmeta().custom_metadata_map.get("quantization", "fp32")
    return _result("onnxruntime", device, batch_size, precision, times, threads=threads)


def _environment() -> dict:
    env = environment_info()
    env.update(cpu=platform.processor() or platform.machine(), cpu_count=os.cpu_count(),
               torch_threads=torch.get_num_threads())
    try:
        import onnx
        import onnxruntime as ort
        env.update(onnx=onnx.__version__, onnxruntime=ort.__version__, ort_providers=ort.get_available_providers())
    except ImportError:
        env.update(onnx=None, onnxruntime=None, ort_providers=[])
    return env


def _size_key(label: str) -> str:
    return "onnx" if label in ("fp32", "onnx") else f"onnx_{label}"


def run_benchmark(model: nn.Module, input_size: int | tuple[int, int], bench_cfg: dict,
                  checkpoint_path: str | Path | None = None,
                  onnx_paths: dict[str, str | Path] | None = None) -> dict:
    """Sizes + latency grid (devices x batch sizes, PyTorch fp32 and every ONNX file) -> benchmark.json dict.

    bench_cfg = the `benchmark` config section. onnx_paths maps a precision label to a file, by
    convention {"fp32": export/model.onnx, "int8": export/model_int8.onnx}; size keys become
    "onnx" for fp32 and "onnx_<label>" otherwise. CUDA runs are skipped (and listed) when unavailable.
    """
    devices = [str(d) for d in bench_cfg.get("devices") or ["cpu"]]
    batch_sizes = [int(b) for b in bench_cfg.get("batch_sizes") or [1]]
    warmup, iters = int(bench_cfg.get("warmup", 10)), int(bench_cfg.get("iters", 50))
    cpu_threads = bench_cfg.get("cpu_threads")
    onnx_paths = {label: Path(p) for label, p in (onnx_paths or {}).items() if p is not None}
    latency, skipped = [], []

    def skip(backend: str, device: str, reason: str, **extra) -> None:
        log.warning("Skipping %s on %s: %s", backend, device, reason)
        skipped.append({"backend": backend, "device": device, "reason": reason, **extra})

    for dev in devices:
        is_cuda = torch.device(dev).type == "cuda"
        if is_cuda and not torch.cuda.is_available():
            skip("pytorch", dev, "CUDA not available")
            continue
        for bs in batch_sizes:
            latency.append(benchmark_torch(model, input_size, dev, bs, warmup, iters,
                                           threads=None if is_cuda else cpu_threads))

    if onnx_paths:
        import onnxruntime as ort

        for dev in devices:
            is_cuda = torch.device(dev).type == "cuda"
            if is_cuda and "CUDAExecutionProvider" not in ort.get_available_providers():
                skip("onnxruntime", dev, "CUDAExecutionProvider not available")
                continue
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if is_cuda else ["CPUExecutionProvider"]
            for label, path in onnx_paths.items():
                for bs in batch_sizes:
                    try:
                        res = benchmark_onnx(path, input_size, bs, warmup, iters, None if is_cuda else cpu_threads,
                                             providers, precision=label)
                    except ValueError as exc:  # fixed-batch export
                        skip("onnxruntime", dev, str(exc), precision=label, batch_size=bs)
                        continue
                    if res["device"] != torch.device(dev).type:
                        skip("onnxruntime", dev, "CUDAExecutionProvider failed to initialize", precision=label)
                        break
                    latency.append(res)

    sizes = {"checkpoint": file_size_mb(checkpoint_path), "state_dict_fp32": state_dict_size_mb(model),
             "onnx": None, "onnx_int8": None}
    sizes.update({_size_key(label): file_size_mb(p) for label, p in onnx_paths.items()})
    return {
        "params": parameter_counts(model),
        "size_mb": sizes,
        "latency": latency,
        "skipped": skipped,
        "settings": {"input_size": list(image_hw(input_size)), "devices": devices, "batch_sizes": batch_sizes,
                     "warmup": warmup, "iters": iters, "cpu_threads": cpu_threads,
                     "input": "random normal batch (preprocessing excluded)"},
        "environment": _environment(),
    }
