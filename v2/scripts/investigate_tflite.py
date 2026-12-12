"""Investigate PyTorch -> TFLite (LiteRT) conversion of the deployment model for the mobile app.

For every backbone config the recognizer is built with the pinned pretrained backbone (neck and heads
randomly initialised: enough to test conversion and numerics), then every method (litert_torch,
onnx2tf, onnx2tf_tf) x precision (fp32, fp16, dynamic_int8; quantizer litert_quantizer and/or
native) is converted, its file size measured, its outputs compared with PyTorch on random normalized
images and its latency measured with the LiteRT CPU interpreter. PyTorch and ONNX Runtime CPU
latencies of the same graph are recorded as a desktop reference. Failures are recorded, not raised.

By default a method only runs if every earlier method failed (litert_torch first, onnx2tf as the
fallback); --all-methods runs them all. Run it in the separate TFLite environment, e.g.
  d:/azira-pest/.venv-tflite/Scripts/python.exe scripts/investigate_tflite.py --all-methods --probe-pip litert-torch
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402
import importlib.metadata  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pest_engine.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from pest_engine.evaluation.benchmark import (  # noqa: E402
    benchmark_onnx, benchmark_torch, file_size_mb, parameter_counts)
from pest_engine.export import tflite  # noqa: E402
from pest_engine.export.onnx_export import ExportWrapper, export_onnx  # noqa: E402
from pest_engine.models.recognizer import build_model  # noqa: E402
from pest_engine.utils import (  # noqa: E402
    environment_info, get_logger, save_json, seed_everything, setup_logging, today)

log = get_logger("investigate_tflite")

DEFAULT_CONFIGS = ["configs/dinov3_vits16.yaml", "configs/dinov3_convnext_tiny.yaml"]
PRECISIONS = ("fp32", "fp16", "dynamic_int8")
# distributions whose installed versions are recorded in environment.packages
ENV_PACKAGES = ("numpy", "torch", "torchvision", "timm", "onnx", "onnxruntime", "onnxscript", "onnx-ir", "onnxsim",
                "onnx2tf", "sng4onnx", "sne4onnx", "tensorflow", "tf-keras", "ai-edge-litert", "litert-quantizer",
                "flatbuffers", "ml-dtypes", "protobuf", "psutil", "tqdm", "pillow", "matplotlib", "pytest",
                "scikit-learn", "scipy", "PyYAML")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", action="append", help="model config (repeatable; default: both DINOv3 configs)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override (all configs)")
    p.add_argument("--methods", nargs="+", default=list(tflite.METHODS), choices=tflite.METHODS)
    p.add_argument("--all-methods", action="store_true", help="run every method, not only the fallbacks")
    p.add_argument("--precisions", nargs="+", default=list(PRECISIONS), choices=PRECISIONS)
    p.add_argument("--quantizers", nargs="+", default=list(tflite.QUANTIZERS), choices=tflite.QUANTIZERS)
    p.add_argument("--nchw", action="store_true", help="keep the NCHW input layout (default NHWC)")
    p.add_argument("--no-prototypes", action="store_true", help="export without the prototype_similarity output")
    p.add_argument("--num-species", type=int, default=15)
    p.add_argument("--num-images", type=int, default=8, help="random normalized images for the comparison")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--threads", type=int, default=4, help="CPU threads for every runtime")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--probe-pip", action="append", default=[], metavar="PACKAGE",
                   help="record the output of `pip install --dry-run PACKAGE` (installability evidence)")
    p.add_argument("--work-dir", default=None,
                   help="where .tflite/.onnx files go (default runs/<today>_tflite_investigation)")
    p.add_argument("--out", default="reports/tflite_investigation.json")
    return p.parse_args(argv)


def _error(exc: BaseException, limit: int = 3000) -> str:
    text = f"{type(exc).__name__}: {exc}".strip()
    return text if len(text) <= limit else text[:limit] + " ...[truncated]"


def _rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def probe_pip(package: str) -> dict:
    """`pip install --dry-run` in this interpreter: exit code and the tail of its output."""
    cmd = [sys.executable, "-m", "pip", "install", "--dry-run", "--disable-pip-version-check", package]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except Exception as exc:  # pip missing, timeout ...
        return {"command": " ".join(cmd[1:]), "installable": False, "error": _error(exc)}
    lines = [ln.rstrip() for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()]
    return {"command": "python " + " ".join(cmd[1:]), "returncode": proc.returncode,
            "installable": proc.returncode == 0, "output_tail": lines[-25:]}


def package_versions() -> dict:
    """Installed versions (None = not installed) of ENV_PACKAGES."""
    out = {}
    for dist in ENV_PACKAGES:
        try:
            out[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            out[dist] = None
    return out


def requirements(dist: str) -> list[str] | None:
    """Declared requirements of an installed distribution (e.g. onnx2tf's exact pins)."""
    try:
        return importlib.metadata.requires(dist) or []
    except importlib.metadata.PackageNotFoundError:
        return None


def pip_check() -> dict:
    """`pip check` of this interpreter: dependency mismatches (onnx2tf is installed with --no-deps)."""
    cmd = [sys.executable, "-m", "pip", "check", "--disable-pip-version-check"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except Exception as exc:
        return {"error": _error(exc)}
    lines = [ln.rstrip() for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()]
    return {"returncode": proc.returncode, "output": lines}


def normalized_images(n: int, dc: dict, seed: int) -> torch.Tensor:
    """Uniform random pixels in [0, 1] normalized with the backbone mean/std, [N, 3, S, S]."""
    s = dc["input_size"]
    pixels = np.random.default_rng(seed).random((n, 3, s, s), dtype=np.float32)
    mean = np.asarray(dc["mean"], np.float32).reshape(1, 3, 1, 1)
    std = np.asarray(dc["std"], np.float32).reshape(1, 3, 1, 1)
    return torch.from_numpy((pixels - mean) / std)


def _evaluate(entry: dict, path: Path, model, images, protos, args) -> None:
    """Size, numerical agreement with PyTorch and interpreter latency of one .tflite file (in place)."""
    entry.update(path=_rel(path), size_mb=file_size_mb(path))
    entry["stage"] = "load"  # interpreter creation + tensor allocation
    interpreter = tflite.tflite_interpreter(path, args.threads)
    entry.update(input=tflite.input_spec(interpreter), outputs=tflite.output_spec(interpreter))
    del interpreter
    entry["stage"] = "analyze"
    entry["analysis"] = tflite.analyze_tflite(path)
    entry["stage"] = "validate"
    v = tflite.validate_tflite(path, model, images, protos, threads=args.threads)
    entry.update(input=v["input"], output_mapping=v["output_mapping"], all_finite=v["passed"],
                 max_abs_diff={k: o.get("max_abs_diff") for k, o in v["outputs"].items()},
                 mean_abs_diff={k: o.get("mean_abs_diff") for k, o in v["outputs"].items()},
                 output_errors={k: o["error"] for k, o in v["outputs"].items() if "error" in o} or None,
                 top1_agreement=v.get("top1_agreement"), embedding_cosine_min=v.get("embedding_cosine_min"))
    entry["stage"] = "benchmark"
    entry["latency"] = tflite.benchmark_tflite(path, args.warmup, args.iters, args.threads, entry["precision"])
    entry.update(status="ok", stage=None)


def run_method(method: str, backbone: str, model, size: int, protos, images, onnx_info: dict,
               args, out_dir: Path) -> list[dict]:
    """Convert once to float32, derive the quantized variants, evaluate each one."""
    nhwc = not args.nchw
    variants = [("fp32", None)] * ("fp32" in args.precisions) + [
        (p, q) for p in args.precisions if p != "fp32" for q in args.quantizers]
    native_int8 = "dynamic_int8" in args.precisions and "native" in args.quantizers
    entries = [{"backbone": backbone, "method": method, "precision": p, "quantizer": q, "status": "failed",
                "stage": "convert", "error": None} for p, q in variants]
    t0 = time.perf_counter()
    try:
        if method == "litert_torch":
            native = {}
            fp32 = tflite.convert_litert_torch(model, size, out_dir / "model_float32.tflite", protos, None, nhwc)
        else:
            if not onnx_info.get("path"):
                raise RuntimeError(f"ONNX export failed: {onnx_info.get('error')}")
            native = tflite.convert_onnx2tf(PROJECT_ROOT / onnx_info["path"], out_dir, tflite.ONNX2TF_BACKENDS[method],
                                            nhwc, native_dynamic_int8=native_int8)
            fp32 = native["fp32"]
    except Exception as exc:
        log.warning("%s / %s: conversion failed: %s", backbone, method, _error(exc, 300))
        pointer = f"{method} conversion failed (see the {entries[0]['precision']} entry)" if entries else ""
        for i, e in enumerate(entries):  # every variant derives from this conversion: full text once
            e["error"] = _error(exc) if i == 0 else pointer
        return entries
    convert_s = time.perf_counter() - t0
    for entry in entries:
        precision, quantizer = entry["precision"], entry["quantizer"]
        entry["convert_seconds"] = convert_s if precision == "fp32" or quantizer == "native" else None
        try:
            entry["stage"] = "quantize"
            t0 = time.perf_counter()
            if precision == "fp32":
                path = fp32
            elif quantizer == "litert_quantizer":
                path = tflite.quantize_tflite(fp32, out_dir / f"model_{precision}_litert_quantizer.tflite", precision)
                entry["quantize_seconds"] = time.perf_counter() - t0
            elif method == "litert_torch":
                path = tflite.convert_litert_torch(model, size, out_dir / f"model_{precision}_native.tflite", protos,
                                                   precision, nhwc)
                entry["convert_seconds"] = time.perf_counter() - t0
            elif precision in native:
                path = native[precision]
            else:
                raise RuntimeError(f"{method} wrote no {precision} model")
            _evaluate(entry, path, model, images, protos, args)
        except Exception as exc:
            entry["error"] = _error(exc)
        log.info("%s / %s / %s / %s: %s%s", backbone, method, precision, quantizer or "-", entry["status"],
                 f" ({entry['stage']}: {entry['error'][:200]})" if entry["error"] else "")
    return entries


def investigate_backbone(cfg_path: str, args, work_dir: Path) -> tuple[dict, list[dict]]:
    cfg = load_config(resolve_path(cfg_path), args.set)
    seed_everything(args.seed)
    model, info = build_model(cfg["model"], cfg["data"], num_species=args.num_species, load_weights=True)
    model.eval()
    dc, name = info["data_config"], cfg["model"]["backbone"]["name"]
    size = dc["input_size"]
    rng = np.random.default_rng(args.seed)
    protos = None if args.no_prototypes else rng.standard_normal(
        (args.num_species, model.embedding_dim)).astype(np.float32)
    images = normalized_images(args.num_images, dc, args.seed + 1)
    out_dir = work_dir / name.replace("/", "_")
    b = info["backbone"]
    meta = {"name": name, "config": cfg_path, "pretrained": b["pretrained"], "hf_repo": b["hf_repo"],
            "revision": b["revision"], "sha256": b["sha256"], "num_features": b["num_features"], "data_config": dc,
            "num_species": args.num_species, "embedding_dim": model.embedding_dim, "params": parameter_counts(model),
            "prototypes": protos is not None, "heads": "random init (conversion test only)",
            "reference_latency": [  # the exported graph (incl. prototype similarity) in eager PyTorch
                benchmark_torch(ExportWrapper(model, protos), size, "cpu", 1, args.warmup, args.iters,
                                threads=args.threads)]}
    onnx_info: dict = {}
    if any(m in tflite.ONNX2TF_BACKENDS for m in args.methods):
        t0 = time.perf_counter()
        try:
            path = export_onnx(model, out_dir / "model.onnx", size, protos, opset=cfg["export"]["opset"],
                               dynamic_batch=False)
            onnx_info = {"path": _rel(path), "size_mb": file_size_mb(path), "seconds": time.perf_counter() - t0,
                         "opset": cfg["export"]["opset"]}
            meta["reference_latency"].append(
                benchmark_onnx(path, size, 1, args.warmup, args.iters, threads=args.threads, precision="fp32"))
        except Exception as exc:
            onnx_info = {"path": None, "error": _error(exc)}
            log.warning("%s: ONNX export failed: %s", name, _error(exc, 300))
    meta["onnx_export"] = onnx_info

    results: list[dict] = []
    for method in args.methods:
        earlier_ok = [r["method"] for r in results if r["precision"] == "fp32" and r["status"] == "ok"]
        if earlier_ok and not args.all_methods:
            results.append({"backbone": name, "method": method, "precision": None, "quantizer": None,
                            "status": "skipped", "stage": None,
                            "error": f"not run: {earlier_ok[0]} succeeded (use --all-methods)"})
            continue
        log.info("%s: converting with %s", name, method)
        results += run_method(method, name, model, size, protos, images, onnx_info, args, out_dir / method)
    return meta, results


def _fmt(v, spec: str) -> str:
    return "n/a" if v is None else format(v, spec)


def summary_markdown(results: list[dict]) -> str:
    """Markdown table of all results (numbers straight from the result entries)."""
    rows = ["| backbone | method | precision | quantizer | status | size MiB | max abs diff species logits "
            "| max abs diff embedding | top-1 agreement | CPU median ms |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        diff = r.get("max_abs_diff") or {}
        lat = (r.get("latency") or {}).get("median_ms")
        status = r["status"] if r["status"] != "failed" else f"failed ({r.get('stage')})"
        rows.append(f"| {r['backbone']} | {r['method']} | {r['precision'] or '-'} | {r['quantizer'] or '-'} | {status} "
                    f"| {_fmt(r.get('size_mb'), '.1f')} | {_fmt(diff.get('species_logits'), '.2e')} "
                    f"| {_fmt(diff.get('embedding'), '.2e')} | {_fmt(r.get('top1_agreement'), '.3f')} "
                    f"| {_fmt(lat, '.1f')} |")
    return "\n".join(rows)


def main(argv=None) -> dict:
    args = parse_args(argv)
    setup_logging()
    work_dir = resolve_path(args.work_dir or f"runs/{today()}_tflite_investigation")
    work_dir.mkdir(parents=True, exist_ok=True)
    env = {**environment_info(), "executable": sys.executable, "cpu": platform.processor() or platform.machine(),
           "cpu_count": os.cpu_count(), "packages": package_versions(),
           "requirements": {"onnx2tf": requirements("onnx2tf")}, "pip_check": pip_check()}
    report = {"generated_by": "scripts/investigate_tflite.py", "argv": sys.argv[1:] if argv is None else list(argv),
              "environment": env, "converters": tflite.tflite_converters_available(),
              "install_probes": {pkg: probe_pip(pkg) for pkg in args.probe_pip},
              "settings": {k: v for k, v in vars(args).items() if k not in ("probe_pip",)},
              "work_dir": _rel(work_dir), "backbones": {}, "results": []}
    for cfg_path in args.config or DEFAULT_CONFIGS:
        try:
            meta, results = investigate_backbone(cfg_path, args, work_dir)
        except Exception as exc:  # e.g. pretrained weights unavailable
            log.error("%s: %s", cfg_path, _error(exc, 500))
            report["backbones"][cfg_path] = {"config": cfg_path, "error": _error(exc)}
            continue
        report["backbones"][meta["name"]] = meta
        report["results"] += results
    report["summary_markdown"] = summary_markdown(report["results"])
    out = resolve_path(args.out)
    save_json(report, out)
    log.info("Results:\n%s", report["summary_markdown"])
    log.info("Wrote %s", out)
    return report


if __name__ == "__main__":
    main()
