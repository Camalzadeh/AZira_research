"""PyTorch -> TFLite (LiteRT) export for the mobile app, validation against PyTorch and CPU latency.

Conversion methods (all produce the deployment graph of export/onnx_export.py: one image input and
the outputs embedding, presence_logit, species_logits[, prototype_similarity]):
  onnx2tf       dynamo ONNX export -> onnx2tf "flatbuffer_direct" backend (writes the .tflite itself).
                The only method that works on Windows (default; export.py uses it with fp16 weights).
  litert_torch  PyTorch -> LiteRT directly with litert-torch (formerly ai-edge-torch). Experimental:
                not installable on Windows, never executed (docs/mobile_deployment.md).
  onnx2tf_tf    dynamo ONNX export -> onnx2tf "tf_converter" backend (TF graph + TFLiteConverter).
                Experimental: failed for both backbones in the investigation.
Quantization: "fp16" (float16 weights) or "dynamic_int8" (int8 weights, activations quantized on
the fly). quantizer="litert_quantizer" post-processes the float32 .tflite with Google's LiteRT
quantizer (litert-quantizer, formerly ai-edge-quantizer); quantizer="native" uses the converter's
own option (litert-torch quant recipes / onnx2tf's float16 and dynamic-range outputs; onnx2tf's files
fail on the LiteRT runtime, investigation only).

Every converter is optional and imported lazily, so the main environment works without TF.
TFLite models have a fixed batch size of 1; with nhwc=True the input is [1, H, W, 3] (the usual
layout of mobile image buffers), otherwise [1, 3, H, W]. Preprocessing (resize, center crop,
mean/std normalization) is NOT part of the graph: the app must apply it.
"""
from __future__ import annotations

import contextlib
import copy
import importlib.metadata
import importlib.util
import io
import os
import random
import re
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..evaluation.benchmark import _result, _time_ms
from ..utils import get_logger
from .onnx_export import INPUT_NAME, OUTPUT_NAMES, ExportWrapper, cosine_rows, export_onnx, image_hw, torch_outputs

log = get_logger("tflite")

METHODS = ("litert_torch", "onnx2tf", "onnx2tf_tf")
QUANTIZATIONS = (None, "fp16", "dynamic_int8")
QUANTIZERS = ("litert_quantizer", "native")
ONNX2TF_BACKENDS = {"onnx2tf": "flatbuffer_direct", "onnx2tf_tf": "tf_converter"}
# onnx2tf output file suffix per precision
_ONNX2TF_FILES = {"fp32": "float32", "fp16": "float16", "dynamic_int8": "dynamic_range_quant"}
# import name -> distribution name (versions reported by tflite_converters_available)
PACKAGES = {
    "litert_torch": "litert-torch", "ai_edge_torch": "ai-edge-torch", "onnx2tf": "onnx2tf",
    "tensorflow": "tensorflow", "tf_keras": "tf-keras", "ai_edge_litert": "ai-edge-litert",
    "litert_quantizer": "litert-quantizer", "ai_edge_quantizer": "ai-edge-quantizer",
    "onnx": "onnx", "onnxruntime": "onnxruntime", "onnxsim": "onnxsim",
}


def _version(module: str, dist: str) -> str | None:
    if importlib.util.find_spec(module) is None:
        return None
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def tflite_converters_available() -> dict:
    """Installed converter / runtime packages (found without importing them) and usable methods."""
    v = {m: _version(m, d) for m, d in PACKAGES.items()}
    return {
        "packages": v,
        "methods": {
            "litert_torch": bool(v["litert_torch"] or v["ai_edge_torch"]),
            "onnx2tf": bool(v["onnx2tf"] and v["onnx"]),
            "onnx2tf_tf": bool(v["onnx2tf"] and v["onnx"] and v["tensorflow"] and v["tf_keras"]),
        },
        "quantizer": bool(v["litert_quantizer"] or v["ai_edge_quantizer"]),
        "interpreter": "ai_edge_litert" if v["ai_edge_litert"] else ("tensorflow" if v["tensorflow"] else None),
    }


def _import_first(names: tuple[str, ...], hint: str):
    for name in names:
        if importlib.util.find_spec(name) is not None:
            return importlib.import_module(name)
    raise ImportError(f"None of {', '.join(names)} is installed in {sys.executable}. {hint}")


def _check_args(method: str, quantization: str | None, quantizer: str) -> None:
    if method not in METHODS:
        raise ValueError(f"Unknown TFLite method '{method}'; choose from {METHODS}")
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"Unknown quantization '{quantization}'; choose from {QUANTIZATIONS}")
    if quantizer not in QUANTIZERS:
        raise ValueError(f"Unknown quantizer '{quantizer}'; choose from {QUANTIZERS}")


def _wrapper(model: nn.Module, prototypes) -> ExportWrapper:
    """ExportWrapper in eval mode on CPU, on a copy so the caller's model keeps its mode and device."""
    return ExportWrapper(copy.deepcopy(model).cpu(), prototypes).eval()


@contextlib.contextmanager
def _captured_output(buffer: io.StringIO):
    """Silence converter prints / progress bars (kept in `buffer` for error messages)."""
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        yield


def _tail(buffer: io.StringIO, lines: int = 15) -> str:
    text = [ln.rstrip() for ln in re.sub(r"\x1b\[[0-9;]*m", "", buffer.getvalue()).splitlines() if ln.strip()]
    return "\n".join(text[-lines:])


@contextlib.contextmanager
def _isolated_process_state(scripts_on_path: bool = False):
    """Undo the process-wide side effects of the converters: onnx2tf sets CUDA_VISIBLE_DEVICES=-1,
    seeds Python's and NumPy's global RNGs and silences all warnings; importing TensorFlow changes the
    warnings filters and Python's RNG. Environment variables, warnings filters and both RNG states are
    restored afterwards. scripts_on_path: put this interpreter's Scripts/bin folder on PATH (onnx2tf
    calls the `onnxsim` CLI)."""
    saved_env = dict(os.environ)
    py_rng, np_rng = random.getstate(), np.random.get_state()
    if scripts_on_path:
        os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + saved_env.get("PATH", "")
    try:
        with warnings.catch_warnings():
            yield
    finally:  # only touch changed variables (no clear(): other threads may read the environment)
        for key in set(os.environ) - set(saved_env):
            del os.environ[key]
        for key, value in saved_env.items():
            if os.environ.get(key) != value:
                os.environ[key] = value
        random.setstate(py_rng)
        np.random.set_state(np_rng)


# ----------------------------------------------------------------------------------------------
# Converters
# ----------------------------------------------------------------------------------------------
def convert_litert_torch(model: nn.Module, input_size: int | tuple[int, int], out_path: str | Path,
                         prototypes=None, quantization: str | None = None, nhwc: bool = True) -> Path:
    """PyTorch -> .tflite with litert-torch; quantization uses its quant recipes (fp16 / dynamic int8)."""
    h, w = image_hw(input_size)
    module: nn.Module = _wrapper(model, prototypes)
    sample = torch.randn(1, 3, h, w, generator=torch.Generator().manual_seed(0))  # leaves the global RNG alone
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with _isolated_process_state():
        lt = _import_first(("litert_torch", "ai_edge_torch"),
                           "Install litert-torch (its dependency litert-converter has no Windows wheels as of 0.11.1).")
        if nhwc:
            module = lt.to_channel_last_io(module, args=[0]).eval()
            sample = sample.permute(0, 2, 3, 1).contiguous()
        quant_config = None
        if quantization:
            recipes = importlib.import_module(f"{lt.__name__}.generative.quantize.quant_recipes")
            if quantization == "fp16":
                quant_config = recipes.full_fp16_recipe()
            else:  # renamed from full_int8_dynamic_recipe in litert-torch
                quant_config = getattr(recipes, "full_dynamic_recipe", None) or recipes.full_int8_dynamic_recipe
                quant_config = quant_config()
        with torch.no_grad():
            edge_model = lt.convert(module, (sample,), quant_config=quant_config)
        edge_model.export(str(out_path))
    return out_path


def convert_onnx2tf(onnx_path: str | Path, out_dir: str | Path, backend: str = "flatbuffer_direct",
                    nhwc: bool = True, native_dynamic_int8: bool = False) -> dict[str, Path]:
    """ONNX -> .tflite files with onnx2tf. Returns {precision: path} for fp32, fp16 (always written by
    onnx2tf) and dynamic_int8 (if requested). The ONNX file is copied first: onnx2tf rewrites its input."""
    if importlib.util.find_spec("onnx2tf") is None:
        raise ImportError(f"onnx2tf is not installed in {sys.executable}. "
                          "Install it in the TFLite environment (docs/mobile_deployment.md).")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = out_dir / "model.onnx"
    shutil.copyfile(onnx_path, src)
    kwargs = dict(input_onnx_file_path=str(src), output_folder_path=str(out_dir), tflite_backend=backend,
                  output_dynamic_range_quantized_tflite=native_dynamic_int8, non_verbose=True,
                  copy_onnx_input_output_names_to_tflite=backend != "flatbuffer_direct")
    if not nhwc:
        kwargs["keep_ncw_or_nchw_or_ncdhw_input_names"] = [INPUT_NAME]
    buffer = io.StringIO()
    with _isolated_process_state(scripts_on_path=True), _captured_output(buffer):
        onnx2tf = importlib.import_module("onnx2tf")
        try:
            onnx2tf.convert(**kwargs)
        except SystemExit as exc:  # onnx2tf calls sys.exit(1) on some conversion errors
            raise RuntimeError(f"onnx2tf ({backend}) exited with code {exc.code}:\n{_tail(buffer)}") from None
        except Exception as exc:
            raise RuntimeError(f"onnx2tf ({backend}) failed: {type(exc).__name__}: {exc}\n{_tail(buffer)}") from exc
        finally:  # tool by-products: onnxsim staging copies of the weights (model.onnx is self-contained)
            for pattern in (".model.onnx.onnx2tf_onnxsim_*", "schema.fbs", "schema_generated.py"):
                for leftover in out_dir.glob(pattern):
                    leftover.unlink(missing_ok=True)
    if "Failed to optimize the onnx file" in buffer.getvalue():
        log.warning("onnx2tf: onnxsim optimization failed, converted the unsimplified graph")
    files = {p: out_dir / f"model_{suffix}.tflite" for p, suffix in _ONNX2TF_FILES.items()}
    found = {p: f for p, f in files.items() if f.is_file()}
    if "fp32" not in found:
        raise RuntimeError(f"onnx2tf ({backend}) wrote no float32 model:\n{_tail(buffer)}")
    return found


def quantize_tflite(float_tflite: str | Path, out_path: str | Path, quantization: str) -> Path:
    """Post-training quantization of a float32 .tflite with the LiteRT quantizer.

    fp16: weight-only float16 (FLOAT_CASTING, float32 compute and I/O); dynamic_int8: channel-wise int8
    weights, float32 activations quantized on the fly (recipe dynamic_wi8_afp32).
    """
    if quantization not in ("fp16", "dynamic_int8"):
        raise ValueError(f"quantization must be fp16 or dynamic_int8, got {quantization!r}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    with _isolated_process_state(), _captured_output(buffer):
        pkg = _import_first(("litert_quantizer", "ai_edge_quantizer"), "Install litert-quantizer.").__name__
        am, qt, qz, rc, rmgr = (importlib.import_module(f"{pkg}.{m}") for m in
                                ("algorithm_manager", "qtyping", "quantizer", "recipe", "recipe_manager"))
        if quantization == "fp16":
            manager = rmgr.RecipeManager()
            manager.add_weight_only_config(regex=".*", operation_name=qt.TFLOperationName.ALL_SUPPORTED,
                                           num_bits=16, algorithm_key=am.AlgorithmName.FLOAT_CASTING)
            recipe = manager.get_quantization_recipe()
        else:
            recipe = rc.dynamic_wi8_afp32()
        result = qz.Quantizer(str(float_tflite), recipe).quantize()
        result.export_model(str(out_path), overwrite=True)
    return out_path


def export_tflite(model: nn.Module, input_size: int | tuple[int, int], out_path: str | Path,
                  prototypes=None, method: str = "onnx2tf", quantization: str | None = None, *,
                  quantizer: str = "litert_quantizer", nhwc: bool = True, opset: int = 18) -> Path:
    """Export the deployment graph to a single .tflite file (batch 1). See the module docstring.

    Raises ImportError when the converter is not installed and RuntimeError when it fails.
    """
    _check_args(method, quantization, quantizer)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    native = quantization if quantizer == "native" else None
    with tempfile.TemporaryDirectory(prefix="tflite_", ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        if method == "litert_torch":
            src = convert_litert_torch(model, input_size, tmp / "model.tflite", prototypes, native, nhwc)
        else:
            onnx_path = export_onnx(model, tmp / "model.onnx", input_size, prototypes, opset=opset, dynamic_batch=False)
            files = convert_onnx2tf(onnx_path, tmp / "onnx2tf", ONNX2TF_BACKENDS[method], nhwc,
                                    native_dynamic_int8=native == "dynamic_int8")
            if (native or "fp32") not in files:
                raise RuntimeError(f"onnx2tf wrote no {native} model")
            src = files[native or "fp32"]
        if quantization and not native:
            quantize_tflite(src, out_path, quantization)
        else:
            shutil.copyfile(src, out_path)
    log.info("Exported TFLite (%s, %s, %s) -> %s (%.1f MiB)", method, quantization or "fp32",
             quantizer if quantization else "-", out_path, out_path.stat().st_size / 2**20)
    return out_path


# ----------------------------------------------------------------------------------------------
# Runtime: interpreter, validation, latency
# ----------------------------------------------------------------------------------------------
def _interpreter_class():
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        if importlib.util.find_spec("tensorflow") is None:
            raise ImportError("No TFLite runtime: install ai-edge-litert (or tensorflow)") from None
        with _isolated_process_state():
            import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    return Interpreter


def tflite_interpreter(path: str | Path, threads: int | None = None):
    """LiteRT interpreter (ai_edge_litert, else tf.lite) with tensors allocated (CPU, XNNPACK)."""
    interpreter = _interpreter_class()(model_path=str(path), num_threads=threads)
    interpreter.allocate_tensors()
    return interpreter


def analyze_tflite(path: str | Path) -> dict:
    """Operator histogram of a .tflite model and, if TensorFlow is installed, its static GPU-delegate
    compatibility check (tf.lite.experimental.Analyzer; runtime support on the phone may still differ)."""
    ops: dict[str, int] = {}
    # not allocated, so the graph is not yet rewritten by the default XNNPACK delegate;
    # _get_ops_details is private but the only API for the op list
    for d in _interpreter_class()(model_path=str(path))._get_ops_details():
        ops[d["op_name"]] = ops.get(d["op_name"], 0) + 1
    report = {"ops": dict(sorted(ops.items())), "gpu_delegate_check": None}
    if importlib.util.find_spec("tensorflow") is not None:
        buffer = io.StringIO()
        with _isolated_process_state(), contextlib.redirect_stdout(buffer):
            import tensorflow as tf

            tf.lite.experimental.Analyzer.analyze(model_path=str(path), gpu_compatibility=True)
        text = buffer.getvalue()
        report["gpu_delegate_check"] = {
            "compatible": "looks compatible with GPU delegate" in text,
            "warnings": [ln.strip() for ln in text.splitlines() if "GPU COMPATIBILITY WARNING" in ln][:20],
            "tool": f"tf.lite.experimental.Analyzer (tensorflow {tf.__version__})"}
    return report


def _is_nhwc(shape) -> bool:
    return len(shape) == 4 and int(shape[-1]) == 3 and int(shape[1]) != 3


def input_spec(interpreter) -> dict:
    d = interpreter.get_input_details()[0]
    return {"name": d["name"], "shape": [int(s) for s in d["shape"]], "dtype": np.dtype(d["dtype"]).name,
            "layout": "NHWC" if _is_nhwc(d["shape"]) else "NCHW"}


def output_spec(interpreter) -> list[dict]:
    """Output tensors in interpreter order: TFLite name, shape, dtype and the OUTPUT_NAMES entry it maps to."""
    details = interpreter.get_output_details()
    names, _ = output_names(details)
    return [{"name": d["name"], "maps_to": n, "shape": [int(s) for s in d["shape"]], "dtype": np.dtype(d["dtype"]).name}
            for d, n in zip(details, names)]


def output_names(details: list[dict]) -> tuple[list[str], str]:
    """Map TFLite output tensors to OUTPUT_NAMES -> (names in `details` order, how they were matched).

    by_name: names kept by the converter; by_index: numbered names (output_0, Identity_1, ...) in the
    order of the PyTorch outputs; positional: fallback in tensor order (check the diffs).
    """
    raw = [d["name"] for d in details]
    if set(raw) <= set(OUTPUT_NAMES):
        return raw, "by_name"
    idx = []
    for name in raw:
        m = re.search(r"[_:](\d+)$", name)
        idx.append(int(m.group(1)) if m else 0)
    if sorted(idx) == list(range(len(raw))) and len(raw) <= len(OUTPUT_NAMES):
        return [OUTPUT_NAMES[i] for i in idx], "by_index"
    return list(OUTPUT_NAMES[:len(raw)]), "positional"


def run_tflite(interpreter, images: np.ndarray | torch.Tensor) -> dict[str, np.ndarray]:
    """Run NCHW float images (normalized like the eval transform) through the interpreter, in chunks of
    the model's fixed batch size; layout and dtype (e.g. float16 input) are adapted. Outputs float32."""
    if isinstance(images, torch.Tensor):
        images = images.detach().cpu().numpy()
    images = np.asarray(images, dtype=np.float32)
    inp = interpreter.get_input_details()[0]
    if not np.issubdtype(np.dtype(inp["dtype"]), np.floating):
        raise ValueError(f"Integer-input models are not supported here (input dtype {np.dtype(inp['dtype']).name})")
    if _is_nhwc(inp["shape"]):
        images = images.transpose(0, 2, 3, 1)
    batch = max(int(inp["shape"][0]), 1)
    if len(images) % batch:
        raise ValueError(f"TFLite model has a fixed batch size {batch}; got {len(images)} images")
    details = interpreter.get_output_details()
    names, _ = output_names(details)
    chunks: dict[str, list[np.ndarray]] = {n: [] for n in names}
    for i in range(0, len(images), batch):
        interpreter.set_tensor(inp["index"], np.ascontiguousarray(images[i:i + batch], dtype=inp["dtype"]))
        interpreter.invoke()
        for name, d in zip(names, details):
            chunks[name].append(interpreter.get_tensor(d["index"]).astype(np.float32))
    return {n: np.concatenate(c) for n, c in chunks.items()}


def validate_tflite(tflite_path: str | Path, model: nn.Module, images: torch.Tensor, prototypes=None,
                    atol: float | None = None, threads: int | None = None) -> dict:
    """Compare a .tflite model with PyTorch (fp32, CPU) on `images` [N, 3, H, W] (normalized).

    Reports the input / output tensor specs, max/mean abs diff per output, species top-1 agreement and
    min embedding cosine. passed = every reference output present and finite (and max abs diff <= atol
    when given).
    """
    ref = torch_outputs(model, prototypes, images)
    interpreter = tflite_interpreter(tflite_path, threads)
    got = run_tflite(interpreter, images)
    outputs, ok = {}, True
    for name, r in ref.items():
        g = got.get(name)
        if g is None or g.size != r.size:
            outputs[name] = {"error": f"missing or size {None if g is None else g.shape} != {r.shape}"}
            ok = False
            continue
        g = g.reshape(r.shape)
        diff = np.abs(g.astype(np.float64) - r)
        finite = bool(np.isfinite(g).all())
        outputs[name] = {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()), "finite": finite}
        ok &= finite and (atol is None or float(diff.max()) <= atol)
        got[name] = g
    report = {"tflite_path": str(tflite_path), "num_images": int(len(images)), "input": input_spec(interpreter),
              "output_tensors": output_spec(interpreter),
              "output_mapping": output_names(interpreter.get_output_details())[1], "outputs": outputs,
              "atol": atol}
    if "error" not in outputs.get("species_logits", {"error": 1}):
        report["top1_agreement"] = float((got["species_logits"].argmax(1) == ref["species_logits"].argmax(1)).mean())
    if "error" not in outputs.get("embedding", {"error": 1}):
        report["embedding_cosine_min"] = float(cosine_rows(got["embedding"], ref["embedding"]).min())
    report["passed"] = bool(ok)
    return report


def benchmark_tflite(tflite_path: str | Path, warmup: int = 5, iters: int = 20, threads: int | None = None,
                     precision: str | None = None) -> dict:
    """CPU latency of one interpreter call (set input, invoke, read outputs) on a fixed random input.

    Same keys as the latency entries of benchmark.json (backend "tflite"). Desktop CPU numbers only
    compare variants with each other; on-device latency must be measured on the phones.
    """
    interpreter = tflite_interpreter(tflite_path, threads)
    inp = interpreter.get_input_details()[0]
    outs = interpreter.get_output_details()
    x = np.random.default_rng(0).standard_normal(inp["shape"]).astype(inp["dtype"])

    def step() -> None:
        interpreter.set_tensor(inp["index"], x)
        interpreter.invoke()
        for d in outs:
            interpreter.get_tensor(d["index"])

    return _result("tflite", "cpu", int(inp["shape"][0]), precision or "unknown", _time_ms(step, warmup, iters),
                   threads=threads)
