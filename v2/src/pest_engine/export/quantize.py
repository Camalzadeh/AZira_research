"""ONNX Runtime INT8 quantization of the exported model and numerical comparison with fp32.

- dynamic: int8 weights, activations quantized on the fly (no calibration data needed). Only
  MatMul / Gemm by default: ONNX Runtime's CPU ConvInteger kernel is slow (ConvNeXt depthwise convs
  became much slower than fp32 in a local check), and Linear layers hold most of the weights anyway.
- static: QDQ format, int8 activations calibrated (MinMax) on real validation images; Conv / MatMul /
  Gemm by default.
LayerNorm, Softmax, GELU and everything computed from the `embedding` output (presence / species
heads, prototype similarity) stay in float: negligible compute, and they feed the decision thresholds
calibrated in fp32. Metadata of the input model is carried over and `quantization` is added to it.
`mlp_down_projection_nodes` finds the GELU-fed MLP down projections, which can be kept in float too
(DINOv3's large MLP activations dominate the int8 error of the ViT).
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quant_pre_process, quantize_dynamic, quantize_static)

from ..utils import get_logger
from .onnx_export import INPUT_NAME, OUTPUT_NAMES, cosine_rows

log = get_logger("quantize")

DYNAMIC_OP_TYPES = ("MatMul", "Gemm")
STATIC_OP_TYPES = ("Conv", "MatMul", "Gemm")


def _preprocess(onnx_in: Path, out: Path) -> Path:
    """quant_pre_process (shape inference + graph optimization). Symbolic shape inference fails on the
    dynamic-batch Expand nodes of the exported graphs, so retry without it; if preprocessing still
    fails, the raw model is quantized."""
    for kwargs in ({}, {"skip_symbolic_shape": True}):
        try:
            quant_pre_process(str(onnx_in), str(out), **kwargs)
            log.info("quant_pre_process done%s", " (without symbolic shape inference)" if kwargs else "")
            return out
        except Exception as exc:  # the ORT tooling raises assorted errors on unsupported patterns
            log.info("quant_pre_process%s failed: %s: %s", " (no symbolic shapes)" if kwargs else "",
                     type(exc).__name__, exc)
    log.info("Skipping quant_pre_process; quantizing the exported model directly")
    return onnx_in


def float_head_nodes(onnx_path: str | Path, tensor: str = OUTPUT_NAMES[0]) -> list[str]:
    """Names of the MatMul / Gemm nodes computed from `tensor` (default: the embedding output),
    i.e. the presence / species heads and the prototype similarity, which are kept in float."""
    nodes = list(onnx.load(str(onnx_path), load_external_data=False).graph.node)
    consumers: dict[str, list[int]] = {}
    for i, node in enumerate(nodes):
        for name in node.input:
            consumers.setdefault(name, []).append(i)
    seen, todo = set(), [tensor]
    while todo:
        for i in consumers.get(todo.pop(), []):
            if i not in seen:
                seen.add(i)
                todo.extend(nodes[i].output)
    return [nodes[i].name for i in sorted(seen) if nodes[i].name and nodes[i].op_type in ("MatMul", "Gemm")]


# activation ops of transformer / ConvNeXt MLPs (exported GELU = x * 0.5 * (1 + erf(x / sqrt 2)))
_GELU_LIKE_OPS = ("Erf", "Tanh", "Gelu", "FastGelu", "BiasGelu", "QuickGelu", "Sigmoid")
_ELEMENTWISE_OPS = ("Mul", "Add", "Sub", "Div", "Pow", "Cast")


def mlp_down_projection_nodes(onnx_path: str | Path, max_depth: int = 4) -> list[str]:
    """Names of the MatMul / Gemm nodes whose activation input comes out of a GELU-like activation:
    the MLP down projections (fc2) of every ViT / ConvNeXt block.

    Derived from the graph, never from dynamo's generated node names: a MatMul / Gemm with exactly one
    constant (initializer) operand whose other operand is produced by a Gelu-type op, or by a short
    chain of element-wise ops (Mul / Add / Div ...) that contains Erf / Tanh / Sigmoid. DINOv3's very
    large MLP activations make per-tensor int8 activation quantization of these MatMuls inaccurate,
    so export keeps them in float (export.int8_keep_mlp_down_proj_float).
    """
    graph = onnx.load(str(onnx_path), load_external_data=False).graph
    constants = {i.name for i in graph.initializer}
    constants |= {o for n in graph.node if n.op_type == "Constant" for o in n.output}
    producer = {o: n for n in graph.node for o in n.output}

    def gelu_like(tensor: str) -> bool:
        frontier = [(tensor, 0)]
        while frontier:
            name, depth = frontier.pop()
            node = producer.get(name)
            if node is None or depth > max_depth:
                continue
            if node.op_type in _GELU_LIKE_OPS:
                return True
            if node.op_type in _ELEMENTWISE_OPS:
                frontier += [(x, depth + 1) for x in node.input if x and x not in constants]
        return False

    names = []
    for node in graph.node:
        if node.op_type not in ("MatMul", "Gemm") or not node.name:
            continue
        a, b = node.input[0], node.input[1]
        if (b in constants) == (a in constants):  # need exactly one weight operand
            continue
        if gelu_like(a if b in constants else b):
            names.append(node.name)
    return names


def _excluded(src: Path, nodes_to_exclude: Iterable[str]) -> list[str]:
    names = sorted(set(float_head_nodes(src)) | set(nodes_to_exclude))
    log.info("Kept in float: %s", ", ".join(names) or "-")
    # dynamic quantization first rewrites Gemm as MatMul (+ Add) named "<gemm name>_MatMul"
    return names + [f"{n}_MatMul" for n in names]


def _finalize(onnx_in: Path, onnx_out: Path, kind: str) -> Path:
    """Copy metadata_props of the fp32 model and record the quantization kind."""
    props = {p.key: p.value for p in onnx.load(str(onnx_in), load_external_data=False).metadata_props}
    model = onnx.load(str(onnx_out))
    props.update({p.key: p.value for p in model.metadata_props}, quantization=kind)
    onnx.helper.set_model_props(model, props)
    onnx.save_model(model, str(onnx_out), save_as_external_data=False)
    log.info("Wrote %s model -> %s (%.1f MiB)", kind, onnx_out, onnx_out.stat().st_size / 2**20)
    return onnx_out


def quantize_dynamic_int8(onnx_in: str | Path, onnx_out: str | Path,
                          op_types: Iterable[str] = DYNAMIC_OP_TYPES, nodes_to_exclude: Iterable[str] = ()) -> Path:
    """Dynamic INT8 quantization (int8 weights, per-tensor). Returns the output path.

    nodes_to_exclude: extra node names (of the exported graph) kept in float, on top of the heads."""
    onnx_in, onnx_out = Path(onnx_in), Path(onnx_out)
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        src = _preprocess(onnx_in, Path(tmp) / "preprocessed.onnx")
        quantize_dynamic(src, onnx_out, op_types_to_quantize=list(op_types), weight_type=QuantType.QInt8,
                         nodes_to_exclude=_excluded(src, nodes_to_exclude))
    return _finalize(onnx_in, onnx_out, "dynamic_int8")


class _ArrayReader(CalibrationDataReader):
    """Calibration batches of `batch_size` images from an array."""

    def __init__(self, images: np.ndarray, batch_size: int):
        self._batches = iter([{INPUT_NAME: images[i:i + batch_size]} for i in range(0, len(images), batch_size)])

    def get_next(self) -> dict | None:
        return next(self._batches, None)


def _fixed_batch(onnx_path: Path) -> int | None:
    dim = onnx.load(str(onnx_path), load_external_data=False).graph.input[0].type.tensor_type.shape.dim[0]
    return int(dim.dim_value) if dim.HasField("dim_value") else None


def quantize_static_int8(onnx_in: str | Path, onnx_out: str | Path, calibration_images: np.ndarray,
                         per_channel: bool = True, op_types: Iterable[str] = STATIC_OP_TYPES,
                         batch_size: int = 8, nodes_to_exclude: Iterable[str] = ()) -> Path:
    """Static INT8 (QDQ, int8 activations + weights, MinMax calibration on `calibration_images`
    [N, 3, H, W], preprocessed exactly like the model input). Returns the output path.
    nodes_to_exclude: as in quantize_dynamic_int8."""
    onnx_in, onnx_out = Path(onnx_in), Path(onnx_out)
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    images = np.ascontiguousarray(calibration_images, dtype=np.float32)
    if images.ndim != 4 or len(images) == 0:
        raise ValueError(f"calibration_images must be a non-empty [N, 3, H, W] array, got {images.shape}")
    reader = _ArrayReader(images, _fixed_batch(onnx_in) or batch_size)  # fixed-batch export: batch 1
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        src = _preprocess(onnx_in, Path(tmp) / "preprocessed.onnx")
        quantize_static(src, onnx_out, reader, quant_format=QuantFormat.QDQ, op_types_to_quantize=list(op_types),
                        per_channel=per_channel, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=_excluded(src, nodes_to_exclude))
    log.info("Static INT8 calibrated on %d images (per_channel=%s)", len(images), per_channel)
    return _finalize(onnx_in, onnx_out, "static_int8_qdq")


def compare_outputs(ref: dict[str, np.ndarray], test: dict[str, np.ndarray]) -> dict:
    """Agreement of a quantized (test) model with the fp32 reference on the same images."""
    r, t = ref["species_logits"].astype(np.float64), test["species_logits"].astype(np.float64)
    logit_diff = np.abs(r - t)
    cos = cosine_rows(ref["embedding"], test["embedding"])
    out = {
        "num_images": int(len(r)),
        "species_top1_agreement": float((r.argmax(1) == t.argmax(1)).mean()),
        "species_logits_max_abs_diff": float(logit_diff.max()),
        "species_logits_mean_abs_diff": float(logit_diff.mean()),
        "embedding_cosine_mean": float(cos.mean()),
        "embedding_cosine_min": float(cos.min()),
        "presence_logit_max_abs_diff": float(np.abs(ref["presence_logit"].astype(np.float64)
                                                    - test["presence_logit"]).max()),
    }
    if "prototype_similarity" in ref and "prototype_similarity" in test:
        out["prototype_similarity_max_abs_diff"] = float(
            np.abs(ref["prototype_similarity"].astype(np.float64) - test["prototype_similarity"]).max())
    return out
