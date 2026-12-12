"""ONNX export of the deployment graph (recognizer + optional prototype similarity) and validation.

The exported model has one input ``images`` [B, 3, H, W] float32 (already resized, center-cropped
and normalized exactly like the evaluation transform) and the outputs listed in OUTPUT_NAMES.
Export uses the dynamo-based exporter: the legacy TorchScript exporter fails on the DINOv3 ViT
(RoPE / SDPA). ONNX Runtime is the reference runtime for validation.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import get_logger

log = get_logger("export")

INPUT_NAME = "images"
OUTPUT_NAMES = ("embedding", "presence_logit", "species_logits", "prototype_similarity")


class ExportWrapper(nn.Module):
    """Recognizer -> (embedding, presence_logit, species_logits[, prototype_similarity]).

    prototype_similarity [B, C] = cosine between the L2-normalized embedding and each
    (L2-normalized) class prototype; it is omitted when `prototypes` is None.
    """

    def __init__(self, model: nn.Module, prototypes: np.ndarray | torch.Tensor | None = None):
        super().__init__()
        self.model = model
        protos = None
        if prototypes is not None:
            if isinstance(prototypes, torch.Tensor):  # may live on the GPU; np.asarray would fail
                protos = prototypes.detach().to("cpu", torch.float32)
            else:
                protos = torch.as_tensor(np.asarray(prototypes), dtype=torch.float32)
            emb_dim = getattr(model, "embedding_dim", protos.shape[-1])
            if protos.ndim != 2 or protos.shape[1] != emb_dim:
                raise ValueError(f"prototypes must be [C, {emb_dim}], got {tuple(protos.shape)}")
            protos = F.normalize(protos, dim=-1).to(next(model.parameters()).device)
        self.register_buffer("prototypes", protos)
        self.output_names = OUTPUT_NAMES if protos is not None else OUTPUT_NAMES[:3]

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.model(images)
        emb = out["embedding"]
        result = (emb, out["presence_logit"], out["species_logits"])
        if self.prototypes is not None:
            result += (F.normalize(emb, dim=-1) @ self.prototypes.t(),)
        return result


def image_hw(input_size: int | tuple[int, int] | list[int]) -> tuple[int, int]:
    """(H, W) from an int or a (..., H, W) sequence."""
    if isinstance(input_size, (tuple, list)):
        return int(input_size[-2]), int(input_size[-1])
    return int(input_size), int(input_size)


def train_flags(model: nn.Module) -> list[tuple[nn.Module, bool]]:
    """Per-module training flags (model.train(x) alone would lose e.g. a frozen backbone kept in eval)."""
    return [(m, m.training) for m in model.modules()]


def restore_train_flags(flags: list[tuple[nn.Module, bool]]) -> None:
    for module, training in flags:
        module.training = training


def _json_default(obj: Any) -> Any:
    """numpy / torch values (scalars, arrays) -> plain Python for json.dumps; anything else -> str."""
    return obj.tolist() if hasattr(obj, "tolist") else str(obj)


def _cpu_wrapper(model: nn.Module, prototypes) -> ExportWrapper:
    """ExportWrapper in eval mode on CPU (a copy if the model lives elsewhere; the caller's model is untouched)."""
    if next(model.parameters()).device.type != "cpu":
        model = copy.deepcopy(model).cpu()
    return ExportWrapper(model, prototypes).eval()


def export_onnx(model: nn.Module, out_path: str | Path, input_size: int | tuple[int, int],
                prototypes: np.ndarray | torch.Tensor | None = None, opset: int = 18,
                dynamic_batch: bool = True, metadata: dict[str, Any] | None = None) -> Path:
    """Export to a single-file ONNX model (no external data). Returns the written path.

    `metadata` is stored in metadata_props; non-string values are JSON-encoded (e.g. class names,
    preprocessing). The input/output layout is always recorded as well.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = image_hw(input_size)
    flags = train_flags(model)
    wrapper = _cpu_wrapper(model, prototypes)
    # batch 2 avoids 0/1 specialization of the dynamic dim; own generator leaves the global RNG alone
    example = torch.randn(2 if dynamic_batch else 1, 3, h, w, generator=torch.Generator().manual_seed(0))
    dynamic_shapes = ({0: torch.export.Dim("batch", min=1)},) if dynamic_batch else None
    try:
        with torch.no_grad():
            program = torch.onnx.export(
                wrapper, (example,), dynamo=True, opset_version=opset, input_names=[INPUT_NAME],
                output_names=list(wrapper.output_names), dynamic_shapes=dynamic_shapes, verbose=False)
    finally:
        restore_train_flags(flags)

    import onnx

    proto = program.model_proto
    props = {"input_name": INPUT_NAME, "input_layout": "NCHW", "input_size": [h, w],
             "dynamic_batch": dynamic_batch, "output_names": list(wrapper.output_names),
             **(metadata or {})}
    onnx.helper.set_model_props(proto, {str(k): v if isinstance(v, str) else json.dumps(v, default=_json_default)
                                        for k, v in props.items()})
    onnx.save_model(proto, str(out_path), save_as_external_data=False)
    onnx.checker.check_model(str(out_path))
    log.info("Exported ONNX (opset %d, outputs %s) -> %s (%.1f MiB)", opset, ", ".join(wrapper.output_names),
             out_path, out_path.stat().st_size / 2**20)
    return out_path


def read_metadata(onnx_path: str | Path) -> dict[str, str]:
    """metadata_props of an ONNX file as a plain dict of strings."""
    import onnx

    return {p.key: p.value for p in onnx.load(str(onnx_path), load_external_data=False).metadata_props}


def onnx_session(path: str | Path, providers: list[str] | None = None, threads: int | None = None):
    """ONNX Runtime session; CPU provider unless `providers` is given. threads = intra-op threads."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if threads:
        opts.intra_op_num_threads = int(threads)
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers or ["CPUExecutionProvider"])


def run_onnx(session, images: np.ndarray | torch.Tensor) -> dict[str, np.ndarray]:
    """Run a session on a batch; a model exported with a fixed batch size is run in chunks of that size."""
    if isinstance(images, torch.Tensor):
        images = images.detach().cpu().numpy()
    images = np.ascontiguousarray(images, dtype=np.float32)
    inp = session.get_inputs()[0]
    names = [o.name for o in session.get_outputs()]
    fixed = inp.shape[0] if isinstance(inp.shape[0], int) else None
    if fixed is None or fixed == len(images):
        return dict(zip(names, session.run(names, {inp.name: images})))
    if len(images) % fixed:
        raise ValueError(f"ONNX model has a fixed batch size {fixed}; got {len(images)} images")
    chunks = [session.run(names, {inp.name: images[i:i + fixed]}) for i in range(0, len(images), fixed)]
    return {n: np.concatenate([c[j] for c in chunks]) for j, n in enumerate(names)}


def torch_outputs(model: nn.Module, prototypes, images: torch.Tensor) -> dict[str, np.ndarray]:
    """Reference outputs of the export graph computed with PyTorch (fp32, CPU, eval mode)."""
    flags = train_flags(model)
    wrapper = _cpu_wrapper(model, prototypes)
    try:
        with torch.inference_mode():
            outs = wrapper(images.detach().float().cpu())
    finally:
        restore_train_flags(flags)
    return {n: o.numpy() for n, o in zip(wrapper.output_names, outs)}


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity of two [N, D] arrays (float64)."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)


def validate_onnx(onnx_path: str | Path, model: nn.Module, prototypes, images: torch.Tensor,
                  atol: float = 1e-3) -> dict:
    """Compare ONNX Runtime (CPU) with PyTorch on `images` (full batch and the first image alone).

    passed = every output present with the right shape, finite, and max abs diff <= atol in both runs.
    """
    ref = torch_outputs(model, prototypes, images)
    session = onnx_session(onnx_path)
    got = run_onnx(session, images)
    got1 = run_onnx(session, images[:1])
    outputs, ok = {}, True
    for name, r in ref.items():
        shapes = (getattr(got.get(name), "shape", None), getattr(got1.get(name), "shape", None))
        if shapes != (r.shape, r[:1].shape):  # also catches a batch-1 output that would only broadcast
            outputs[name] = {"error": f"missing or shape (batch N, batch 1) {shapes} != {(r.shape, r[:1].shape)}"}
            ok = False
            continue
        diff = np.abs(got[name].astype(np.float64) - r)
        diff1 = float(np.abs(got1[name].astype(np.float64) - r[:1]).max())
        outputs[name] = {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
                         "batch1_max_abs_diff": diff1}
        ok &= bool(np.isfinite(got[name]).all() and np.isfinite(got1[name]).all()
                   and diff.max() <= atol and diff1 <= atol)
    report = {"onnx_path": str(onnx_path), "num_images": int(len(images)), "atol": float(atol), "outputs": outputs}
    if "embedding" in got and got["embedding"].shape == ref["embedding"].shape:
        report["embedding_cosine_min"] = float(cosine_rows(got["embedding"], ref["embedding"]).min())
    if "species_logits" in got and got["species_logits"].shape == ref["species_logits"].shape:
        report["species_argmax_agreement"] = float(
            (got["species_logits"].argmax(1) == ref["species_logits"].argmax(1)).mean())
        report["batch1_species_argmax_agreement"] = float(
            (got1["species_logits"].argmax(1) == ref["species_logits"][:1].argmax(1)).mean())
    report["passed"] = bool(ok)
    (log.info if ok else log.warning)("ONNX validation %s (%d images, atol %g): %s", "passed" if ok else "FAILED",
                                      len(images), atol, {k: v.get("max_abs_diff") for k, v in outputs.items()})
    return report
