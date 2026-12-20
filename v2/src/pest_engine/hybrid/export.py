"""Export a calibrated hybrid run for the phone.

<run>/export/
    encoder.onnx              image tower only: images [B,3,H,W] -> L2-normalised embedding [B,D]
    encoder_fp32.tflite       (optional, onnx2tf)  /  encoder_fp16.tflite (litert-quantizer, weight-only)
    gallery.bin               float16 [n_gallery, D] row-major, labels in gallery_labels.bin (int32)
    text.bin                  float16 [U, D] one text embedding per universe species
    deployment_config.json    preprocessing, universe, fusion, thresholds, decision order, quality,
                              presence probe weights; everything the app needs besides the three files

The app reproduces fusion.py + decision.py on top of the embedding (a few dot products and a softmax).
New species: append rows to text.bin (text only) or photos to gallery.bin; recalibrate when possible.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..data.transforms import eval_preprocessing
from ..export.onnx_export import INPUT_NAME
from ..utils import get_logger, now_iso, resolve_device, save_json, sha256_file
from .decision import HYBRID_DECISION_ORDER
from .encoder import load_encoder
from .steps import load_hybrid_run

log = get_logger("hybrid.export")

OUTPUT_NAME = "embedding"


class _ImageTower(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)


def export_encoder_onnx(encoder, out_path: Path, opset: int = 18) -> Path:
    import onnx

    size = int(encoder.data_cfg["input_size"])
    model = _ImageTower(encoder).cpu().eval()
    example = torch.randn(2, 3, size, size, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        program = torch.onnx.export(model, (example,), dynamo=True, opset_version=opset, input_names=[INPUT_NAME],
                                    output_names=[OUTPUT_NAME],
                                    dynamic_shapes=({0: torch.export.Dim("batch", min=1)},), verbose=False)
    onnx.save_model(program.model_proto, str(out_path), save_as_external_data=False)
    onnx.checker.check_model(str(out_path))
    return out_path


def _check_onnx(onnx_path: Path, encoder, n: int = 4) -> float:
    """Min cosine between torch and ONNX Runtime embeddings on random inputs."""
    import onnxruntime as ort

    size = int(encoder.data_cfg["input_size"])
    x = torch.randn(n, 3, size, size, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ref = encoder.cpu()(x).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {INPUT_NAME: x.numpy()})[0]
    return float(np.min(np.sum(ref * got, axis=1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1))))


def export_run(run_dir: str | Path, tflite: bool = False, device: str = "cpu") -> dict:
    run = load_hybrid_run(run_dir)
    calib = run.calibration()
    cfg = run.cfg
    out = run.run_dir / "export"
    out.mkdir(parents=True, exist_ok=True)
    dtype = np.float16 if cfg["export"].get("bank_dtype", "float16") == "float16" else np.float32

    encoder = load_encoder(cfg["encoder"], resolve_device(device))
    onnx_path = export_encoder_onnx(encoder, out / "encoder.onnx", int(cfg["export"].get("opset", 18)))
    min_cos = _check_onnx(onnx_path, encoder)
    log.info("ONNX vs torch: min cosine %.6f", min_cos)
    files = {"encoder_onnx": onnx_path}
    if tflite:
        from ..export.tflite import convert_onnx2tf, quantize_tflite

        found = convert_onnx2tf(onnx_path, out / "tflite")
        files["encoder_fp32_tflite"] = found["fp32"]
        files["encoder_fp16_tflite"] = quantize_tflite(found["fp32"], out / "encoder_fp16.tflite", "fp16")

    run.gallery.embeddings.astype(dtype).tofile(out / "gallery.bin")
    run.gallery.labels.astype(np.int32).tofile(out / "gallery_labels.bin")
    run.text_embeddings.astype(dtype).tofile(out / "text.bin")
    files.update(gallery=out / "gallery.bin", gallery_labels=out / "gallery_labels.bin", text=out / "text.bin")

    d = int(run.text_embeddings.shape[1])
    pres = calib.get("presence") or {}
    config = {
        "kind": "hybrid", "created": now_iso(), "encoder": encoder.meta,
        "input": {"name": INPUT_NAME, "layout": "NCHW (ONNX) / NHWC (onnx2tf TFLite)",
                  "preprocessing": eval_preprocessing(encoder.data_cfg)},
        "output": {"name": OUTPUT_NAME, "dim": d, "normalised": True},
        "banks": {"dtype": np.dtype(dtype).name, "gallery": {"file": "gallery.bin", "rows": int(len(run.gallery.labels)),
                                                              "labels_file": "gallery_labels.bin"},
                  "text": {"file": "text.bin", "rows": int(len(run.text_embeddings))}},
        "universe": {"names": run.universe.names, "has_gallery": run.universe.has_gallery.tolist(),
                     "latin_names": [e.latin_name for e in run.universe.entries]},
        "gallery_scoring": {"mode": cfg["gallery"]["mode"], "knn_k": int(cfg["gallery"]["knn_k"])},
        "fusion": calib["fusion"],
        "thresholds": {k: calib["thresholds"][k] for k in ("t_fs", "t_zs", "confidence_threshold", "text_only_threshold")},
        "presence": ({"used": True, "t_absent": pres["t_absent"], "t_present": pres["t_present"],
                      "weight": run.probe.weight.tolist(), "bias": run.probe.bias}
                     if pres.get("used") and run.probe is not None else {"used": False}),
        "decision": {**cfg["decision"], "order": HYBRID_DECISION_ORDER},
        "quality": cfg["quality"],
        "validation": {"onnx_min_cosine": min_cos},
        "files": {k: {"path": p.name, "sha256": sha256_file(p)} for k, p in files.items()},
        "split_fingerprint": run.info["split_fingerprint"],
    }
    save_json(config, out / "deployment_config.json")
    log.info("Exported to %s", out)
    return config
