"""Single-image / batch inference with the calibrated open-set decision policy of a run.

    predictor = Predictor("runs/2026-12-12_dinov3_vits16")                  # PyTorch model.pt
    predictor = Predictor("runs/2026-12-12_dinov3_vits16", backend="onnx")  # export/model.onnx (CPU)
    predictor.predict("photo.jpg")  -> {"image", "decision", "species", "confidence", "reasons", ...}

Per image: decode (EXIF orientation, RGB) -> quality gate on the original image -> evaluation
preprocessing -> model (embedding, presence_logit, species_logits) -> OOD scores with the run's
fitted scorers (calibration/ood_state.pt) -> DecisionPolicy with calibration/calibration.json.
Both backends run fp32 (like calibration) and feed the same Python OOD scorers and policy, so they
agree up to float noise.
An unreadable file gives decision "retake" with an "error" field; it never aborts a batch. Results
are plain Python values; a non-finite output (fail-safe decision) shows as float NaN, which
utils.to_jsonable(result, strict=True) turns into null for strict JSON.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image, ImageOps

from .config import load_config
from .data.image_io import load_image
from .data.transforms import build_eval_transform
from .decision import Decision, DecisionPolicy
from .evaluation.extract import OUTPUT_KEYS
from .models.quality import assess_quality
from .ood.scorers import score_all
from .run_files import ONNX_FILES, load_calibration, require_model, resolve_run_dir, run_device, strict_fp32
from .utils import get_logger, sha256_file

log = get_logger("inference")

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
_EMPTY = {"species": None, "species_index": None, "candidate_species": None, "confidence": None, "margin": None,
          "top_k": [], "presence_probability": None, "ood": None, "quality": None}


class Predictor:
    """Calibrated predictor of a trained + calibrated run folder (backend "torch" or "onnx")."""

    def __init__(self, run_dir: str | Path, device: str | torch.device = "auto", backend: str = "torch",
                 onnx_path: str | Path | None = None):
        if backend not in ("torch", "onnx"):
            raise ValueError(f"backend must be 'torch' or 'onnx', got '{backend}'")
        self.run_dir = resolve_run_dir(run_dir)
        self.backend = backend
        self.cfg = load_config(self.run_dir / "config.yaml")
        self.model = self.session = None
        if backend == "torch":
            from .models.recognizer import load_model_checkpoint  # not needed (timm) for the onnx backend

            model_path = require_model(self.run_dir)
            self.device = run_device(device, self.cfg)
            self.model, meta = load_model_checkpoint(model_path, self.device)
            class_names, data_config = list(meta["class_names"]), dict(meta["data_config"])
            model_sha = sha256_file(model_path)
            self.source = str(model_path)
        else:
            from .export.onnx_export import onnx_session, read_metadata, run_onnx

            path = Path(onnx_path) if onnx_path else self.run_dir / "export" / ONNX_FILES["fp32"]
            if not path.exists():
                raise FileNotFoundError(f"ONNX file {path} not found" if onnx_path else
                                        f"{path} not found: run python scripts/export.py --run {self.run_dir} first")
            self.device = torch.device("cpu")
            self._run_onnx = run_onnx
            self.session = onnx_session(path)
            meta = read_metadata(path)
            if "class_names" not in meta or "data_config" not in meta:
                raise ValueError(f"{path} has no class_names / data_config metadata (not exported by export_run)")
            class_names, data_config = json.loads(meta["class_names"]), json.loads(meta["data_config"])
            model_sha = meta.get("model_sha256")  # checkpoint the ONNX file was exported from
            self.source = str(path)
        self.calibration, self.scorers, _ = load_calibration(self.run_dir, class_names, model_sha256=model_sha)
        self.class_names = class_names
        self.data_config = data_config
        self.transform = build_eval_transform(data_config)
        self.qcfg, dcfg = self.cfg["quality"], self.cfg["decision"]
        self.quality_check = bool(dcfg.get("quality_check", True))
        self.presence_used = bool(self.calibration.get("presence_used"))
        self.policy = DecisionPolicy(self.calibration, class_names, dcfg)

    # ------------------------------------------------------------------ model outputs
    @torch.no_grad()
    def _forward(self, x: torch.Tensor) -> dict[str, np.ndarray]:
        if self.backend == "onnx":
            out = self._run_onnx(self.session, x)
            return {k: np.asarray(out[k], dtype=np.float32) for k in OUTPUT_KEYS}
        with strict_fp32():  # fp32, no autocast / TF32: the numerics the thresholds were fitted with
            out = self.model(x.to(self.device))
        return {k: out[k].float().cpu().numpy() for k in OUTPUT_KEYS}

    # ------------------------------------------------------------------ public API
    def predict(self, image: str | Path | Image.Image) -> dict:
        return self.predict_batch([image], batch_size=1)[0]

    def predict_batch(self, images: Iterable[str | Path | Image.Image], batch_size: int = 16) -> list[dict]:
        """One JSON-serializable result per input, in input order."""
        images = list(images)
        results: list[dict | None] = [None] * len(images)
        pending: list[tuple[int, torch.Tensor, dict | None]] = []
        for i, item in enumerate(images):
            try:
                if isinstance(item, Image.Image):
                    img = ImageOps.exif_transpose(item).convert("RGB")
                else:
                    img = load_image(item)
                quality = assess_quality(img, self.qcfg) if self.quality_check else None
                pending.append((i, self.transform(img), quality))
            except Exception as exc:  # unreadable / corrupt file: ask for a retake, keep going
                msg = f"{type(exc).__name__}: {exc}"
                log.warning("Unreadable image %s: %s", _label(item), msg)
                results[i] = {"image": _label(item), "decision": Decision.RETAKE.value, **_EMPTY, "error": msg,
                              "reasons": [f"unreadable image: {msg}"]}
            if len(pending) >= max(1, int(batch_size)):
                self._decide(pending, images, results)
                pending = []
        if pending:
            self._decide(pending, images, results)
        return results  # type: ignore[return-value]

    def _decide(self, pending: list, images: list, results: list) -> None:
        idx, tensors, qualities = zip(*pending)
        out = self._forward(torch.stack(tensors))
        scores = score_all(self.scorers, out["embedding"], out["species_logits"])
        decided = self.policy.decide_batch(out["species_logits"], out["presence_logit"] if self.presence_used else None,
                                           scores, list(qualities))
        for i, res in zip(idx, decided):
            results[i] = {"image": _label(images[i]), **res}


def _label(item) -> str:
    return "<PIL image>" if isinstance(item, Image.Image) else str(item)
