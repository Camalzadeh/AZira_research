"""Image-text encoder of the hybrid recogniser (open_clip; BioCLIP by default).

One model embeds photos and species text into the same space, so the few-shot branch (photo vs
gallery photos) and the zero-shot branch (photo vs species text) share a single image embedding.
Only the image tower ships to the phone; text embeddings are computed offline.

The evaluation preprocessing is pest_engine's own (data.transforms.build_eval_transform) with the
encoder's mean / std / size, so training, calibration, export and the app use one recipe.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..models.backbone import CheckpointError
from ..utils import get_logger, sha256_file

log = get_logger("hybrid.encoder")

# CLIP's preprocessing constants; used when the checkpoint does not carry its own.
OPENAI_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_STD = (0.26862954, 0.26130258, 0.27577711)


def import_open_clip():
    try:
        import open_clip
    except ImportError as exc:  # optional dependency of the hybrid recogniser only
        raise ImportError("pest_engine.hybrid needs open_clip: python -m pip install open_clip_torch") from exc
    return open_clip


def resolve_encoder_weights(ecfg: dict) -> Path:
    """Local `weights_path` or a pinned Hugging Face download, verified against `sha256` if given."""
    if ecfg.get("weights_path"):
        path = Path(ecfg["weights_path"])
    else:
        if not ecfg.get("hf_repo"):
            raise CheckpointError("Set encoder.hf_repo or encoder.weights_path")
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(ecfg["hf_repo"], ecfg["filename"], revision=ecfg.get("revision")))
    if not path.exists():
        raise CheckpointError(f"Encoder weights not found: {path}")
    if ecfg.get("sha256"):
        got = sha256_file(path)
        if got != ecfg["sha256"]:
            raise CheckpointError(f"SHA-256 mismatch for {path}: expected {ecfg['sha256']}, got {got}")
    else:
        log.warning("encoder.sha256 is not set: %s is not verified (pin revision + sha256 before reporting)", path)
    if not ecfg.get("revision") and not ecfg.get("weights_path"):
        log.warning("encoder.revision is not pinned: the download can change between runs")
    return path


def encoder_data_config(ecfg: dict, preprocess_cfg: dict | None) -> dict:
    """Data config in the format of pest_engine.data.transforms (center crop, crop_pct 1.0)."""
    pp = dict(preprocess_cfg or {})
    size = pp.get("size", 224)
    if isinstance(size, (list, tuple)):
        size = size[0]
    return {
        "input_size": int(ecfg.get("input_size") or size),
        "crop_pct": 1.0,
        "interpolation": ecfg.get("interpolation") or pp.get("interpolation") or "bicubic",
        "mean": list(ecfg.get("mean") or pp.get("mean") or OPENAI_MEAN),
        "std": list(ecfg.get("std") or pp.get("std") or OPENAI_STD),
    }


class ImageTextEncoder(torch.nn.Module):
    """Wraps an open_clip model. forward(images) = L2-normalised image embeddings (what ships)."""

    def __init__(self, model: torch.nn.Module, tokenizer, data_cfg: dict, meta: dict):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.data_cfg = data_cfg
        self.meta = meta

    @property
    def visual(self) -> torch.nn.Module:
        return self.model.visual

    @property
    def embedding_dim(self) -> int:
        return int(self.model.visual.output_dim)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.model.encode_image(images).float(), dim=-1)

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            tokens = self.tokenizer(list(texts[i:i + batch_size])).to(self.device)
            out.append(F.normalize(self.model.encode_text(tokens).float(), dim=-1).cpu().numpy())
        if not out:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        return np.concatenate(out).astype(np.float32)


def load_encoder(ecfg: dict, device: str | torch.device = "cpu") -> ImageTextEncoder:
    open_clip = import_open_clip()
    weights = resolve_encoder_weights(ecfg)
    model, _, _ = open_clip.create_model_and_transforms(ecfg["arch"], pretrained=str(weights))
    tokenizer = open_clip.get_tokenizer(ecfg["arch"])
    if ecfg.get("visual_checkpoint"):
        state = torch.load(ecfg["visual_checkpoint"], map_location="cpu", weights_only=True)
        model.visual.load_state_dict(state["visual"], strict=True)
        log.info("Loaded fine-tuned image tower from %s", ecfg["visual_checkpoint"])
    data_cfg = encoder_data_config(ecfg, getattr(model.visual, "preprocess_cfg", None))
    meta = {"arch": ecfg["arch"], "hf_repo": ecfg.get("hf_repo"), "revision": ecfg.get("revision"),
            "weights": str(weights), "sha256": ecfg.get("sha256"),
            "visual_checkpoint": ecfg.get("visual_checkpoint"), "data_config": data_cfg}
    model.eval().to(device)
    return ImageTextEncoder(model, tokenizer, data_cfg, meta)
