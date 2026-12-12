"""Shared-backbone recognizer: DINOv3 backbone -> projection neck -> presence + species heads.

    image -> backbone (pooled features F) -> neck (embedding E) -> presence_logit  [B]
                                                                -> species_logits  [B, C]
The embedding is what the OOD scorers (prototypes, Mahalanobis, kNN) work on.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import create_backbone, resolve_data_config

CHECKPOINT_FORMAT = "pest_engine.model.v1"


class CosineClassifier(nn.Module):
    """Logits = scale * cos(embedding, class weight)."""

    def __init__(self, in_features: int, num_classes: int, scale: float = 16.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, in_features) * 0.01)
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * F.linear(F.normalize(x, dim=-1), F.normalize(self.weight, dim=-1))


class PestRecognizer(nn.Module):
    def __init__(self, backbone: nn.Module, num_features: int, num_species: int,
                 embedding_dim: int | None = 256, neck_dropout: float = 0.0,
                 species_head: str = "linear", cosine_scale: float = 16.0):
        super().__init__()
        self.backbone = backbone
        if embedding_dim:
            self.neck = nn.Sequential(nn.Dropout(neck_dropout), nn.Linear(num_features, embedding_dim),
                                      nn.LayerNorm(embedding_dim))
            emb = embedding_dim
        else:
            self.neck = nn.Dropout(neck_dropout)
            emb = num_features
        self.embedding_dim = emb
        self.num_species = num_species
        self.presence_head = nn.Linear(emb, 1)
        if species_head == "linear":
            self.species_head = nn.Linear(emb, num_species)
        elif species_head == "cosine":
            self.species_head = CosineClassifier(emb, num_species, cosine_scale)
        else:
            raise ValueError(f"Unknown species_head '{species_head}'")

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(x)
        embedding = self.neck(features)
        return {
            "features": features,
            "embedding": embedding,
            "presence_logit": self.presence_head(embedding).squeeze(-1),
            "species_logits": self.species_head(embedding),
        }

    def head_modules(self) -> list[nn.Module]:
        return [self.neck, self.presence_head, self.species_head]


def build_model(model_cfg: dict, data_cfg: dict, num_species: int,
                load_weights: bool = True) -> tuple[PestRecognizer, dict]:
    """Build the recognizer. Returns (model, info) with backbone provenance and resolved preprocessing.

    load_weights=False skips the pretrained download (used before loading a fine-tuned checkpoint).
    """
    bcfg = model_cfg["backbone"]
    backbone, binfo = create_backbone(bcfg, input_size=data_cfg.get("input_size"), load_weights=load_weights)
    model = PestRecognizer(
        backbone, binfo["num_features"], num_species,
        embedding_dim=model_cfg.get("embedding_dim"), neck_dropout=float(model_cfg.get("neck_dropout") or 0.0),
        species_head=model_cfg.get("species_head", "linear"), cosine_scale=float(model_cfg.get("cosine_scale", 16.0)),
    )
    info = {"backbone": binfo, "data_config": resolve_data_config(data_cfg, backbone)}
    return model, info


def save_model_checkpoint(path: str | Path, model: PestRecognizer, meta: dict) -> None:
    """Model-only checkpoint used by calibration / evaluation / inference / export.

    `meta` must contain: model_cfg, data_config (resolved), class_names, presence_trained,
    backbone_info; it may contain anything else JSON-like (stage, epoch, metrics, fingerprint).
    """
    for key in ("model_cfg", "data_config", "class_names", "presence_trained", "backbone_info"):
        if key not in meta:
            raise KeyError(f"checkpoint meta is missing '{key}'")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"format": CHECKPOINT_FORMAT, "model_state": model.state_dict(), **meta}, tmp)
    tmp.replace(path)


def load_model_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[PestRecognizer, dict]:
    """Rebuild the architecture from the stored config and load the fine-tuned weights (no download)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
    data_config = ckpt["data_config"]
    model, _ = build_model(ckpt["model_cfg"], {"input_size": data_config["input_size"]},
                           num_species=len(ckpt["class_names"]), load_weights=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k not in ("model_state", "format")}
    return model, meta
