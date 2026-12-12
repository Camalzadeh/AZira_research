"""Multi-task training loss: presence (BCE) + masked species CE + optional outlier exposure / SupCon.

    total = presence_weight * BCE(presence_logit, presence)            all samples (if enabled)
          + species_weight  * CE(species_logits, species)              known samples only (species >= 0)
          + oe_weight       * CE(species_logits, uniform)               'other' organisms only
          + supcon_weight   * SupCon(normalize(embedding), species)     known samples only

Every term is computed in float32 with masks instead of boolean indexing, so a batch without any
sample of a term gives an exact 0 that stays in the graph (no NaN, no host sync).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.manifest import CATEGORY_INDEX

CLASS_WEIGHTING = ("none", "inverse", "sqrt_inverse", "effective_number")
_OTHER = CATEGORY_INDEX["other"]


def compute_class_weights(counts: Sequence[int] | np.ndarray | torch.Tensor, mode: str | None,
                          beta: float = 0.999) -> torch.Tensor | None:
    """Per-class CE weights normalized to mean 1 over classes with count > 0 (zero-count classes get 0).

    inverse: 1/n, sqrt_inverse: 1/sqrt(n), effective_number: (1 - beta) / (1 - beta^n) (Cui et al. 2019).
    """
    if mode in (None, "none"):
        return None
    if mode not in CLASS_WEIGHTING:
        raise ValueError(f"Unknown class_weighting '{mode}', expected one of {CLASS_WEIGHTING}")
    c = torch.as_tensor(np.asarray(counts, dtype=np.float64))
    present = c > 0
    if not present.any():
        raise ValueError("compute_class_weights: every class count is zero")
    n = c[present]
    if mode == "inverse":
        raw = 1.0 / n
    elif mode == "sqrt_inverse":
        raw = n.rsqrt()
    else:
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"effective_number_beta must be in [0, 1), got {beta}")
        raw = (1.0 - beta) / (1.0 - torch.pow(torch.tensor(beta, dtype=torch.float64), n))
    w = torch.zeros_like(c)
    w[present] = raw / raw.mean()
    return w.float()


def supcon_loss(embedding: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Single-view supervised contrastive loss (Khosla et al. 2020, L_out) over samples with label >= 0.

    Samples with label < 0 are neither anchors nor contrast candidates; anchors without a positive
    in the batch are skipped. Returns an exact graph-connected 0 when no anchor has a positive.
    """
    z = F.normalize(embedding.float(), dim=-1)
    n = z.shape[0]
    valid = labels >= 0
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    contrast = valid[None, :] & ~eye                                   # candidates a != i
    sim = (z @ z.T / temperature).masked_fill(~contrast, torch.finfo(z.dtype).min)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = contrast & valid[:, None] & (labels[:, None] == labels[None, :])
    n_pos = pos.sum(1)
    per_anchor = -torch.where(pos, log_prob, 0.0).sum(1) / n_pos.clamp_min(1)
    has_pos = n_pos > 0
    return torch.where(has_pos, per_anchor, 0.0).sum() / has_pos.sum().clamp_min(1)


class MultiTaskLoss(nn.Module):
    """forward(out, batch) -> (total, parts) with parts = {loss, presence, species, oe, supcon} as floats.

    `out` is the PestRecognizer output (presence_logit, species_logits, embedding); `batch` holds
    presence (float), species (long, -1 = not a known species) and category (long, CATEGORY_INDEX).
    """

    def __init__(self, loss_cfg: dict, num_species: int, species_counts: Sequence[int] | np.ndarray,
                 presence_enabled: bool, presence_pos_weight: float | None = None):
        super().__init__()
        self.num_species = int(num_species)
        self.presence_enabled = bool(presence_enabled)
        self.presence_weight = float(loss_cfg.get("presence_weight") or 0.0)
        self.species_weight = float(loss_cfg.get("species_weight", 1.0))
        self.label_smoothing = float(loss_cfg.get("label_smoothing") or 0.0)
        self.oe_weight = float(loss_cfg.get("outlier_exposure_weight") or 0.0)
        sc = loss_cfg.get("supcon") or {}
        self.supcon_weight = float(sc.get("weight", 0.0)) if sc.get("enabled") else 0.0
        self.supcon_temperature = float(sc.get("temperature", 0.1))
        if len(species_counts) != self.num_species:
            raise ValueError(f"species_counts has {len(species_counts)} entries, expected {self.num_species}")
        weights = compute_class_weights(species_counts, loss_cfg.get("class_weighting"),
                                        float(loss_cfg.get("effective_number_beta", 0.999)))
        self.register_buffer("class_weights", weights)
        pos_weight = None
        if self.presence_enabled and presence_pos_weight is not None:
            pos_weight = torch.tensor([float(presence_pos_weight)])
        self.register_buffer("pos_weight", pos_weight)

    def forward(self, out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        logits = out["species_logits"].float()
        species = batch["species"].to(logits.device)
        category = batch["category"].to(logits.device)
        known = species >= 0
        zero = logits.new_zeros(())

        # Species: CE on known samples only; mean normalized by sum of target weights like F.cross_entropy.
        target = species.clamp_min(0)
        ce = F.cross_entropy(logits, target, weight=self.class_weights,
                             label_smoothing=self.label_smoothing, reduction="none")
        norm = self.class_weights[target] if self.class_weights is not None else torch.ones_like(ce)
        den = torch.where(known, norm, 0.0).sum()
        # den == 0: no known sample, or (validation) only classes with zero train images (weight 0) -> exact 0.
        species_loss = torch.where(den > 0, torch.where(known, ce, 0.0).sum() / den.clamp_min(1e-12), 0.0)

        presence_loss = zero
        if self.presence_enabled:
            presence_logit = out["presence_logit"].float()
            presence = batch["presence"].to(presence_logit.device).float()
            presence_loss = F.binary_cross_entropy_with_logits(presence_logit, presence, pos_weight=self.pos_weight)

        oe_loss = zero
        if self.oe_weight > 0:  # cross-entropy to the uniform distribution on 'other' organisms
            is_other = category == _OTHER
            per = -F.log_softmax(logits, dim=-1).mean(-1)
            oe_loss = torch.where(is_other, per, 0.0).sum() / is_other.sum().clamp_min(1)

        sup_loss = zero
        if self.supcon_weight > 0:
            sup_loss = supcon_loss(out["embedding"], torch.where(known, species, -1), self.supcon_temperature)

        total = (self.species_weight * species_loss + self.presence_weight * presence_loss
                 + self.oe_weight * oe_loss + self.supcon_weight * sup_loss)
        values = torch.stack([total, presence_loss, species_loss, oe_loss, sup_loss]).detach().cpu().tolist()
        return total, dict(zip(("loss", "presence", "species", "oe", "supcon"), values))
