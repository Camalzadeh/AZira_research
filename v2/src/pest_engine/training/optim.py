"""Freezing, parameter groups (layer-wise lr decay, no decay for norms / biases), AdamW and the lr schedule."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR

from ..models.backbone import layer_groups, trainable_group_count
from ..utils import count_parameters


def set_backbone_trainable(model: nn.Module, fraction: float) -> dict:
    """Freeze the backbone, then unfreeze its deepest layer groups for `fraction`; heads stay trainable."""
    groups = layer_groups(model.backbone)
    n_unfrozen = trainable_group_count(len(groups), fraction)
    unfreeze_all = n_unfrozen >= len(groups)
    names = {n for group in groups[len(groups) - n_unfrozen:] for n in group} if n_unfrozen else set()
    for name, p in model.backbone.named_parameters():
        p.requires_grad_(unfreeze_all or name in names)
    for module in model.head_modules():
        module.requires_grad_(True)
    return {"num_groups": len(groups), "unfrozen_groups": n_unfrozen,
            "trainable_params": count_parameters(model, trainable_only=True),
            "total_params": count_parameters(model)}


def build_param_groups(model: nn.Module, stage_cfg: dict) -> list[dict]:
    """AdamW parameter groups for one stage (only parameters with requires_grad).

    heads: lr = stage.lr. Backbone layer group i of G (shallow -> deep):
    lr = stage.lr * backbone_lr_mult * layer_decay ** (G - 1 - i) (deepest = 1.0; no decay if layer_decay
    is null); the backbone is left out entirely when backbone_lr_mult == 0. 1-D parameters (biases,
    norms, layer scales) and backbone.no_weight_decay() names get weight_decay 0.
    """
    lr = float(stage_cfg["lr"])
    wd = float(stage_cfg.get("weight_decay") or 0.0)
    mult = float(stage_cfg.get("backbone_lr_mult") or 0.0)
    decay = stage_cfg.get("layer_decay")
    buckets: dict[tuple[str, bool], dict] = {}

    def add(label: str, scale: float, p: torch.Tensor, no_wd: bool) -> None:
        key = (label, no_wd)
        if key not in buckets:
            buckets[key] = {"name": f"{label}{'.no_wd' if no_wd else ''}", "params": [], "lr": lr * scale,
                            "initial_lr": lr * scale, "lr_scale": scale, "weight_decay": 0.0 if no_wd else wd}
        buckets[key]["params"].append(p)

    for module in model.head_modules():  # heads first: param_groups[0] carries the head lr
        for p in module.parameters():
            if p.requires_grad:
                add("heads", 1.0, p, p.ndim <= 1)

    if mult > 0:
        backbone = model.backbone
        groups = layer_groups(backbone)
        depth_of = {n: i for i, group in enumerate(groups) for n in group}
        skip = set(backbone.no_weight_decay()) if hasattr(backbone, "no_weight_decay") else set()
        last = max(len(groups) - 1, 0)
        for name, p in backbone.named_parameters():
            if not p.requires_grad:
                continue
            i = depth_of.get(name, 0)  # parameters outside timm's groups: treat as the stem
            scale = mult * (float(decay) ** (last - i) if decay else 1.0)
            add(f"backbone.{i:02d}", scale, p, p.ndim <= 1 or name in skip)
    return list(buckets.values())


def build_optimizer(model: nn.Module, stage_cfg: dict) -> torch.optim.Optimizer:
    groups = build_param_groups(model, stage_cfg)
    if not groups:
        raise ValueError(f"Stage '{stage_cfg.get('name')}' has no trainable parameters")
    return torch.optim.AdamW(groups, lr=float(stage_cfg["lr"]), weight_decay=float(stage_cfg.get("weight_decay") or 0.0))


def lr_factor(step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> float:
    """Linear warmup to 1 over `warmup_steps`, then cosine from 1 (first step after warmup) to
    `min_lr_ratio` (last step)."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps - 1))
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_scheduler(optimizer: torch.optim.Optimizer, stage_cfg: dict, steps_per_epoch: int) -> LambdaLR:
    """Per-optimizer-step LambdaLR: warmup_epochs of linear warmup, cosine decay to min_lr_ratio."""
    total = max(1, int(stage_cfg["epochs"]) * int(steps_per_epoch))
    warmup = min(total, int(round(float(stage_cfg.get("warmup_epochs") or 0.0) * steps_per_epoch)))
    min_ratio = float(stage_cfg.get("min_lr_ratio") or 0.0)
    return LambdaLR(optimizer, lambda step: lr_factor(step, total, warmup, min_ratio))
