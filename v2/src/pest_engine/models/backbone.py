"""DINOv3 backbones through timm, loaded from a pinned, hash-verified checkpoint.

Weights come from the timm-format mirrors of Meta's DINOv3 release on the Hugging Face Hub
(e.g. timm/vit_small_patch16_dinov3.lvd1689m), pinned by commit (`revision`) and SHA-256. A
missing or mismatching checkpoint raises: there is never a silent fallback to random weights.
`pretrained: false` is only accepted together with `allow_random_init: true` (tests).
"""
from __future__ import annotations

import math
from pathlib import Path

import timm
import torch.nn as nn
from timm.models import get_pretrained_cfg, group_parameters

from ..utils import get_logger, sha256_file

log = get_logger("backbone")


class CheckpointError(RuntimeError):
    """The pinned pretrained checkpoint could not be obtained or verified."""


def resolve_weights_file(bcfg: dict, verify_hash: bool = True) -> Path:
    """Download (or reuse from the HF cache) the pinned weights file and check its SHA-256."""
    from huggingface_hub import hf_hub_download

    repo, revision = bcfg.get("hf_repo"), bcfg.get("revision")
    if not repo or not revision:
        raise CheckpointError("model.backbone.hf_repo and model.backbone.revision must be set for pretrained weights")
    try:
        path = Path(hf_hub_download(repo, bcfg.get("filename") or "model.safetensors", revision=revision))
    except Exception as exc:  # network, gating, missing revision ...
        raise CheckpointError(
            f"Could not download {repo}@{revision}: {type(exc).__name__}: {exc}. "
            "Check the internet connection / HF_TOKEN, or pre-populate the Hugging Face cache. "
            "Refusing to continue without the pretrained weights.") from exc
    expected = bcfg.get("sha256")
    if verify_hash:
        if not expected:
            raise CheckpointError("model.backbone.sha256 is not set; refusing unverified weights")
        actual = sha256_file(path)
        if actual != expected:
            raise CheckpointError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    return path


def _timm_kwargs(bcfg: dict, input_size: int | None) -> dict:
    kwargs = dict(bcfg.get("kwargs") or {})
    kwargs.setdefault("drop_path_rate", float(bcfg.get("drop_path_rate") or 0.0))
    if bcfg.get("global_pool") is not None:
        kwargs.setdefault("global_pool", bcfg["global_pool"])
    pcfg = get_pretrained_cfg(bcfg["name"])
    # ViTs with absolute/rope grids need the input size at construction; ConvNets do not accept it.
    if input_size and pcfg is not None and pcfg.fixed_input_size:
        kwargs.setdefault("img_size", int(input_size))
    return kwargs


def create_backbone(bcfg: dict, input_size: int | None = None, load_weights: bool = True) -> tuple[nn.Module, dict]:
    """Build a timm backbone returning pooled features (num_classes=0).

    load_weights=False builds the architecture only (used when a fine-tuned checkpoint is loaded
    right after). Returns (module, info) where info records the weight provenance.
    """
    name = bcfg.get("name")
    if not name:
        raise ValueError("model.backbone.name is not set")
    if "eupe" in name.lower() or "eupe" in str(bcfg.get("hf_repo") or "").lower():
        # timm/*dinov3*.eupe_lvd1689m weights are under the FAIR Noncommercial Research License.
        raise CheckpointError(f"{name}: EUPE weights are non-commercial; use the .lvd1689m DINOv3-licensed weights")
    kwargs = _timm_kwargs(bcfg, input_size)
    info = {"name": name, "hf_repo": bcfg.get("hf_repo"), "revision": bcfg.get("revision"),
            "sha256": bcfg.get("sha256"), "license": bcfg.get("license"), "pretrained": False,
            "timm_kwargs": {k: v for k, v in kwargs.items()}}

    if load_weights and bcfg.get("pretrained", True):
        path = resolve_weights_file(bcfg)
        model = timm.create_model(name, pretrained=True, num_classes=0,
                                  pretrained_cfg_overlay={"file": str(path), "hf_hub_id": None}, **kwargs)
        info["pretrained"] = True
        log.info("Loaded pretrained %s from %s@%s (sha256 verified)", name, bcfg.get("hf_repo"), bcfg.get("revision"))
    else:
        if load_weights and not bcfg.get("allow_random_init", False):
            raise CheckpointError("pretrained: false requires allow_random_init: true (random weights are for tests only)")
        model = timm.create_model(name, pretrained=False, num_classes=0, **kwargs)
        if load_weights:
            log.warning("RANDOM INITIALISATION of %s - results are NOT meaningful (tests / smoke runs only)", name)

    if bcfg.get("grad_checkpointing") and hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)
    info["num_features"] = int(model.num_features)
    info["num_params"] = int(sum(p.numel() for p in model.parameters()))
    return model, info


def resolve_data_config(data_cfg: dict, backbone: nn.Module) -> dict:
    """Preprocessing actually used: config values where set, else the backbone's pretrained cfg."""
    pcfg = dict(getattr(backbone, "pretrained_cfg", {}) or {})
    size = data_cfg.get("input_size") or pcfg.get("input_size", (3, 224, 224))[-1]
    return {
        "input_size": int(size),
        "mean": tuple(float(x) for x in (data_cfg.get("mean") or pcfg.get("mean", (0.485, 0.456, 0.406)))),
        "std": tuple(float(x) for x in (data_cfg.get("std") or pcfg.get("std", (0.229, 0.224, 0.225)))),
        "interpolation": data_cfg.get("interpolation") or pcfg.get("interpolation", "bicubic"),
        "crop_pct": float(data_cfg.get("crop_pct") or pcfg.get("crop_pct", 1.0)),
    }


def layer_groups(backbone: nn.Module) -> list[list[str]]:
    """Parameter names of the backbone grouped shallow -> deep (timm group_matcher), e.g.
    ViT: [stem, block0, ..., block11(+norm)]; ConvNeXt: [stem, stage/blocks..., norm]."""
    if hasattr(backbone, "group_matcher"):
        groups = group_parameters(backbone, backbone.group_matcher(coarse=False))
        return [groups[k] for k in sorted(groups)]
    # Fallback: one group per top-level child module, in registration order.
    out = []
    for child_name, child in backbone.named_children():
        names = [f"{child_name}.{n}" for n, _ in child.named_parameters()]
        if names:
            out.append(names)
    return out


def trainable_group_count(num_groups: int, fraction: float) -> int:
    """Number of deepest layer groups unfrozen for a given backbone_trainable_fraction."""
    fraction = min(max(float(fraction), 0.0), 1.0)
    return num_groups if fraction >= 1.0 else int(math.ceil(fraction * num_groups))
