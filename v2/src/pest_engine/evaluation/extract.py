"""Run a model over manifest samples and collect outputs + labels as numpy arrays.

Used by calibration (train / val) and evaluation (test), always with the deterministic evaluation
preprocessing and in the model's own precision (the caller wraps it in run_files.strict_fp32; no
autocast: thresholds must be fitted with the numerics of the exported model).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from ..data.dataset import make_loader
from ..data.manifest import Sample
from ..data.transforms import build_eval_transform
from ..utils import get_logger

log = get_logger("extract")

OUTPUT_KEYS = ("embedding", "presence_logit", "species_logits")
LABEL_KEYS = ("species", "presence", "category", "sample_id")


@torch.no_grad()
def extract_outputs(model: torch.nn.Module, samples: Sequence[Sample], image_roots: dict[str, str],
                    data_config: dict, batch_size: int = 128, device: str | torch.device = "cpu",
                    num_workers: int = 0, desc: str = "") -> dict[str, np.ndarray]:
    """Returns embedding [N,E], presence_logit [N], species_logits [N,C], species, presence, category, sample_id."""
    device = torch.device(device)
    model.eval().to(device)
    out: dict[str, list[np.ndarray]] = {k: [] for k in OUTPUT_KEYS + LABEL_KEYS}
    if len(samples) == 0:
        return {
            "embedding": np.zeros((0, model.embedding_dim), np.float32),
            "presence_logit": np.zeros((0,), np.float32),
            "species_logits": np.zeros((0, model.num_species), np.float32),
            **{k: np.zeros((0,), np.int64) for k in LABEL_KEYS},
        }
    loader = make_loader(samples, image_roots, build_eval_transform(data_config), batch_size,
                         shuffle=False, num_workers=num_workers, pin_memory=device.type == "cuda")
    for i, batch in enumerate(loader):
        res = model(batch["image"].to(device, non_blocking=True))
        for k in OUTPUT_KEYS:
            out[k].append(res[k].float().cpu().numpy())
        for k in LABEL_KEYS:
            out[k].append(batch[k].numpy())
        if desc and (i + 1) % 20 == 0:
            log.info("%s: %d / %d batches", desc, i + 1, len(loader))
    return {k: np.concatenate(v) for k, v in out.items()}
