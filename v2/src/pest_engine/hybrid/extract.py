"""Image embeddings (+ quality metrics of the original image) for manifest samples, cached per split.

Every photo is decoded once: the dataset returns the eval-transformed tensor and the quality metrics
of the untouched original, so the quality gate sees what the phone camera produced (not the crop).
The gallery, the presence probe, calibration and evaluation all read these caches; only a change of
encoder (or of its fine-tuned image tower) makes them stale, see `cache_key`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..data.image_io import load_image
from ..data.manifest import Sample, resolve_image_path
from ..data.transforms import build_eval_transform
from ..models.quality import quality_metrics
from ..utils import amp_settings, get_logger, worker_init_fn

log = get_logger("hybrid.extract")

QUALITY_KEYS = ("width", "height", "min_side", "laplacian_var", "brightness", "contrast", "clipped_fraction")


class EmbeddingDataset(Dataset):
    def __init__(self, samples: Sequence[Sample], image_roots: dict[str, str], data_cfg: dict,
                 analysis_max_side: int = 512):
        self.samples = list(samples)
        self.image_roots = image_roots
        self.transform = build_eval_transform(data_cfg)
        self.analysis_max_side = int(analysis_max_side)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        s = self.samples[i]
        path = resolve_image_path(s, self.image_roots)
        try:
            img = load_image(path)
        except Exception as exc:
            raise RuntimeError(f"Failed to load {path} (sample {s.sample_id}); re-run prepare_data.py") from exc
        q = quality_metrics(img, self.analysis_max_side)
        return {"image": self.transform(img),
                "quality": torch.tensor([float(q[k]) for k in QUALITY_KEYS], dtype=torch.float64),
                "index": torch.tensor(i, dtype=torch.long)}


def cache_key(encoder_meta: dict, data_cfg: dict, analysis_max_side: int) -> str:
    """Changes whenever the embeddings would change: weights, fine-tuned tower, preprocessing."""
    blob = json.dumps({"arch": encoder_meta.get("arch"), "weights": encoder_meta.get("sha256") or encoder_meta.get("weights"),
                       "revision": encoder_meta.get("revision"), "visual": encoder_meta.get("visual_checkpoint"),
                       "data": data_cfg, "q": analysis_max_side}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _labels(samples: Sequence[Sample]) -> dict[str, np.ndarray]:
    return {
        "sample_id": np.array([s.sample_id for s in samples], dtype=np.int64),
        "species": np.array([s.species_idx if s.category == "known" else -1 for s in samples], dtype=np.int64),
        "category": np.array([s.category for s in samples], dtype="U16"),
        "presence": np.array([s.presence for s in samples], dtype=np.int64),
        "group_id": np.array([str(s.group_id) for s in samples], dtype="U64"),
        "source_class": np.array([s.source_class for s in samples], dtype="U128"),
    }


@torch.no_grad()
def extract_embeddings(encoder, samples: Sequence[Sample], image_roots: dict[str, str], batch_size: int = 64,
                       num_workers: int = 0, amp: bool = False, analysis_max_side: int = 512,
                       desc: str = "") -> dict[str, np.ndarray]:
    """Returns z [N, D] (L2-normalised, fp32), quality [N, len(QUALITY_KEYS)] and the label arrays."""
    device = encoder.device
    out = _labels(samples)
    if not samples:
        out.update(z=np.zeros((0, encoder.embedding_dim), np.float32),
                   quality=np.zeros((0, len(QUALITY_KEYS)), np.float64))
        return out
    ds = EmbeddingDataset(samples, image_roots, encoder.data_cfg, analysis_max_side)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda", worker_init_fn=worker_init_fn)
    use_amp, dtype = amp_settings(device, amp)
    z = np.zeros((len(ds), encoder.embedding_dim), np.float32)
    q = np.zeros((len(ds), len(QUALITY_KEYS)), np.float64)
    encoder.eval()
    for b, batch in enumerate(loader):
        idx = batch["index"].numpy()
        with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
            emb = encoder(batch["image"].to(device, non_blocking=True))
        z[idx] = emb.float().cpu().numpy()
        q[idx] = batch["quality"].numpy()
        if desc and (b + 1) % 20 == 0:
            log.info("%s: %d / %d batches", desc, b + 1, len(loader))
    # re-normalise in fp32 (autocast output is normalised in reduced precision)
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    out.update(z=z, quality=q)
    return out


def quality_dicts(quality: np.ndarray) -> list[dict]:
    return [{k: float(v) for k, v in zip(QUALITY_KEYS, row)} for row in quality]


def cached_embeddings(cache_dir: Path, split: str, key: str, encoder, samples: Sequence[Sample],
                      image_roots: dict[str, str], dcfg: dict, ecfg: dict, analysis_max_side: int) -> dict:
    """Load <cache_dir>/<split>.npz if it was made with the same key and sample list, else extract."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{split}.npz"
    ids = np.array([s.sample_id for s in samples], dtype=np.int64)
    if path.exists():
        d = dict(np.load(path, allow_pickle=False))
        if str(d.get("cache_key")) == key and np.array_equal(d["sample_id"], ids):
            log.info("Embeddings for %s from cache (%d photos)", split, len(ids))
            d.pop("cache_key")
            return d
        log.info("Cache %s is stale (encoder or split changed): re-extracting", path)
    if encoder is None:
        raise RuntimeError(f"{path} missing or stale and no encoder was loaded")
    d = extract_embeddings(encoder, samples, image_roots, batch_size=int(dcfg["batch_size"]),
                           num_workers=int(dcfg.get("num_workers") or 0), amp=bool(ecfg.get("amp")),
                           analysis_max_side=analysis_max_side, desc=split)
    np.savez(path, cache_key=np.array(key), **d)
    return d
