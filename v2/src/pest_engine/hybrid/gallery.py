"""Few-shot branch: compare a photo embedding with gallery photos of each known species.

The gallery is built from TRAIN embeddings of known species only (the same rule as the OOD reference
statistics in pest_engine.ood). Adding a species = adding its embeddings; nothing is retrained.

Per-species score (cosine similarity, higher = closer), gallery.mode:
    prototype  cosine to the normalised class mean
    knn_mean   mean of the k highest cosines among the class's gallery photos (default)
    max        highest cosine among the class's gallery photos
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils import get_logger

log = get_logger("hybrid.gallery")

MODES = ("prototype", "knn_mean", "max")


def l2n(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def _farthest_point(z: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """n indices spread over the class in embedding space (greedy farthest-point sampling)."""
    chosen = [int(rng.integers(len(z)))]
    dist = 1.0 - z @ z[chosen[0]]
    while len(chosen) < n:
        i = int(np.argmax(dist))
        chosen.append(i)
        dist = np.minimum(dist, 1.0 - z @ z[i])
    return np.array(chosen)


class Gallery:
    def __init__(self, embeddings: np.ndarray, labels: np.ndarray, num_classes: int, sample_ids: np.ndarray | None = None):
        self.embeddings = l2n(embeddings)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.num_classes = int(num_classes)
        self.sample_ids = None if sample_ids is None else np.asarray(sample_ids, dtype=np.int64)
        counts = np.bincount(self.labels, minlength=self.num_classes)
        if (counts == 0).any():
            raise ValueError(f"Gallery has no photo for classes {np.flatnonzero(counts == 0).tolist()}")
        self.counts = counts
        means = np.stack([self.embeddings[self.labels == c].mean(axis=0) for c in range(self.num_classes)])
        self.prototypes = l2n(means)

    @classmethod
    def build(cls, embeddings: np.ndarray, labels: np.ndarray, num_classes: int, sample_ids: np.ndarray | None = None,
              max_per_class: int | None = None, selection: str = "random", seed: int = 0) -> "Gallery":
        z, y = l2n(embeddings), np.asarray(labels, dtype=np.int64)
        if (y < 0).any():
            raise ValueError("Gallery.build: only known species (label >= 0) belong in the gallery")
        keep = np.arange(len(y))
        if max_per_class:
            rng = np.random.default_rng(seed)
            parts = []
            for c in range(num_classes):
                idx = np.flatnonzero(y == c)
                if len(idx) <= max_per_class:
                    parts.append(idx)
                elif selection == "spread":
                    parts.append(idx[_farthest_point(z[idx], max_per_class, rng)])
                elif selection == "random":
                    parts.append(rng.choice(idx, size=max_per_class, replace=False))
                else:
                    raise ValueError(f"gallery.selection must be random | spread, got {selection!r}")
            keep = np.sort(np.concatenate(parts))
        ids = None if sample_ids is None else np.asarray(sample_ids)[keep]
        g = cls(z[keep], y[keep], num_classes, ids)
        log.info("Gallery: %d photos, %d species (min %d, max %d per species)",
                 len(keep), num_classes, g.counts.min(), g.counts.max())
        return g

    def scores(self, queries: np.ndarray, mode: str = "knn_mean", k: int = 5, chunk: int = 2048,
               drop_classes: np.ndarray | None = None) -> np.ndarray:
        """[N, num_classes] cosine scores; columns in `drop_classes` are set to -inf (text-only simulation)."""
        if mode not in MODES:
            raise ValueError(f"gallery.mode must be one of {MODES}, got {mode!r}")
        q = l2n(queries)
        if mode == "prototype":
            out = q @ self.prototypes.T
        else:
            out = np.empty((len(q), self.num_classes), dtype=np.float32)
            for start in range(0, len(q), chunk):
                sims = q[start:start + chunk] @ self.embeddings.T
                for c in range(self.num_classes):
                    s = sims[:, self.labels == c]
                    if mode == "max":
                        out[start:start + chunk, c] = s.max(axis=1)
                    else:
                        kk = min(int(k), s.shape[1])
                        top = np.partition(s, s.shape[1] - kk, axis=1)[:, -kk:]
                        out[start:start + chunk, c] = top.mean(axis=1)
        if drop_classes is not None and len(drop_classes):
            out = out.copy()
            out[:, np.asarray(drop_classes)] = -np.inf
        return out.astype(np.float32)

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, embeddings=self.embeddings, labels=self.labels, num_classes=self.num_classes,
                            sample_ids=self.sample_ids if self.sample_ids is not None else np.zeros(0, np.int64))

    @classmethod
    def load(cls, path: str | Path) -> "Gallery":
        d = np.load(path)
        ids = d["sample_ids"] if d["sample_ids"].size else None
        return cls(d["embeddings"], d["labels"], int(d["num_classes"]), ids)
