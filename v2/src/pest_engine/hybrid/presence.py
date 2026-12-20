"""Presence probe: "is any organism visible?" as logistic regression on the frozen image embedding.

The hybrid encoder has no presence head, so a linear probe takes its place. It is fitted on TRAIN
embeddings (pest + other organisms = 1, pest-free = 0) and its two thresholds are chosen on
validation with pest_engine.calibration.thresholds.presence_thresholds, as for the DINOv3 model.
Without pest-free photos in train and val it is disabled and `no_pest` cannot occur.
On the phone it is one dot product: p = sigmoid(w . z + b).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit

from ..utils import get_logger

log = get_logger("hybrid.presence")


@dataclass
class PresenceProbe:
    weight: np.ndarray   # [D]
    bias: float

    def prob(self, z: np.ndarray) -> np.ndarray:
        return expit(np.asarray(z, dtype=np.float64) @ self.weight + self.bias)

    def save(self, path: str | Path) -> None:
        np.savez(path, weight=self.weight.astype(np.float32), bias=np.float32(self.bias))

    @classmethod
    def load(cls, path: str | Path) -> "PresenceProbe":
        d = np.load(path)
        return cls(weight=d["weight"].astype(np.float64), bias=float(d["bias"]))


def presence_possible(train_presence: np.ndarray, val_presence: np.ndarray) -> bool:
    """Both splits need pest (1) and pest-free (0) photos."""
    return all(len(np.unique(p)) == 2 for p in (train_presence, val_presence))


def fit_presence_probe(z: np.ndarray, presence: np.ndarray, c: float = 1.0, seed: int = 0) -> PresenceProbe:
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(presence).astype(int)
    clf = LogisticRegression(C=float(c), class_weight="balanced", max_iter=2000, random_state=seed)
    clf.fit(np.asarray(z, dtype=np.float64), y)
    log.info("Presence probe fitted on %d photos (%d pest-free)", len(y), int((y == 0).sum()))
    return PresenceProbe(weight=clf.coef_[0].astype(np.float64), bias=float(clf.intercept_[0]))
