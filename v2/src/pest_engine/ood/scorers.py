"""Open-set (out-of-distribution) scorers. Every score is HIGHER = more in-distribution (known species).

Embedding scorers (prototype, mahalanobis, knn) keep reference statistics fitted ONLY on train
embeddings of known species (`fit_scorers` refuses any other split); logit scorers (energy, msp)
need no fitting. Rejection thresholds are chosen on validation by `calibration.thresholds`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import logsumexp

from ..calibration.temperature import softmax
from ..utils import get_logger

log = get_logger("ood")

OOD_METHODS = ("prototype", "mahalanobis", "knn", "energy", "msp")
STATE_FORMAT = "pest_engine.ood.v1"


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def _class_means(z: np.ndarray, labels: np.ndarray, num_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-class mean rows [C, E] and a mask of classes that have at least one sample."""
    means = np.zeros((num_classes, z.shape[1]))
    present = np.zeros(num_classes, dtype=bool)
    for c in range(num_classes):
        m = labels == c
        if m.any():
            means[c], present[c] = z[m].mean(axis=0), True
    if not present.all():
        log.warning("OOD fit: classes without training embeddings: %s", np.flatnonzero(~present).tolist())
    return means, present


class OODScorer:
    """Interface: fit (no-op for logit scorers) -> score -> state_dict / load_state_dict."""

    name = ""

    def fit(self, embeddings: np.ndarray, labels: np.ndarray, num_classes: int) -> "OODScorer":
        return self

    def score(self, embeddings: np.ndarray | None, logits: np.ndarray | None) -> np.ndarray:
        raise NotImplementedError

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> "OODScorer":
        return self

    def _require(self, value: Any) -> Any:
        if value is None:
            raise RuntimeError(f"{self.name} scorer is not fitted")
        return value


class PrototypeScorer(OODScorer):
    """Class prototype = re-normalized mean of L2-normalized train embeddings; score = max cosine."""

    name = "prototype"

    def __init__(self) -> None:
        self.prototypes: np.ndarray | None = None  # [C, E] unit rows (zero row = class without data)

    def fit(self, embeddings, labels, num_classes):
        means, _ = _class_means(l2_normalize(embeddings), np.asarray(labels), num_classes)
        self.prototypes = l2_normalize(means)
        return self

    def similarities(self, embeddings: np.ndarray) -> np.ndarray:
        """Cosine similarity of every embedding to every prototype, [N, C]."""
        return l2_normalize(embeddings) @ self._require(self.prototypes).T

    def score(self, embeddings, logits=None):
        """Max cosine over classes that had training data (a zero row must not floor the score at 0)."""
        sims = self.similarities(embeddings)
        present = np.linalg.norm(self.prototypes, axis=1) > 0
        return sims[:, present].max(axis=1) if present.any() else np.full(len(sims), -1.0)

    def state_dict(self):
        return {"prototypes": self._require(self.prototypes)}

    def load_state_dict(self, state):
        self.prototypes = np.asarray(state["prototypes"], dtype=np.float64)
        return self


class MahalanobisScorer(OODScorer):
    """Class-conditional Gaussians with a shared covariance on L2-normalized embeddings.

    shrinkage 'auto' = Ledoit-Wolf on class-centred embeddings; a float s gives
    (1 - s) * S + s * tr(S) / d * I. Score = -min_c squared Mahalanobis distance.
    """

    name = "mahalanobis"

    def __init__(self, shrinkage: str | float | None = "auto") -> None:
        if shrinkage in (None, "auto"):
            shrinkage = "auto"
        elif not 0.0 <= float(shrinkage) <= 1.0:
            raise ValueError(f"mahalanobis shrinkage must be 'auto' or in [0, 1], got {shrinkage}")
        else:
            shrinkage = float(shrinkage)
        self.shrinkage = shrinkage
        self.shrinkage_used: float | None = None
        self.means: np.ndarray | None = None      # [C', E] means of classes with data
        self.precision: np.ndarray | None = None  # [E, E]

    def fit(self, embeddings, labels, num_classes):
        z = l2_normalize(embeddings)
        labels = np.asarray(labels, dtype=np.int64)
        means, present = _class_means(z, labels, num_classes)
        centred = z - means[labels]
        if self.shrinkage == "auto":
            from sklearn.covariance import LedoitWolf
            lw = LedoitWolf(assume_centered=True).fit(centred)
            cov, self.shrinkage_used = lw.covariance_, float(lw.shrinkage_)
        else:
            s = float(self.shrinkage)
            emp = centred.T @ centred / len(centred)
            cov = (1.0 - s) * emp + s * np.trace(emp) / emp.shape[0] * np.eye(emp.shape[0])
            self.shrinkage_used = s
        self.precision = np.linalg.pinv(cov, hermitian=True)
        self.means = means[present]
        return self

    def score(self, embeddings, logits=None):
        prec, mu = self._require(self.precision), self._require(self.means)
        z = l2_normalize(embeddings)
        zp = z @ prec
        d2 = (np.einsum("ij,ij->i", zp, z)[:, None] - 2.0 * zp @ mu.T
              + np.einsum("ij,ij->i", mu @ prec, mu)[None, :])
        return -d2.min(axis=1)

    def state_dict(self):
        return {"shrinkage": self.shrinkage, "shrinkage_used": self.shrinkage_used,
                "means": self._require(self.means), "precision": self._require(self.precision)}

    def load_state_dict(self, state):
        self.shrinkage = state["shrinkage"]
        self.shrinkage_used = state.get("shrinkage_used")
        self.means = np.asarray(state["means"], dtype=np.float64)
        self.precision = np.asarray(state["precision"], dtype=np.float64)
        return self


class KNNScorer(OODScorer):
    """Score = cosine similarity to the k-th nearest normalized train embedding (Sun et al. 2022)."""

    name = "knn"

    def __init__(self, k: int = 10, chunk_size: int = 1024) -> None:
        if int(k) < 1:
            raise ValueError("knn k must be >= 1")
        self.k, self.chunk_size = int(k), int(chunk_size)
        self.bank: np.ndarray | None = None  # [N, E] float32 unit rows

    def fit(self, embeddings, labels, num_classes):
        self.bank = l2_normalize(embeddings).astype(np.float32)
        return self

    def score(self, embeddings, logits=None):
        bank = self._require(self.bank)
        z = l2_normalize(embeddings).astype(np.float32)
        k = min(self.k, len(bank))
        out = np.empty(len(z), dtype=np.float64)
        for i in range(0, len(z), self.chunk_size):
            sims = z[i:i + self.chunk_size] @ bank.T
            out[i:i + self.chunk_size] = -np.partition(-sims, k - 1, axis=1)[:, k - 1]
        return out

    def state_dict(self):
        return {"k": self.k, "bank": self._require(self.bank)}

    def load_state_dict(self, state):
        self.k = int(state["k"])
        self.bank = np.asarray(state["bank"], dtype=np.float32)
        return self


class EnergyScorer(OODScorer):
    """Negative free energy: T * logsumexp(logits / T) (Liu et al. 2020)."""

    name = "energy"

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(temperature)

    def score(self, embeddings, logits):
        t = self.temperature
        return t * logsumexp(np.asarray(logits, dtype=np.float64) / t, axis=1)

    def state_dict(self):
        return {"temperature": self.temperature}

    def load_state_dict(self, state):
        self.temperature = float(state["temperature"])
        return self


class MSPScorer(OODScorer):
    """Maximum softmax probability of the (uncalibrated) species logits (Hendrycks & Gimpel 2017)."""

    name = "msp"

    def score(self, embeddings, logits):
        return softmax(logits).max(axis=1)


SCORER_CLASSES: dict[str, type[OODScorer]] = {
    "prototype": PrototypeScorer, "mahalanobis": MahalanobisScorer, "knn": KNNScorer,
    "energy": EnergyScorer, "msp": MSPScorer,
}


def build_scorers(ood_cfg: dict) -> dict[str, OODScorer]:
    """Scorers for `ood.methods` plus the primary / secondary method if they are not listed."""
    methods = list(ood_cfg.get("methods") or [])
    for extra in (ood_cfg.get("primary"), ood_cfg.get("secondary")):
        if extra and extra not in methods:
            methods.append(extra)
    unknown = [m for m in methods if m not in OOD_METHODS]
    if unknown:
        raise ValueError(f"Unknown OOD method(s) {unknown}; available: {list(OOD_METHODS)}")
    factories = {
        "prototype": lambda: PrototypeScorer(),
        "mahalanobis": lambda: MahalanobisScorer(ood_cfg.get("mahalanobis_shrinkage", "auto")),
        "knn": lambda: KNNScorer(int(ood_cfg.get("knn_k", 10))),
        "energy": lambda: EnergyScorer(float(ood_cfg.get("energy_temperature", 1.0))),
        "msp": lambda: MSPScorer(),
    }
    return {m: factories[m]() for m in methods}


def fit_scorers(scorers: dict[str, OODScorer], embeddings: np.ndarray, labels: np.ndarray,
                num_classes: int, source_split: str, max_samples: int | None = None,
                seed: int = 0) -> dict[str, OODScorer]:
    """Fit all scorers on TRAIN embeddings of known species (labels in [0, num_classes))."""
    if source_split != "train":
        raise ValueError(f"OOD reference statistics must be fitted on the train split only, got '{source_split}'")
    emb = np.asarray(embeddings)
    labels = np.asarray(labels, dtype=np.int64)
    if emb.ndim != 2 or len(emb) != len(labels) or len(emb) == 0:
        raise ValueError(f"need non-empty embeddings [N, E] with N labels, got {emb.shape} and {labels.shape}")
    if labels.min() < 0 or labels.max() >= num_classes:
        raise ValueError("OOD scorers are fitted on known-species embeddings only (labels in [0, num_classes))")
    if max_samples and len(emb) > int(max_samples):
        idx = np.sort(np.random.default_rng(seed).choice(len(emb), int(max_samples), replace=False))
        log.info("OOD fit: subsampled %d of %d train embeddings (seed %d)", len(idx), len(emb), seed)
        emb, labels = emb[idx], labels[idx]
    for name, scorer in scorers.items():
        scorer.fit(emb, labels, num_classes)
        log.info("OOD scorer '%s' fitted on %d train embeddings", name, len(emb))
    return scorers


def score_all(scorers: dict[str, OODScorer], embeddings: np.ndarray | None,
              logits: np.ndarray | None) -> dict[str, np.ndarray]:
    return {name: np.asarray(s.score(embeddings, logits), dtype=np.float64) for name, s in scorers.items()}


def _to_torch(obj: Any) -> Any:
    """numpy -> tensors so the file loads with torch.load(weights_only=True)."""
    if isinstance(obj, dict):
        return {str(k): _to_torch(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_torch(v) for v in obj]
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in "biuf":  # numeric / bool -> tensor; strings, objects -> plain lists
            return torch.from_numpy(np.ascontiguousarray(obj))
        return _to_torch(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _to_numpy(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _to_numpy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_numpy(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return obj.numpy()
    return obj


def save_ood_state(path: str | Path, scorers: dict[str, OODScorer], extra: dict | None = None) -> None:
    """Write fitted scorer states (+ free-form `extra`, e.g. fit provenance) atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": STATE_FORMAT,
               "scorers": {k: {"method": s.name, "state": _to_torch(s.state_dict())} for k, s in scorers.items()},
               "extra": _to_torch(extra or {})}
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_ood_state(path: str | Path) -> tuple[dict[str, OODScorer], dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != STATE_FORMAT:
        raise ValueError(f"{path} is not a {STATE_FORMAT} file")
    scorers = {k: SCORER_CLASSES[e["method"]]().load_state_dict(_to_numpy(e["state"]))
               for k, e in payload["scorers"].items()}
    return scorers, _to_numpy(payload["extra"])
