"""Scores of the two branches and their fusion into one probability over the species universe.

Index conventions (they line up by construction, see knowledge.build_universe):
    gallery column g  = class_map species index g
    universe index u  = class_map species index for u < num_known, text-only species after them
So a known sample's `species_idx` is its gallery column and its universe index at the same time.

    p_fs = softmax(fs_scores / T_fs)               over gallery species   [N, G]
    p_zs = softmax(zs_scores / T_zs)               over the universe       [N, U]
    p    = w * scatter(p_fs -> universe) + (1 - w) * p_zs                  [N, U]

Text-only species can only receive the zero-shot share (1 - w); decision rule 7 additionally asks
for their own, stricter confidence threshold.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .gallery import Gallery


@dataclass
class FusionParams:
    t_fs: float = 1.0      # temperature of the few-shot softmax (on cosine scores)
    t_zs: float = 1.0      # temperature of the zero-shot softmax
    w: float = 0.5         # weight of the few-shot branch

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class BranchScores:
    fs: np.ndarray         # [N, G] gallery cosine scores (-inf for dropped columns)
    zs: np.ndarray         # [N, U] text cosine scores

    @property
    def s_fs(self) -> np.ndarray:
        """Best few-shot similarity per sample (-inf if every column was dropped)."""
        return self.fs.max(axis=1) if self.fs.shape[1] else np.full(len(self.fs), -np.inf, np.float32)

    @property
    def s_zs(self) -> np.ndarray:
        return self.zs.max(axis=1)


def branch_scores(z: np.ndarray, gallery: Gallery, text_embeddings: np.ndarray, mode: str, k: int,
                  drop_classes: np.ndarray | None = None) -> BranchScores:
    fs = gallery.scores(z, mode=mode, k=k, drop_classes=drop_classes)
    zn = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    zs = (zn @ np.asarray(text_embeddings, dtype=np.float32).T).astype(np.float32)
    return BranchScores(fs=fs, zs=zs)


def stable_softmax(scores: np.ndarray, temperature: float) -> np.ndarray:
    """Softmax over the last axis; -inf columns get 0, an all -inf row gives all zeros (not NaN)."""
    x = np.asarray(scores, dtype=np.float64) / float(temperature)
    mx = np.max(x, axis=-1, keepdims=True)
    finite = np.isfinite(mx)
    e = np.where(np.isfinite(x), np.exp(x - np.where(finite, mx, 0.0)), 0.0)
    s = e.sum(axis=-1, keepdims=True)
    return np.where(s > 0, e / np.where(s > 0, s, 1.0), 0.0)


def fuse(p_fs: np.ndarray, p_zs: np.ndarray, gallery_index: np.ndarray, w: float) -> np.ndarray:
    """[N, U] fused probabilities. Rows whose few-shot part is all zero fall back to p_zs alone."""
    p = (1.0 - w) * np.asarray(p_zs, dtype=np.float64)
    fs_mass = p_fs.sum(axis=1, keepdims=True)
    p[:, gallery_index] += w * p_fs
    return np.where(fs_mass > 0, p, p_zs)


def fused_probs(scores: BranchScores, params: FusionParams, gallery_index: np.ndarray) -> dict:
    p_fs = stable_softmax(scores.fs, params.t_fs)
    p_zs = stable_softmax(scores.zs, params.t_zs)
    return {"p_fs": p_fs, "p_zs": p_zs, "p": fuse(p_fs, p_zs, gallery_index, params.w)}


def nll(p: np.ndarray, labels: np.ndarray, eps: float = 1e-12) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(labels)), labels], eps, 1.0))))
