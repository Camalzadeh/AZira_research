"""Evaluation metrics: closed-set classification, presence, OOD, calibration, selective prediction
and open-set decisions. Inputs are numpy arrays; outputs are JSON-ready dicts (None = not computable).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)

from ..calibration.thresholds import threshold_at_tpr
from ..data.manifest import CATEGORIES
from ..decision import DECISIONS, Decision

SELECTIVE_COVERAGES = ("1.0", "0.95", "0.9", "0.8", "0.7", "0.5")
MAX_CURVE_POINTS = 200


def _rate(mask: np.ndarray) -> float | None:
    return float(np.mean(mask)) if mask.size else None


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]) -> dict:
    """Accuracy, balanced accuracy, macro / weighted P/R/F1, per-class table and confusion matrix.

    Macro averages (and balanced accuracy) are taken over classes present in y_true.
    """
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    labels = np.arange(len(class_names))
    if y_true.size != y_pred.size:
        raise ValueError(f"classification_metrics: {y_true.size} labels vs {y_pred.size} predictions")
    if y_true.size and (y_true.min() < 0 or y_true.max() >= len(labels)):
        raise ValueError("classification_metrics: y_true must be known-species indices in [0, C) "
                         "(filter out non-known samples first)")
    cm = confusion_matrix(y_true, y_pred, labels=labels) if y_true.size else np.zeros((len(labels),) * 2, int)
    out = {"n": int(y_true.size), "num_classes": len(labels), "num_classes_evaluated": 0,
           **{k: None for k in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
                                "macro_f1", "weighted_precision", "weighted_recall", "weighted_f1")},
           "per_class": [], "confusion_matrix": cm.tolist()}
    if y_true.size == 0:
        return out
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    present = s > 0
    out.update(
        num_classes_evaluated=int(present.sum()),
        accuracy=float(np.mean(y_true == y_pred)),
        balanced_accuracy=float(r[present].mean()),
        macro_precision=float(p[present].mean()), macro_recall=float(r[present].mean()),
        macro_f1=float(f[present].mean()),
        weighted_precision=float(np.average(p, weights=s)), weighted_recall=float(np.average(r, weights=s)),
        weighted_f1=float(np.average(f, weights=s)),
        per_class=[{"class": name, "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                    "support": int(s[i])} for i, name in enumerate(class_names)],
    )
    return out


def presence_metrics(labels: np.ndarray | None, probs: np.ndarray | None, t_absent: float | None,
                     t_present: float | None) -> dict:
    """Presence head (positive = organism visible). fpr = pest-free with p >= t_present,
    fnr = pest with p < t_absent, uncertain = t_absent <= p < t_present."""
    y = np.asarray([] if labels is None else labels).astype(np.int64).reshape(-1)
    p = np.asarray([] if probs is None else probs, dtype=np.float64).reshape(-1)
    pest, free = p[y == 1], p[y == 0]
    both = bool(pest.size and free.size)
    have_t = t_absent is not None and t_present is not None
    band = (lambda v: (v >= t_absent) & (v < t_present)) if have_t else None
    return {
        "counts": {"n": int(y.size), "pest": int(pest.size), "pest_free": int(free.size)},
        "auroc": float(roc_auc_score(y, p)) if both else None,
        "average_precision": float(average_precision_score(y, p)) if both else None,
        "t_absent": t_absent, "t_present": t_present,
        "fpr": _rate(free >= t_present) if t_present is not None else None,
        "fnr": _rate(pest < t_absent) if t_absent is not None else None,
        "uncertain_rate": _rate(band(p)) if have_t else None,
        "uncertain_rate_pest": _rate(band(pest)) if have_t else None,
        "uncertain_rate_pest_free": _rate(band(free)) if have_t else None,
    }


def ood_metrics(id_scores: np.ndarray | None, ood_scores: np.ndarray | None) -> dict:
    """Higher score = in-distribution. AUROC, AUPR (in: ID positive; out: OOD positive on -score) and
    FPR of OOD samples at the threshold keeping 95 % of ID samples (threshold_at_tpr)."""
    a = np.asarray([] if id_scores is None else id_scores, dtype=np.float64).reshape(-1)
    b = np.asarray([] if ood_scores is None else ood_scores, dtype=np.float64).reshape(-1)
    out = {"auroc": None, "aupr_in": None, "aupr_out": None, "fpr_at_95_tpr": None,
           "threshold_at_95_tpr": None, "n_id": int(a.size), "n_ood": int(b.size)}
    if a.size == 0 or b.size == 0:
        return out
    y = np.concatenate([np.ones(a.size), np.zeros(b.size)])
    s = np.concatenate([a, b])
    t95 = threshold_at_tpr(a, 0.95)
    out.update(auroc=float(roc_auc_score(y, s)), aupr_in=float(average_precision_score(y, s)),
               aupr_out=float(average_precision_score(1 - y, -s)),
               fpr_at_95_tpr=float(np.mean(b >= t95)), threshold_at_95_tpr=t95)
    return out


def calibration_metrics(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict:
    """ECE / MCE over equal-width confidence bins (lo, hi], NLL, multiclass Brier, reliability table."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = {"n": int(y.size), "ece": None, "mce": None, "nll": None, "brier": None, "accuracy": None,
           "mean_confidence": None,
           "reliability": {"bin_edges": edges.tolist(), "bin_accuracy": [None] * n_bins,
                           "bin_confidence": [None] * n_bins, "bin_count": [0] * n_bins}}
    if y.size == 0:
        return out
    if p.ndim != 2 or len(p) != y.size or y.min() < 0 or y.max() >= p.shape[1]:
        raise ValueError("calibration_metrics: need probs [N, C] and labels in [0, C) (known species only)")
    conf, correct = p.max(axis=1), (p.argmax(axis=1) == y).astype(np.float64)
    idx = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    nonempty = count > 0
    acc = np.bincount(idx, weights=correct, minlength=n_bins) / np.maximum(count, 1)
    mean_conf = np.bincount(idx, weights=conf, minlength=n_bins) / np.maximum(count, 1)
    gap = np.abs(acc - mean_conf)[nonempty]
    onehot = np.eye(p.shape[1])[y]
    out.update(
        ece=float(np.sum(count[nonempty] / y.size * gap)), mce=float(gap.max()),
        nll=float(-np.mean(np.log(np.clip(p[np.arange(y.size), y], 1e-12, 1.0)))),
        brier=float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
        accuracy=float(correct.mean()), mean_confidence=float(conf.mean()),
        reliability={"bin_edges": edges.tolist(),
                     "bin_accuracy": [float(v) if m else None for v, m in zip(acc, nonempty)],
                     "bin_confidence": [float(v) if m else None for v, m in zip(mean_conf, nonempty)],
                     "bin_count": count.astype(int).tolist()},
    )
    return out


def selective_metrics(confidence: np.ndarray, correct: np.ndarray) -> dict:
    """Risk-coverage curve (accept confidence >= t), AURC and accuracy of the most confident fractions.

    Ties are handled by thresholds: every sample's risk is the risk of accepting all samples with
    confidence >= its own; AURC is the mean of these risks.
    """
    c = np.asarray(confidence, dtype=np.float64).reshape(-1)
    k = np.asarray(correct, dtype=bool).reshape(-1)
    n = c.size
    if n == 0:
        return {"n": 0, "aurc": None, "risk_coverage": {"coverage": [], "risk": [], "threshold": []},
                "selective_accuracy_at": {key: None for key in SELECTIVE_COVERAGES}}
    order = np.argsort(-c, kind="stable")
    cs, cum = c[order], np.cumsum(k[order])
    accepted = np.searchsorted(-cs, -cs, side="right")  # samples with confidence >= each sample's
    risk = 1.0 - cum[accepted - 1] / accepted
    ends = np.unique(accepted)
    if ends.size > MAX_CURVE_POINTS:
        ends = ends[np.unique(np.linspace(0, ends.size - 1, MAX_CURVE_POINTS).round().astype(int))]
    at = {}
    for key in SELECTIVE_COVERAGES:
        m = int(np.clip(np.ceil(float(key) * n - 1e-9), 1, n))
        at[key] = float(cum[m - 1] / m)
    return {
        "n": int(n), "aurc": float(risk.mean()),
        "risk_coverage": {"coverage": (ends / n).tolist(), "risk": (1.0 - cum[ends - 1] / ends).tolist(),
                          "threshold": cs[ends - 1].tolist()},
        "selective_accuracy_at": at,
    }


def open_set_metrics(categories: Sequence[str], decisions: Sequence[str], species_true: np.ndarray,
                     species_pred: np.ndarray) -> dict:
    """Decision quality per category (names from CATEGORIES); species_pred = top-1 candidate index.

    known: acceptance_rate (known_pest), accepted_accuracy, overall_correct_rate (accepted & correct)
    unknown / other: rejection_rate (not known_pest), flagged_unknown_rate, as_no_pest_rate (should be
    low), misidentified_rate (known_pest); pest_free: no_pest_rate, false_pest_rate (known_pest),
    false_organism_rate (known_pest or unknown_organism).
    """
    cats = np.asarray(categories).astype(str).reshape(-1)
    dec = np.asarray(decisions).astype(str).reshape(-1)
    st = np.asarray(species_true, dtype=np.int64).reshape(-1)
    sp = np.asarray(species_pred, dtype=np.int64).reshape(-1)
    if not (cats.size == dec.size == st.size == sp.size):
        raise ValueError("open_set_metrics: inputs must have equal length")
    out: dict = {"n": int(cats.size)}
    rows = [c for c in CATEGORIES if (cats == c).any()]
    for c in rows:
        m = cats == c
        d = dec[m]
        counts = {x: int(np.sum(d == x)) for x in DECISIONS}
        rate = {x: counts[x] / d.size for x in DECISIONS}
        entry = {"n": int(d.size), "decisions": counts, "uncertain_rate": rate[Decision.UNCERTAIN.value],
                 "retake_rate": rate[Decision.RETAKE.value]}
        if c == "known":
            accepted = d == Decision.KNOWN_PEST.value
            right = accepted & (sp[m] == st[m])
            entry.update(acceptance_rate=float(accepted.mean()),
                         accepted_accuracy=float(right.sum() / accepted.sum()) if accepted.any() else None,
                         overall_correct_rate=float(right.mean()))
        elif c in ("unknown", "other"):
            entry.update(rejection_rate=1.0 - rate[Decision.KNOWN_PEST.value],
                         flagged_unknown_rate=rate[Decision.UNKNOWN.value],
                         as_no_pest_rate=rate[Decision.NO_PEST.value],
                         misidentified_rate=rate[Decision.KNOWN_PEST.value])
        elif c == "pest_free":
            entry.update(no_pest_rate=rate[Decision.NO_PEST.value],
                         false_pest_rate=rate[Decision.KNOWN_PEST.value],
                         false_organism_rate=rate[Decision.KNOWN_PEST.value] + rate[Decision.UNKNOWN.value])
        out[c] = entry
    out["decision_matrix"] = {"rows": rows, "cols": list(DECISIONS),
                              "counts": [[out[c]["decisions"][x] for x in DECISIONS] for c in rows]}
    return out
