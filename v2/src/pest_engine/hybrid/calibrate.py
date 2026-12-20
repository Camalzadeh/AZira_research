"""Fit the hybrid recogniser on VALIDATION outputs: temperatures, branch weight w and every threshold.

Same protocol as pest_engine.calibration: the gallery and the presence probe come from train, all
operating points from val (known species; pest-free photos for presence), test is never read here.

    t_fs, t_zs               temperatures of the two softmaxes (val NLL, pest_engine's fit_temperature)
    w                        branch weight, grid search on fused val NLL (fusion.weight_grid)
    t_fs / t_zs gates        similarity thresholds keeping ood_target_tpr of val known photos
    confidence_threshold     fused top-1, smallest threshold reaching species_target_selective_accuracy
    text_only_threshold      same idea for text-only answers, fitted by a leave-one-species-out
                             simulation: drop each species' gallery in turn and treat it as text-only
    presence thresholds      pest_engine.calibration.thresholds.presence_thresholds on the probe output
"""
from __future__ import annotations

import numpy as np

from ..calibration.temperature import fit_temperature
from ..calibration.thresholds import confidence_threshold, presence_thresholds, threshold_at_tpr
from ..utils import get_logger, now_iso
from .fusion import BranchScores, FusionParams, branch_scores, fuse, fused_probs, nll, stable_softmax
from .gallery import Gallery

log = get_logger("hybrid.calibrate")

OVERRIDE_KEYS = ("t_fs_temperature", "t_zs_temperature", "w", "t_fs", "t_zs", "confidence_threshold",
                 "text_only_threshold", "presence_t_absent", "presence_t_present")


def fit_weight(p_fs: np.ndarray, p_zs: np.ndarray, labels: np.ndarray, gallery_index: np.ndarray,
               grid) -> tuple[float, dict]:
    table = {float(w): nll(fuse(p_fs, p_zs, gallery_index, float(w)), labels) for w in grid}
    best = min(table, key=table.get)
    return best, table


def simulate_text_only(z: np.ndarray, labels: np.ndarray, gallery: Gallery, text_emb: np.ndarray,
                       params: FusionParams, gallery_index: np.ndarray, gcfg: dict) -> dict:
    """Leave-one-species-out: for every known species c, drop its gallery column and collect the answers
    whose fused top-1 is c (now a text-only species). Returns confidences, correctness and per-species
    recall (how often photos of c still come out as c)."""
    conf, correct, recall = [], [], {}
    for c in range(gallery.num_classes):
        s = branch_scores(z, gallery, text_emb, gcfg["mode"], gcfg["knn_k"], drop_classes=np.array([c]))
        p = fused_probs(s, params, gallery_index)["p"]
        top1 = p.argmax(axis=1)
        sel = top1 == gallery_index[c]
        conf.append(p[sel, gallery_index[c]])
        correct.append(labels[sel] == c)
        mine = labels == c
        recall[c] = float(np.mean(top1[mine] == gallery_index[c])) if mine.any() else None
    return {"confidence": np.concatenate(conf) if conf else np.zeros(0),
            "correct": np.concatenate(correct) if correct else np.zeros(0, bool), "recall": recall}


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    if not len(pos) or not len(neg):
        return None
    from sklearn.metrics import roc_auc_score

    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    s = np.where(np.isfinite(s), s, -1e9)
    return float(roc_auc_score(y, s))


def fit_hybrid_calibration(val: dict, gallery: Gallery, text_emb: np.ndarray, universe, cfg: dict,
                           probe=None, presence_used: bool = False) -> dict:
    """`val` = cached val embeddings (z, species, category, presence). Returns calibration.json content."""
    ccfg, gcfg, fcfg = cfg["calibration"], cfg["gallery"], cfg["fusion"]
    overrides = dict(ccfg.get("overrides") or {})
    unknown_keys = set(overrides) - set(OVERRIDE_KEYS)
    if unknown_keys:
        raise ValueError(f"calibration.overrides: unknown keys {sorted(unknown_keys)} (allowed: {OVERRIDE_KEYS})")
    gidx = universe.gallery_index
    known = val["category"] == "known"
    if known.sum() < 2:
        raise ValueError("Validation has fewer than 2 known-species photos: cannot calibrate")
    zk, yk = val["z"][known], val["species"][known].astype(np.int64)

    s_known = branch_scores(zk, gallery, text_emb, gcfg["mode"], gcfg["knn_k"])
    t_fs_temp = float(overrides.get("t_fs_temperature") or fit_temperature(s_known.fs, yk))
    t_zs_temp = float(overrides.get("t_zs_temperature") or fit_temperature(s_known.zs, yk))
    p_fs, p_zs = stable_softmax(s_known.fs, t_fs_temp), stable_softmax(s_known.zs, t_zs_temp)
    if overrides.get("w") is not None or fcfg.get("weight") is not None:
        w = float(overrides.get("w", fcfg.get("weight")))
        w_table = {}
    else:
        w, w_table = fit_weight(p_fs, p_zs, yk, gidx, fcfg["weight_grid"])
    params = FusionParams(t_fs=t_fs_temp, t_zs=t_zs_temp, w=w)
    p = fuse(p_fs, p_zs, gidx, w)

    tpr = float(ccfg["ood_target_tpr"])
    t_fs = float(overrides.get("t_fs", threshold_at_tpr(s_known.s_fs, tpr)))
    t_zs = float(overrides.get("t_zs", threshold_at_tpr(s_known.s_zs, tpr)))

    top1 = p.argmax(axis=1)
    conf_fit = confidence_threshold(p.max(axis=1), top1 == yk, float(ccfg["species_target_selective_accuracy"]),
                                    float(ccfg.get("species_min_confidence") or 0.0))
    sim = simulate_text_only(zk, yk, gallery, text_emb, params, gidx, gcfg)
    text_fit = confidence_threshold(sim["confidence"], sim["correct"],
                                    float(ccfg["text_only_target_selective_accuracy"]),
                                    float(ccfg.get("species_min_confidence") or 0.0))
    conf_t = float(overrides.get("confidence_threshold", conf_fit["threshold"]))
    text_t = float(overrides.get("text_only_threshold", max(text_fit["threshold"], conf_t)))

    presence = {"used": False}
    if presence_used and probe is not None:
        pp = probe.prob(val["z"])
        fit = presence_thresholds(pp, val["presence"], float(ccfg["presence_target_recall"]),
                                  float(ccfg["presence_target_fpr"]))
        presence = {"used": True, "t_absent": float(overrides.get("presence_t_absent", fit["t_absent"])),
                    "t_present": float(overrides.get("presence_t_present", fit["t_present"])), "fit": fit}

    novel = np.isin(val["category"], ["unknown", "other"])
    s_all = branch_scores(val["z"], gallery, text_emb, gcfg["mode"], gcfg["knn_k"])
    diagnostics = {
        "val_known": int(known.sum()),
        "val_novel": int(novel.sum()),
        "accuracy_few_shot": float(np.mean(gidx[p_fs.argmax(axis=1)] == yk)),
        "accuracy_zero_shot": float(np.mean(p_zs.argmax(axis=1) == yk)),
        "accuracy_fused": float(np.mean(top1 == yk)),
        "nll_by_w": w_table,
        "text_only_recall_by_species": {universe.names[gidx[c]]: r for c, r in sim["recall"].items()},
        "auroc_known_vs_novel": {"s_fs": _auroc(s_all.s_fs[known], s_all.s_fs[novel]),
                                 "s_zs": _auroc(s_all.s_zs[known], s_all.s_zs[novel])},
    }
    log.info("val accuracy: few-shot %.3f, zero-shot %.3f, fused %.3f (w=%.2f)",
             diagnostics["accuracy_few_shot"], diagnostics["accuracy_zero_shot"], diagnostics["accuracy_fused"], w)
    return {
        "created": now_iso(),
        "fitted_on": "val",
        "fusion": params.to_json(),
        "thresholds": {"t_fs": t_fs, "t_zs": t_zs, "confidence_threshold": conf_t, "text_only_threshold": text_t,
                       "confidence_fit": conf_fit, "text_only_fit": text_fit, "ood_target_tpr": tpr},
        "presence": presence,
        "overrides": overrides,
        "diagnostics": diagnostics,
    }
