"""Operating-point selection on VALIDATION outputs and the full calibration fit (calibration.json).

Nothing here looks at the test split: OOD reference statistics come from train (ood.scorers),
temperatures and every threshold come from validation, the test split is only evaluated. Held-out
species placed in val (holdout.val_unknown_classes, category 'unknown') never set a temperature or a
threshold: they only appear in the diagnostics.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from ..data.manifest import CATEGORIES, CATEGORY_INDEX
from ..decision import DECISIONS, DecisionPolicy, presence_allowed
from ..utils import get_logger
from .temperature import fit_binary_temperature, fit_temperature, sigmoid, softmax

log = get_logger("calibration")

OVERRIDE_KEYS = ("species_temperature", "presence_temperature", "ood_threshold", "ood_thresholds",
                 "confidence_threshold", "presence_t_absent", "presence_t_present")
MIN_FALLBACK_COVERAGE = 0.2
_EPS = 1e-9


def _mean(mask: np.ndarray) -> float | None:
    return float(np.mean(mask)) if mask.size else None


def threshold_at_tpr(id_scores: np.ndarray, target_tpr: float) -> float:
    """Largest t with mean(id_scores >= t) >= target_tpr (higher score = in-distribution)."""
    s = np.asarray(id_scores, dtype=np.float64).reshape(-1)
    s = np.sort(s[~np.isnan(s)])[::-1]
    if s.size == 0:
        raise ValueError("threshold_at_tpr: no in-distribution scores")
    k = int(np.clip(np.ceil(float(target_tpr) * s.size - _EPS), 1, s.size))
    return float(s[k - 1])


def presence_thresholds(probs: np.ndarray, labels: np.ndarray, target_recall: float,
                        target_fpr: float) -> dict:
    """Two presence thresholds: p < t_absent -> no_pest, t_absent <= p < t_present -> uncertain.

    t_absent  = largest t with recall(p >= t | pest) >= target_recall
    t_present = smallest t with FPR(p >= t | pest_free) <= target_fpr
    If t_present <= t_absent the band collapses (t_present = t_absent).
    """
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(labels).astype(np.int64).reshape(-1)
    pest, free = p[y == 1], p[y == 0]
    notes = []
    if pest.size:
        t_absent = threshold_at_tpr(pest, target_recall)
    else:
        t_absent = 0.0
        notes.append("no pest images: absent threshold disabled (0)")
    if free.size:
        allowed = int(np.floor(float(target_fpr) * free.size + _EPS))  # pest-free images allowed above t
        desc = np.sort(free)[::-1]
        t_present = 0.0 if allowed >= free.size else float(np.nextafter(desc[allowed], np.inf))
    else:
        t_present = t_absent
        notes.append("no pest-free images: no uncertain band")
    if t_present <= t_absent:
        if free.size and pest.size:
            notes.append("present threshold <= absent threshold: no uncertain band")
        t_present = t_absent
    elif t_present > 1.0:
        notes.append("too many pest-free images at probability 1: t_present > 1, every image with "
                     "p >= t_absent is 'uncertain'")
        log.warning("presence_thresholds: %s", notes[-1])
    return {
        "t_absent": t_absent, "t_present": t_present,
        "target_recall": float(target_recall), "target_fpr": float(target_fpr),
        "achieved_recall": _mean(pest >= t_absent), "achieved_fpr": _mean(free >= t_present),
        "uncertain_rate_pest": _mean((pest >= t_absent) & (pest < t_present)),
        "uncertain_rate_pest_free": _mean((free >= t_absent) & (free < t_present)),
        "n_pest": int(pest.size), "n_pest_free": int(free.size),
        "note": "; ".join(notes),
    }


def confidence_threshold(confidence: np.ndarray, correct: np.ndarray, target_accuracy: float,
                         min_threshold: float = 0.0) -> dict:
    """Smallest t >= min_threshold whose accepted set (confidence >= t) reaches target_accuracy.

    The smallest such t maximizes coverage. If no t reaches the target, the t with the best selective
    accuracy among those keeping coverage >= 0.2 is returned with achievable=False.
    """
    conf = np.asarray(confidence, dtype=np.float64).reshape(-1)
    ok = np.asarray(correct, dtype=bool).reshape(-1)
    n = conf.size
    result = {"threshold": float(min_threshold), "coverage": 0.0 if n else None, "selective_accuracy": None,
              "achievable": False, "target_accuracy": float(target_accuracy), "n": int(n)}
    order = np.argsort(conf, kind="stable")
    c, k = conf[order], ok[order]
    suffix_correct = np.concatenate([np.cumsum(k[::-1])[::-1], [0]])  # correct among c[i:]
    cands = np.unique(np.concatenate([[float(min_threshold)], c[c >= min_threshold]]))  # ascending
    start = np.searchsorted(c, cands, side="left")
    n_acc = n - start
    keep = n_acc > 0
    if not keep.any():
        log.warning("confidence_threshold: no sample reaches min_threshold %.3f", min_threshold)
        return result
    cands, start, n_acc = cands[keep], start[keep], n_acc[keep]
    acc, cov = suffix_correct[start] / n_acc, n_acc / n
    hits = np.flatnonzero(acc >= float(target_accuracy) - _EPS)
    if hits.size:
        i, achievable = int(hits[0]), True
    else:
        pool = np.flatnonzero(cov >= MIN_FALLBACK_COVERAGE)
        i = int(pool[np.argmax(acc[pool])]) if pool.size else 0
        achievable = False
        log.warning("confidence_threshold: target accuracy %.3f not reachable; best %.3f at coverage %.3f",
                    target_accuracy, acc[i], cov[i])
    result.update(threshold=float(cands[i]), coverage=float(cov[i]), selective_accuracy=float(acc[i]),
                  achievable=achievable)
    return result


def fit_calibration(val: dict, ood_val_scores: dict[str, np.ndarray], cfg: dict,
                    presence_trained: bool) -> dict:
    """Fit temperatures and all thresholds on validation outputs -> calibration.json content.

    `val`: species_logits [N, C], presence_logit [N], species [N] (-1 = not a known species),
    presence [N], category [N] (CATEGORY_INDEX). `ood_val_scores`: method -> [N] scores from scorers
    fitted on train. `calibration.overrides` replace a fitted value where it is determined, so every
    downstream threshold is consistent with it (e.g. an overridden temperature feeds the confidence
    threshold).
    """
    ccfg, ocfg, dcfg = cfg["calibration"], cfg["ood"], cfg["decision"]
    overrides = {k: v for k, v in (ccfg.get("overrides") or {}).items() if v is not None}
    bad = sorted(set(overrides) - set(OVERRIDE_KEYS))
    if bad:
        raise ValueError(f"Unknown calibration override(s) {bad}; allowed: {list(OVERRIDE_KEYS)}")
    applied: list[str] = []

    def pick(key: str, fitted: float) -> float:
        if key not in overrides:
            return fitted
        value = float(overrides[key])
        if key.endswith("temperature") and not value > 0:
            raise ValueError(f"override {key} must be > 0, got {overrides[key]}")
        applied.append(key)
        log.warning("calibration override %s = %s (fitted value %s)", key, value, fitted)
        return value

    logits = np.asarray(val["species_logits"], dtype=np.float64)
    species = np.asarray(val["species"], dtype=np.int64)
    presence = np.asarray(val["presence"], dtype=np.int64)
    category = np.asarray(val["category"], dtype=np.int64)
    known = (category == CATEGORY_INDEX["known"]) & (species >= 0)
    if not known.any():
        raise ValueError("validation split has no known-species samples; cannot calibrate")
    fit_rows = category != CATEGORY_INDEX["unknown"]  # held-out species in val: diagnostics only

    # 1. species temperature on known validation images
    t_species = fit_temperature(logits[known], species[known]) if ccfg.get("species_temperature", True) else 1.0
    t_species = pick("species_temperature", t_species)

    # 2. presence: only if trained, allowed by config and both labels exist in validation (known / other /
    #    pest-free images; held-out species never shape the gate that must also catch unseen organisms)
    p_labels = presence[fit_rows]
    both_labels = bool((p_labels == 1).any() and (p_labels == 0).any())
    presence_used = bool(presence_trained) and presence_allowed(dcfg) and both_labels
    presence_note = ("" if presence_used else
                     "presence head not trained" if not presence_trained else
                     "decision.use_presence is false" if not presence_allowed(dcfg) else
                     "validation lacks pest / pest-free labels")
    if presence_note:
        log.info("presence gate disabled: %s", presence_note)
    t_presence = None
    if presence_used:
        plogit = np.asarray(val["presence_logit"], dtype=np.float64)[fit_rows]
        t_presence = fit_binary_temperature(plogit, p_labels) if ccfg.get("presence_temperature", True) else 1.0
        t_presence = pick("presence_temperature", t_presence)

    # 3. OOD threshold for every method at the target TPR on known validation images
    primary, secondary = ocfg["primary"], ocfg.get("secondary") or None
    scores = {m: np.asarray(s, dtype=np.float64).reshape(-1) for m, s in ood_val_scores.items()}
    for m, s in scores.items():
        if len(s) != len(category):
            raise ValueError(f"OOD scores '{m}' have {len(s)} entries, validation has {len(category)}")
    for m in filter(None, (primary, secondary)):
        if m not in scores:
            raise ValueError(f"OOD method '{m}' (primary/secondary) has no validation scores")
    target_tpr = float(ccfg["ood_target_tpr"])
    ood_thresholds = {m: threshold_at_tpr(s[known], target_tpr) for m, s in scores.items()}
    for m, t in (overrides.get("ood_thresholds") or {}).items():
        if m not in ood_thresholds:
            raise ValueError(f"override ood_thresholds.{m}: no such OOD method")
        ood_thresholds[m] = float(t)
        applied.append(f"ood_thresholds.{m}")
    ood_thresholds[primary] = pick("ood_threshold", ood_thresholds[primary])

    # 4. confidence threshold on known validation images accepted by the OOD gate
    gate = known & (scores[primary] >= ood_thresholds[primary])
    if secondary:
        gate &= scores[secondary] >= ood_thresholds[secondary]
    probs = softmax(logits, t_species)
    conf, correct = probs.max(axis=1), probs.argmax(axis=1) == species
    conf_fit = confidence_threshold(conf[gate], correct[gate], float(ccfg["species_target_selective_accuracy"]),
                                    float(ccfg.get("species_min_confidence") or 0.0))
    t_conf = pick("confidence_threshold", conf_fit["threshold"])

    # 5. presence thresholds
    t_absent = t_present = pres_fit = None
    if presence_used:
        pres_fit = presence_thresholds(sigmoid(plogit, t_presence), p_labels,
                                       float(ccfg["presence_target_recall"]), float(ccfg["presence_target_fpr"]))
        t_absent = pick("presence_t_absent", pres_fit["t_absent"])
        t_present = pick("presence_t_present", pres_fit["t_present"])
        if t_present < t_absent:
            if "presence_t_present" in overrides:
                raise ValueError(f"presence_t_present ({t_present}) must be >= presence_t_absent ({t_absent})")
            # only t_absent was set by hand: collapse the band as the fit itself does
            log.warning("presence_t_present %.4f < overridden presence_t_absent %.4f: no uncertain band",
                        t_present, t_absent)
            t_present = t_absent
    elif {"presence_t_absent", "presence_t_present", "presence_temperature"} & set(overrides):
        log.warning("presence overrides ignored: presence gate is not used")

    calib = {
        "species_temperature": t_species,
        "presence_temperature": t_presence,
        "presence_used": presence_used,
        "presence_t_absent": t_absent,
        "presence_t_present": t_present,
        "ood_primary": primary,
        "ood_secondary": secondary,
        "ood_thresholds": ood_thresholds,
        "confidence_threshold": t_conf,
        "min_margin": float(dcfg.get("min_margin") or 0.0),
        "targets": {k: ccfg.get(k) for k in ("ood_target_tpr", "species_target_selective_accuracy",
                                              "species_min_confidence", "presence_target_recall",
                                              "presence_target_fpr")},
        "overrides_applied": applied,
        "fitted_on": {"ood_reference": "train", "calibration": "val"},
        "val_unknown_use": "diagnostics only (no temperature or threshold is fitted on held-out species)",
    }
    calib["diagnostics"] = _diagnostics(calib, val, scores, known, category, presence, conf_fit, pres_fit,
                                        presence_note)
    return calib


def _diagnostics(calib: dict, val: dict, scores: dict[str, np.ndarray], known: np.ndarray,
                 category: np.ndarray, presence: np.ndarray, conf_fit: dict, pres_fit: dict | None,
                 presence_note: str) -> dict:
    """Validation-side sanity numbers (informational, never used to pick thresholds)."""
    novel = (category != CATEGORY_INDEX["known"]) & (presence == 1)  # unknown / other organisms in val

    def auroc(s: np.ndarray) -> float | None:  # known (positive) vs novel, higher score = known
        if not novel.any():
            return None
        y = np.r_[np.ones(int(known.sum())), np.zeros(int(novel.sum()))]
        return float(roc_auc_score(y, np.r_[s[known], s[novel]]))

    policy = DecisionPolicy(calib, [str(i) for i in range(np.asarray(val["species_logits"]).shape[1])],
                            {"min_margin": calib["min_margin"], "quality_check": False})
    decisions = np.array([d["decision"] for d in policy.decide_batch(
        val["species_logits"], val.get("presence_logit") if calib["presence_used"] else None, scores)])
    t = calib["ood_thresholds"]
    return {
        "val_counts": {c: int((category == CATEGORY_INDEX[c]).sum()) for c in CATEGORIES},
        "known_acceptance": {
            "per_method": {m: float(np.mean(s[known] >= t[m])) for m, s in scores.items()},
            "confidence_gate_coverage": conf_fit["coverage"],
            "confidence_gate_selective_accuracy": conf_fit["selective_accuracy"],
            "confidence_target_achievable": conf_fit["achievable"],
            "final_known_pest_rate": float(np.mean(decisions[known] == "known_pest")),
        },
        "val_decisions": {c: {d: int(np.sum(decisions[category == CATEGORY_INDEX[c]] == d)) for d in DECISIONS}
                          for c in CATEGORIES if (category == CATEGORY_INDEX[c]).any()},
        "presence": pres_fit,
        "presence_note": presence_note,
        "n_val_novel": int(novel.sum()),
        "val_ood_auroc_vs_novel": {m: auroc(s) for m, s in scores.items()},
    }
