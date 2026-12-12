"""Temperature scaling, threshold selection and the full validation calibration fit."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from pest_engine.calibration.temperature import (T_MAX, T_MIN, fit_binary_temperature, fit_temperature,
                                                 sigmoid, softmax)
from pest_engine.calibration.thresholds import (OVERRIDE_KEYS, confidence_threshold, fit_calibration,
                                                presence_thresholds, threshold_at_tpr)
from pest_engine.config import PROJECT_ROOT, load_config
from pest_engine.data.manifest import CATEGORY_INDEX


# ----------------------------------------------------------------------------- temperature
def test_softmax_sigmoid_stable():
    p = softmax(np.array([[1000.0, 0.0], [0.0, 0.0]]))
    assert np.allclose(p, [[1.0, 0.0], [0.5, 0.5]]) and np.isfinite(p).all()
    assert np.allclose(softmax(np.array([2.0, 0.0]), T=2.0), softmax(np.array([1.0, 0.0])))
    assert np.allclose(sigmoid(np.array([-1000.0, 0.0, 1000.0])), [0.0, 0.5, 1.0])
    assert float(sigmoid(2.0, T=2.0)) == pytest.approx(1 / (1 + np.exp(-1)))


@pytest.mark.parametrize("t_true", [0.5, 2.0, 4.0])
def test_fit_temperature_recovers_known_t(t_true):
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3, (20000, 5))
    p = softmax(logits, t_true)  # labels drawn from the "true" calibrated distribution
    labels = (rng.random((len(p), 1)) > np.cumsum(p, axis=1)).sum(axis=1)
    assert fit_temperature(logits, labels) == pytest.approx(t_true, rel=0.06)


def test_fit_binary_temperature_recovers_known_t():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 3, 20000)
    for t_true in (0.5, 3.0):
        y = (rng.random(len(x)) < sigmoid(x, t_true)).astype(int)
        assert fit_binary_temperature(x, y) == pytest.approx(t_true, rel=0.08)


def test_temperature_edge_cases():
    assert fit_temperature(np.zeros((0, 3)), np.zeros(0, int)) == 1.0
    assert fit_binary_temperature(np.array([1.0, 2.0]), np.array([1, 1])) == 1.0  # one label only
    # always correct -> sharpen (down to the bound for tiny logits); always wrong -> flatten to the bound
    logits = np.array([[5.0, 0.0], [0.0, 5.0]] * 10)
    assert T_MIN <= fit_temperature(logits, np.array([0, 1] * 10)) < 1.0
    assert fit_temperature(0.01 * logits, np.array([0, 1] * 10)) == pytest.approx(T_MIN)
    assert fit_temperature(logits, np.array([1, 0] * 10)) == pytest.approx(T_MAX)


# ----------------------------------------------------------------------------- thresholds
def test_threshold_at_tpr():
    s = np.arange(1, 21, dtype=float)
    assert threshold_at_tpr(s, 0.95) == 2.0
    assert threshold_at_tpr(s, 1.0) == 1.0
    assert threshold_at_tpr(s, 0.5) == 11.0
    assert threshold_at_tpr(s, 0.0) == 20.0  # at least the best sample is kept
    assert threshold_at_tpr(np.ones(4), 0.5) == 1.0  # ties
    assert threshold_at_tpr(np.array([np.nan, 3.0, 1.0]), 1.0) == 1.0
    with pytest.raises(ValueError):
        threshold_at_tpr(np.array([]), 0.95)
    rng = np.random.default_rng(0)
    for _ in range(50):  # property: largest t with mean(s >= t) >= target
        x = np.round(rng.normal(size=rng.integers(1, 60)), 1)
        target = rng.uniform(0.05, 1.0)
        t = threshold_at_tpr(x, target)
        assert np.mean(x >= t) >= target - 1e-12
        above = x[x > t]
        assert above.size == 0 or np.mean(x >= above.min()) < target


def test_presence_thresholds_band():
    pest = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.05])
    free = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.95])
    probs, labels = np.r_[pest, free], np.r_[np.ones(10), np.zeros(10)]
    r = presence_thresholds(probs, labels, target_recall=0.9, target_fpr=0.1)
    assert r["t_absent"] == 0.15
    assert 0.85 < r["t_present"] < 0.85 + 1e-12  # smallest t leaving only 0.95 above
    assert r["achieved_recall"] == pytest.approx(0.9) and r["achieved_fpr"] == pytest.approx(0.1)
    assert r["n_pest"] == 10 and r["n_pest_free"] == 10 and r["note"] == ""
    # target_fpr 0 -> no pest-free image above t_present
    r0 = presence_thresholds(probs, labels, 0.9, 0.0)
    assert r0["achieved_fpr"] == 0.0 and r0["t_present"] > 0.95


def test_presence_thresholds_collapse_and_missing_sides():
    probs = np.array([0.8, 0.9, 0.95, 0.99, 0.1, 0.2])
    labels = np.array([1, 1, 1, 1, 0, 0])
    r = presence_thresholds(probs, labels, 1.0, 0.0)
    assert r["t_absent"] == 0.8 and r["t_present"] == 0.8 and "no uncertain band" in r["note"]
    only_pest = presence_thresholds(np.array([0.6, 0.9]), np.array([1, 1]), 0.5, 0.05)
    assert only_pest["t_present"] == only_pest["t_absent"] == 0.9 and only_pest["achieved_fpr"] is None
    only_free = presence_thresholds(np.array([0.1, 0.3]), np.array([0, 0]), 0.98, 0.5)
    assert only_free["t_absent"] == 0.0 and only_free["achieved_recall"] is None


def test_confidence_threshold_cases():
    conf = np.array([0.95, 0.9, 0.8, 0.7, 0.6, 0.5])
    ok = np.array([1, 1, 1, 0, 1, 0], bool)
    r = confidence_threshold(conf, ok, 1.0)
    assert (r["threshold"], r["coverage"], r["selective_accuracy"], r["achievable"]) == (0.8, 0.5, 1.0, True)
    r = confidence_threshold(conf, ok, 0.8)
    assert r["threshold"] == 0.6 and r["coverage"] == pytest.approx(5 / 6) and r["achievable"]
    r = confidence_threshold(conf, ok, 0.5)  # whole set already good enough -> no rejection
    assert r["threshold"] == 0.0 and r["coverage"] == 1.0
    r = confidence_threshold(conf, ok, 0.5, min_threshold=0.85)
    assert r["threshold"] == 0.85 and r["coverage"] == pytest.approx(2 / 6)
    # unattainable -> best selective accuracy with coverage >= 0.2
    r = confidence_threshold(conf, np.array([0, 1, 0, 1, 1, 0], bool), 0.99)
    assert r["threshold"] == 0.6 and r["selective_accuracy"] == pytest.approx(0.6) and not r["achievable"]
    r = confidence_threshold(np.array([]), np.array([], bool), 0.9, min_threshold=0.3)
    assert r["threshold"] == 0.3 and r["coverage"] is None and not r["achievable"]
    r = confidence_threshold(conf, ok, 0.9, min_threshold=0.99)
    assert r["threshold"] == 0.99 and r["coverage"] == 0.0 and not r["achievable"]


# ----------------------------------------------------------------------------- fit_calibration
def make_val(seed: int = 0, num_classes: int = 4, with_pest_free: bool = True) -> tuple[dict, dict]:
    """Synthetic validation outputs: over-confident species logits, separable presence and OOD scores."""
    rng = np.random.default_rng(seed)
    n = {"known": 400, "unknown": 60, "other": 40, "pest_free": 80 if with_pest_free else 0}
    species = rng.integers(0, num_classes, n["known"])
    known_logits = 3.0 * (np.eye(num_classes)[species] * 2.0 + rng.normal(0, 1.2, (n["known"], num_classes)))
    novel_logits = 3.0 * rng.normal(0, 1.0, (n["unknown"] + n["other"] + n["pest_free"], num_classes))
    cat = np.repeat([CATEGORY_INDEX[c] for c in n], list(n.values()))
    presence = (cat != CATEGORY_INDEX["pest_free"]).astype(int)
    val = {
        "species_logits": np.concatenate([known_logits, novel_logits]),
        "presence_logit": np.where(presence == 1, rng.normal(3, 1.5, len(cat)), rng.normal(-3, 1.5, len(cat))),
        "species": np.concatenate([species, np.full(len(cat) - n["known"], -1)]),
        "presence": presence,
        "category": cat,
    }
    is_known = cat == CATEGORY_INDEX["known"]
    scores = {
        "prototype": np.where(is_known, rng.normal(0.8, 0.05, len(cat)), rng.normal(0.55, 0.08, len(cat))),
        "energy": np.where(is_known, rng.normal(8, 1.0, len(cat)), rng.normal(4, 1.0, len(cat))),
    }
    return val, scores


def base_cfg(**ood) -> dict:
    cfg = load_config(PROJECT_ROOT / "configs" / "base.yaml")
    cfg["ood"].update(ood)
    return cfg


def test_fit_calibration_full():
    val, scores = make_val()
    cfg = base_cfg()
    cal = fit_calibration(val, scores, cfg, presence_trained=True)
    json.dumps(cal)  # plain JSON types only
    for key in ("species_temperature", "presence_temperature", "presence_used", "presence_t_absent",
                "presence_t_present", "ood_primary", "ood_secondary", "ood_thresholds", "confidence_threshold",
                "min_margin", "targets", "diagnostics", "overrides_applied", "fitted_on"):
        assert key in cal, key
    assert cal["fitted_on"] == {"ood_reference": "train", "calibration": "val"}
    assert cal["species_temperature"] > 1.0  # logits were made over-confident
    assert cal["presence_used"] and cal["presence_t_absent"] <= cal["presence_t_present"]
    known = val["category"] == CATEGORY_INDEX["known"]
    for m, s in scores.items():  # every method gets a threshold at the target TPR on known val
        assert cal["ood_thresholds"][m] == threshold_at_tpr(s[known], cfg["calibration"]["ood_target_tpr"])
        assert np.mean(s[known] >= cal["ood_thresholds"][m]) >= 0.95
    d = cal["diagnostics"]
    assert d["val_counts"] == {"known": 400, "unknown": 60, "other": 40, "pest_free": 80}
    assert d["n_val_novel"] == 100 and d["val_ood_auroc_vs_novel"]["prototype"] > 0.95
    assert d["known_acceptance"]["per_method"]["prototype"] >= 0.95
    if d["known_acceptance"]["confidence_target_achievable"]:
        assert d["known_acceptance"]["confidence_gate_selective_accuracy"] >= 0.95
    assert sum(d["val_decisions"]["known"].values()) == 400
    assert cal["overrides_applied"] == []


def test_fit_calibration_presence_disabled_paths():
    val, scores = make_val()
    cal = fit_calibration(val, scores, base_cfg(), presence_trained=False)
    assert not cal["presence_used"] and cal["presence_temperature"] is None
    assert cal["presence_t_absent"] is None and cal["presence_t_present"] is None
    cfg = base_cfg()
    cfg["decision"]["use_presence"] = False
    assert not fit_calibration(val, scores, cfg, presence_trained=True)["presence_used"]
    val_nf, scores_nf = make_val(with_pest_free=False)
    cal = fit_calibration(val_nf, scores_nf, base_cfg(), presence_trained=True)
    assert not cal["presence_used"] and "pest-free" in cal["diagnostics"]["presence_note"]


def test_fit_calibration_overrides_and_secondary():
    val, scores = make_val()
    cfg = base_cfg(secondary="energy")
    cfg["calibration"]["overrides"] = {"species_temperature": 1.5, "ood_threshold": 0.7,
                                       "ood_thresholds": {"energy": 5.0}, "confidence_threshold": 0.3,
                                       "presence_t_absent": 0.2, "presence_t_present": 0.6}
    cal = fit_calibration(val, scores, cfg, presence_trained=True)
    assert cal["species_temperature"] == 1.5 and cal["ood_thresholds"] == {"prototype": 0.7, "energy": 5.0}
    assert cal["confidence_threshold"] == 0.3 and cal["ood_secondary"] == "energy"
    assert (cal["presence_t_absent"], cal["presence_t_present"]) == (0.2, 0.6)
    assert set(cal["overrides_applied"]) == {"species_temperature", "ood_threshold", "ood_thresholds.energy",
                                             "confidence_threshold", "presence_t_absent", "presence_t_present"}
    bad = copy.deepcopy(cfg)
    bad["calibration"]["overrides"] = {"ood_treshold": 0.5}
    with pytest.raises(ValueError, match="Unknown calibration override"):
        fit_calibration(val, scores, bad, presence_trained=True)
    bad["calibration"]["overrides"] = {"presence_t_absent": 0.9, "presence_t_present": 0.1}
    with pytest.raises(ValueError, match="presence_t_present"):
        fit_calibration(val, scores, bad, presence_trained=True)
    assert set(OVERRIDE_KEYS) >= {"ood_threshold", "ood_thresholds"}
    bad["calibration"]["overrides"] = {"species_temperature": 0.0}
    with pytest.raises(ValueError, match="> 0"):
        fit_calibration(val, scores, bad, presence_trained=True)


def test_val_unknown_species_are_diagnostics_only():
    """Held-out species placed in val (category 'unknown') never shape a temperature or threshold: refitting
    without them gives the same calibration; they only appear in the diagnostics."""
    val, scores = make_val()
    unknown = val["category"] == CATEGORY_INDEX["unknown"]
    skewed = {k: v.copy() for k, v in val.items()}
    skewed["presence_logit"][unknown] = -8.0  # unknowns the presence head misses: must not pull the gate down
    with_unknown = fit_calibration(skewed, scores, base_cfg(), presence_trained=True)
    without = fit_calibration({k: v[~unknown] for k, v in skewed.items()}, {m: s[~unknown] for m, s in scores.items()},
                              base_cfg(), presence_trained=True)
    for key in ("species_temperature", "presence_temperature", "presence_t_absent", "presence_t_present",
                "ood_thresholds", "confidence_threshold"):
        assert with_unknown[key] == without[key], key
    assert with_unknown["diagnostics"]["val_counts"]["unknown"] == 60 and "diagnostics" in with_unknown["val_unknown_use"]
    assert with_unknown["diagnostics"]["n_val_novel"] == without["diagnostics"]["n_val_novel"] + 60
    # presence used only when known / other / pest-free rows hold both labels (unknown rows do not count)
    no_free = {k: v[val["category"] != CATEGORY_INDEX["pest_free"]] for k, v in val.items()}
    no_free["presence"] = no_free["presence"].copy()
    no_free["presence"][no_free["category"] == CATEGORY_INDEX["unknown"]] = 0
    cal = fit_calibration(no_free, {m: s[val["category"] != CATEGORY_INDEX["pest_free"]] for m, s in scores.items()},
                          base_cfg(), presence_trained=True)
    assert not cal["presence_used"]


def test_fit_calibration_override_only_t_absent_collapses_band():
    """Raising t_absent above the fitted t_present by hand must not crash: the band collapses."""
    val, scores = make_val()
    fitted = fit_calibration(val, scores, base_cfg(), presence_trained=True)
    cfg = base_cfg()
    t = min(0.999, fitted["presence_t_present"] + 0.01)
    cfg["calibration"]["overrides"] = {"presence_t_absent": t}
    cal = fit_calibration(val, scores, cfg, presence_trained=True)
    assert cal["presence_t_absent"] == t and cal["presence_t_present"] == t
    assert cal["overrides_applied"] == ["presence_t_absent"]


def test_pipeline_train_fit_val_calibrate_test_decide():
    """Scorers fitted on train, thresholds on val, decisions on test: the pieces compose."""
    from pest_engine.decision import DecisionPolicy
    from pest_engine.evaluation.metrics import open_set_metrics
    from pest_engine.ood.scorers import build_scorers, fit_scorers, score_all

    rng = np.random.default_rng(5)
    dim, c = 12, 3
    centers = np.eye(dim)[:c] * 4

    def split(n_known, n_unknown, n_free):
        y = rng.integers(0, c, n_known)
        emb = np.concatenate([centers[y] + rng.normal(0, 0.6, (n_known, dim)),
                              np.eye(dim)[6] * 4 + rng.normal(0, 0.6, (n_unknown, dim)),
                              rng.normal(0, 0.6, (n_free, dim))])
        cat = np.repeat([CATEGORY_INDEX["known"], CATEGORY_INDEX["unknown"], CATEGORY_INDEX["pest_free"]],
                        [n_known, n_unknown, n_free])
        presence = (cat != CATEGORY_INDEX["pest_free"]).astype(int)
        return {"embedding": emb, "species_logits": 2 * emb[:, :c],
                "presence_logit": np.where(presence == 1, 4.0, -4.0) + rng.normal(0, 1, len(cat)),
                "species": np.concatenate([y, np.full(n_unknown + n_free, -1)]), "presence": presence,
                "category": cat}

    train, val, test = split(300, 0, 0), split(150, 40, 40), split(150, 40, 40)
    cfg = base_cfg()
    scorers = fit_scorers(build_scorers(cfg["ood"]), train["embedding"], train["species"], c, "train")
    cal = fit_calibration(val, score_all(scorers, val["embedding"], val["species_logits"]), cfg, True)
    policy = DecisionPolicy(cal, ["a", "b", "c"], cfg["decision"])
    test_scores = score_all(scorers, test["embedding"], test["species_logits"])
    decisions = [d["decision"] for d in policy.decide_batch(test["species_logits"], test["presence_logit"], test_scores)]
    names = np.array(["known", "unknown", "other", "pest_free"])[test["category"]]
    m = open_set_metrics(names, decisions, test["species"], test["species_logits"].argmax(1))
    assert m["known"]["acceptance_rate"] > 0.8 and m["known"]["accepted_accuracy"] > 0.95
    assert m["unknown"]["rejection_rate"] > 0.9 and m["unknown"]["as_no_pest_rate"] < 0.1
    assert m["pest_free"]["no_pest_rate"] > 0.8


def test_fit_calibration_errors():
    val, scores = make_val()
    with pytest.raises(ValueError, match="no validation scores"):
        fit_calibration(val, {"energy": scores["energy"]}, base_cfg(), presence_trained=True)
    with pytest.raises(ValueError, match="entries"):
        fit_calibration(val, {**scores, "prototype": scores["prototype"][:-5]}, base_cfg(), presence_trained=True)
    no_known = {k: v[val["category"] != CATEGORY_INDEX["known"]] for k, v in val.items()}
    no_known_scores = {k: v[val["category"] != CATEGORY_INDEX["known"]] for k, v in scores.items()}
    with pytest.raises(ValueError, match="no known-species"):
        fit_calibration(no_known, no_known_scores, base_cfg(), presence_trained=True)
