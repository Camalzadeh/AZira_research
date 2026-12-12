"""Decision policy: rule order retake > no_pest > uncertain(presence) > unknown > uncertain(conf) > known."""
from __future__ import annotations

import json

import numpy as np
import pytest

from pest_engine.decision import DECISIONS, Decision, DecisionPolicy, presence_allowed

CLASSES = ["aphid", "beetle", "moth"]
CONFIDENT = np.array([5.0, 0.0, 0.0])   # top-1 prob ~0.987
UNSURE = np.array([0.5, 0.0, 0.0])      # top-1 prob ~0.45
BAD_QUALITY = {"ok": False, "issues": ["blurry", "too_dark"], "metrics": {}}
GOOD_QUALITY = {"ok": True, "issues": [], "metrics": {}}
DCFG = {"quality_check": True, "use_presence": "auto", "min_margin": 0.0, "top_k": 3}


def logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def calibration(**kw) -> dict:
    cal = {"species_temperature": 1.0, "presence_temperature": 1.0, "presence_used": True,
           "presence_t_absent": 0.2, "presence_t_present": 0.6, "ood_primary": "prototype",
           "ood_secondary": None, "ood_thresholds": {"prototype": 0.5, "energy": 2.0},
           "confidence_threshold": 0.6, "min_margin": 0.0}
    cal.update(kw)
    return cal


def run(policy, logits=CONFIDENT, p=0.9, proto=0.8, energy=5.0, quality=GOOD_QUALITY):
    return policy.decide(logits, None if p is None else logit(p), {"prototype": proto, "energy": energy}, quality)


@pytest.mark.parametrize("case, expected", [
    (dict(quality=BAD_QUALITY, p=0.1, proto=0.1, logits=UNSURE), "retake"),
    (dict(p=0.1, proto=0.1, logits=UNSURE), "no_pest"),
    (dict(p=0.4, proto=0.1, logits=UNSURE), "uncertain"),
    (dict(p=0.9, proto=0.1, logits=UNSURE), "unknown_organism"),
    (dict(p=0.9, proto=0.8, logits=UNSURE), "uncertain"),
    (dict(p=0.9, proto=0.8, logits=CONFIDENT), "known_pest"),
    (dict(quality=None, p=0.9, proto=0.8), "known_pest"),  # no quality info -> gate skipped
])
def test_rule_order(case, expected):
    assert run(DecisionPolicy(calibration(), CLASSES, DCFG), **case)["decision"] == expected


def test_reasons_and_fields():
    policy = DecisionPolicy(calibration(), CLASSES, DCFG)
    r = run(policy, quality=BAD_QUALITY)
    assert r["decision"] == "retake" and r["reasons"] == ["quality:blurry", "quality:too_dark"]
    assert r["species"] is None and r["candidate_species"] == "aphid" and r["quality"] is BAD_QUALITY
    r = run(policy, p=0.4)
    assert "uncertain band" in r["reasons"][0] and r["presence_probability"] == pytest.approx(0.4)
    r = run(policy, proto=0.3)
    assert r["decision"] == "unknown_organism" and r["reasons"][0].startswith("ood:prototype")
    assert r["ood"] == {"method": "prototype", "score": 0.3, "threshold": 0.5, "is_ood": True,
                        "scores": {"prototype": 0.3, "energy": 5.0}}
    assert r["species"] is None and r["species_index"] is None and r["candidate_species"] == "aphid"
    r = run(policy, logits=np.array([0.0, 0.0, 0.5]))
    assert r["decision"] == "uncertain" and r["reasons"][0].startswith("confidence")
    r = run(policy)
    assert r["decision"] == Decision.KNOWN_PEST.value and r["species"] == "aphid" and r["species_index"] == 0
    assert r["confidence"] == pytest.approx(np.exp(5) / (np.exp(5) + 2))
    assert [t["species"] for t in r["top_k"]] == ["aphid", "beetle", "moth"]
    assert r["top_k"][0]["probability"] >= r["top_k"][1]["probability"]
    assert not r["ood"]["is_ood"]
    json.dumps(r)


def test_quality_check_disabled():
    policy = DecisionPolicy(calibration(), CLASSES, {**DCFG, "quality_check": False})
    assert run(policy, quality=BAD_QUALITY)["decision"] == "known_pest"


@pytest.mark.parametrize("cal_kw, dcfg_kw", [
    ({"presence_used": False, "presence_temperature": None, "presence_t_absent": None, "presence_t_present": None}, {}),
    ({}, {"use_presence": False}),
    ({}, {"use_presence": "false"}),
])
def test_presence_disabled(cal_kw, dcfg_kw):
    policy = DecisionPolicy(calibration(**cal_kw), CLASSES, {**DCFG, **dcfg_kw})
    r = run(policy, p=0.01)
    assert r["decision"] == "known_pest" and r["presence_probability"] is None
    assert run(policy, p=0.01, proto=0.1)["decision"] == "unknown_organism"  # never no_pest without presence


def test_presence_logit_missing_skips_presence_gate():
    policy = DecisionPolicy(calibration(), CLASSES, DCFG)
    assert run(policy, p=None)["decision"] == "known_pest"


def test_presence_temperature_applied():
    policy = DecisionPolicy(calibration(presence_temperature=4.0), CLASSES, DCFG)
    r = run(policy, p=0.9)  # logit 2.197 / 4 -> p 0.634 (> t_present 0.6)
    assert r["presence_probability"] == pytest.approx(1 / (1 + np.exp(-logit(0.9) / 4)))
    assert run(policy, p=0.8)["decision"] == "uncertain"  # 1.386 / 4 -> 0.586 in the band


def test_secondary_gate_and_margin():
    policy = DecisionPolicy(calibration(ood_secondary="energy"), CLASSES, DCFG)
    r = run(policy, proto=0.8, energy=1.0)
    assert r["decision"] == "unknown_organism" and r["reasons"][0].startswith("ood:energy")
    assert r["ood"]["secondary"] == {"method": "energy", "score": 1.0, "threshold": 2.0}
    margin_policy = DecisionPolicy(calibration(confidence_threshold=0.0), CLASSES, {**DCFG, "min_margin": 0.3})
    r = run(margin_policy, logits=np.array([2.0, 1.9, -5.0]))
    assert r["decision"] == "uncertain" and "margin" in r["reasons"][0]
    assert run(margin_policy)["decision"] == "known_pest"


def test_species_temperature_changes_confidence():
    logits = np.array([2.0, 0.0, 0.0])  # T=1 -> 0.787; T=4 -> softmax([.5, 0, 0]) = 0.45
    assert run(DecisionPolicy(calibration(), CLASSES, DCFG), logits=logits)["decision"] == "known_pest"
    assert run(DecisionPolicy(calibration(species_temperature=4.0), CLASSES, DCFG),
               logits=logits)["decision"] == "uncertain"


def test_nan_inputs_fail_safe():
    """Non-finite model outputs must never yield known_pest (or no_pest)."""
    policy = DecisionPolicy(calibration(), CLASSES, DCFG)
    nan = float("nan")
    assert run(policy, proto=nan)["decision"] == "unknown_organism"
    assert run(policy, logits=np.array([nan, 0.0, 0.0]))["decision"] == "uncertain"
    assert policy.decide(CONFIDENT, nan, {"prototype": 0.8, "energy": 5.0})["decision"] == "uncertain"
    secondary = DecisionPolicy(calibration(ood_secondary="energy"), CLASSES, DCFG)
    assert run(secondary, energy=nan)["decision"] == "unknown_organism"


def test_decide_batch_matches_decide():
    policy = DecisionPolicy(calibration(), CLASSES, DCFG)
    logits = np.stack([CONFIDENT, UNSURE, CONFIDENT, CONFIDENT, CONFIDENT])
    plog = np.array([logit(p) for p in (0.9, 0.9, 0.1, 0.4, 0.9)])
    scores = {"prototype": np.array([0.8, 0.8, 0.8, 0.8, 0.1]), "energy": np.full(5, 5.0)}
    quals = [GOOD_QUALITY, None, None, None, BAD_QUALITY]
    out = policy.decide_batch(logits, plog, scores, quals)
    assert [r["decision"] for r in out] == ["known_pest", "uncertain", "no_pest", "uncertain", "retake"]
    for i, r in enumerate(out):
        assert r == policy.decide(logits[i], plog[i], {k: v[i] for k, v in scores.items()}, quals[i])
    assert len(policy.decide_batch(logits, None, scores)) == 5
    with pytest.raises(ValueError, match="expected 5"):
        policy.decide_batch(logits, plog[:3], scores)


def test_errors_and_enum():
    policy = DecisionPolicy(calibration(), CLASSES, DCFG)
    with pytest.raises(ValueError, match="prototype"):
        policy.decide(CONFIDENT, logit(0.9), {"energy": 5.0})
    with pytest.raises(ValueError, match="no OOD threshold"):
        DecisionPolicy(calibration(ood_secondary="knn"), CLASSES, DCFG)
    with pytest.raises(ValueError, match="presence thresholds"):
        DecisionPolicy(calibration(presence_t_absent=None), CLASSES, DCFG)
    with pytest.raises(ValueError, match="class names"):
        policy.decide(np.zeros(4), logit(0.9), {"prototype": 0.8})
    assert DECISIONS == ("known_pest", "unknown_organism", "no_pest", "uncertain", "retake")
    assert Decision.UNKNOWN == "unknown_organism" and isinstance(Decision.RETAKE, str)
    assert presence_allowed({"use_presence": "auto"}) and presence_allowed({}) and presence_allowed(None)
    assert not presence_allowed({"use_presence": False})
