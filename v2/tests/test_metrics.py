"""Metrics with hand-computed answers, plots, markdown report and run comparison.

The metrics.json dicts built here are FABRICATED TEST DATA (random arrays fed through the real metric
functions, invented benchmark numbers) written only to tmp_path to exercise the rendering code.
"""
from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from pest_engine.calibration.temperature import softmax
from pest_engine.config import PROJECT_ROOT
from pest_engine.evaluation.metrics import (calibration_metrics, classification_metrics, ood_metrics,
                                            open_set_metrics, presence_metrics, selective_metrics)
from pest_engine.evaluation.plots import (plot_confusion_matrix, plot_decision_matrix, plot_ood_histograms,
                                          plot_reliability_diagram, plot_risk_coverage)
from pest_engine.evaluation.report import compare_runs, write_markdown_report
from pest_engine.utils import load_json, save_json


# ----------------------------------------------------------------------------- metrics
def test_classification_metrics_known_answer():
    m = classification_metrics([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0], ["a", "b", "c", "d"])
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["balanced_accuracy"] == pytest.approx((0.5 + 1 + 0.5) / 3)
    assert m["macro_f1"] == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)  # class 'd' has no support -> excluded
    assert m["macro_precision"] == pytest.approx((0.5 + 2 / 3 + 1) / 3)
    assert m["num_classes_evaluated"] == 3 and m["n"] == 6
    assert m["weighted_f1"] == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)  # equal supports
    assert m["per_class"][1] == {"class": "b", "precision": pytest.approx(2 / 3), "recall": 1.0,
                                 "f1": pytest.approx(0.8), "support": 2}
    assert m["confusion_matrix"] == [[1, 1, 0, 0], [0, 2, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0]]
    empty = classification_metrics([], [], ["a", "b"])
    assert empty["accuracy"] is None and empty["confusion_matrix"] == [[0, 0], [0, 0]]
    with pytest.raises(ValueError, match="known-species"):  # -1 (non-known) must be filtered by the caller
        classification_metrics([0, -1, 1], [0, 1, 1], ["a", "b"])
    with pytest.raises(ValueError, match="known species"):
        calibration_metrics(np.array([[0.9, 0.1], [0.2, 0.8]]), np.array([0, -1]))


def test_ood_metrics_known_answers():
    m = ood_metrics([0.6, 0.7, 0.8, 0.9], [0.1, 0.2, 0.65, 0.3])
    assert m["auroc"] == pytest.approx(15 / 16)
    assert m["threshold_at_95_tpr"] == 0.6 and m["fpr_at_95_tpr"] == 0.25
    assert (m["n_id"], m["n_ood"]) == (4, 4)
    m = ood_metrics(np.arange(1, 21), [1.5, 2.5, 19.5, 0.0])
    assert m["threshold_at_95_tpr"] == 2.0 and m["fpr_at_95_tpr"] == 0.5
    perfect = ood_metrics([0.9, 0.8], [0.1, 0.2])
    assert perfect["auroc"] == 1.0 and perfect["aupr_in"] == 1.0 and perfect["aupr_out"] == 1.0
    assert perfect["fpr_at_95_tpr"] == 0.0
    inverted = ood_metrics([0.1, 0.2], [0.8, 0.9])
    assert inverted["auroc"] == 0.0 and inverted["fpr_at_95_tpr"] == 1.0
    for none_case in (ood_metrics([0.5], []), ood_metrics([], [0.5]), ood_metrics(None, None)):
        assert none_case["auroc"] is None and none_case["fpr_at_95_tpr"] is None


def test_calibration_metrics_known_answer():
    probs = np.array([[0.9, 0.1]] * 4 + [[0.7, 0.3]] * 4)
    labels = np.array([0, 0, 0, 1, 0, 0, 1, 1])
    m = calibration_metrics(probs, labels, n_bins=15)
    assert m["ece"] == pytest.approx(0.5 * 0.15 + 0.5 * 0.2)
    assert m["mce"] == pytest.approx(0.2)
    nll = -(3 * math.log(0.9) + math.log(0.1) + 2 * math.log(0.7) + 2 * math.log(0.3)) / 8
    assert m["nll"] == pytest.approx(nll) and m["brier"] == pytest.approx(0.5)
    rel = m["reliability"]
    assert len(rel["bin_edges"]) == 16 and rel["bin_count"][13] == 4 and rel["bin_count"][10] == 4
    assert rel["bin_accuracy"][13] == pytest.approx(0.75) and rel["bin_accuracy"][0] is None
    perfect = calibration_metrics(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([0, 1]))
    assert perfect["ece"] == 0.0 and perfect["nll"] == pytest.approx(0.0, abs=1e-9)
    assert calibration_metrics(np.zeros((0, 3)), np.zeros(0, int))["ece"] is None


def test_selective_metrics_known_answer():
    m = selective_metrics([0.9, 0.8, 0.7, 0.6], [1, 1, 0, 1])
    assert m["aurc"] == pytest.approx((0 + 0 + 1 / 3 + 1 / 4) / 4)
    assert m["selective_accuracy_at"]["1.0"] == 0.75 and m["selective_accuracy_at"]["0.5"] == 1.0
    assert m["selective_accuracy_at"]["0.7"] == pytest.approx(2 / 3)
    assert m["risk_coverage"]["coverage"] == [0.25, 0.5, 0.75, 1.0]
    ties = selective_metrics([0.5, 0.5], [1, 0])  # ties: one threshold, risk 0.5 for both
    assert ties["aurc"] == 0.5 and ties["risk_coverage"]["coverage"] == [1.0]
    rng = np.random.default_rng(0)
    big = selective_metrics(rng.random(1000), rng.random(1000) > 0.3)
    assert len(big["risk_coverage"]["coverage"]) <= 200 and big["risk_coverage"]["coverage"][-1] == 1.0
    assert selective_metrics([], [])["aurc"] is None


def test_presence_metrics_known_answer():
    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    probs = [0.9, 0.7, 0.5, 0.1, 0.05, 0.3, 0.6, 0.8]
    m = presence_metrics(labels, probs, t_absent=0.2, t_present=0.65)
    assert m["auroc"] == pytest.approx(10 / 16)
    assert m["fnr"] == 0.25 and m["fpr"] == 0.25 and m["uncertain_rate"] == pytest.approx(3 / 8)
    assert m["counts"] == {"n": 8, "pest": 4, "pest_free": 4}
    no_free = presence_metrics([1, 1], [0.9, 0.4], 0.5, 0.5)
    assert no_free["auroc"] is None and no_free["fpr"] is None and no_free["fnr"] == 0.5
    none = presence_metrics(None, None, None, None)
    assert none["auroc"] is None and none["fpr"] is None and none["counts"]["n"] == 0


def test_open_set_metrics_known_answer():
    cats = ["known"] * 4 + ["unknown"] * 3 + ["pest_free"] * 2
    dec = ["known_pest", "known_pest", "uncertain", "unknown_organism",
           "unknown_organism", "known_pest", "no_pest", "no_pest", "unknown_organism"]
    m = open_set_metrics(cats, dec, [0, 1, 2, 0, -1, -1, -1, -1, -1], [0, 2, 2, 1, 0, 1, 0, 0, 0])
    k, u, pf = m["known"], m["unknown"], m["pest_free"]
    assert (k["acceptance_rate"], k["accepted_accuracy"], k["overall_correct_rate"]) == (0.5, 0.5, 0.25)
    assert u["rejection_rate"] == pytest.approx(2 / 3) and u["flagged_unknown_rate"] == pytest.approx(1 / 3)
    assert u["as_no_pest_rate"] == pytest.approx(1 / 3) and u["misidentified_rate"] == pytest.approx(1 / 3)
    assert (pf["no_pest_rate"], pf["false_pest_rate"], pf["false_organism_rate"]) == (0.5, 0.0, 0.5)
    assert "other" not in m and m["n"] == 9
    dm = m["decision_matrix"]
    assert dm["rows"] == ["known", "unknown", "pest_free"]
    assert dm["cols"] == ["known_pest", "unknown_organism", "no_pest", "uncertain", "retake"]
    assert dm["counts"][0] == [2, 1, 0, 1, 0] and sum(map(sum, dm["counts"])) == 9
    with pytest.raises(ValueError):
        open_set_metrics(["known"], [], [0], [0])


# ----------------------------------------------------------------------------- fabricated test data
def fake_metrics(name: str, seed: int = 0, fingerprint: str = "fp-TEST", eval_split: str = "test",
                 random_init: bool = True, presence: bool = False, benchmark: bool = True) -> dict:
    """FABRICATED TEST DATA: random arrays through the real metric functions + invented benchmark."""
    rng = np.random.default_rng(seed)
    classes = ["test_species_a", "test_species_b", "test_species_c"]
    y = rng.integers(0, 3, 90)
    logits = rng.normal(0, 1, (90, 3)) + 2.5 * np.eye(3)[y]
    probs = softmax(logits)
    s_known, s_unknown = rng.normal(0.8, 0.1, 90), rng.normal(0.5, 0.1, 30)
    cats = ["known"] * 90 + ["unknown"] * 30 + (["pest_free"] * 10 if presence else [])
    dec = np.where(probs.max(1) > 0.6, "known_pest", "uncertain").tolist() + ["unknown_organism"] * 25 \
        + ["known_pest"] * 5 + (["no_pest"] * 10 if presence else [])
    st = y.tolist() + [-1] * (len(cats) - 90)
    sp = probs.argmax(1).tolist() + [0] * (len(cats) - 90)
    ood = {m: {"unknown": ood_metrics(s_known, s_unknown), "other": ood_metrics(s_known, []),
               "all_novel": ood_metrics(s_known, s_unknown)} for m in ("prototype", "energy")}
    return {
        "run": {"name": name, "run_dir": f"runs/{name}", "backbone": f"fake_backbone_{seed}", "pretrained": False,
                "weights_sha256": None, "split_fingerprint": fingerprint, "prepared_dir": "prepared/TEST",
                "eval_split": eval_split, "timestamp": "2000-01-01T00:00:00", "num_species": 3,
                "class_names": classes, "random_init": random_init},
        "counts": {"known": 90, "unknown": 30, "other": 0, "pest_free": 10 if presence else 0},
        "closed_set": classification_metrics(y, probs.argmax(1), classes),
        "calibration": {"before": calibration_metrics(softmax(3 * logits), y), "after": calibration_metrics(probs, y)},
        "selective": selective_metrics(probs.max(1), probs.argmax(1) == y),
        "ood": ood,
        "presence": presence_metrics([1] * 120 + [0] * 10, rng.random(130), 0.1, 0.9) if presence else None,
        "open_set": open_set_metrics(cats, dec, st, sp),
        "operating_point": {"species_temperature": 1.3, "presence_used": presence, "presence_temperature": None,
                            "presence_t_absent": None, "presence_t_present": None, "ood_primary": "prototype",
                            "ood_secondary": None, "ood_thresholds": {"prototype": 0.6, "energy": 3.0},
                            "confidence_threshold": 0.6, "min_margin": 0.0, "overrides_applied": []},
        "benchmark": {"params": {"total": 1000 + seed, "backbone": 900, "heads": 100 + seed},
                      "size_mb": {"checkpoint": 1.5, "state_dict_fp32": 1.4, "onnx": 1.4, "onnx_int8": None},
                      "latency": [{"backend": "torch", "device": "cpu", "batch_size": 1, "precision": "fp32",
                                   "median_ms": 10.0 + seed, "p90_ms": 11.0, "mean_ms": 10.5, "images_per_s": 95.0},
                                  {"backend": "torch", "device": "cpu", "batch_size": 32, "precision": "fp32",
                                   "median_ms": 100.0, "p90_ms": 110.0, "mean_ms": 101.0, "images_per_s": 320.0}],
                      "environment": {"torch": "test"}} if benchmark else None,
    }


def write_run(root, name, **kw):
    m = fake_metrics(name, **kw)
    save_json(m, root / name / "eval" / "metrics.json")
    return root / name, m


# ----------------------------------------------------------------------------- plots
def test_plots_write_pngs(tmp_path):
    m = fake_metrics("TEST-plots")
    paths = [
        plot_confusion_matrix(m["closed_set"]["confusion_matrix"], m["run"]["class_names"], tmp_path / "cm.png"),
        plot_reliability_diagram({"before": m["calibration"]["before"]["reliability"],
                                  "after": m["calibration"]["after"]["reliability"]}, tmp_path / "rel.png"),
        plot_reliability_diagram(m["calibration"]["after"]["reliability"], tmp_path / "rel_single.png"),
        plot_risk_coverage(m["selective"]["risk_coverage"], tmp_path / "rc.png"),
        plot_ood_histograms(np.random.default_rng(0).normal(0.8, 0.1, 50),
                            {"unknown": np.random.default_rng(1).normal(0.5, 0.1, 20), "other": np.array([])},
                            0.6, tmp_path / "sub" / "ood.png", method="prototype"),
        plot_ood_histograms(np.array([0.5, 0.6]), {}, None, tmp_path / "ood_id_only.png"),
        plot_decision_matrix(m["open_set"]["decision_matrix"], tmp_path / "dm.png"),
    ]
    for p in paths:
        assert p.exists() and p.stat().st_size > 1000 and p.suffix == ".png"


# ----------------------------------------------------------------------------- report / compare
def test_markdown_report_warnings_and_na(tmp_path):
    m = fake_metrics("TEST-report", random_init=True, presence=False, benchmark=False)
    (tmp_path / "eval").mkdir()
    plot_decision_matrix(m["open_set"]["decision_matrix"], tmp_path / "eval" / "decision_matrix.png")
    path = write_markdown_report(m, tmp_path / "eval" / "report.md")
    text = path.read_text(encoding="utf-8")
    assert "WARNING" in text and "RANDOMLY INITIALIZED" in text
    presence_section = text.split("## Presence")[1].split("##")[0]
    assert "n/a" in presence_section
    assert "n/a (no benchmark.json)" in text
    assert "prototype (primary)" in text and "test_species_b" in text
    assert "![decision_matrix](decision_matrix.png)" in text
    assert f"{m['closed_set']['accuracy']:.4f}" in text  # numbers come from the dict

    # in-memory dicts may hold numpy scalars (np.int64 counts): they must print, not show n/a
    m_np = {"run": {"name": "TEST-np", "random_init": np.bool_(True)},
            "counts": {"known": np.int64(90), "unknown": np.int64(30)}, "closed_set": {"accuracy": np.float64(0.5)}}
    text_np = write_markdown_report(m_np, tmp_path / "np.md").read_text(encoding="utf-8")
    assert "| known | 90 |" in text_np and "| unknown | 30 |" in text_np and "0.5000" in text_np
    assert "RANDOMLY INITIALIZED" in text_np and "| other | n/a |" in text_np

    m2 = fake_metrics("TEST-report-2", random_init=False, presence=True)
    text2 = write_markdown_report(m2, tmp_path / "r2.md").read_text(encoding="utf-8")
    assert "WARNING" not in text2 and "RANDOMLY" not in text2
    assert f"{m2['presence']['auroc']:.4f}" in text2 and "10.00" in text2  # latency median


def test_markdown_report_quality_section(tmp_path):
    m = fake_metrics("TEST-quality", benchmark=False)
    m["quality"] = {"computed": True, "quality_check": True, "retake_rate": {"known": 0.25, "unknown": 0.0},
                    "failed_rate": {"known": 0.25, "unknown": 0.0}, "issue_counts": {"blurry": 3, "too_dark": 1}}
    text = write_markdown_report(m, tmp_path / "q.md").read_text(encoding="utf-8")
    section = text.split("## Image-quality gate")[1].split("## ")[0]
    assert "| known | 25.0 % | 25.0 % |" in section and "| blurry | 3 |" in section
    m["quality"] = {"computed": False}
    assert "Not computed" in write_markdown_report(m, tmp_path / "q2.md").read_text(encoding="utf-8")


def test_compare_runs(tmp_path):
    a, ma = write_run(tmp_path, "TEST-run-A", seed=0)
    b, mb = write_run(tmp_path, "TEST-run-B", seed=1, random_init=False)
    out_md, out_json = tmp_path / "cmp" / "comparison.md", tmp_path / "cmp" / "comparison.json"
    res = compare_runs([a, b], out_md, out_json)
    assert res["comparable"] and load_json(out_json)["comparable"]
    assert res["metrics"]["accuracy"]["values"] == [ma["closed_set"]["accuracy"], mb["closed_set"]["accuracy"]]
    assert res["metrics"]["ood_auroc_unknown"]["values"][0] == ma["ood"]["prototype"]["unknown"]["auroc"]
    assert res["metrics"]["known_acceptance"]["values"][1] == mb["open_set"]["known"]["acceptance_rate"]
    assert res["metrics"]["presence_fpr"]["values"] == [None, None]
    assert res["metrics"]["latency_bs1_torch_cpu_fp32_ms"]["values"] == [10.0, 11.0]
    assert set(res["per_class_f1"]) == {"test_species_a", "test_species_b", "test_species_c"}
    text = out_md.read_text(encoding="utf-8")
    assert "TEST-run-A" in text and "TEST-run-B" in text
    assert "WARNING: run 'TEST-run-A'" in text and "WARNING: run 'TEST-run-B'" not in text
    assert "**10.00**" in text  # lower latency marked best
    assert "n/a" in text  # missing presence / int8 size


def test_compare_runs_mismatch(tmp_path):
    a, _ = write_run(tmp_path, "TEST-A", fingerprint="fp-1")
    b, _ = write_run(tmp_path, "TEST-B", fingerprint="fp-2")
    with pytest.raises(ValueError, match="split_fingerprint"):
        compare_runs([a, b], tmp_path / "c.md")
    c, _ = write_run(tmp_path, "TEST-C", fingerprint="fp-1", eval_split="val")
    with pytest.raises(ValueError, match="eval_split"):
        compare_runs([a, c], tmp_path / "c.md")
    res = compare_runs([a, b], tmp_path / "c.md", allow_mismatch=True)
    assert not res["comparable"] and "DIFFERENT data" in (tmp_path / "c.md").read_text(encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        compare_runs([a, tmp_path / "missing"], tmp_path / "c.md")
    with pytest.raises(ValueError, match="two runs"):
        compare_runs([a], tmp_path / "c.md")


def test_report_banners_for_leaky_split_and_non_test_split(tmp_path):
    m = fake_metrics("TEST-banners", random_init=False)
    clean = write_markdown_report(m, tmp_path / "clean.md").read_text(encoding="utf-8")
    assert "WARNING" not in clean and "NOTE" not in clean
    m["run"].update(split_mode="existing_file", leakage_clean=False)
    text = write_markdown_report(m, tmp_path / "leaky.md").read_text(encoding="utf-8")
    assert "FAILED the leakage check" in text and "| leakage_clean | False |" in text
    m = fake_metrics("TEST-val", random_init=False, eval_split="val")
    text = write_markdown_report(m, tmp_path / "val.md").read_text(encoding="utf-8")
    assert "NOTE: evaluated on the val split, not test" in text and "optimistic" in text


def test_compare_runs_headline_separates_rejection_outcomes(tmp_path):
    """'not known_pest' also counts no_pest / retake: the comparison shows flagged-unknown and as-no-pest too."""
    a, ma = write_run(tmp_path, "TEST-X", seed=0)
    b, mb = write_run(tmp_path, "TEST-Y", seed=1)
    mb["open_set"] = open_set_metrics(["unknown"] * 4 + ["known"], ["no_pest"] * 4 + ["known_pest"],
                                      np.array([-1] * 4 + [0]), np.zeros(5, int))
    save_json(mb, b / "eval" / "metrics.json")
    res = compare_runs([a, b], tmp_path / "h.md")
    m = res["metrics"]
    assert m["unknown_rejection"]["values"][1] == 1.0  # every unknown 'rejected' ...
    assert m["unknown_as_no_pest"]["values"][1] == 1.0 and m["unknown_as_no_pest"]["better"] == "lower"  # ... as no_pest
    assert m["unknown_flagged"]["values"] == [ma["open_set"]["unknown"]["flagged_unknown_rate"], 0.0]
    assert "Unknown species declared no_pest" in (tmp_path / "h.md").read_text(encoding="utf-8")


def test_compare_runs_settings_mismatch_and_leakage_flag(tmp_path):
    a, ma = write_run(tmp_path, "TEST-S1")
    b, mb = write_run(tmp_path, "TEST-S2", seed=1)
    for m, computed in ((ma, False), (mb, True)):  # e.g. evaluate.py --no-quality for one run only
        m["quality"] = {"computed": computed, "thresholds": {"min_side": 160} if computed else None}
    save_json(ma, a / "eval" / "metrics.json")
    save_json(mb, b / "eval" / "metrics.json")
    with pytest.raises(ValueError, match="quality gate"):
        compare_runs([a, b], tmp_path / "s.md")
    mb["quality"] = ma["quality"]
    mb["operating_point"]["targets"] = {"ood_target_tpr": 0.9}
    save_json(mb, b / "eval" / "metrics.json")
    with pytest.raises(ValueError, match="calibration targets"):
        compare_runs([a, b], tmp_path / "s.md")
    res = compare_runs([a, b], tmp_path / "s.md", allow_mismatch=True)
    assert not res["comparable"] and any("calibration targets" in p for p in res["problems"])
    mb["operating_point"] = ma["operating_point"]
    mb["run"].update(split_mode="existing_file", leakage_clean=False)
    save_json(mb, b / "eval" / "metrics.json")
    res = compare_runs([a, b], tmp_path / "s.md")
    assert res["comparable"] and res["warnings"] == ["run 'TEST-S2': split failed the leakage check"]
    assert "FAILED the leakage check" in (tmp_path / "s.md").read_text(encoding="utf-8")


def test_compare_runs_cli(tmp_path):
    a, _ = write_run(tmp_path, "TEST-cli-A")
    b, _ = write_run(tmp_path, "TEST-cli-B", seed=2)
    out = tmp_path / "cli" / "comparison.md"
    proc = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "compare_runs.py"), str(a), str(b),
                           "--out", str(out)], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert out.exists() and out.with_suffix(".json").exists()
    fail = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "compare_runs.py"), str(a),
                           str(write_run(tmp_path, "TEST-cli-C", fingerprint="other")[0]), "--out", str(out)],
                          capture_output=True, text=True, timeout=120)
    assert fail.returncode != 0 and "not comparable" in fail.stderr
