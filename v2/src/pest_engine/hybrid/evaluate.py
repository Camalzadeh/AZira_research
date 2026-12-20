"""Metrics of the hybrid recogniser on one split (default test), from cached embeddings.

Reuses pest_engine.evaluation.metrics so the numbers are comparable with the DINOv3 runs:
    closed_set        few-shot only, zero-shot only and fused top-1 / top-3 on known species
    selective         risk-coverage of the fused top-1 confidence
    calibration       ECE / NLL of the fused probabilities
    ood               known vs unknown / other photos for s_fs, s_zs and the combined gate
                      max(s_fs - t_fs, s_zs - t_zs)  (< 0 exactly when rule 3 says unknown_organism)
    open_set          decision distribution per category (pest_engine open_set_metrics)
    sources           how many known_pest answers came from the photo gallery vs from text only
    text_only         (a) leave-one-species-out simulation on known species
                      (b) held-out species that were given text (knowledge.exclude_holdout = false)
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ..data.manifest import CATEGORIES
from ..evaluation import metrics as M
from ..models.quality import assess_quality
from .calibrate import simulate_text_only
from .extract import quality_dicts
from .fusion import FusionParams, branch_scores, fused_probs


def _topk_acc(p: np.ndarray, y: np.ndarray, k: int) -> float | None:
    if not len(y):
        return None
    top = np.argsort(-p, axis=1)[:, :k]
    return float(np.mean((top == y[:, None]).any(axis=1)))


def evaluate_split(data: dict, gallery, text_emb: np.ndarray, universe, calib: dict, cfg: dict, policy,
                   probe=None) -> tuple[dict, list[dict]]:
    gcfg = cfg["gallery"]
    gidx = universe.gallery_index
    names = universe.names
    scores = branch_scores(data["z"], gallery, text_emb, gcfg["mode"], gcfg["knn_k"])
    params = FusionParams(**{k: float(v) for k, v in calib["fusion"].items()})
    probs = fused_probs(scores, params, gidx)
    qcfg = cfg["quality"]
    quality = [assess_quality(q, qcfg) for q in quality_dicts(data["quality"])]
    presence_prob = probe.prob(data["z"]) if (probe is not None and policy.presence_used) else None
    results = policy.decide_batch(scores, presence_prob, quality)

    cats = data["category"].astype(str)
    known = cats == "known"
    y = data["species"][known]
    p, p_fs, p_zs = probs["p"], probs["p_fs"], probs["p_zs"]
    top1 = p.argmax(axis=1)
    known_names = [names[i] for i in gidx]

    closed = {
        "few_shot": {"top1": float(np.mean(gidx[p_fs[known].argmax(axis=1)] == y)) if known.any() else None,
                     "top3": _topk_acc(p_fs[known], y, 3)},
        "zero_shot": {"top1": float(np.mean(p_zs[known].argmax(axis=1) == y)) if known.any() else None,
                      "top3": _topk_acc(p_zs[known], y, 3)},
        "fused": {**M.classification_metrics(y, top1[known], known_names), "top3": _topk_acc(p[known], y, 3)},
    }
    conf = p.max(axis=1)
    th = calib["thresholds"]
    combined = np.maximum(scores.s_fs - th["t_fs"], scores.s_zs - th["t_zs"])
    novel = np.isin(cats, ["unknown", "other"])
    decisions = np.array([r["decision"] for r in results])
    accepted = decisions == "known_pest"
    sources = Counter(r["source"] for r in results if r["decision"] == "known_pest")

    metrics = {
        "n": {c: int((cats == c).sum()) for c in CATEGORIES},
        "closed_set": closed,
        "selective": M.selective_metrics(conf[known], top1[known] == y),
        "calibration": M.calibration_metrics(p[known], y),
        "ood": {"s_fs": M.ood_metrics(scores.s_fs[known], scores.s_fs[novel]),
                "s_zs": M.ood_metrics(scores.s_zs[known], scores.s_zs[novel]),
                "combined_gate": M.ood_metrics(combined[known], combined[novel])},
        "open_set": M.open_set_metrics(cats, decisions, data["species"], top1),
        "presence": (M.presence_metrics(data["presence"], presence_prob, policy.t_absent, policy.t_present)
                     if presence_prob is not None else None),
        "sources": {"photo": int(sources.get("photo", 0)), "text": int(sources.get("text", 0))},
        "quality_retake_rate": float(np.mean(decisions == "retake")) if len(decisions) else None,
    }

    sim = simulate_text_only(data["z"][known], y, gallery, text_emb, params, gidx, gcfg) if known.any() else None
    if sim is not None:
        t = float(th["text_only_threshold"])
        ok = sim["confidence"] >= t
        metrics["text_only_simulation"] = {
            "recall_by_species": {names[gidx[c]]: r for c, r in sim["recall"].items()},
            "mean_recall": float(np.mean([r for r in sim["recall"].values() if r is not None])),
            "accepted_at_threshold": int(ok.sum()),
            "selective_accuracy_at_threshold": float(sim["correct"][ok].mean()) if ok.any() else None,
        }

    text_only = set(universe.text_only)
    held = np.array([c == "unknown" and sc in text_only for c, sc in zip(cats, data["source_class"])], bool)
    if held.any():
        right = np.array([r["decision"] == "known_pest" and r["species"] == sc
                          for r, sc, h in zip(results, data["source_class"], held) if h])
        metrics["text_only_heldout"] = {"n": int(held.sum()), "named_correctly_rate": float(right.mean()),
                                        "species": sorted(set(data["source_class"][held].tolist()))}

    rows = []
    for i, r in enumerate(results):
        true = names[data["species"][i]] if data["species"][i] >= 0 else (data["source_class"][i] or "")
        rows.append({"sample_id": int(data["sample_id"][i]), "category": cats[i], "true": true,
                     "decision": r["decision"], "species": r["species"] or "", "source": r["source"] or "",
                     "confidence": r["confidence"], "margin": r["margin"],
                     "s_fs": r["few_shot"]["similarity"], "s_zs": r["zero_shot"]["similarity"],
                     "few_shot_species": r["few_shot"]["species"] or "", "zero_shot_species": r["zero_shot"]["species"],
                     "presence_prob": r["presence_prob"], "reasons": "; ".join(r["reasons"])})
    return metrics, rows


def _pct(v) -> str:
    return "n/a" if v is None else f"{100 * v:.1f} %"


def report_markdown(metrics: dict, run_info: dict, split: str) -> str:
    """Short report; every number is read from `metrics` (written next to it as metrics.json)."""
    c = metrics["closed_set"]
    lines = [f"# Hybrid recogniser - {split} split", "",
             f"Run: `{run_info.get('run_dir', '')}`, encoder `{run_info.get('encoder', {}).get('arch')}` "
             f"({run_info.get('encoder', {}).get('hf_repo')}), split fingerprint `{run_info.get('split_fingerprint')}`.",
             "All numbers below come from `metrics.json` in this folder.", "",
             "## Closed set (known species)", "",
             "| Branch | Top-1 | Top-3 |", "|---|---|---|",
             f"| Few-shot (gallery) | {_pct(c['few_shot']['top1'])} | {_pct(c['few_shot']['top3'])} |",
             f"| Zero-shot (text) | {_pct(c['zero_shot']['top1'])} | {_pct(c['zero_shot']['top3'])} |",
             f"| Fused | {_pct(c['fused']['accuracy'])} | {_pct(c['fused']['top3'])} |", "",
             f"Fused macro-F1: {_pct(c['fused']['macro_f1'])}.", "",
             "## Unknown photos (known vs unknown / other)", "", "| Score | AUROC | FPR at 95 % TPR |", "|---|---|---|"]
    for k, v in metrics["ood"].items():
        lines.append(f"| {k} | {v['auroc'] if v['auroc'] is None else round(v['auroc'], 4)} | {_pct(v['fpr_at_95_tpr'])} |")
    lines += ["", "## Decisions per category", "", "| Category | n | known_pest | unknown | no_pest | uncertain | retake |",
              "|---|---|---|---|---|---|---|"]
    for cat, e in metrics["open_set"].items():
        if not isinstance(e, dict) or "decisions" not in e:
            continue
        d = e["decisions"]
        lines.append(f"| {cat} | {e['n']} | {d.get('known_pest', 0)} | {d.get('unknown_organism', 0)} | "
                     f"{d.get('no_pest', 0)} | {d.get('uncertain', 0)} | {d.get('retake', 0)} |")
    lines += ["", f"known_pest answers by source: photo {metrics['sources']['photo']}, text {metrics['sources']['text']}."]
    sim = metrics.get("text_only_simulation")
    if sim:
        lines += ["", "## Text-only recognition (leave-one-species-out simulation)", "",
                  f"Mean recall when a species has no gallery: {_pct(sim['mean_recall'])}; selective accuracy at "
                  f"text_only_threshold: {_pct(sim['selective_accuracy_at_threshold'])} "
                  f"({sim['accepted_at_threshold']} answers)."]
    held = metrics.get("text_only_heldout")
    if held:
        lines += ["", f"Held-out species with text only ({', '.join(held['species'])}): named correctly in "
                      f"{_pct(held['named_correctly_rate'])} of {held['n']} photos."]
    return "\n".join(lines) + "\n"
