"""Markdown reports generated from eval/metrics.json, and side-by-side comparison of runs.

Every number printed here is read from metrics.json files written by the evaluation step (and
refreshed by the benchmark step); missing parts print "n/a". Runs are only compared if they were
evaluated on the same data (split_fingerprint + eval_split) with the same evaluation settings (quality
gate, decision settings, calibration targets / overrides, OOD methods), unless explicitly allowed.
"""
from __future__ import annotations

import math
import numbers
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ..utils import get_logger, load_json, now_iso, save_json

log = get_logger("report")

NA = "n/a"
CATEGORY_RATES = {
    "known": [("acceptance_rate", "accepted as known_pest"), ("accepted_accuracy", "species accuracy among accepted"),
              ("overall_correct_rate", "accepted and correct (of all known)")],
    "unknown": [("rejection_rate", "rejected (not known_pest)"), ("flagged_unknown_rate", "flagged unknown_organism"),
                ("as_no_pest_rate", "declared no_pest (should be ~0)"),
                ("misidentified_rate", "misidentified as a known species")],
    "other": [("rejection_rate", "rejected (not known_pest)"), ("flagged_unknown_rate", "flagged unknown_organism"),
              ("as_no_pest_rate", "declared no_pest (should be ~0)"),
              ("misidentified_rate", "misidentified as a known species")],
    "pest_free": [("no_pest_rate", "declared no_pest"), ("false_pest_rate", "declared known_pest"),
                  ("false_organism_rate", "declared known_pest or unknown_organism")],
}


# ----------------------------------------------------------------------------------- formatting
def _get(d: Any, *keys: Any) -> Any:
    """Nested lookup through dicts / lists; None if any level is missing."""
    for k in keys:
        if isinstance(d, dict):
            d = d.get(k)
        elif isinstance(d, list) and isinstance(k, int) and -len(d) <= k < len(d):
            d = d[k]
        else:
            return None
        if d is None:
            return None
    return d


def _is_num(v: Any) -> bool:
    """Finite real number (Python or numpy scalar, bools excluded)."""
    return (isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))
            and math.isfinite(float(v)))


def _num(v: Any, nd: int = 4) -> str:
    if isinstance(v, (bool, np.bool_, str)):
        return str(v)
    if isinstance(v, numbers.Integral):
        return f"{int(v):,}"
    return f"{float(v):.{nd}f}" if _is_num(v) else NA


def _pct(v: Any, nd: int = 1) -> str:
    return f"{100 * v:.{nd}f} %" if _is_num(v) else NA


def _text(v: Any) -> str:
    return NA if v is None or v == "" else str(v)


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    esc = lambda s: str(s).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    lines = ["| " + " | ".join(esc(h) for h in header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(esc(c) for c in row) + " |" for row in rows]
    return lines + [""]


# ----------------------------------------------------------------------------------- single run
def _section_run(m: dict) -> list[str]:
    run = m.get("run") or {}
    keys = ["name", "run_dir", "backbone", "pretrained", "random_init", "weights_sha256", "split_fingerprint",
            "prepared_dir", "split_mode", "leakage_clean", "eval_split", "timestamp", "num_species"]
    out = ["## Run", ""] + _table(["field", "value"], [[k, _text(run.get(k))] for k in keys])
    counts = m.get("counts") or {}
    out += ["## Evaluated images", ""]
    out += _table(["category", "images"], [[c, _num(counts.get(c))] for c in ("known", "unknown", "other", "pest_free")])
    return out


def _section_closed_set(m: dict) -> list[str]:
    cs = m.get("closed_set")
    out = ["## Closed-set species classification", "",
           "Known-species images only, argmax over known species, no rejection.", ""]
    if not cs:
        return out + [NA, ""]
    keys = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    out += _table(["metric", "value"], [[k, _num(cs.get(k))] for k in keys])
    if cs.get("per_class"):
        out += ["### Per class", ""]
        out += _table(["class", "precision", "recall", "f1", "support"],
                      [[r["class"], _num(r.get("precision")), _num(r.get("recall")), _num(r.get("f1")),
                        _num(r.get("support"))] for r in cs["per_class"]])
    return out


def _section_calibration(m: dict) -> list[str]:
    before, after = _get(m, "calibration", "before"), _get(m, "calibration", "after")
    out = ["## Calibration (known species)", "",
           f"Species temperature (fitted on validation): {_num(_get(m, 'operating_point', 'species_temperature'))}", ""]
    out += _table(["metric", "before temperature scaling", "after"],
                  [[k, _num(_get(before, k)), _num(_get(after, k))] for k in ("ece", "mce", "nll", "brier")])
    sel = m.get("selective") or {}
    out += ["## Selective prediction (known species, accept by calibrated confidence)", "",
            f"AURC (lower is better): {_num(sel.get('aurc'))}", ""]
    at = sel.get("selective_accuracy_at") or {}
    out += _table(["coverage", "accuracy of the most confident images"], [[k, _num(v)] for k, v in at.items()])
    return out


def _section_ood(m: dict) -> list[str]:
    ood = m.get("ood") or {}
    primary = _get(m, "operating_point", "ood_primary")
    out = ["## Open-set rejection scores", "",
           "Score higher = more like a known species. FPR@95 = fraction of novel images accepted at the "
           "threshold that keeps 95 % of known test images (test-side reference, not the deployed threshold).", ""]
    if not ood:
        return out + [NA, ""]
    rows = []
    for method, groups in ood.items():
        row = [f"{method} (primary)" if method == primary else method]
        for g in ("unknown", "other", "all_novel"):
            row += [_num(_get(groups, g, "auroc")), _pct(_get(groups, g, "fpr_at_95_tpr"))]
        rows.append(row)
    out += _table(["method", "AUROC unknown", "FPR@95 unknown", "AUROC other", "FPR@95 other",
                   "AUROC all novel", "FPR@95 all novel"], rows)
    n = next(iter(ood.values()), {})
    out += [f"Images: known {_num(_get(n, 'unknown', 'n_id'))}, unknown {_num(_get(n, 'unknown', 'n_ood'))}, "
            f"other {_num(_get(n, 'other', 'n_ood'))}.", ""]
    return out


def _section_presence(m: dict) -> list[str]:
    p = m.get("presence")
    out = ["## Presence (organism visible vs pest-free)", ""]
    if not p:
        return out + [f"{NA} (presence gate not used or no pest-free evaluation images)", ""]
    rows = [["AUROC", _num(p.get("auroc"))], ["average precision", _num(p.get("average_precision"))],
            ["FPR (pest-free declared present)", _pct(p.get("fpr"))],
            ["FNR (pest declared absent)", _pct(p.get("fnr"))],
            ["uncertain band rate", _pct(p.get("uncertain_rate"))],
            ["t_absent / t_present", f"{_num(p.get('t_absent'))} / {_num(p.get('t_present'))}"],
            ["images pest / pest-free", f"{_num(_get(p, 'counts', 'pest'))} / {_num(_get(p, 'counts', 'pest_free'))}"]]
    return out + _table(["metric", "value"], rows)


def _section_open_set(m: dict) -> list[str]:
    os_ = m.get("open_set") or {}
    out = ["## Open-set decisions (full policy on the evaluation split)", ""]
    rows = []
    for cat, rates in CATEGORY_RATES.items():
        for key, label in rates:
            rows.append([cat, label, _pct(_get(os_, cat, key)), _num(_get(os_, cat, "n"))])
    out += _table(["category", "rate", "value", "images"], rows)
    dm = os_.get("decision_matrix")
    if dm and dm.get("rows"):
        out += ["### Decision matrix (counts)", ""]
        out += _table(["true category", *dm["cols"]],
                      [[r, *[_num(v) for v in counts]] for r, counts in zip(dm["rows"], dm["counts"])])
    return out


def _section_operating_point(m: dict) -> list[str]:
    op = m.get("operating_point")
    out = ["## Operating point (fitted on validation, OOD reference on train)", ""]
    if not op:
        return out + [NA, ""]
    rows = [[k, _num(op.get(k)) if _is_num(op.get(k)) else _text(op.get(k))]
            for k in ("species_temperature", "presence_used", "presence_temperature", "presence_t_absent",
                      "presence_t_present", "ood_primary", "ood_secondary", "confidence_threshold", "min_margin")]
    rows += [[f"ood_threshold[{k}]", _num(v)] for k, v in (op.get("ood_thresholds") or {}).items()]
    rows.append(["overrides_applied", ", ".join(op.get("overrides_applied") or []) or "none"])
    return out + _table(["parameter", "value"], rows)


def _latency_rows(bench: dict | None) -> list[dict]:
    return [r for r in (_get(bench, "latency") or []) if isinstance(r, dict)]


def _section_benchmark(m: dict) -> list[str]:
    b = m.get("benchmark")
    out = ["## Model size and speed", ""]
    if not b:
        return out + [f"{NA} (no benchmark.json)", ""]
    rows = [[f"parameters {k}", _num(_get(b, "params", k))] for k in ("total", "backbone", "heads")]
    rows += [[f"size {k} (MiB)", _num(_get(b, "size_mb", k), 2)] for k in ("checkpoint", "state_dict_fp32", "onnx", "onnx_int8")]
    out += _table(["item", "value"], rows)
    lat = _latency_rows(b)
    if lat:
        out += _table(["backend", "device", "batch", "precision", "median ms", "p90 ms", "images/s"],
                      [[_text(r.get("backend")), _text(r.get("device")), _num(r.get("batch_size")),
                        _text(r.get("precision")), _num(r.get("median_ms"), 2), _num(r.get("p90_ms"), 2),
                        _num(r.get("images_per_s"), 1)] for r in lat])
    gpu = _get(b, "environment", "gpu")
    out += [f"Environment: torch {_text(_get(b, 'environment', 'torch'))}, GPU {_text(gpu)}.", ""]
    return out


def _section_quality(m: dict) -> list[str]:
    q = m.get("quality")
    out = ["## Image-quality gate", ""]
    if not q:
        return out + [f"{NA} (no quality block)", ""]
    if not q.get("computed"):
        return out + ["Not computed for this evaluation (quality check disabled or `--no-quality`).", ""]
    retake, failed = q.get("retake_rate") or {}, q.get("failed_rate") or {}
    cats = sorted(set(retake) | set(failed))
    out += _table(["category", "failed quality checks", "decided retake"],
                  [[c, _pct(failed.get(c)), _pct(retake.get(c))] for c in cats])
    issues = q.get("issue_counts") or {}
    if issues:
        out += _table(["issue", "images"], [[k, _num(v)] for k, v in issues.items()])
    return out


def _leakage_warning(run: dict) -> list[str]:
    if run.get("leakage_clean") is not False:
        return []
    return ["> **WARNING: the split of this run FAILED the leakage check** (imported with "
            "`split.existing_split_file`: photos of one occurrence or duplicate images in different splits, see "
            "the prepared folder's audit.md). Test numbers are optimistic.", ""]


def write_markdown_report(metrics: dict, path: str | Path) -> Path:
    """Human-readable report for one evaluated run; figures (*.png) next to it are linked."""
    path = Path(path)
    run = metrics.get("run") or {}
    lines = [f"# Evaluation report: {_text(run.get('name'))}", "",
             "_Generated from `metrics.json` (evaluation step, refreshed by the benchmark step); every number below "
             "is read from that file._", ""]
    if run.get("random_init"):
        lines += ["> **WARNING: this run used a RANDOMLY INITIALIZED backbone (no pretrained weights).**",
                  "> Its numbers only validate the pipeline and say nothing about real model quality.", ""]
    lines += _leakage_warning(run)
    split = run.get("eval_split")
    if split and split != "test":
        lines += [f"> **NOTE: evaluated on the {split} split, not test.** "
                  + ("Temperatures and thresholds were fitted on these images, so the numbers are optimistic; "
                     if split == "val" else "The OOD reference and the model were fitted on these images; ")
                  + "diagnostics only, not a test result.", ""]
    for section in (_section_run, _section_closed_set, _section_calibration, _section_ood, _section_presence,
                    _section_open_set, _section_operating_point, _section_quality, _section_benchmark):
        lines += section(metrics)
    figures = sorted(path.parent.glob("*.png")) if path.parent.exists() else []
    if figures:
        lines += ["## Figures", ""] + [f"![{f.stem}]({f.name})" for f in figures] + [""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ----------------------------------------------------------------------------------- comparison
def _primary(m: dict) -> str | None:
    return _get(m, "operating_point", "ood_primary") or next(iter(m.get("ood") or {}), None)


# key, label, getter, better ("higher" | "lower" | ""), formatter
HEADLINE: list[tuple[str, str, Callable[[dict], Any], str, Callable[[Any], str]]] = [
    ("accuracy", "Closed-set accuracy", lambda m: _get(m, "closed_set", "accuracy"), "higher", _num),
    ("macro_f1", "Macro F1", lambda m: _get(m, "closed_set", "macro_f1"), "higher", _num),
    ("macro_precision", "Macro precision", lambda m: _get(m, "closed_set", "macro_precision"), "higher", _num),
    ("macro_recall", "Macro recall", lambda m: _get(m, "closed_set", "macro_recall"), "higher", _num),
    ("ece_before", "ECE before temperature scaling", lambda m: _get(m, "calibration", "before", "ece"), "lower", _num),
    ("ece_after", "ECE after temperature scaling", lambda m: _get(m, "calibration", "after", "ece"), "lower", _num),
    ("aurc", "AURC (selective risk)", lambda m: _get(m, "selective", "aurc"), "lower", _num),
    ("ood_auroc_unknown", "Primary OOD AUROC, unknown species",
     lambda m: _get(m, "ood", _primary(m), "unknown", "auroc"), "higher", _num),
    ("ood_fpr95_unknown", "Primary OOD FPR@95%TPR, unknown species",
     lambda m: _get(m, "ood", _primary(m), "unknown", "fpr_at_95_tpr"), "lower", _pct),
    ("known_acceptance", "Known species accepted (known_pest)",
     lambda m: _get(m, "open_set", "known", "acceptance_rate"), "higher", _pct),
    ("known_accepted_accuracy", "Species accuracy among accepted",
     lambda m: _get(m, "open_set", "known", "accepted_accuracy"), "higher", _pct),
    ("unknown_rejection", "Unknown species not accepted as known_pest (any other decision)",
     lambda m: _get(m, "open_set", "unknown", "rejection_rate"), "higher", _pct),
    ("unknown_flagged", "Unknown species flagged unknown_organism",
     lambda m: _get(m, "open_set", "unknown", "flagged_unknown_rate"), "higher", _pct),
    ("unknown_as_no_pest", "Unknown species declared no_pest (must be ~0)",
     lambda m: _get(m, "open_set", "unknown", "as_no_pest_rate"), "lower", _pct),
    ("unknown_retake", "Unknown species sent to retake",
     lambda m: _get(m, "open_set", "unknown", "retake_rate"), "", _pct),
    ("other_as_no_pest", "Other organisms declared no_pest (must be ~0)",
     lambda m: _get(m, "open_set", "other", "as_no_pest_rate"), "lower", _pct),
    ("presence_fpr", "Presence FPR (pest-free declared present)", lambda m: _get(m, "presence", "fpr"), "lower", _pct),
    ("presence_fnr", "Presence FNR (pest declared absent)", lambda m: _get(m, "presence", "fnr"), "lower", _pct),
    ("params_total", "Parameters (total)", lambda m: _get(m, "benchmark", "params", "total"), "", _num),
    ("size_checkpoint_mb", "Checkpoint size (MiB)", lambda m: _get(m, "benchmark", "size_mb", "checkpoint"), "",
     lambda v: _num(v, 2)),
    ("size_onnx_mb", "ONNX size (MiB)", lambda m: _get(m, "benchmark", "size_mb", "onnx"), "", lambda v: _num(v, 2)),
    ("size_onnx_int8_mb", "ONNX INT8 size (MiB)", lambda m: _get(m, "benchmark", "size_mb", "onnx_int8"), "",
     lambda v: _num(v, 2)),
]

# evaluation settings that must agree for a fair comparison (besides the evaluation data itself)
COMPARED_SETTINGS: list[tuple[str, Callable[[dict], Any]]] = [
    ("quality gate", lambda m: (_get(m, "quality", "computed"), _get(m, "quality", "thresholds"))),
    ("decision settings", lambda m: _get(m, "run", "decision_settings")),
    ("calibration targets", lambda m: _get(m, "operating_point", "targets")),
    ("calibration overrides", lambda m: sorted(_get(m, "operating_point", "overrides_applied") or [])),
    ("OOD methods", lambda m: [_get(m, "operating_point", "ood_primary"), _get(m, "operating_point", "ood_secondary")]),
]


def _latency_metrics(all_metrics: list[dict]) -> list[tuple[str, str, Callable[[dict], Any], str, Callable]]:
    """One 'lower is better' row per (backend, device, precision) measured at batch size 1 (cpu first)."""
    combos: list[tuple[str, str, str]] = []
    for m in all_metrics:
        for r in _latency_rows(m.get("benchmark")):
            combo = (str(r.get("backend")), str(r.get("device")), str(r.get("precision")))
            if r.get("batch_size") == 1 and combo not in combos:
                combos.append(combo)
    combos.sort(key=lambda c: (not c[1].startswith("cpu"), c[1], c[0], c[2]))

    def getter(combo):
        def get(m):
            for r in _latency_rows(m.get("benchmark")):
                if r.get("batch_size") == 1 and (str(r.get("backend")), str(r.get("device")),
                                                 str(r.get("precision"))) == combo:
                    return r.get("median_ms")
            return None
        return get

    return [(f"latency_bs1_{b}_{d}_{p}_ms", f"Latency bs1 {b} {d} {p} (median ms)", getter((b, d, p)), "lower",
             lambda v: _num(v, 2)) for b, d, p in combos]


def _load_run(run_dir: str | Path) -> tuple[dict, Path]:
    """metrics.json given directly, or <run>/eval/metrics.json (test split) of a run folder."""
    p = Path(run_dir)
    for cand in ([p] if p.is_file() else [p / "eval" / "metrics.json", p / "metrics.json"]):
        if cand.is_file():
            return load_json(cand), cand
    raise FileNotFoundError(f"No eval/metrics.json found for run '{run_dir}' (run scripts/evaluate.py first; "
                            "for another split pass <run>/eval_<split>/metrics.json)")


def compare_runs(run_dirs: Sequence[str | Path], out_md: str | Path, out_json: str | Path | None = None,
                 allow_mismatch: bool = False) -> dict:
    """Side-by-side comparison of evaluated runs (run folders or metrics.json files). Same evaluation data
    and settings required unless allow_mismatch; runs on a split that failed the leakage check are flagged."""
    if len(run_dirs) < 2:
        raise ValueError("compare_runs needs at least two runs")
    loaded = [_load_run(d) for d in run_dirs]
    all_m = [m for m, _ in loaded]
    runs = [m.get("run") or {} for m in all_m]

    problems = []
    for key in ("split_fingerprint", "eval_split"):
        values = [r.get(key) for r in runs]
        if None in values or len(set(values)) > 1:
            problems.append(f"{key} differs or is missing: {values}")
    for label, get in COMPARED_SETTINGS:
        values = [get(m) for m in all_m]
        if any(v != values[0] for v in values):
            problems.append(f"{label} differ: {values}")
    if problems and not allow_mismatch:
        raise ValueError("Runs are not comparable (different evaluation data or settings): " + "; ".join(problems)
                         + ". Pass allow_mismatch=True (--allow-mismatch) to compare anyway.")
    for p in problems:
        log.warning("compare_runs: %s", p)

    names: list[str] = []
    for (_, path), r in zip(loaded, runs):
        run_folder = path.parent.parent if path.parent.name.startswith("eval") else path.parent
        name = str(r.get("name") or run_folder.name)
        names.append(name if name not in names else f"{name} ({len(names) + 1})")
    leaky = [n for n, r in zip(names, runs) if r.get("leakage_clean") is False]
    for n in leaky:
        log.warning("compare_runs: run '%s' was evaluated on a split that failed the leakage check", n)

    rows_def = HEADLINE + _latency_metrics(all_m)
    table, metrics_json = [], {}
    for key, label, get, better, fmt in rows_def:
        values = [get(m) for m in all_m]
        cells = [fmt(v) for v in values]
        nums = [v for v in values if _is_num(v)]
        if better and len(nums) >= 2 and len(set(nums)) > 1:
            best = max(nums) if better == "higher" else min(nums)
            cells = [f"**{c}**" if _is_num(v) and v == best else c for c, v in zip(cells, values)]
        table.append([label, better or "-", *cells])
        metrics_json[key] = {"label": label, "better": better or None, "values": values}

    methods = list(dict.fromkeys(k for m in all_m for k in (m.get("ood") or {})))
    ood_unknown = {meth: [_get(m, "ood", meth, "unknown", "auroc") for m in all_m] for meth in methods}
    classes = list(dict.fromkeys(r["class"] for m in all_m for r in (_get(m, "closed_set", "per_class") or [])))
    per_class = {c: [next((r.get("f1") for r in (_get(m, "closed_set", "per_class") or []) if r["class"] == c), None)
                     for m in all_m] for c in classes}

    lines = ["# Run comparison", "",
             "_Generated by compare_runs from each run's evaluation `metrics.json`; every number is read "
             "from those files. Best value per row in bold._", ""]
    for name, r in zip(names, runs):
        if r.get("random_init"):
            lines += [f"> **WARNING: run '{name}' used a RANDOMLY INITIALIZED backbone; its numbers are not "
                      "meaningful for model selection.**", ""]
    if leaky:
        lines += [f"> **WARNING: run(s) {', '.join(repr(n) for n in leaky)} were evaluated on a split that FAILED "
                  "the leakage check (imported split file); their numbers are optimistic.**", ""]
    if problems:
        lines += ["> **WARNING: runs were evaluated on DIFFERENT data or with different settings; the comparison is "
                  "not fair.** " + "; ".join(problems), ""]
    lines += ["## Runs", ""]
    lines += _table(["field", *names], [
        [k, *[_text(r.get(k)) for r in runs]]
        for k in ("backbone", "pretrained", "random_init", "eval_split", "split_fingerprint", "split_mode",
                  "leakage_clean", "timestamp", "run_dir")])
    lines += _table(["evaluated images", *names],
                    [[c, *[_num(_get(m, "counts", c)) for m in all_m]] for c in ("known", "unknown", "other", "pest_free")])
    lines += ["## Headline metrics", ""] + _table(["metric", "better", *names], table)
    if ood_unknown:
        lines += ["## OOD AUROC per method (unknown species)", ""]
        lines += _table(["method", *names], [[k, *[_num(v) for v in vals]] for k, vals in ood_unknown.items()])
    if per_class:
        lines += ["## Per-class F1 (known species)", ""]
        lines += _table(["class", *names], [[k, *[_num(v) for v in vals]] for k, vals in per_class.items()])

    out_md = Path(out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    result = {
        "generated": now_iso(),
        "comparable": not problems, "problems": problems,
        "warnings": [f"run '{n}': split failed the leakage check" for n in leaky],
        "runs": [{"name": n, "metrics_path": str(p), **{k: r.get(k) for k in (
            "run_dir", "backbone", "pretrained", "random_init", "eval_split", "split_fingerprint", "split_mode",
            "leakage_clean")}}
                 for n, (_, p), r in zip(names, loaded, runs)],
        "metrics": metrics_json,
        "ood_auroc_unknown": ood_unknown,
        "per_class_f1": per_class,
    }
    if out_json is not None:
        save_json(result, out_json)
    log.info("comparison written to %s", out_md)
    return result
