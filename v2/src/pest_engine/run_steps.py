"""Pipeline steps on a run folder: train -> calibrate -> export -> benchmark -> evaluate.

The scripts in scripts/ are thin argparse wrappers around these functions and
scripts/run_experiment.py chains them. Data protocol enforced here:
  - OOD reference statistics: train split, known species only (fit_scorers refuses anything else);
  - temperatures and thresholds: validation split (known, other and pest-free images; held-out
    species in val are diagnostics only), see calibration/thresholds.py;
  - the test split is only read by evaluate_run.
Every step re-reads the run's config.yaml and checkpoints/model.pt, and refuses to run when the
prepared data (split fingerprint) or the model changed since the previous step. The run-folder layout
itself (file names, run lookup, strict fp32, loading the calibration) lives in run_files.
"""
from __future__ import annotations

import csv
import gc
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch

from .calibration.temperature import sigmoid, softmax
from .calibration.thresholds import fit_calibration
from .config import load_config, resolve_path
from .data.image_io import load_image
from .data.manifest import CATEGORIES, CATEGORY_INDEX, PreparedData, Sample, load_prepared
from .data.transforms import build_eval_transform, eval_preprocessing
from .decision import DECISION_ORDER, DecisionPolicy
from .evaluation import metrics as M
from .evaluation import plots
from .evaluation.extract import OUTPUT_KEYS, extract_outputs
from .evaluation.report import write_markdown_report
from .models.quality import assess_quality
from .models.recognizer import PestRecognizer, load_model_checkpoint
from .ood.scorers import OODScorer, build_scorers, fit_scorers, save_ood_state, score_all
# run-folder contract, re-exported for existing callers (run_steps.MODEL_FILE, run_steps.strict_fp32, ...)
from .run_files import (CALIBRATION_FILE, INFERENCE_PRECISION, MODEL_FILE, ONNX_FILES, OOD_STATE_FILE,  # noqa: F401
                        eval_dir, load_calibration, require_model, resolve_run_dir, run_device, run_eval_split,
                        strict_fp32)
from .utils import environment_info, file_size_mib, get_logger, load_json, now_iso, save_json, sha256_file

log = get_logger("run_steps")

OPERATING_POINT_KEYS = ("species_temperature", "presence_temperature", "presence_used", "presence_t_absent",
                        "presence_t_present", "ood_primary", "ood_secondary", "ood_thresholds",
                        "confidence_threshold", "min_margin", "targets", "overrides_applied", "fitted_on")
ON_DEVICE_OOD = ("prototype", "energy", "msp")  # computable from the exported model's outputs alone
TFLITE_HINT = "run export.py with the TFLite environment, see docs/mobile_deployment.md"
TFLITE_FILE = "model_fp16.tflite"
DECISION_SETTINGS = ("quality_check", "use_presence", "min_margin")  # recorded with every evaluation


# ------------------------------------------------------------------------------------------ run context
@dataclass
class RunContext:
    """Everything a post-training step needs about one run folder. The model runs in strict fp32
    (run_files.INFERENCE_PRECISION) in every post-training step, whatever train.amp says."""

    run_dir: Path
    cfg: dict
    model: PestRecognizer
    meta: dict
    class_names: list[str]
    data_config: dict
    prepared: PreparedData | None
    device: torch.device
    model_sha256: str

    @property
    def model_path(self) -> Path:
        return self.run_dir / MODEL_FILE

    @property
    def backbone_info(self) -> dict:
        return self.meta.get("backbone_info") or {}


def _prepared_for(meta: dict, cfg: dict) -> PreparedData:
    """The prepared dataset the model was trained on (recorded path first, then the config's path)."""
    candidates = [Path(meta["prepared_dir"])] if meta.get("prepared_dir") else []
    candidates.append(resolve_path(cfg["data"]["prepared_dir"]))
    root = next((c for c in candidates if (c / "manifest.csv").exists()), candidates[0])
    prepared = load_prepared(root, cfg["data"].get("image_roots"))
    if prepared.fingerprint() != meta.get("split_fingerprint"):
        raise RuntimeError(f"The prepared data in {root} changed since training (split fingerprint "
                           f"{prepared.fingerprint()[:12]} != {str(meta.get('split_fingerprint'))[:12]} of the model). "
                           "Calibration / evaluation would use other splits or images than training; retrain on "
                           "this data or restore the original prepared folder.")
    if prepared.species_names != list(meta["class_names"]):
        raise RuntimeError(f"Class names in {root} differ from the model's class names")
    return prepared


def load_run(run_dir: str | Path, device: str | torch.device = "auto", load_data: bool = True) -> RunContext:
    """Load config.yaml + checkpoints/model.pt (+ the prepared data, fingerprint-checked) of a run."""
    run_dir = resolve_run_dir(run_dir)
    model_path = require_model(run_dir)
    cfg = load_config(run_dir / "config.yaml")
    dev = run_device(device, cfg)
    model, meta = load_model_checkpoint(model_path, dev)
    prepared = _prepared_for(meta, cfg) if load_data else None
    return RunContext(run_dir=run_dir, cfg=cfg, model=model, meta=meta, class_names=list(meta["class_names"]),
                      data_config=dict(meta["data_config"]), prepared=prepared, device=dev,
                      model_sha256=sha256_file(model_path))


def _loader_args(ctx: RunContext, batch_size: int | None, num_workers: int | None) -> tuple[int, int]:
    bs = int(batch_size or ctx.cfg["train"]["eval_batch_size"])
    nw = int(ctx.cfg["data"].get("num_workers") or 0) if num_workers is None else int(num_workers)
    return bs, nw


def _extract(ctx: RunContext, samples: Sequence[Sample], batch_size: int, num_workers: int, desc: str) -> dict:
    log.info("Extracting %s: %d images (%s)", desc, len(samples), INFERENCE_PRECISION)
    with strict_fp32():  # thresholds must be fitted with the deployed model's numerics
        out = extract_outputs(ctx.model, samples, ctx.prepared.image_roots, ctx.data_config, batch_size=batch_size,
                              device=ctx.device, num_workers=num_workers, desc=desc)
    if [int(i) for i in out["sample_id"]] != [s.sample_id for s in samples]:
        raise RuntimeError("extract_outputs returned samples in a different order")
    return out


def _require_split(samples: Sequence[Sample], split: str, purpose: str) -> None:
    """Protocol guard: calibration-time steps never see another split (in particular never test)."""
    bad = sorted({s.split for s in samples if s.split != split})
    if bad:
        raise RuntimeError(f"{purpose} must only use split '{split}', got samples from {bad}")


def _eval_tensors(ctx: RunContext, samples: Sequence[Sample]) -> torch.Tensor:
    transform = build_eval_transform(ctx.data_config)
    return torch.stack([transform(load_image(ctx.prepared.image_path(s))) for s in samples])


def _spread(items: list, n: int) -> list:
    """Up to n items evenly spread over the list (deterministic)."""
    if n <= 0 or not items:
        return []
    if len(items) <= n:
        return list(items)
    return [items[int(i)] for i in np.linspace(0, len(items) - 1, n).round().astype(int)]


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------ train
def train_run(cfg: dict, overrides: Sequence[str] | None = None, run_dir: str | Path | None = None,
              new: bool = False, max_epochs_this_session: int | None = None) -> dict:
    """Train (or resume) like scripts/train.py: run-folder selection via training.rundirs.resolve_run; a
    resumed run uses its saved config.yaml. Returns Trainer.fit()'s summary (status, run_dir, model_path, ...)."""
    from .training.rundirs import resolve_run

    rd, cfg = resolve_run(cfg, overrides, run_dir, new)
    return train_in_dir(rd, cfg, max_epochs_this_session)


def train_in_dir(run_dir: Path, cfg: dict, max_epochs_this_session: int | None = None) -> dict:
    """Train / resume `run_dir` with `cfg` (as returned by rundirs.resolve_run); a completed run is a no-op."""
    from .training.trainer import Trainer

    # the prepared data is checked before the run folder is created (no empty folders for a missing dataset)
    prepared = load_prepared(resolve_path(cfg["data"]["prepared_dir"]), cfg["data"].get("image_roots"))
    trainer = Trainer(cfg, run_dir, prepared, max_epochs_this_session=max_epochs_this_session)
    try:
        return trainer.fit()
    finally:
        del trainer
        free_memory()


# ------------------------------------------------------------------------------------------ calibrate
def calibrate_run(run_dir: str | Path, device: str | torch.device = "auto", batch_size: int | None = None,
                  num_workers: int | None = None) -> dict:
    """Fit OOD reference statistics on train (known species) and temperatures / thresholds on val.

    Writes calibration/calibration.json, calibration/ood_state.pt and calibration/reliability_val.png.
    """
    ctx = load_run(run_dir, device)
    cfg, prepared = ctx.cfg, ctx.prepared
    bs, nw = _loader_args(ctx, batch_size, num_workers)
    train_ref = prepared.select("train", ["known"])
    val = prepared.select("val")  # every category; held-out species (val_unknown) only enter the diagnostics
    _require_split(train_ref, "train", "OOD reference statistics")
    _require_split(val, "val", "Calibration")
    if not train_ref:
        raise ValueError("No known-species images in the train split: cannot fit the OOD reference")

    tr = _extract(ctx, train_ref, bs, nw, "train reference (known)")
    scorers = fit_scorers(build_scorers(cfg["ood"]), tr["embedding"], tr["species"], len(ctx.class_names),
                          source_split="train", max_samples=cfg["ood"].get("fit_max_samples"),
                          seed=int(cfg["experiment"]["seed"]))
    va = _extract(ctx, val, bs, nw, "validation (all categories)")
    calib = fit_calibration(va, score_all(scorers, va["embedding"], va["species_logits"]), cfg,
                            presence_trained=bool(ctx.meta["presence_trained"]))
    n_val = {c: int((va["category"] == CATEGORY_INDEX[c]).sum()) for c in CATEGORIES}
    max_samples = cfg["ood"].get("fit_max_samples")
    calib.update(
        class_names=ctx.class_names, split_fingerprint=ctx.meta["split_fingerprint"],
        n_train_reference=len(train_ref),
        n_ood_fit=min(len(train_ref), int(max_samples)) if max_samples else len(train_ref),
        n_val=n_val, model_checkpoint=MODEL_FILE.as_posix(), model_sha256=ctx.model_sha256,
        device=str(ctx.device), precision=INFERENCE_PRECISION, created=now_iso(),
    )
    out_dir = ctx.run_dir / "calibration"
    save_ood_state(ctx.run_dir / OOD_STATE_FILE, scorers, extra={
        "class_names": ctx.class_names, "embedding_dim": int(ctx.model.embedding_dim), "fitted_on": "train",
        "n_train": len(train_ref), "split_fingerprint": ctx.meta["split_fingerprint"],
        "model_sha256": ctx.model_sha256})
    save_json(calib, ctx.run_dir / CALIBRATION_FILE)

    known = (va["category"] == CATEGORY_INDEX["known"]) & (va["species"] >= 0)
    if known.any():
        nb = int(cfg["evaluation"].get("ece_bins") or 15)
        logits, y, t = va["species_logits"][known], va["species"][known], float(calib["species_temperature"])
        plots.plot_reliability_diagram(
            {"before temperature scaling": M.calibration_metrics(softmax(logits), y, nb)["reliability"],
             f"after (T = {t:.3f})": M.calibration_metrics(softmax(logits, t), y, nb)["reliability"]},
            out_dir / "reliability_val.png", title="Reliability on validation (known species)")
    log.info("Calibration written to %s (species T %.3f, presence used %s, %s threshold %.4f, confidence %.3f)",
             out_dir, calib["species_temperature"], calib["presence_used"], calib["ood_primary"],
             calib["ood_thresholds"][calib["ood_primary"]], calib["confidence_threshold"])
    return calib


def _ctx_calibration(ctx: RunContext) -> tuple[dict, dict[str, OODScorer], dict]:
    return load_calibration(ctx.run_dir, ctx.class_names, ctx.meta.get("split_fingerprint"), ctx.model_sha256)


# ------------------------------------------------------------------------------------------ evaluate
def _assess(prepared: PreparedData, samples: Sequence[Sample], qcfg: dict, workers: int) -> list[dict]:
    """Image-quality gate on the ORIGINAL images (EXIF-transposed RGB, before any resize)."""
    def one(s: Sample) -> dict:
        return assess_quality(load_image(prepared.image_path(s)), qcfg)

    with ThreadPoolExecutor(max(1, min(int(workers), 8))) as pool:
        return list(pool.map(one, samples))


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _fmt(v) -> str:
    if v is None:
        return ""
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def _quality_summary(qualities: list[dict] | None, decisions: np.ndarray, cats: np.ndarray, qcfg: dict,
                     dcfg: dict) -> dict:
    quality = {"computed": qualities is not None, "quality_check": bool(dcfg.get("quality_check", True)),
               "thresholds": dict(qcfg) if qualities is not None else None,
               "retake_rate": {c: float(np.mean(decisions[cats == c] == "retake")) for c in CATEGORIES
                               if (cats == c).any()},
               "failed_rate": None, "issue_counts": {}}
    if qualities is not None:
        ok = np.array([bool(q["ok"]) for q in qualities])
        quality["failed_rate"] = {c: float(np.mean(~ok[cats == c])) for c in CATEGORIES if (cats == c).any()}
        quality["issue_counts"] = dict(Counter(i for q in qualities for i in q["issues"]).most_common())
    return quality


def _per_class_rows(closed_set: dict, known: np.ndarray, species: np.ndarray, pred: np.ndarray,
                    decisions: np.ndarray) -> list[list]:
    rows = []
    for i, row in enumerate(closed_set["per_class"]):
        m = known & (species == i)
        accepted = decisions[m] == "known_pest"
        right = accepted & (pred[m] == i)
        rows.append([row["class"], row["support"], _fmt(row["precision"]), _fmt(row["recall"]), _fmt(row["f1"]),
                     _fmt(float(accepted.mean())) if m.any() else "",
                     _fmt(float(right.sum() / accepted.sum())) if accepted.any() else ""])
    return rows


def _prediction_rows(samples: Sequence[Sample], results: list[dict], species: np.ndarray, names: list[str]) -> list[list]:
    rows = []
    for s, r, sp in zip(samples, results, species):
        true = names[sp] if sp >= 0 else s.source_class
        rows.append([s.sample_id, s.source, s.relpath, s.category, true, r["candidate_species"], r["decision"],
                     r["species"] or "", _fmt(r["confidence"]), _fmt(r["presence_probability"]),
                     _fmt(r["ood"]["score"]), " | ".join(r["reasons"])])
    return rows


def evaluate_run(run_dir: str | Path, split: str | None = None, device: str | torch.device = "auto",
                 compute_quality: bool | None = None) -> dict:
    """Evaluate the calibrated decision policy on a split (default: the run's evaluation.split, i.e. test)
    -> eval/ (eval_<split>/ otherwise): *.png, metrics.json, per_class.csv, predictions.csv, report.md.
    compute_quality None = decision.quality_check. Returns the metrics dict."""
    ctx = load_run(run_dir, device)
    cfg, prepared, names = ctx.cfg, ctx.prepared, ctx.class_names
    split = split or cfg["evaluation"].get("split") or "test"
    calib, scorers, _ = _ctx_calibration(ctx)
    samples = prepared.select(split)
    if not samples:
        raise ValueError(f"Split '{split}' has no samples in {prepared.root}")
    bs, nw = _loader_args(ctx, None, None)
    out = _extract(ctx, samples, bs, nw, f"{split} (all categories)")
    out_dir = eval_dir(ctx.run_dir, split)
    out_dir.mkdir(parents=True, exist_ok=True)

    qcfg, dcfg = cfg["quality"], cfg["decision"]
    if compute_quality is None:
        compute_quality = bool(dcfg.get("quality_check", True))
    qualities = _assess(prepared, samples, qcfg, nw) if compute_quality else None

    presence_used = bool(calib.get("presence_used"))
    logits, emb = out["species_logits"], out["embedding"]
    scores = score_all(scorers, emb, logits)
    policy = DecisionPolicy(calib, names, dcfg)
    results = policy.decide_batch(logits, out["presence_logit"] if presence_used else None, scores, qualities)
    decisions = np.array([r["decision"] for r in results])

    cats = np.array([CATEGORIES[int(c)] for c in out["category"]])
    species = out["species"].astype(np.int64)
    pred = logits.argmax(axis=1)
    known = (cats == "known") & (species >= 0)
    t_species = float(calib["species_temperature"])
    nb = int(cfg["evaluation"].get("ece_bins") or 15)
    probs_k = softmax(logits[known], t_species)
    calibration = {"before": M.calibration_metrics(softmax(logits[known]), species[known], nb),
                   "after": M.calibration_metrics(probs_k, species[known], nb)}
    selective = M.selective_metrics(probs_k.max(axis=1), probs_k.argmax(axis=1) == species[known])
    novel = {"unknown": cats == "unknown", "other": cats == "other"}
    novel["all_novel"] = novel["unknown"] | novel["other"]
    ood = {m: {g: M.ood_metrics(s[known], s[mask]) for g, mask in novel.items()} for m, s in scores.items()}
    presence = None
    if presence_used:
        p = sigmoid(out["presence_logit"], float(calib.get("presence_temperature") or 1.0))
        presence = M.presence_metrics(out["presence"], p, calib["presence_t_absent"], calib["presence_t_present"])
    open_set = M.open_set_metrics(cats, decisions, species, pred)
    closed_set = M.classification_metrics(species[known], pred[known], names)
    bench_path = ctx.run_dir / "benchmark" / "benchmark.json"
    binfo = ctx.backbone_info
    pretrained = bool(binfo.get("pretrained"))
    leakage = prepared.class_map.get("leakage") or {}

    metrics = {
        "run": {"name": ctx.run_dir.name, "run_dir": str(ctx.run_dir), "backbone": binfo.get("name"),
                "pretrained": pretrained, "weights_sha256": binfo.get("sha256") if pretrained else None,
                "split_fingerprint": ctx.meta.get("split_fingerprint"), "prepared_dir": str(prepared.root),
                "split_mode": prepared.class_map.get("split_mode"), "leakage_clean": leakage.get("clean"),
                "eval_split": split, "timestamp": now_iso(), "num_species": len(names), "class_names": names,
                "random_init": not pretrained, "model_checkpoint": MODEL_FILE.as_posix(),
                "model_sha256": ctx.model_sha256, "stage": ctx.meta.get("stage"), "epoch": ctx.meta.get("epoch"),
                "device": str(ctx.device), "precision": INFERENCE_PRECISION,
                "decision_settings": {k: dcfg.get(k) for k in DECISION_SETTINGS}},
        "counts": {c: int((cats == c).sum()) for c in CATEGORIES},
        "closed_set": closed_set,
        "calibration": calibration,
        "selective": selective,
        "ood": ood,
        "presence": presence,
        "open_set": open_set,
        "operating_point": {k: calib.get(k) for k in OPERATING_POINT_KEYS},
        "benchmark": load_json(bench_path) if bench_path.exists() else None,
        "quality": _quality_summary(qualities, decisions, cats, qcfg, dcfg),
    }

    # figures first: the markdown report links every *.png of eval/
    for old in out_dir.glob("*.png"):
        old.unlink()
    if cfg["evaluation"].get("save_plots", True):
        _evaluation_plots(out_dir, metrics, scores, known, novel, calib)
    save_json(metrics, out_dir / "metrics.json")
    _write_csv(out_dir / "per_class.csv", ["class", "support", "precision", "recall", "f1", "known_pest_rate",
                                           "accepted_accuracy"],
               _per_class_rows(closed_set, known, species, pred, decisions))
    if cfg["evaluation"].get("save_predictions", True):
        _write_csv(out_dir / "predictions.csv", ["sample_id", "source", "relpath", "category", "true_species",
                                                 "candidate_species", "decision", "species", "confidence",
                                                 "presence_probability", f"{calib['ood_primary']}_score", "reasons"],
                   _prediction_rows(samples, results, species, names))
    write_markdown_report(metrics, out_dir / "report.md")
    log.info("Evaluation (%s, %d images) written to %s", split, len(samples), out_dir)
    return metrics


def _evaluation_plots(out_dir: Path, metrics: dict, scores: dict[str, np.ndarray], known: np.ndarray,
                      novel: dict[str, np.ndarray], calib: dict) -> None:
    """Figures into eval/; a plot without data is skipped."""
    names = metrics["run"]["class_names"]
    if known.any():
        plots.plot_confusion_matrix(metrics["closed_set"]["confusion_matrix"], names, out_dir / "confusion.png")
        plots.plot_reliability_diagram({"before temperature scaling": metrics["calibration"]["before"]["reliability"],
                                        "after": metrics["calibration"]["after"]["reliability"]},
                                       out_dir / "reliability.png")
        plots.plot_risk_coverage(metrics["selective"]["risk_coverage"], out_dir / "risk_coverage.png")
        if novel["all_novel"].any():
            for method, s in scores.items():
                groups = {g: s[novel[g]] for g in ("unknown", "other") if novel[g].any()}
                plots.plot_ood_histograms(s[known], groups, calib["ood_thresholds"].get(method),
                                          out_dir / f"ood_{method}.png", method=method)
    if metrics["open_set"]["decision_matrix"]["rows"]:
        plots.plot_decision_matrix(metrics["open_set"]["decision_matrix"], out_dir / "decision_matrix.png")


# ------------------------------------------------------------------------------------------ benchmark
def benchmark_run(run_dir: str | Path, device: str | torch.device = "auto", overrides: dict | None = None) -> dict:
    """Sizes + latency (PyTorch and every exported ONNX file) -> benchmark/benchmark.json; also refreshes
    eval*/metrics.json + report.md. `overrides` replace keys of the `benchmark` config section."""
    from .evaluation.benchmark import run_benchmark

    ctx = load_run(run_dir, device, load_data=False)
    bench_cfg = {**ctx.cfg["benchmark"], **{k: v for k, v in (overrides or {}).items() if v is not None}}
    exp = ctx.run_dir / "export"
    onnx_paths = {label: exp / name for label, name in ONNX_FILES.items() if (exp / name).exists()}
    result = run_benchmark(ctx.model, ctx.data_config["input_size"], bench_cfg, checkpoint_path=ctx.model_path,
                           onnx_paths=onnx_paths)
    result["run"] = {"name": ctx.run_dir.name, "backbone": ctx.backbone_info.get("name"),
                     "model_sha256": ctx.model_sha256, "onnx_files": {k: str(p.relative_to(ctx.run_dir).as_posix())
                                                                      for k, p in onnx_paths.items()}}
    save_json(result, ctx.run_dir / "benchmark" / "benchmark.json")
    for metrics_path in sorted(ctx.run_dir.glob("eval*/metrics.json")):
        metrics = load_json(metrics_path)
        metrics["benchmark"] = result
        save_json(metrics, metrics_path)
        write_markdown_report(metrics, metrics_path.parent / "report.md")
    log.info("Benchmark written to %s", ctx.run_dir / "benchmark" / "benchmark.json")
    return result


# ------------------------------------------------------------------------------------------ export
def _file_entry(path: Path, root: Path) -> dict:
    return {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path), "size_mb": file_size_mib(path)}


def _decisions(policy: DecisionPolicy, scorers: dict[str, OODScorer], outputs: dict[str, np.ndarray],
               presence_used: bool) -> list[dict]:
    """Decision policy on raw model outputs (quality not applied)."""
    return policy.decide_batch(outputs["species_logits"], outputs["presence_logit"] if presence_used else None,
                               score_all(scorers, outputs["embedding"], outputs["species_logits"]))


def _compare_backends(ref: dict, test: dict, policy: DecisionPolicy, scorers: dict, presence_used: bool) -> dict:
    from .export.quantize import compare_outputs

    res = compare_outputs(ref, test)
    a, b = _decisions(policy, scorers, ref, presence_used), _decisions(policy, scorers, test, presence_used)
    same = [x["decision"] == y["decision"] for x, y in zip(a, b)]
    res.update(decision_agreement=float(np.mean(same)),
               decision_and_species_agreement=float(np.mean([s and x["species"] == y["species"]
                                                             for s, x, y in zip(same, a, b)])),
               decisions_reference=dict(Counter(x["decision"] for x in a)),
               decisions_quantized=dict(Counter(y["decision"] for y in b)))
    return res


def _export_tflite(ctx: RunContext, prototypes, images: torch.Tensor, exp_dir: Path,
                   compare: Callable[[dict], dict] | None = None) -> dict:
    """fp16 TFLite via onnx2tf + litert-quantizer; skipped (never raises) where the converters are missing.

    `compare(outputs)` compares the TFLite outputs on the validation images with the fp32 ONNX reference
    (output differences + decision agreement, like the INT8 entries). status 'failed_validation' (file not
    listed in deployment_config.json) when the TFLite outputs are missing or non-finite."""
    from .export import tflite as tfl

    avail = tfl.tflite_converters_available()
    if not (avail["methods"]["onnx2tf"] and avail["quantizer"] and avail["interpreter"]):
        return {"status": "skipped", "converters": avail,
                "reason": f"onnx2tf / litert-quantizer / LiteRT runtime not installed in {sys.executable}: {TFLITE_HINT}"}
    t0 = time.perf_counter()
    try:
        path = tfl.export_tflite(ctx.model, ctx.data_config["input_size"], exp_dir / TFLITE_FILE, prototypes,
                                 method="onnx2tf", quantization="fp16", opset=int(ctx.cfg["export"]["opset"]))
        validation = tfl.validate_tflite(path, ctx.model, images, prototypes)
        vs_onnx = compare(tfl.run_tflite(tfl.tflite_interpreter(path), images)) if compare is not None else None
    except ImportError as exc:
        return {"status": "skipped", "reason": f"{type(exc).__name__}: {exc} ({TFLITE_HINT})"}
    except Exception as exc:  # converter failures must not lose the ONNX export
        log.exception("TFLite export failed")
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    status = "ok" if validation["passed"] else "failed_validation"
    if status != "ok":
        log.warning("TFLite validation FAILED (missing or non-finite outputs): do not ship %s", path)
    return {"status": status, "path": path.name, "method": "onnx2tf", "quantization": "fp16",
            "quantizer": "litert_quantizer", "seconds": round(time.perf_counter() - t0, 2),
            "size_mb": file_size_mib(path), "validation": validation, "vs_fp32_onnx": vs_onnx}


def _license_copy(ctx: RunContext, exp_dir: Path) -> dict:
    """Ship the DINOv3 licence (pinned revision) next to DINOv3-derived weights."""
    binfo = ctx.backbone_info
    if not binfo.get("pretrained"):
        return {"status": "skipped", "reason": "random-init backbone: no DINOv3 weights are redistributed"}
    repo, revision = binfo.get("hf_repo"), binfo.get("revision")
    try:
        from huggingface_hub import hf_hub_download

        src = Path(hf_hub_download(repo, "LICENSE.md", revision=revision))
        dst = exp_dir / "DINOv3_LICENSE.md"
        shutil.copyfile(src, dst)
        return {"status": "ok", "file": dst.name, "source": f"{repo}@{revision}/LICENSE.md", "sha256": sha256_file(dst)}
    except Exception as exc:
        log.warning("Could not fetch LICENSE.md of %s@%s: %s", repo, revision, exc)
        return {"status": "failed", "source": f"{repo}@{revision}/LICENSE.md", "error": f"{type(exc).__name__}: {exc}",
                "action": "copy the DINOv3 LICENSE.md into export/ manually before redistributing the model"}


def _on_device_ood(calib: dict, cfg: dict, prototypes: np.ndarray | None) -> dict:
    primary, secondary = calib["ood_primary"], calib.get("ood_secondary")
    unsupported = [m for m in filter(None, (primary, secondary)) if m not in ON_DEVICE_OOD]
    rule = "unknown_organism if score < ood_threshold"
    if secondary:
        rule += f" or the {secondary} score < ood_secondary_threshold (either method rejects)"
    info = {
        "method": primary, "secondary": secondary, "supported_on_device": not unsupported,
        "prototype": "score = max over the prototype_similarity outputs of classes whose prototype row has non-zero "
                     "norm (classes with train images); known if score >= threshold",
        "energy": f"score = T * logsumexp(species_logits / T), T = ood.energy_temperature = "
                  f"{float(cfg['ood'].get('energy_temperature', 1.0))}",
        "msp": "score = max softmax(species_logits) with T = 1 (uncalibrated)",
        "rule": rule,
        "warning": None,
    }
    if prototypes is not None:
        info["prototype_rows_without_train_data"] = [int(i) for i in np.flatnonzero(np.linalg.norm(prototypes, axis=1) == 0)]
    if unsupported:
        info["warning"] = (f"OOD method(s) {unsupported} need reference statistics (calibration/ood_state.pt) that "
                           "are not part of the exported model: on-device rejection needs ood.primary (and "
                           f"ood.secondary) in {list(ON_DEVICE_OOD)} (re-calibrate), or score on a server")
        log.warning("deployment_config: %s", info["warning"])
    return info


def _deployment_calibration(calib: dict) -> dict:
    """Calibrated temperatures / thresholds the app applies (every gate the evaluated policy uses)."""
    thresholds, primary, secondary = calib["ood_thresholds"], calib["ood_primary"], calib.get("ood_secondary")
    return {"species_temperature": calib["species_temperature"],
            "presence_temperature": calib.get("presence_temperature"),
            "presence_used": bool(calib.get("presence_used")), "presence_t_absent": calib.get("presence_t_absent"),
            "presence_t_present": calib.get("presence_t_present"),
            "ood_primary": primary, "ood_threshold": thresholds[primary],
            "ood_secondary": secondary, "ood_secondary_threshold": thresholds[secondary] if secondary else None,
            "confidence_threshold": calib["confidence_threshold"], "min_margin": calib.get("min_margin"),
            "species_probabilities": "softmax(species_logits / species_temperature)",
            "presence_probability": "sigmoid(presence_logit / presence_temperature)",
            "fitted_on": calib.get("fitted_on"),
            "note": "fitted on PyTorch outputs of the validation split; re-check on quantized files"}


def _deployment_config(ctx: RunContext, calib: dict, report: dict, files: dict[str, Path], prototypes) -> dict:
    """export/deployment_config.json: everything the app needs besides the model file."""
    cfg, exp_dir = ctx.cfg, ctx.run_dir / "export"
    size = int(ctx.data_config["input_size"])
    deploy = {
        "format_version": 1,
        "created": now_iso(),
        "run": ctx.run_dir.name,
        "backbone": {k: ctx.backbone_info.get(k) for k in ("name", "hf_repo", "revision", "sha256", "pretrained")},
        "files": {name: _file_entry(p, exp_dir) for name, p in files.items()},
        "input": {"name": "images", "layout": "NCHW",
                  "shape": ["batch" if cfg["export"]["dynamic_batch"] else 1, 3, size, size], "dtype": "float32"},
        "outputs": report["onnx"]["outputs"],
        "preprocessing": {**eval_preprocessing(ctx.data_config),
                          "note": "same as pest_engine.data.transforms.build_eval_transform"},
        "class_names": ctx.class_names,
        "calibration": _deployment_calibration(calib),
        "on_device_ood": _on_device_ood(calib, cfg, prototypes),
        "decision_order": DECISION_ORDER,
        "decision": {k: cfg["decision"].get(k) for k in ("quality_check", "use_presence", "min_margin", "top_k")},
        "quality": dict(cfg["quality"]),
        "license": {"name": "DINOv3 License", "file": "DINOv3_LICENSE.md", "notice": "Built with DINOv3",
                    "status": report["license"]["status"]},
    }
    if report["tflite"]["status"] == "ok":
        deploy["tflite"] = {"file": report["tflite"]["path"], "input": report["tflite"]["validation"].get("input"),
                            "note": "batch 1, NHWC float32 input; outputs as in 'outputs'"}
    return deploy


def export_run(run_dir: str | Path, tflite: bool | None = None, device: str | torch.device = "auto") -> dict:
    """ONNX (fp32, validated) + INT8 variants + optional TFLite + licence + deployment_config.json +
    export_report.json into <run>/export/. Returns the export report."""
    from .export.onnx_export import export_onnx, onnx_session, run_onnx, validate_onnx
    from .export.quantize import mlp_down_projection_nodes, quantize_dynamic_int8, quantize_static_int8

    ctx = load_run(run_dir, device)
    calib, scorers, _ = _ctx_calibration(ctx)
    cfg, ecfg, dc = ctx.cfg, ctx.cfg["export"], ctx.data_config
    exp_dir = ctx.run_dir / "export"
    exp_dir.mkdir(parents=True, exist_ok=True)
    for name in (*ONNX_FILES.values(), TFLITE_FILE, "DINOv3_LICENSE.md", "deployment_config.json",
                 "export_report.json"):
        (exp_dir / name).unlink(missing_ok=True)  # never leave files of an older export behind

    prototypes = scorers["prototype"].prototypes if "prototype" in scorers else None
    presence_used = bool(calib.get("presence_used"))
    policy = DecisionPolicy(calib, ctx.class_names, cfg["decision"])
    val_known = ctx.prepared.select("val", ["known"])[: int(ecfg.get("validate_samples") or 64)]
    if not val_known:
        raise ValueError("No known-species validation images to validate the export with")
    images = _eval_tensors(ctx, val_known)
    report: dict = {"run": ctx.run_dir.name, "model_sha256": ctx.model_sha256, "created": now_iso(),
                    "validation_images": {"split": "val", "category": "known", "n": len(val_known),
                                          "sample_ids": [s.sample_id for s in val_known]}}
    files: dict[str, Path] = {}

    # 1. fp32 ONNX + validation against PyTorch
    t0 = time.perf_counter()
    metadata = {"producer": "pest_engine.run_steps.export_run", "run_name": ctx.run_dir.name,
                "class_names": ctx.class_names, "data_config": dc, "backbone": ctx.backbone_info.get("name"),
                "split_fingerprint": ctx.meta.get("split_fingerprint"), "model_sha256": ctx.model_sha256,
                "presence_trained": bool(ctx.meta.get("presence_trained"))}
    fp32 = export_onnx(ctx.model, exp_dir / ONNX_FILES["fp32"], dc["input_size"], prototypes,
                       opset=int(ecfg["opset"]), dynamic_batch=bool(ecfg["dynamic_batch"]), metadata=metadata)
    export_s = time.perf_counter() - t0
    validation = validate_onnx(fp32, ctx.model, prototypes, images, atol=float(ecfg["atol"]))
    files[fp32.name] = fp32
    session = onnx_session(fp32)
    ref = run_onnx(session, images)

    def compare(outputs: dict) -> dict:
        return _compare_backends(ref, outputs, policy, scorers, presence_used)

    report["onnx"] = {"path": fp32.name, "seconds": round(export_s, 2), "size_mb": file_size_mib(fp32),
                      "opset": int(ecfg["opset"]), "dynamic_batch": bool(ecfg["dynamic_batch"]),
                      "outputs": [o.name for o in session.get_outputs()], "validation": validation,
                      "torch_vs_onnx_decisions": _compare_backends(_torch_outputs(ctx.model, images), ref, policy,
                                                                   scorers, presence_used)}
    if not validation["passed"]:
        log.warning("ONNX validation FAILED (atol %s): do not ship %s", ecfg["atol"], fp32)

    # 2. INT8 (never validate_onnx on int8 files: compare with the fp32 ONNX outputs instead)
    def int8_entry(path: Path, started: float, **extra) -> dict:
        files[path.name] = path
        return {"path": path.name, "seconds": round(time.perf_counter() - started, 2), "size_mb": file_size_mib(path),
                **extra, "vs_fp32_onnx": compare(run_onnx(onnx_session(path), images))}

    keep = mlp_down_projection_nodes(fp32) if ecfg.get("int8_keep_mlp_down_proj_float", True) else []
    quant: dict = {"kept_float_mlp_down_projections": keep}
    if ecfg.get("quantize_dynamic"):
        t0 = time.perf_counter()
        path = quantize_dynamic_int8(fp32, exp_dir / ONNX_FILES["int8"], nodes_to_exclude=keep)
        quant["dynamic_int8"] = int8_entry(path, t0)
    if ecfg.get("quantize_static"):
        # activation ranges from val images of the categories the model is calibrated on (held-out species
        # placed in val are diagnostics only)
        n = int(ecfg.get("static_calibration_samples") or 128)
        calib_samples = _spread(ctx.prepared.select("val", ["known", "other", "pest_free"]), n)
        t0 = time.perf_counter()
        path = quantize_static_int8(fp32, exp_dir / ONNX_FILES["int8_static"],
                                    _eval_tensors(ctx, calib_samples).numpy(), nodes_to_exclude=keep)
        quant["static_int8"] = int8_entry(path, t0, calibration_images={
            "split": "val", "categories": ["known", "other", "pest_free"], "n": len(calib_samples)})
    report["quantization"] = quant

    # 3. TFLite (optional, separate environment)
    want_tflite = bool(ecfg.get("tflite")) if tflite is None else bool(tflite)
    report["tflite"] = _export_tflite(ctx, prototypes, images, exp_dir, compare) if want_tflite else {
        "status": "not_requested"}
    if report["tflite"]["status"] == "ok":
        files[TFLITE_FILE] = exp_dir / report["tflite"]["path"]

    # 4. licence
    report["license"] = _license_copy(ctx, exp_dir)
    if report["license"]["status"] == "ok":
        files["DINOv3_LICENSE.md"] = exp_dir / "DINOv3_LICENSE.md"

    # 5. deployment_config.json, 6. export_report.json
    save_json(_deployment_config(ctx, calib, report, files, prototypes), exp_dir / "deployment_config.json")
    report["sizes_mb"] = {name: file_size_mib(p) for name, p in files.items()}
    report["environment"] = environment_info()
    save_json(report, exp_dir / "export_report.json")
    log.info("Export written to %s (%s)", exp_dir, ", ".join(files))
    return report


@torch.no_grad()
def _torch_outputs(model: PestRecognizer, images: torch.Tensor) -> dict[str, np.ndarray]:
    """fp32 PyTorch outputs on the model's device (the numerics the calibration was fitted with)."""
    device = next(model.parameters()).device
    model.eval()
    with strict_fp32():
        out = model(images.to(device))
    return {k: out[k].float().cpu().numpy() for k in OUTPUT_KEYS}
