"""Run steps of the hybrid recogniser: build -> calibrate -> evaluate (-> export, see export.py).

There is no training step: the encoder is used as downloaded (or with a fine-tuned image tower,
scripts/hybrid_finetune.py), so a run is "built" from embeddings.

<run>/
    config.yaml            resolved config
    run_info.json          encoder identity, split fingerprint, counts, presence_used, cache key
    universe.json          species the recogniser can name (+ which have photos)
    banks/gallery.npz      train photo embeddings of known species  (few-shot branch)
    banks/text.npz         one text embedding per universe species  (zero-shot branch)
    banks/prompts.json     the prompts behind each text embedding
    banks/presence.npz     presence probe (only if presence_used)
    embeddings/<split>.npz cached image embeddings + quality metrics
    calibration/calibration.json
    evaluation/<split>/{metrics.json, report.md, predictions.csv}
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ..config import resolve_path, save_config, load_config
from ..data.manifest import PreparedData, load_prepared
from ..training.rundirs import new_run_dir
from ..utils import environment_info, get_logger, load_json, now_iso, resolve_device, save_json, seed_everything
from .calibrate import fit_hybrid_calibration
from .decision import HYBRID_DECISION_ORDER, HybridDecisionPolicy
from .extract import cache_key, cached_embeddings
from .gallery import Gallery
from .knowledge import SpeciesEntry, SpeciesUniverse, build_universe, read_knowledge, text_bank
from .presence import PresenceProbe, fit_presence_probe, presence_possible

log = get_logger("hybrid.steps")

GALLERY_FILE = Path("banks") / "gallery.npz"
TEXT_FILE = Path("banks") / "text.npz"
PROMPTS_FILE = Path("banks") / "prompts.json"
PRESENCE_FILE = Path("banks") / "presence.npz"
UNIVERSE_FILE = Path("universe.json")
RUN_INFO_FILE = Path("run_info.json")
CALIBRATION_FILE = Path("calibration") / "calibration.json"
EMBEDDINGS_DIR = Path("embeddings")


def universe_from_json(d: dict) -> SpeciesUniverse:
    entries = [SpeciesEntry(class_name=n, latin_name=l) for n, l in zip(d["names"], d["latin_names"])]
    return SpeciesUniverse(names=list(d["names"]), has_gallery=np.asarray(d["has_gallery"], dtype=bool),
                           entries=entries, excluded=list(d.get("excluded", [])))


@dataclass
class HybridRun:
    run_dir: Path
    cfg: dict
    info: dict
    universe: SpeciesUniverse
    gallery: Gallery
    text_embeddings: np.ndarray
    probe: PresenceProbe | None

    def calibration(self) -> dict:
        path = self.run_dir / CALIBRATION_FILE
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run scripts/hybrid_calibrate.py first")
        return load_json(path)

    def policy(self, calib: dict | None = None) -> HybridDecisionPolicy:
        return HybridDecisionPolicy(calib or self.calibration(), self.universe.names, self.universe.has_gallery,
                                    self.cfg["decision"])


def load_hybrid_run(run_dir: str | Path) -> HybridRun:
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / "config.yaml")
    info = load_json(run_dir / RUN_INFO_FILE)
    probe = PresenceProbe.load(run_dir / PRESENCE_FILE) if info.get("presence_used") else None
    return HybridRun(run_dir=run_dir, cfg=cfg, info=info, universe=universe_from_json(load_json(run_dir / UNIVERSE_FILE)),
                     gallery=Gallery.load(run_dir / GALLERY_FILE),
                     text_embeddings=np.load(run_dir / TEXT_FILE)["embeddings"].astype(np.float32), probe=probe)


def _prepared(cfg: dict) -> PreparedData:
    return load_prepared(resolve_path(cfg["data"]["prepared_dir"]), cfg["data"].get("image_roots"))


def _holdout(prepared: PreparedData) -> list[str]:
    cm = prepared.class_map
    return list(cm.get("holdout_unknown") or []) + list(cm.get("val_unknown") or [])


def _embeddings(run: HybridRun, prepared: PreparedData, split: str, encoder=None) -> dict:
    """Cached embeddings of every sample of `split`; loads the encoder only if the cache is missing/stale."""
    samples = prepared.select(split)
    if not samples:
        raise ValueError(f"Split '{split}' has no samples in {prepared.root}")
    qmax = int(run.cfg["quality"].get("analysis_max_side") or 512)
    path = run.run_dir / EMBEDDINGS_DIR / f"{split}.npz"
    if encoder is None and not path.exists():
        from .encoder import load_encoder
        encoder = load_encoder(run.cfg["encoder"], resolve_device(run.cfg["encoder"].get("device", "auto")))
    return cached_embeddings(run.run_dir / EMBEDDINGS_DIR, split, run.info["cache_key"], encoder, samples,
                             prepared.image_roots, run.cfg["data"], run.cfg["encoder"], qmax)


# ------------------------------------------------------------------------------------------- build
def build_run(cfg: dict, run_dir: str | Path | None = None) -> Path:
    """Encode train / val, build the gallery, the text bank and the presence probe."""
    from .encoder import load_encoder

    seed = int(cfg["experiment"]["seed"])
    seed_everything(seed)
    prepared = _prepared(cfg)
    run_dir = Path(run_dir) if run_dir else new_run_dir(resolve_path(cfg["experiment"]["output_root"]),
                                                       cfg["experiment"]["name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")

    ecfg, kcfg, gcfg = cfg["encoder"], cfg["knowledge"], cfg["gallery"]
    encoder = load_encoder(ecfg, resolve_device(ecfg.get("device", "auto")))
    universe = build_universe(prepared.species_names, read_knowledge(resolve_path(kcfg["csv"])),
                              _holdout(prepared), bool(kcfg.get("exclude_holdout", True)))
    qmax = int(cfg["quality"].get("analysis_max_side") or 512)
    info = {
        "created": now_iso(), "run_dir": str(run_dir), "kind": "hybrid",
        "encoder": encoder.meta, "cache_key": cache_key(encoder.meta, encoder.data_cfg, qmax),
        "prepared_dir": str(prepared.root), "split_fingerprint": prepared.fingerprint(),
        "universe_size": universe.size, "num_known": int(universe.has_gallery.sum()),
        "text_only": universe.text_only, "excluded_holdout": universe.excluded,
        "environment": environment_info(),
    }
    run = HybridRun(run_dir, cfg, info, universe, gallery=None, text_embeddings=None, probe=None)  # type: ignore[arg-type]

    tb = text_bank(encoder, universe, kcfg["templates"], int(kcfg.get("batch_size") or 64))
    (run_dir / "banks").mkdir(parents=True, exist_ok=True)
    np.savez(run_dir / TEXT_FILE, embeddings=tb["embeddings"])
    save_json({n: p for n, p in zip(universe.names, tb["prompts"])}, run_dir / PROMPTS_FILE)
    save_json(universe.to_json(), run_dir / UNIVERSE_FILE)

    tr = _embeddings(run, prepared, "train", encoder)
    va = _embeddings(run, prepared, "val", encoder)
    known = tr["category"] == "known"
    gallery = Gallery.build(tr["z"][known], tr["species"][known], info["num_known"], tr["sample_id"][known],
                            gcfg.get("max_per_class"), gcfg.get("selection", "random"), seed)
    gallery.save(run_dir / GALLERY_FILE)

    pcfg = cfg["presence"]
    possible = presence_possible(tr["presence"], va["presence"])
    use = possible if pcfg.get("enabled", "auto") == "auto" else bool(pcfg["enabled"])
    if use and not possible:
        raise ValueError("presence.enabled is true but train or val has no pest-free photos")
    if use:
        fit_presence_probe(tr["z"], tr["presence"], float(pcfg.get("c", 1.0)), seed).save(run_dir / PRESENCE_FILE)
    info.update(presence_used=bool(use), n_gallery=int(len(gallery.labels)),
                n_train=int(len(tr["sample_id"])), n_val=int(len(va["sample_id"])))
    save_json(info, run_dir / RUN_INFO_FILE)
    log.info("Hybrid run built in %s: %d known + %d text-only species, gallery %d photos, presence %s",
             run_dir, info["num_known"], len(universe.text_only), info["n_gallery"], use)
    return run_dir


# --------------------------------------------------------------------------------------- calibrate
def calibrate_run(run_dir: str | Path) -> dict:
    """Temperatures, w and thresholds on VAL embeddings. Test is never read."""
    run = load_hybrid_run(run_dir)
    prepared = _prepared(run.cfg)
    if prepared.fingerprint() != run.info["split_fingerprint"]:
        raise ValueError("The prepared split changed since this run was built: build a new run")
    va = _embeddings(run, prepared, "val")
    calib = fit_hybrid_calibration(va, run.gallery, run.text_embeddings, run.universe, run.cfg, run.probe,
                                   bool(run.info.get("presence_used")))
    calib.update(universe=run.universe.names, split_fingerprint=run.info["split_fingerprint"],
                 cache_key=run.info["cache_key"], decision_order=HYBRID_DECISION_ORDER)
    save_json(calib, run.run_dir / CALIBRATION_FILE)
    th = calib["thresholds"]
    log.info("Calibration written (w %.2f, t_fs %.3f, t_zs %.3f, confidence %.3f, text-only %.3f)",
             calib["fusion"]["w"], th["t_fs"], th["t_zs"], th["confidence_threshold"], th["text_only_threshold"])
    return calib


# ---------------------------------------------------------------------------------------- evaluate
def _write_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        if not rows:
            return
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate_run(run_dir: str | Path, split: str | None = None) -> dict:
    from .evaluate import evaluate_split, report_markdown

    run = load_hybrid_run(run_dir)
    split = split or run.cfg["evaluation"].get("split", "test")
    prepared = _prepared(run.cfg)
    if prepared.fingerprint() != run.info["split_fingerprint"]:
        raise ValueError("The prepared split changed since this run was built: build a new run")
    calib = run.calibration()
    if calib.get("cache_key") != run.info["cache_key"]:
        raise ValueError("calibration.json was made with a different encoder: re-run hybrid_calibrate.py")
    data = _embeddings(run, prepared, split)
    metrics, rows = evaluate_split(data, run.gallery, run.text_embeddings, run.universe, calib, run.cfg,
                                   run.policy(calib), run.probe)
    metrics.update(split=split, created=now_iso(), run_dir=str(run.run_dir),
                   split_fingerprint=run.info["split_fingerprint"])
    out = run.run_dir / "evaluation" / split
    out.mkdir(parents=True, exist_ok=True)
    save_json(metrics, out / "metrics.json")
    (out / "report.md").write_text(report_markdown(metrics, run.info, split), encoding="utf-8")
    _write_csv(out / "predictions.csv", rows)
    log.info("Evaluation written to %s", out)
    return metrics
