"""Per-file image checks (decode, size, hashes, quality) and the dataset audit report (JSON + Markdown)."""
from __future__ import annotations

import functools
import hashlib
import io
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from ..config import PROJECT_ROOT, load_config
from ..models.quality import QUALITY_ISSUES, assess_quality, quality_metrics
from ..utils import get_logger
from .image_io import load_image
from .dedup import dhash, dihedral_dhashes
from .manifest import CATEGORIES, EXCLUDED, SPLITS, Sample

log = get_logger("audit")

PERCENTILES = (0, 1, 5, 25, 50, 75, 95, 99, 100)
QUALITY_METRICS = ("min_side", "laplacian_var", "brightness", "contrast", "clipped_fraction")


@dataclass
class FileReport:
    path: str
    ok: bool = False
    error: str = ""          # '' | 'corrupt: <msg>' | 'too_small' | 'bad_aspect_ratio'
    sha256: str = ""
    size_bytes: int = 0
    format: str = ""
    width: int = 0
    height: int = 0
    dhash: str = ""
    dhash_variants: list[str] = field(default_factory=list)  # dihedral transforms (mirrored / rotated copies)
    quality: dict = field(default_factory=dict)


def default_quality_config() -> dict:
    """The `quality` section of configs/base.yaml (inference-time gate thresholds)."""
    return load_config(PROJECT_ROOT / "configs" / "base.yaml")["quality"]


def inspect_file(path: str | Path, hash_size: int = 8, compute_quality: bool = True, min_side: int = 32,
                 max_aspect_ratio: float = 8.0, analysis_max_side: int = 512) -> FileReport:
    """Hash, fully decode (truncated files fail) and measure one image file. Never raises."""
    rep = FileReport(path=str(path))
    try:
        data = Path(path).read_bytes()  # read once: images often live on a network / cloud drive
        rep.sha256 = hashlib.sha256(data).hexdigest()
        rep.size_bytes = len(data)
        with Image.open(io.BytesIO(data)) as im:
            rep.format = im.format or ""
            im.verify()
        img = load_image(io.BytesIO(data))  # full decode + EXIF orientation + RGB, exactly as in training
    except Exception as exc:  # noqa: BLE001 - any decoder failure makes the file unusable
        rep.error = f"corrupt: {type(exc).__name__}: {exc}"
        return rep
    rep.width, rep.height = img.size
    rep.dhash = dhash(img, hash_size)
    rep.dhash_variants = dihedral_dhashes(img, hash_size)
    if compute_quality:
        rep.quality = quality_metrics(img, analysis_max_side)
    short, long_ = min(img.size), max(img.size)
    if short < min_side:
        rep.error = "too_small"
    elif long_ / short > max_aspect_ratio:
        rep.error = "bad_aspect_ratio"
    rep.ok = not rep.error
    return rep


def inspect_files(paths: Sequence[str | Path], num_workers: int = 0, **kw) -> list[FileReport]:
    """inspect_file for many files (process pool if num_workers > 1); output order = input order."""
    fn = functools.partial(inspect_file, **kw)
    n = len(paths)
    if os.name == "nt":
        num_workers = min(num_workers, 61)  # ProcessPoolExecutor limit on Windows
    step = max(500, n // 20)
    t0 = time.perf_counter()
    reports: list[FileReport] = []
    log.info("Inspecting %d files with %d process(es)", n, max(num_workers, 1))
    with ExitStack() as stack:
        if num_workers > 1 and n > 1:  # top-level function + spawn-safe pool (Windows)
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=num_workers))
            results = pool.map(fn, paths, chunksize=max(1, min(64, n // (num_workers * 8))))
        else:
            results = map(fn, paths)
        for rep in results:
            reports.append(rep)
            if len(reports) % step == 0:
                log.info("  inspected %d/%d (%.0f s)", len(reports), n, time.perf_counter() - t0)
    log.info("Inspected %d files in %.1f s (%d unusable)", n, time.perf_counter() - t0,
             sum(not r.ok for r in reports))
    return reports


# --------------------------------------------------------------------------------------- audit
def _percentiles(values: Sequence[float]) -> dict | None:
    if len(values) == 0:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {f"p{p}": float(v) for p, v in zip(PERCENTILES, np.percentile(arr, PERCENTILES))}


def _imbalance(counts: dict[str, int], beta: float = 0.999) -> dict:
    """Imbalance statistics and suggested class weights (mean 1 over classes with images)."""
    names = sorted(counts)
    n = np.array([counts[c] for c in names], dtype=np.float64)
    pos = n > 0
    out = {"max_min_ratio": None, "coefficient_of_variation": None, "effective_number": {},
           "class_weights": {}}
    if not pos.any():
        return out
    out["max_min_ratio"] = float(n[pos].max() / n[pos].min())
    out["coefficient_of_variation"] = float(n.std() / n.mean()) if n.mean() > 0 else None
    eff = np.where(pos, (1.0 - beta ** n) / (1.0 - beta), 0.0)
    out["effective_number"] = dict(zip(names, eff.tolist()))
    safe_n, safe_eff = np.where(pos, n, 1.0), np.where(pos, eff, 1.0)
    for mode, raw in (("inverse", 1.0 / safe_n), ("sqrt_inverse", 1.0 / np.sqrt(safe_n)),
                      ("effective_number", 1.0 / safe_eff)):
        w = np.where(pos, raw, 0.0)
        w = w / w[pos].mean()
        out["class_weights"][mode] = dict(zip(names, w.tolist()))
    return out


def _class_label(s: Sample) -> str:
    return s.source_class if s.source == "species" else (f"{s.category}:{s.source_class}" if s.source_class
                                                           else s.category)


def build_audit(samples: Sequence[Sample], reports: Sequence[FileReport], *, data_cfg: dict, class_map: dict,
                scan_stats: dict, duplicates: dict, leakage: dict, holdout: dict, split_info: dict,
                quality_cfg: dict | None = None) -> dict:
    """Dataset audit (all numbers computed here from the manifest rows and file reports).
    `reports[i]` belongs to `samples[i]`."""
    quality_cfg = quality_cfg if quality_cfg is not None else default_quality_config()
    usable = [s for s in samples if s.split != EXCLUDED]
    usable_reps = [reports[i] for i, s in enumerate(samples) if s.split != EXCLUDED]

    excluded = Counter(s.exclude_reason for s in samples if s.split == EXCLUDED)
    errors = [{"source": s.source, "relpath": s.relpath, "error": reports[i].error}
              for i, s in enumerate(samples) if reports[i].error.startswith("corrupt")]

    by_source = {}
    for src in sorted({s.source for s in samples}):
        rows = [s for s in samples if s.source == src]
        by_source[src] = {"scanned": len(rows), "usable": sum(s.split != EXCLUDED for s in rows)}
    split_cat = {sp: {c: sum(s.split == sp and s.category == c for s in usable) for c in CATEGORIES}
                 for sp in SPLITS}

    # per class: species folders (known / held-out / too small) and other sources by label
    group_size = Counter(s.group_id for s in usable)
    per_class = []
    rows_by_class: dict[tuple[str, str], list[Sample]] = defaultdict(list)
    for s in samples:
        rows_by_class[(s.source, _class_label(s))].append(s)
    role = {**{c: "known" for c in class_map["species"]},
            **{c: "held-out (test)" for c in class_map["holdout_unknown"]},
            **{c: "held-out (val)" for c in class_map["val_unknown"]}}
    for (src, label), rows in sorted(rows_by_class.items()):
        ok = [s for s in rows if s.split != EXCLUDED]
        groups = {s.group_id for s in ok}
        per_class.append({
            "source": src, "class": label,
            "role": role.get(label, "excluded") if src == "species" else rows[0].category,
            "scanned": len(rows), "usable": len(ok), **{sp: sum(s.split == sp for s in ok) for sp in SPLITS},
            "groups": len(groups),
            "multi_image_group_fraction": (sum(group_size[s.group_id] > 1 for s in ok) / len(ok)) if ok else None,
        })

    known = Counter((s.source_class, s.split) for s in usable if s.category == "known")
    counts = {c: {sp: known[(c, sp)] for sp in SPLITS} for c in class_map["species"]}
    imbalance: dict = {"counts": counts}
    for sp in (*SPLITS, "all"):
        stats = _imbalance({c: sum(v.values()) if sp == "all" else v[sp] for c, v in counts.items()})
        if sp != "train":  # suggested weights only matter for the training split
            stats.pop("class_weights")
            stats.pop("effective_number")
        imbalance[sp] = stats

    sizes = {"width": _percentiles([r.width for r in usable_reps]),
             "height": _percentiles([r.height for r in usable_reps]),
             "min_side": _percentiles([min(r.width, r.height) for r in usable_reps]),
             "megapixels": _percentiles([r.width * r.height / 1e6 for r in usable_reps]),
             "file_kb": _percentiles([r.size_bytes / 1024 for r in usable_reps])}
    formats = dict(Counter(r.format or "unknown" for r in usable_reps).most_common())
    extensions = dict(Counter(Path(s.relpath).suffix.lower() for s in usable).most_common())

    with_q = [r.quality for r in usable_reps if r.quality]
    quality = {"computed_for": len(with_q), "thresholds": quality_cfg, "percentiles": {},
               "failing_fraction": {}}
    if with_q:
        quality["percentiles"] = {m: _percentiles([q[m] for q in with_q]) for m in QUALITY_METRICS}
        issues = [assess_quality(q, quality_cfg)["issues"] for q in with_q]
        counts = Counter(i for iss in issues for i in iss)
        quality["failing_fraction"] = {i: counts[i] / len(with_q) for i in QUALITY_ISSUES}
        quality["failing_fraction"]["any"] = sum(bool(i) for i in issues) / len(with_q)

    sizes_hist = Counter(group_size.values())
    groups = {"n_groups": len(group_size),
              "size_distribution": {str(k): v for k, v in sorted(sizes_hist.items())},
              "max_size": max(group_size.values(), default=0),
              "images_in_multi_image_groups_fraction":
                  (sum(group_size[s.group_id] > 1 for s in usable) / len(usable)) if usable else None,
              "groups_by_category": {c: len({s.group_id for s in usable if s.category == c}) for c in CATEGORIES}}

    return {
        "generated_by": "scripts/prepare_data.py",
        "dataset_name": data_cfg.get("name"),
        "created": class_map.get("created"),
        "totals": {"scanned": len(samples), "usable": len(usable), "excluded": len(samples) - len(usable)},
        "excluded_by_reason": dict(sorted(excluded.items())),
        "decode_errors": errors[:200],
        "scan": scan_stats,
        "by_source": by_source,
        "by_category": {c: sum(s.category == c for s in usable) for c in CATEGORIES},
        "split_by_category": split_cat,
        "per_class": per_class,
        "class_imbalance": imbalance,
        "image_size": sizes,
        "formats": formats,
        "extensions": extensions,
        "quality": quality,
        "duplicates": duplicates,
        "groups": groups,
        "leakage": leakage,
        "holdout": holdout,
        "split": split_info,
        "known_species": list(class_map["species"]),
    }


# ------------------------------------------------------------------------------------ markdown
def _fmt(v) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _pct(v) -> str:
    return "n/a" if v is None else f"{100 * v:.1f} %"


def _table(headers: list[str], rows: list[list]) -> list[str]:
    """Markdown table; columns holding only numbers are right-aligned."""
    numeric = [bool(rows) and all(isinstance(r[i], (int, float)) and not isinstance(r[i], bool) or r[i] is None
                                  for r in rows) for i in range(len(headers))]
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---:" if n else "---" for n in numeric) + "|"]
    out += ["| " + " | ".join(_fmt(v) for v in r) + " |" for r in rows]
    return out + [""]


def _percentile_table(stats: dict) -> list[str]:
    rows = [[name] + [p[f"p{q}"] for q in PERCENTILES] for name, p in stats.items() if p]
    return _table(["metric"] + [f"p{q}" for q in PERCENTILES], rows) if rows else ["n/a", ""]


def write_audit_markdown(audit: dict, path: str | Path) -> None:
    a = audit
    md = [f"# Dataset audit: {a['dataset_name']}", "",
          "Generated by `scripts/prepare_data.py` from the files on disk. Do not edit by hand; every "
          f"number comes from `audit.json`. Created {a['created']}.", ""]
    t = a["totals"]
    md += ["## Totals", "", f"- Scanned image files: {t['scanned']}; usable: {t['usable']}; excluded: {t['excluded']}", ""]
    md += ["### Excluded by reason", ""] + (_table(["reason", "images"], [[k, v] for k, v in a["excluded_by_reason"].items()])
                                            if a["excluded_by_reason"] else ["None.", ""])
    scan = a["scan"]
    rows = [[src, st["root"], st["images"], st["non_image_files"], st["loose_files_ignored"],
             ", ".join(f"{k} ({v})" for k, v in st["skipped_classes"].items()) or "-"]
            for src, st in scan["sources"].items() if st]
    md += ["## Sources", ""] + _table(["source", "root", "images", "non-image files", "loose images ignored",
                                        "skipped class folders"], rows)
    if scan["warnings"]:
        md += ["Scan warnings:", ""] + [f"- {w}" for w in scan["warnings"]] + [""]
    md += ["## Split x category (usable images)", ""]
    md += _table(["split"] + list(CATEGORIES) + ["total"],
                 [[sp] + list(c.values()) + [sum(c.values())] for sp, c in a["split_by_category"].items()])
    md += ["## Per class", ""]
    md += _table(["source", "class", "role", "scanned", "usable", "train", "val", "test", "groups",
                  "images in multi-image groups"],
                 [[r["source"], r["class"], r["role"], r["scanned"], r["usable"], r["train"], r["val"], r["test"],
                   r["groups"], _pct(r["multi_image_group_fraction"])] for r in a["per_class"]])
    imb = a["class_imbalance"]
    md += ["## Class imbalance (known species)", ""]
    md += _table(["split", "max/min ratio", "coefficient of variation"],
                 [[sp, imb[sp]["max_min_ratio"], imb[sp]["coefficient_of_variation"]] for sp in (*SPLITS, "all")])
    weights = imb["train"]["class_weights"]
    if weights:
        md += ["Suggested class weights from train counts (normalized to mean 1; effective number with beta 0.999):", ""]
        md += _table(["class", "train", "effective number", "inverse", "sqrt_inverse", "effective_number"],
                     [[c, imb["counts"][c]["train"], imb["train"]["effective_number"][c], weights["inverse"][c],
                       weights["sqrt_inverse"][c], weights["effective_number"][c]] for c in imb["counts"]])
    md += ["## Image sizes and formats (usable images)", ""] + _percentile_table(a["image_size"])
    md += ["Formats: " + (", ".join(f"{k} {v}" for k, v in a["formats"].items()) or "n/a"),
           "", "Extensions: " + (", ".join(f"{k} {v}" for k, v in a["extensions"].items()) or "n/a"), ""]
    q = a["quality"]
    md += ["## Image quality (usable images)", ""]
    if q["computed_for"]:
        md += _percentile_table(q["percentiles"])
        md += ["Fraction failing the inference-time quality gate (`quality` in configs/base.yaml):", ""]
        md += _table(["issue", "fraction"], [[k, _pct(v)] for k, v in q["failing_fraction"].items()])
    else:
        md += ["Not computed (audit.compute_quality = false).", ""]
    d = a["duplicates"]
    md += ["## Duplicates", ""] + _table(["statistic", "value"], [[k, v] for k, v in d.items() if not isinstance(v, (dict, list))])
    g = a["groups"]
    md += ["## Groups (leakage units)", "",
           f"- Groups: {g['n_groups']}; largest: {g['max_size']}; images in multi-image groups: "
           f"{_pct(g['images_in_multi_image_groups_fraction'])}", ""]
    md += _table(["group size", "groups"], [[k, v] for k, v in g["size_distribution"].items()])
    lk = a["leakage"]
    md += ["## Leakage check", "", f"Result: **{'clean' if lk['clean'] else 'LEAKAGE FOUND'}**", ""]
    md += _table(["check", "count"], [[k, v] for k, v in lk.items() if isinstance(v, int) and not isinstance(v, bool)])
    for k, ex in lk.get("examples", {}).items():
        if ex:
            md += [f"Examples ({k}): " + "; ".join(map(str, ex)), ""]
    h, sp = a["holdout"], a["split"]
    md += ["## Held-out species and split", "",
           f"- Held-out (test only): {', '.join(h['test_unknown']) or 'none'}",
           f"- Held-out (val only): {', '.join(h['val_unknown']) or 'none'}",
           f"- Selection: {h['selection']} (seed {h['seed']})",
           f"- Known species ({len(a['known_species'])}): {', '.join(a['known_species'])}",
           f"- Split mode: {sp['mode']}; ratios: {sp['ratios']}", ""]
    if sp.get("existing_split"):
        md += _table(["existing split file", "value"], [[k, v] for k, v in sp["existing_split"].items()])
    Path(path).write_text("\n".join(md), encoding="utf-8")
