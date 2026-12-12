"""Build a prepared dataset: scan -> inspect -> exclude unusable -> deduplicate -> eligible species ->
held-out species -> class map -> groups -> split -> leakage check -> manifest / class map / audit.

Every scanned file becomes one manifest row (also excluded ones, with the reason), so the audit
can always be traced back to files on disk.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Sequence

from ..config import resolve_path, save_config
from ..utils import get_logger, load_json, now_iso, save_json
from .audit import build_audit, default_quality_config, inspect_files, write_audit_markdown
from .dedup import connected_components, find_exact_duplicates, find_near_duplicates
from .manifest import (CATEGORIES, EXCLUDED, SOURCES, SPLITS, Sample, split_fingerprint, write_manifest,
                       write_splits_tsv)
from .scan import scan_sources
from .split import apply_existing_split, assign_splits, build_groups, leakage_report, select_holdout

log = get_logger("prepare")

SOURCE_CATEGORY = {"species": "known", "pest_free": "pest_free", "other_organisms": "other",
                   "unknown_species": "unknown"}
DUPLICATE_COLUMNS = ["cluster_id", "kind", "hamming", "source", "relpath", "label", "action"]


class LeakageError(RuntimeError):
    """A generated split failed the leakage check."""


def duplicate_label(s: Sample) -> str:
    """Label compared between duplicates: species folder (held-out ones included) or the source label."""
    if s.source == "species":
        return s.source_class
    if s.source == "pest_free":
        return "pest_free"
    return f"{'other' if s.source == 'other_organisms' else 'unknown'}:{s.source_class}"


def _exclude(s: Sample, reason: str) -> None:
    if s.split != EXCLUDED:
        s.split, s.exclude_reason = EXCLUDED, reason


def _usable(s: Sample) -> bool:
    return s.split != EXCLUDED


def _path_order(samples: list[Sample]):
    """Sort key over sample indices: the 'first' copy of a duplicate is the smallest (source, relpath)."""
    return lambda i: (samples[i].source, samples[i].relpath)


def _dup_row(s: Sample, cluster_id: int, kind: str, hamming: int, action: str) -> dict:
    return {"cluster_id": cluster_id, "kind": kind, "hamming": hamming, "source": s.source,
            "relpath": s.relpath, "label": duplicate_label(s), "action": action}


def _exact_duplicates(samples: list[Sample], drop_conflicts: bool, rows: list[dict]) -> tuple[list, dict]:
    """Same label: keep the first copy. Different labels: exclude all copies (or group them if conflicts
    are kept). Returns (group links, stats).

    Same-label clusters are linked although only one copy stays: the removed copies' occurrences
    (gbifID groups, e.g. one observation published twice) then share the kept copy's group, so their
    other photos cannot land in another split."""
    links, conflicts = [], 0
    clusters = find_exact_duplicates([s.sha256 if _usable(s) else "" for s in samples])
    for cid, members in enumerate(clusters):
        members = sorted(members, key=_path_order(samples))
        conflict = len({duplicate_label(samples[i]) for i in members}) > 1
        conflicts += conflict
        if conflict and drop_conflicts:
            actions = dict.fromkeys(members, "label_conflict")
        elif conflict:  # conflicting copies kept on purpose: they must share one group / split
            actions = dict.fromkeys(members, "grouped")
            links += [(members[0], i) for i in members[1:]]
        else:
            actions = {members[0]: "kept", **dict.fromkeys(members[1:], "exact_duplicate")}
            links += [(members[0], i) for i in members[1:]]
        for i in members:
            if actions[i] in ("label_conflict", "exact_duplicate"):
                _exclude(samples[i], actions[i])
            rows.append(_dup_row(samples[i], cid, "exact", 0, actions[i]))
    return links, {"exact_clusters": len(clusters), "exact_images": sum(map(len, clusters)),
                   "exact_duplicates_removed": sum(r["action"] == "exact_duplicate" for r in rows),
                   "exact_label_conflict_clusters": conflicts}


def _near_duplicates(samples: list[Sample], dcfg: dict, drop_conflicts: bool, rows: list[dict],
                     first_cluster_id: int, variants: Sequence[Sequence[str]] | None = None) -> tuple[list, list, dict]:
    """dHash pairs among usable images (mirrored / rotated copies too, given the dihedral `variants` of
    every sample). Cross-label pairs: excluded if drop_conflicts. Every remaining pair is linked into one
    group, also when one image was excluded by a conflict with a third image or as a dropped copy (its
    occurrence's other photos must still follow the group, as for exact duplicates); action=drop then
    keeps only the first image per cluster. Returns (group links, all pairs, stats)."""
    order = _path_order(samples)
    pairs = find_near_duplicates([s.dhash if _usable(s) else "" for s in samples], int(dcfg["max_hamming"]),
                                 variants=variants)
    cross = [(i, j) for i, j, _ in pairs if duplicate_label(samples[i]) != duplicate_label(samples[j])]
    if drop_conflicts:
        for i, j in cross:
            _exclude(samples[i], "label_conflict")
            _exclude(samples[j], "label_conflict")
    live = [(i, j) for i, j, _ in pairs if _usable(samples[i]) and _usable(samples[j])]
    dropped_cross = set(cross) if drop_conflicts else set()
    links = [(i, j) for i, j, _ in pairs if (i, j) not in dropped_cross]
    if dcfg["action"] == "drop":
        comp, seen = connected_components(len(samples), live), set()
        for k in sorted({k for p in live for k in p}, key=order):
            if comp[k] in seen:
                _exclude(samples[k], "near_duplicate")
            seen.add(comp[k])
    # one duplicates.csv row per image in a near-duplicate cluster (over all pairs) with the action taken
    comp_all = connected_components(len(samples), pairs)
    closest: dict[int, int] = {}
    for i, j, d in pairs:
        closest[i], closest[j] = min(closest.get(i, d), d), min(closest.get(j, d), d)
    cluster_ids = {r: first_cluster_id + n for n, r in enumerate(sorted({comp_all[k] for k in closest}))}
    kept_action = "grouped" if dcfg["action"] == "group" else "kept"
    for k in sorted(closest, key=lambda k: (cluster_ids[comp_all[k]], order(k))):
        reason = samples[k].exclude_reason
        action = reason if reason in ("label_conflict", "near_duplicate") else kept_action
        rows.append(_dup_row(samples[k], cluster_ids[comp_all[k]], "near", closest[k], action))
    return links, pairs, {"near_pairs": len(pairs), "near_clusters": len(cluster_ids), "near_images": len(closest),
                          "near_label_conflict_pairs": len(cross),
                          "near_duplicates_removed": sum(s.exclude_reason == "near_duplicate" for s in samples)}


def _deduplicate(samples: list[Sample], dcfg: dict, variants: Sequence[Sequence[str]] | None = None
                 ) -> tuple[list[tuple[int, int]], list[tuple], list[dict], dict]:
    """Exclude / link duplicates in place. `variants[i]`: dihedral dHashes of sample i (mirrored / rotated
    copies count as near duplicates). Returns (group links, near pairs, duplicates.csv rows, stats)."""
    if dcfg["action"] not in ("group", "drop"):
        raise ValueError(f"dedup.action must be 'group' or 'drop', got {dcfg['action']!r}")
    drop_conflicts = bool(dcfg["drop_label_conflicts"])
    rows: list[dict] = []
    links, stats = _exact_duplicates(samples, drop_conflicts, rows)
    near_pairs: list[tuple] = []
    stats.update(near_duplicate_detection=bool(dcfg["near_duplicates"]), near_action=dcfg["action"],
                 near_max_hamming=int(dcfg["max_hamming"]), hash_bits=int(dcfg["hash_size"]) ** 2,
                 near_mirrored_rotated=variants is not None)
    if dcfg["near_duplicates"]:
        near_links, near_pairs, near_stats = _near_duplicates(samples, dcfg, drop_conflicts, rows,
                                                              stats["exact_clusters"], variants)
        links += near_links
        stats.update(near_stats)
    stats["label_conflict_images_excluded"] = sum(s.exclude_reason == "label_conflict" for s in samples)
    return links, near_pairs, rows, stats


def _eligible_species(samples: list[Sample], min_images: int, species_scan: dict) -> tuple[list[str], dict]:
    """Species folders with >= min_images usable images; smaller ones are excluded in place.
    Returns (eligible names sorted, {excluded class: reason}) incl. classes skipped by exclude_classes."""
    excluded = dict(species_scan.get("skipped_classes", {}))
    counts = Counter(s.source_class for s in samples if s.source == "species" and _usable(s))
    eligible = []
    for name in sorted({s.source_class for s in samples if s.source == "species"}):
        if counts[name] >= min_images:
            eligible.append(name)
            continue
        excluded[name] = f"class_too_small ({counts[name]} usable < {min_images})"
        for s in samples:
            if s.source == "species" and s.source_class == name:
                _exclude(s, "class_too_small")
    return eligible, excluded


def _write_duplicates(rows: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=DUPLICATE_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def prepare_dataset(data_cfg: dict) -> dict:
    """Run the full preparation for a data config (see configs/data/base.yaml); returns a summary."""
    cfg = data_cfg
    seed = int(cfg["seed"])
    out_dir = resolve_path(cfg["output_dir"])
    quality_cfg = default_quality_config()

    # 1. scan + inspect
    files, scan_stats = scan_sources(cfg)
    if not any(f.source == "species" for f in files):
        raise ValueError(f"No species images found (sources.species.root = {cfg['sources']['species']['root']!r})")
    acfg = cfg["audit"]
    reports = inspect_files([f.abs_path for f in files], int(cfg.get("num_workers") or 0),
                            hash_size=int(cfg["dedup"]["hash_size"]), compute_quality=bool(acfg["compute_quality"]),
                            min_side=int(acfg["min_side"]), max_aspect_ratio=float(acfg["max_aspect_ratio"]),
                            analysis_max_side=int(quality_cfg["analysis_max_side"]))
    samples = [Sample(sample_id=i, source=f.source, relpath=f.relpath, source_class=f.source_class,
                      category=SOURCE_CATEGORY[f.source], split="", exclude_reason="", species_idx=-1,
                      presence=0 if f.source == "pest_free" else 1, group_id="", sha256=r.sha256,
                      dhash=r.dhash, width=r.width, height=r.height)
               for i, (f, r) in enumerate(zip(files, reports))]

    # 2. unusable files, duplicates
    for s, r in zip(samples, reports):
        if not r.ok:
            _exclude(s, "corrupt" if r.error.startswith("corrupt") else r.error)
    links, near_pairs, dup_rows, dup_stats = _deduplicate(samples, cfg["dedup"],
                                                          [r.dhash_variants for r in reports])

    # 3. eligible species, held-out species, class map order
    hcfg = cfg["holdout"]
    eligible, excluded_classes = _eligible_species(samples, int(hcfg["min_images_per_class"]),
                                                   (scan_stats["sources"].get("species") or {}))
    test_unknown, val_unknown = select_holdout(eligible, hcfg, seed)
    held = set(test_unknown) | set(val_unknown)
    species = sorted(c for c in eligible if c not in held)  # model output order
    species_index = {c: i for i, c in enumerate(species)}
    for s in samples:
        if s.source == "species":
            if s.source_class in held:
                s.category = "unknown"
            s.species_idx = species_index.get(s.source_class, -1) if s.category == "known" else -1
    log.info("%d known species, held out: test %s, val %s", len(species), test_unknown, val_unknown)

    # 4. groups and split
    for s, g in zip(samples, build_groups(samples, cfg["grouping"]["filename_regex"], links)):
        s.group_id = g
    scfg = cfg["split"]
    fixed = {s.sample_id: ("val" if s.source == "species" and s.source_class in val_unknown else "test")
             for s in samples if _usable(s) and s.category == "unknown"}
    split_file = resolve_path(scfg.get("existing_split_file"))
    existing_info = None
    if split_file is not None:
        file_fixed, existing_info = apply_existing_split(samples, split_file)
        fixed.update(file_fixed)
    other_in_train = bool(scfg["other_organisms_in_train"])
    assignment = assign_splits(samples, fixed, scfg["ratios"], seed, other_in_train)
    for s in samples:
        if _usable(s):
            s.split = assignment[s.sample_id]

    # 5. class map + leakage check
    usable = [s for s in samples if _usable(s)]
    split_mode = "existing_file" if split_file is not None else "generated"
    class_map = {
        "dataset_name": cfg["name"],
        "species": species,
        "holdout_unknown": test_unknown,
        "val_unknown": val_unknown,
        "unknown_extra": sorted({s.source_class for s in usable if s.source == "unknown_species" and s.source_class}),
        "other_classes": sorted({s.source_class for s in usable if s.source == "other_organisms" and s.source_class}),
        "excluded_classes": dict(sorted(excluded_classes.items())),
        "has_pest_free": any(s.category == "pest_free" for s in usable),
        "has_other": any(s.category == "other" for s in usable),
        "created": now_iso(),
        "fingerprint": split_fingerprint(samples),
    }
    leakage = leakage_report(samples, near_pairs, class_map, other_in_train)
    counts = {k: v for k, v in leakage.items() if isinstance(v, int) and not isinstance(v, bool)}
    # recorded for every later step: evaluation reports and run comparisons flag a split that leaks
    class_map.update(split_mode=split_mode, leakage={"clean": leakage["clean"], **counts})
    if not leakage["clean"]:
        problems = {k: v for k, v in counts.items() if v}
        msg = f"Leakage check failed: {problems}; examples: {leakage['examples']}"
        if split_file is None:
            raise LeakageError(msg)
        log.warning("Imported split file %s: %s. Every evaluation report and run comparison on this split "
                    "carries a leakage warning.", split_file, msg)

    # 6. outputs (manifest last: a crash mid-way never leaves a loadable, inconsistent folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "class_map.json").exists():
        old = load_json(out_dir / "class_map.json").get("fingerprint")
        if old != class_map["fingerprint"]:
            log.warning("Split fingerprint in %s changes from %s to %s: runs trained on the previous split are not "
                        "comparable with new ones", out_dir, old, class_map["fingerprint"])
    (out_dir / "manifest.csv").unlink(missing_ok=True)
    known_splits = Counter(s.split for s in usable if s.category == "known")
    split_info = {"mode": split_mode, "ratios": scfg["ratios"],
                  "other_organisms_in_train": other_in_train, "seed": seed,
                  "existing_split": existing_info,
                  "known_fraction": {sp: known_splits[sp] / max(1, sum(known_splits.values())) for sp in SPLITS}}
    holdout = {"test_unknown": test_unknown, "val_unknown": val_unknown, "seed": seed, "eligible": eligible,
               "min_images_per_class": int(hcfg["min_images_per_class"]),
               "selection": "explicit" if hcfg.get("unknown_classes") else ("auto" if test_unknown else "none")}
    audit = build_audit(samples, reports, data_cfg=cfg, class_map=class_map, scan_stats=scan_stats,
                        duplicates=dup_stats, leakage=leakage, holdout=holdout, split_info=split_info,
                        quality_cfg=quality_cfg)
    sources = {}
    for src in SOURCES:
        st = scan_stats["sources"].get(src)
        sources[src] = st["root"] if st and not st.get("missing") else None
    save_json(class_map, out_dir / "class_map.json")
    save_json(sources, out_dir / "sources.json")
    write_splits_tsv(samples, species, out_dir / "splits.tsv")
    _write_duplicates(dup_rows, out_dir / "duplicates.csv")
    save_json(audit, out_dir / "audit.json")
    write_audit_markdown(audit, out_dir / "audit.md")
    save_config(cfg, out_dir / "data_config.yaml")
    write_manifest(samples, out_dir / "manifest.csv")

    summary = {"output_dir": str(out_dir), "totals": audit["totals"],
               "excluded_by_reason": audit["excluded_by_reason"],
               "split_by_category": audit["split_by_category"],
               "categories": {c: audit["by_category"][c] for c in CATEGORIES},
               "species": species, "holdout_unknown": test_unknown, "val_unknown": val_unknown,
               "split_mode": split_info["mode"], "fingerprint": class_map["fingerprint"],
               "leakage_clean": leakage["clean"], "duplicates": dup_stats}
    log.info("Prepared dataset written to %s: %s", out_dir, audit["totals"])
    return summary
