"""Leakage-safe grouping and splitting.

A group is the unit that never crosses splits: all photos of one GBIF occurrence (gbifID = file
name prefix) plus every image linked to them as an exact or near duplicate. Known species,
pest-free images and other organisms are split per stratum by whole groups; held-out / extra
unknown species go to test (or val for `val_unknown_classes`) and are never trained on.
"""
from __future__ import annotations

import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

from ..utils import get_logger
from .dedup import UnionFind
from .manifest import EXCLUDED, SPLITS, Sample

log = get_logger("split")

_MAX_EXAMPLES = 10


def group_from_filename(filename: str, regex: str | None) -> str | None:
    """Group key from a file name (first capture group, else the whole match); None if no match."""
    if not regex:
        return None
    m = re.search(regex, filename)
    if m is None:
        return None
    return m.group(1) if m.groups() else m.group(0)


def build_groups(samples: Sequence[Sample], regex: str | None, pairs: Iterable[Sequence[int]] = ()) -> list[str]:
    """Group id per sample: base id '<source>:<regex match>' (else '<source>:<relpath>'), merged over
    `pairs` (duplicate links, indices into `samples`). Id of a merged group = smallest base id in it."""
    base = []
    for s in samples:
        key = group_from_filename(s.filename, regex)
        base.append(f"{s.source}:{key}" if key is not None else f"{s.source}:{s.relpath}")
    uf = UnionFind(len(samples))
    first: dict[str, int] = {}
    for i, b in enumerate(base):
        if b in first:
            uf.union(first[b], i)
        else:
            first[b] = i
    for p in pairs:
        uf.union(int(p[0]), int(p[1]))
    best: dict[int, str] = {}
    for i, b in enumerate(base):
        r = uf.find(i)
        if r not in best or b < best[r]:
            best[r] = b
    return [best[uf.find(i)] for i in range(len(samples))]


def normalize_ratios(ratios: dict, splits: Sequence[str] = SPLITS) -> dict[str, float]:
    """Positive ratios restricted to `splits`, renormalized to sum 1 (SPLITS order)."""
    unknown = set(ratios) - set(SPLITS)
    if unknown:
        raise ValueError(f"Unknown split names in ratios: {sorted(unknown)}")
    vals = {s: float(ratios.get(s) or 0.0) for s in splits}
    if any(v < 0 for v in vals.values()) or sum(vals.values()) <= 0:
        raise ValueError(f"Split ratios must be >= 0 with a positive sum, got {vals}")
    total = sum(vals.values())
    return {s: v / total for s, v in vals.items() if v > 0}


def stratified_group_split(items: Iterable[tuple[int, str, str]], ratios: dict, seed: int) -> dict[int, str]:
    """Assign (index, stratum, group) items to splits by whole groups.

    Per stratum, groups are sorted by id, shuffled with Random(f"{seed}:{stratum}") and each goes to the
    split with the largest remaining deficit (target - assigned images). While the number of groups
    left is not larger than the number of still-empty splits, only empty splits are candidates, so with
    >= 3 groups every split gets one. A group whose items carry several strata uses its majority stratum.
    """
    ratios = normalize_ratios(ratios)
    order = {s: i for i, s in enumerate(SPLITS)}
    members: dict[str, list[int]] = defaultdict(list)
    strata: dict[str, Counter] = defaultdict(Counter)
    for idx, stratum, group in items:
        members[group].append(idx)
        strata[group][stratum] += 1
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for g, cnt in strata.items():
        by_stratum[min(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0]].append(g)

    out: dict[int, str] = {}
    for stratum in sorted(by_stratum):
        groups = sorted(by_stratum[stratum])
        random.Random(f"{seed}:{stratum}").shuffle(groups)
        total = sum(len(members[g]) for g in groups)
        target = {s: r * total for s, r in ratios.items()}
        assigned = dict.fromkeys(ratios, 0)
        n_groups = dict.fromkeys(ratios, 0)
        for k, g in enumerate(groups):
            empty = [s for s in ratios if n_groups[s] == 0]
            candidates = empty if len(groups) - k <= len(empty) else list(ratios)
            split = max(candidates, key=lambda s: (target[s] - assigned[s], -order[s]))
            assigned[split] += len(members[g])
            n_groups[split] += 1
            for idx in members[g]:
                out[idx] = split
    return out


def select_holdout(eligible_classes: Sequence[str], holdout_cfg: dict, seed: int) -> tuple[list[str], list[str]]:
    """Held-out species: (test_unknown, val_unknown). Explicit names win over `auto_count`."""
    eligible = sorted(eligible_classes)
    explicit = list(holdout_cfg.get("unknown_classes") or [])
    val_unknown = list(holdout_cfg.get("val_unknown_classes") or [])
    for name in explicit + val_unknown:
        if name not in eligible:
            raise ValueError(f"Held-out class '{name}' is not an eligible species folder. "
                             f"Available: {', '.join(eligible)}")
    if explicit:
        test_unknown = explicit
    else:
        k = int(holdout_cfg.get("auto_count") or 0)
        pool = [c for c in eligible if c not in val_unknown]  # = sorted(eligible) without val_unknown names
        if k > len(pool):
            raise ValueError(f"holdout.auto_count={k} but only {len(pool)} eligible species are available")
        test_unknown = random.Random(seed).sample(pool, k) if k > 0 else []
    overlap = set(test_unknown) & set(val_unknown)
    if overlap:
        raise ValueError(f"holdout.unknown_classes and val_unknown_classes overlap: {sorted(overlap)}")
    n_known = len(eligible) - len(set(test_unknown)) - len(set(val_unknown))
    if n_known < 2:
        raise ValueError(f"Holding out {len(test_unknown) + len(val_unknown)} of {len(eligible)} eligible "
                         f"species leaves {n_known} known species; at least 2 are required")
    return sorted(set(test_unknown)), sorted(set(val_unknown))


def stratum_of(s: Sample) -> str:
    if s.category == "known":
        return f"species:{s.source_class}"
    if s.category == "other":
        return f"other:{s.source_class}"
    return s.category


def assign_splits(samples: Sequence[Sample], fixed: dict[int, str], ratios: dict, seed: int,
                  other_in_train: bool = True) -> dict[int, str]:
    """Split of every non-excluded sample (keyed by sample_id).

    `fixed` holds forced splits (held-out / unknown species, or an imported split file); other members
    of a group that contains fixed samples follow them (majority, ties -> test > val > train). The rest
    is split by whole groups per stratum; groups with an 'other' image avoid train if other_in_train
    is false (val/test ratios renormalized). With other_in_train false, an 'other' image whose group is
    forced into train cannot move without splitting its group, so it is excluded in place
    ('other_in_train_group')."""
    by_group: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        if s.split != EXCLUDED:
            by_group[s.group_id].append(s)
    priority = {"test": 0, "val": 1, "train": 2}
    out = dict(fixed)
    free_items, restricted_items = [], []
    for gid in sorted(by_group):
        group = by_group[gid]
        forced = Counter(fixed[s.sample_id] for s in group if s.sample_id in fixed)
        if forced:
            split = min(forced.items(), key=lambda kv: (-kv[1], priority[kv[0]]))[0]
            for s in group:
                if s.sample_id in out:
                    continue
                if split == "train" and not other_in_train and s.category == "other":
                    s.split, s.exclude_reason = EXCLUDED, "other_in_train_group"
                    continue
                out[s.sample_id] = split
            continue
        restricted = not other_in_train and any(s.category == "other" for s in group)
        (restricted_items if restricted else free_items).extend((s.sample_id, stratum_of(s), gid) for s in group)
    if free_items:
        out.update(stratified_group_split(free_items, ratios, seed))
    if restricted_items:
        out.update(stratified_group_split(restricted_items, normalize_ratios(ratios, ("val", "test")), seed))
    return out


# ---------------------------------------------------------------------------- existing split file
def read_split_file(path: str | Path) -> tuple[dict[tuple[str, str], str], dict]:
    """TSV with columns split, class, filename (header optional; extra columns ignored).
    Returns {(class, filename): split} and reading statistics."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.reader(f, delimiter="\t") if r and any(c.strip() for c in r)]
    cols = (0, 1, 2)
    first = [c.strip().lower() for c in rows[0]] if rows else []
    if first and (first[0] == "split" or {"split", "class", "filename"} <= set(first)):  # header, any order
        rows.pop(0)
        missing = [c for c in ("split", "class", "filename") if c not in first]
        if missing:
            raise ValueError(f"{path}: header lacks column(s) {missing}")
        cols = tuple(first.index(c) for c in ("split", "class", "filename"))
    mapping: dict[tuple[str, str], str] = {}
    invalid = conflicting = 0
    for r in rows:
        if len(r) <= max(cols) or r[cols[0]].strip().lower() not in SPLITS:
            invalid += 1
            continue
        split, cls, filename = r[cols[0]].strip().lower(), r[cols[1]].strip(), r[cols[2]].strip()
        previous = mapping.setdefault((cls, filename), split)
        conflicting += previous != split
    if invalid or conflicting:
        log.warning("%s: %d row(s) without a train/val/test split ignored, %d conflicting duplicate row(s) "
                    "(first one kept)", path, invalid, conflicting)
    return mapping, {"file": str(path), "rows": len(rows), "entries": len(mapping), "invalid_rows": invalid,
                     "conflicting_rows": conflicting}


def apply_existing_split(samples: Sequence[Sample], path: str | Path) -> tuple[dict[int, str], dict]:
    """Known-species samples take their split from the file, matched on (class folder, filename).
    Unmatched known samples are excluded in place ('not_in_split_file'). Returns (fixed splits, stats).
    Raises ValueError (before changing anything) if a known species has no image in the file: it would
    stay a model output class without a single image (typically a renamed folder or a malformed file)."""
    mapping, info = read_split_file(path)
    known = [s for s in samples if s.split != EXCLUDED and s.source == "species" and s.category == "known"]
    matched_classes = {s.source_class for s in known if (s.source_class, s.filename) in mapping}
    missing = sorted({s.source_class for s in known} - matched_classes)
    if missing:
        raise ValueError(f"{path}: no image of the known species {missing} matches a (class, filename) row "
                         f"({info['entries']} valid rows, {info['invalid_rows']} invalid rows). Expected TSV columns "
                         "split, class (= species folder name), filename; header optional. Species absent from the "
                         "file can be left out with sources.species.exclude_classes.")
    fixed: dict[int, str] = {}
    used: set[tuple[str, str]] = set()
    unmatched = 0
    for s in known:
        key = (s.source_class, s.filename)
        if key in mapping:
            fixed[s.sample_id] = mapping[key]
            used.add(key)
        else:
            s.split, s.exclude_reason = EXCLUDED, "not_in_split_file"
            unmatched += 1
    if unmatched:
        log.warning("%d known-species image(s) are not listed in %s and are excluded", unmatched, path)
    info.update(matched=len(fixed), unmatched_known_excluded=unmatched, unused_entries=len(mapping) - len(used))
    return fixed, info


# ---------------------------------------------------------------------------------------- leakage
def leakage_report(samples: Sequence[Sample], near_pairs: Iterable[Sequence[int]] = (),
                   class_map: dict | None = None, other_in_train: bool = True) -> dict:
    """Count leakage between splits over non-excluded samples. `near_pairs` index into `samples`.
    With `class_map`, also checks the held-out lists against the known species and val_unknown; with
    other_in_train=False (split.other_organisms_in_train), also counts 'other' images in train."""
    usable = [s for s in samples if s.split != EXCLUDED]
    examples: dict[str, list[str]] = defaultdict(list)

    def found(key: str, what: str) -> None:
        if len(examples[key]) < _MAX_EXAMPLES:
            examples[key].append(what)

    def across(key_fn) -> list[str]:
        splits: dict[str, set[str]] = defaultdict(set)
        for s in usable:
            k = key_fn(s)
            if k:
                splits[k].add(s.split)
        return [k for k, v in sorted(splits.items()) if len(v) > 1]

    groups = across(lambda s: s.group_id)
    for g in groups:
        found("groups_across_splits", g)
    hashes = across(lambda s: s.sha256)
    for h in hashes:
        found("sha256_across_splits", h[:16])
    near = 0
    for p in near_pairs:
        a, b = samples[int(p[0])], samples[int(p[1])]
        if EXCLUDED not in (a.split, b.split) and a.split != b.split:
            near += 1
            found("near_duplicates_across_splits", f"{a.source}/{a.relpath} ({a.split}) ~ {b.source}/{b.relpath} ({b.split})")
    unknown_train = [s for s in usable if s.category == "unknown" and s.split == "train"]
    for s in unknown_train:
        found("unknown_in_train", f"{s.source}/{s.relpath}")
    report = {"groups_across_splits": len(groups), "sha256_across_splits": len(hashes),
              "near_duplicates_across_splits": near, "unknown_in_train": len(unknown_train)}
    if not other_in_train:
        other_train = [s for s in usable if s.category == "other" and s.split == "train"]
        for s in other_train:
            found("other_in_train", f"{s.source}/{s.relpath}")
        report["other_in_train"] = len(other_train)
    if class_map is not None:
        val_unknown = set(class_map.get("val_unknown") or [])
        held = set(class_map.get("holdout_unknown") or []) | val_unknown
        bad_val = [s for s in usable if s.source == "species" and s.source_class in val_unknown and s.split != "val"]
        for s in bad_val:
            found("val_unknown_outside_val", f"{s.relpath} ({s.split})")
        in_known = sorted(held & set(class_map["species"]))
        examples["holdout_in_known_species"] = in_known
        report.update(val_unknown_outside_val=len(bad_val), holdout_in_known_species=len(in_known))
    report["clean"] = all(v == 0 for v in report.values())
    report["examples"] = {k: v for k, v in examples.items() if v}
    return report
