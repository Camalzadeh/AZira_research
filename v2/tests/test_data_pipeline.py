"""Data pipeline: scan, dedup, grouping / splitting and prepare_dataset on the synthetic dataset."""
from __future__ import annotations

import csv
import io
import itertools
import json
import logging
import random
import runpy
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pest_engine.config import PROJECT_ROOT, load_config
from pest_engine.data import prepare as prepare_mod
from pest_engine.data.audit import inspect_file, inspect_files
from pest_engine.data.dedup import (UnionFind, connected_components, dhash, find_exact_duplicates,
                                    find_near_duplicates)
from pest_engine.data.manifest import (EXCLUDED, SPLITS, Sample, load_prepared, read_manifest, split_fingerprint,
                                       write_manifest)
from pest_engine.data.prepare import LeakageError, prepare_dataset
from pest_engine.data.scan import normalize_name, scan_sources
from pest_engine.data.split import (apply_existing_split, assign_splits, build_groups, group_from_filename,
                                    leakage_report, read_split_file, select_holdout, stratified_group_split)
from pest_engine.data.synthetic import _Writer, make_synthetic_dataset, write_synthetic_data_config
from pest_engine.utils import sha256_file

DATA_BASE = PROJECT_ROOT / "configs" / "data" / "base.yaml"


def write_jpg(path: Path, size=(64, 48), seed=0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.random.default_rng(seed).integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr).save(path, "JPEG", quality=90)
    return path


def base_cfg(**roots) -> dict:
    cfg = load_config(DATA_BASE)
    for src, root in roots.items():
        cfg["sources"][src]["root"] = str(root) if root is not None else None
    return cfg


def sample(i, split="train", category="known", group="g", cls="A", sha="", source="species") -> Sample:
    return Sample(sample_id=i, source=source, relpath=f"{cls}/{i}_x.jpg", source_class=cls, category=category,
                  split=split, exclude_reason="", species_idx=0 if category == "known" else -1, presence=1,
                  group_id=group, sha256=sha, dhash="", width=64, height=64)


# ------------------------------------------------------------------------------------------ scan
def test_scan_layouts_filters_and_skips(tmp_path):
    sp = tmp_path / "species"
    for rel in ("train/Alpha/1_a.jpg", "train/Alpha/2_b.JPG", "val/Alpha/3_c.jpg", "Test/Beta/4_d.jpg",
                "train/Beta/sub/5_e.jpg", "train/Gamma/6_f.jpg", "train/Alpha/.hidden.jpg"):
        write_jpg(sp / rel)
    (sp / "train/Alpha/notes.txt").write_text("x")
    (sp / "train/Alpha/desktop.ini").write_text("x")
    (sp / "desktop.ini").write_text("x")
    (sp / "train/Thumbs.db").write_text("x")
    write_jpg(sp / "loose.jpg")
    un = tmp_path / "unknown"
    for rel in ("alpha/7_g.jpg", "Delta_x/8_h.jpg", "flat_9.jpg"):
        write_jpg(un / rel)
    pf = tmp_path / "pest_free"
    for rel in ("10_a.jpg", "leaves/11_b.png"):
        write_jpg(pf / rel)
    cfg = base_cfg(species=sp, unknown_species=un, pest_free=pf, other_organisms=tmp_path / "missing")
    cfg["sources"]["species"]["exclude_classes"] = ["Gamma"]

    files, stats = scan_sources(cfg)
    by_src = defaultdict(list)
    for f in files:
        by_src[f.source].append(f)
    assert Counter(f.source_class for f in by_src["species"]) == {"Alpha": 3, "Beta": 2}  # split dirs merged
    assert "train/Beta/sub/5_e.jpg" in {f.relpath for f in by_src["species"]}
    assert "train/Alpha/2_b.JPG" in {f.relpath for f in by_src["species"]}  # case-insensitive extension
    st = stats["sources"]["species"]
    assert st["non_image_files"] == 1 and st["non_image_examples"] == ["train/Alpha/notes.txt"]
    assert st["loose_files_ignored"] == 1 and st["skipped_classes"] == {"Gamma": "exclude_classes"}
    assert {(f.relpath, f.source_class) for f in by_src["unknown_species"]} == {("Delta_x/8_h.jpg", "Delta_x"),
                                                                                ("flat_9.jpg", "")}
    assert stats["sources"]["unknown_species"]["skipped_classes"] == {"alpha": "named like a known species"}
    assert {(f.relpath, f.source_class) for f in by_src["pest_free"]} == {("10_a.jpg", ""), ("leaves/11_b.png", "leaves")}
    assert stats["sources"]["other_organisms"]["missing"] and not by_src["other_organisms"]
    assert any("loose" in w or "directly" in w for w in stats["warnings"])
    assert all(Path(f.abs_path).is_file() for f in files)
    assert [f.relpath for f in by_src["species"]] == sorted(f.relpath for f in by_src["species"])
    assert scan_sources(cfg)[0] == files  # deterministic
    assert normalize_name("Tetranychus_urticae ") == normalize_name("tetranychus   Urticae")


def test_scan_flat_species_and_unset_roots(tmp_path):
    write_jpg(tmp_path / "Alpha" / "1_a.jpg")
    write_jpg(tmp_path / "Beta" / "deep" / "2_b.webp")
    files, stats = scan_sources(base_cfg(species=tmp_path))
    assert [(f.relpath, f.source_class) for f in files] == [("Alpha/1_a.jpg", "Alpha"), ("Beta/deep/2_b.webp", "Beta")]
    assert stats["sources"]["pest_free"] is None


# ---------------------------------------------------------------------------------------- inspect
def test_inspect_file_errors(tmp_path):
    good = write_jpg(tmp_path / "good.jpg", size=(80, 60))
    data = good.read_bytes()
    (tmp_path / "trunc.jpg").write_bytes(data[: len(data) // 2])
    (tmp_path / "empty.jpg").write_bytes(b"")
    write_jpg(tmp_path / "tiny.jpg", size=(20, 40))
    write_jpg(tmp_path / "wide.jpg", size=(400, 40))
    rep = inspect_file(good)
    assert rep.ok and (rep.width, rep.height) == (80, 60) and len(rep.dhash) == 16 and rep.format == "JPEG"
    assert rep.sha256 == sha256_file(good) and rep.quality["min_side"] == 60
    assert inspect_file(tmp_path / "trunc.jpg").error.startswith("corrupt")
    assert inspect_file(tmp_path / "empty.jpg").error.startswith("corrupt")
    assert inspect_file(tmp_path / "tiny.jpg").error == "too_small"
    assert inspect_file(tmp_path / "wide.jpg").error == "bad_aspect_ratio"
    assert len(inspect_file(good, hash_size=16).dhash) == 64
    assert inspect_file(good, compute_quality=False).quality == {}
    paths = sorted(tmp_path.glob("*.jpg"))
    reps = inspect_files(paths, num_workers=0, min_side=32)
    assert [r.path for r in reps] == [str(p) for p in paths]
    assert [r.ok for r in reps] == [p.name in ("good.jpg",) for p in paths]


# ------------------------------------------------------------------------------------------ dedup
def test_exact_and_near_duplicates():
    assert find_exact_duplicates(["a", "b", "a", "", "b", "c", ""]) == [[0, 2], [1, 4]]
    hashes = ["0000000000000000", "0000000000000003", "ffffffffffffffff", "", "000000000000000f"]
    assert find_near_duplicates(hashes, 2) == [(0, 1, 2), (1, 4, 2)]
    assert find_near_duplicates(hashes, 4) == [(0, 1, 2), (0, 4, 4), (1, 4, 2)]
    assert find_near_duplicates(hashes, 4, chunk_size=1) == find_near_duplicates(hashes, 4)
    long = ["0" * 32, "0" * 31 + "1", "f" * 32]  # 128-bit hashes -> two words
    assert find_near_duplicates(long, 3) == [(0, 1, 1)]
    assert find_near_duplicates(["", "00"], 1) == []
    with pytest.raises(ValueError):
        find_near_duplicates(["00", "0000"], 1)
    rng = np.random.default_rng(0)
    rand = [rng.integers(0, 2**63, dtype=np.int64).item().to_bytes(8, "big").hex() for _ in range(300)]
    brute = [(i, j, bin(int(rand[i], 16) ^ int(rand[j], 16)).count("1")) for i in range(300) for j in range(i + 1, 300)]
    assert find_near_duplicates(rand, 22, chunk_size=64) == sorted(p for p in brute if p[2] <= 22)


def test_mirrored_and_rotated_copies_are_near_duplicates(tmp_path):
    """Augmentation flips / rotates by 90 degrees, so such a copy of a train image would be a training view of
    a test image: the dihedral dHash variants must link it (and not link unrelated images)."""
    wr = _Writer(4, (128, 96))
    originals = [wr.background() for _ in range(4)]
    paths = []
    for k, im in enumerate(originals):
        paths.append(write_image(tmp_path / f"{k}_orig.jpg", im))
    transposes = (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_90)
    for k, t in enumerate(transposes):
        paths.append(write_image(tmp_path / f"{900 + k}_copy.jpg", originals[k].transpose(t)))
    reps = [inspect_file(p) for p in paths]
    assert all(r.ok and len(r.dhash_variants) == 7 for r in reps)
    hashes, variants = [r.dhash for r in reps], [r.dhash_variants for r in reps]
    found = {(i, j) for i, j, _ in find_near_duplicates(hashes, 4, variants=variants)}
    assert found == {(0, 4), (1, 5), (2, 6)}
    assert not {(i, j) for i, j, _ in find_near_duplicates(hashes, 4)} & found  # upright hashes alone miss them
    assert find_near_duplicates(hashes, 4, chunk_size=2, variants=variants) == \
        find_near_duplicates(hashes, 4, variants=variants)
    with pytest.raises(ValueError, match="variants"):
        find_near_duplicates(hashes, 4, variants=[v[:3] if i == 0 else v for i, v in enumerate(variants)])


def write_image(path: Path, img: Image.Image) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "JPEG", quality=90)
    return path


def test_prepare_links_mirrored_copy_to_its_original(tmp_path):
    """A mirrored copy published under another gbifID ends up in the original's group and split."""
    info = make_synthetic_dataset(tmp_path / "ds", num_species=3, images_per_species=12, num_pest_free=6,
                                  num_other=3, include_defects=False, seed=11)
    cfg_path = write_synthetic_data_config(info, tmp_path / "ds" / "synthetic_data.yaml")
    species_root = Path(info["roots"]["species"])
    originals = sorted(species_root.rglob("*.jpg"))[:4]
    copies = {}
    for k, src in enumerate(originals):
        with Image.open(src) as im:
            flipped = im.convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT if k % 2 else Image.Transpose.ROTATE_180)
        dst = src.parent / f"{777000 + k}_mirror.jpg"
        write_image(dst, flipped)
        copies[src.relative_to(species_root).as_posix()] = dst.relative_to(species_root).as_posix()
    summary = prepare_dataset(load_config(cfg_path, [f"output_dir={(tmp_path / 'p').as_posix()}", "num_workers=0"]))
    assert summary["leakage_clean"] and summary["duplicates"]["near_mirrored_rotated"]
    rows = {s.relpath: s for s in load_prepared(tmp_path / "p").samples if s.source == "species"}
    for orig, copy in copies.items():
        assert rows[orig].group_id == rows[copy].group_id and rows[orig].split == rows[copy].split, (orig, copy)


def test_split_fingerprint_covers_image_content():
    """Replacing an image under the same file name must change the fingerprint (stale-data guard)."""
    rows = [sample(0, "train", sha="a"), sample(1, "test", sha="b")]
    before = split_fingerprint(rows)
    rows[1].sha256 = "c"
    assert split_fingerprint(rows) != before


def test_assign_splits_keeps_other_out_of_train_in_forced_groups():
    """other_organisms_in_train=false: an 'other' image sharing a group with a sample forced into train is
    excluded (it cannot move without splitting its group); leakage_report counts 'other' images in train."""
    samples = [sample(0, "", group="g1", cls="A"), sample(1, "", "other", group="g1", cls="O", source="other_organisms"),
               sample(2, "", "other", group="g2", cls="O", source="other_organisms")]
    out = assign_splits(samples, {0: "train"}, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=0, other_in_train=False)
    assert out[0] == "train" and 1 not in out and out[2] in ("val", "test")
    assert (samples[1].split, samples[1].exclude_reason) == (EXCLUDED, "other_in_train_group")
    for s in samples:
        if s.split != EXCLUDED:
            s.split = out[s.sample_id]
    assert leakage_report(samples, other_in_train=False)["other_in_train"] == 0
    samples[2].split = "train"
    rep = leakage_report(samples, other_in_train=False)
    assert rep["other_in_train"] == 1 and not rep["clean"]
    assert "other_in_train" not in leakage_report(samples)  # only checked when the option is off
    kept = [sample(0, "", group="g1", cls="A"), sample(1, "", "other", group="g1", cls="O", source="other_organisms")]
    assert assign_splits(kept, {0: "train"}, {"train": 1.0}, seed=0)[1] == "train"  # default: follows its group


def test_drop_mode_still_links_occurrences():
    """dedup.action=drop excludes the extra copy but still merges its occurrence into the kept copy's group."""
    samples = [_row(0, "A/100_a.jpg", dh="0000000000000000"), _row(1, "A/200_b.jpg", dh="0000000000000003"),
               _row(2, "A/200_c.jpg", dh="ffff0000ffff0000")]  # 2 = another photo of occurrence 200
    dcfg = {"action": "drop", "drop_label_conflicts": True, "near_duplicates": True, "max_hamming": 4, "hash_size": 8}
    links, _, _, stats = prepare_mod._deduplicate(samples, dcfg)
    assert [s.exclude_reason for s in samples] == ["", "near_duplicate", ""] and stats["near_duplicates_removed"] == 1
    groups = build_groups(samples, r"^(\d+)_", links)
    assert groups[0] == groups[2] == "species:100"


def test_union_find_components():
    uf = UnionFind(4)
    assert uf.union(3, 1) == 1 and uf.find(3) == 1
    assert connected_components(6, [(3, 4), (1, 3, 0), (5, 5)]) == [0, 1, 2, 1, 1, 5]


def test_dhash_separates_degraded_copies_from_other_images():
    def hamming(a: str, b: str) -> int:
        return bin(int(a, 16) ^ int(b, 16)).count("1")
    wr = _Writer(1, (128, 96))  # synthetic leaf textures
    images = [wr.background() for _ in range(40)]
    hashes = [dhash(im) for im in images]
    copies = []
    for im, h in zip(images, hashes):
        buf = io.BytesIO()
        im.crop((0, 0, im.width - 1, im.height - 1)).save(buf, "JPEG", quality=60)
        copies.append(hamming(h, dhash(Image.open(buf))))
    cross = [hamming(a, b) for a, b in itertools.combinations(hashes, 2)]
    assert np.median(copies) <= 2 and max(copies) < min(cross)


# ------------------------------------------------------------------------------------------ split
def test_group_from_filename_and_groups():
    assert group_from_filename("4907386710_57260771.jpg", r"^(\d+)_") == "4907386710"
    assert group_from_filename("IMG_0001.jpg", r"^(\d+)_") is None
    assert group_from_filename("123_x.jpg", None) is None
    assert group_from_filename("123_x.jpg", r"^\d+") == "123"
    s = [Sample(i, src, rel, "A", "known", "", "", 0, 1, "", "", "", 1, 1) for i, (src, rel) in enumerate(
        [("species", "A/5_a.jpg"), ("species", "A/5_b.jpg"), ("species", "A/7_c.jpg"), ("species", "A/x.jpg"),
         ("pest_free", "5_d.jpg")])]
    assert build_groups(s, r"^(\d+)_") == ["species:5", "species:5", "species:7", "species:A/x.jpg", "pest_free:5"]
    assert build_groups(s, r"^(\d+)_", [(2, 3), (3, 4)]) == ["species:5", "species:5", "pest_free:5",
                                                             "pest_free:5", "pest_free:5"]


def _items(seed=0):
    rng = random.Random(seed)
    items, idx = [], 0
    for stratum, n_groups in (("species:A", 40), ("species:B", 12), ("pest_free", 3)):
        for g in range(n_groups):
            for _ in range(rng.choice((1, 1, 2, 3))):
                items.append((idx, stratum, f"{stratum}/{g}"))
                idx += 1
    return items


def test_stratified_group_split_properties():
    items = _items()
    ratios = {"train": 0.8, "val": 0.1, "test": 0.1}
    a = stratified_group_split(items, ratios, seed=1)
    assert a == stratified_group_split(items, ratios, seed=1)
    assert a != stratified_group_split(items, ratios, seed=2)
    assert set(a) == {i for i, _, _ in items}
    group_splits = defaultdict(set)
    for i, stratum, g in items:
        group_splits[g].add(a[i])
    assert all(len(v) == 1 for v in group_splits.values())  # groups never cross splits
    for stratum in ("species:A", "species:B", "pest_free"):  # every split gets a group (>= 3 groups)
        assert {a[i] for i, s, _ in items if s == stratum} == set(SPLITS)
    big = Counter(a[i] for i, s, _ in items if s == "species:A")
    n = sum(big.values())
    assert abs(big["train"] / n - 0.8) < 0.06 and abs(big["test"] / n - 0.1) < 0.06
    only_vt = stratified_group_split(items, {"train": 0, "val": 1, "test": 1}, seed=1)
    assert set(only_vt.values()) == {"val", "test"}
    mixed = [(0, "s1", "g"), (1, "s1", "g"), (2, "s2", "g"), (3, "s2", "h")]  # group g spans two strata
    out = stratified_group_split(mixed, ratios, seed=0)
    assert out[0] == out[1] == out[2]
    with pytest.raises(ValueError):
        stratified_group_split(items, {"train": 1, "holdout": 1}, seed=0)


def test_select_holdout():
    eligible = ["C", "A", "B", "E", "D"]
    test_u, val_u = select_holdout(eligible, {"auto_count": 2}, seed=7)
    assert test_u == sorted(random.Random(7).sample(sorted(eligible), 2)) and val_u == []
    assert select_holdout(eligible, {"auto_count": 2}, seed=7) == (test_u, val_u)
    assert select_holdout(eligible, {"unknown_classes": ["B"], "auto_count": 3}, seed=0) == (["B"], [])
    t, v = select_holdout(eligible, {"auto_count": 2, "val_unknown_classes": ["A"]}, seed=3)
    assert "A" not in t and v == ["A"] and len(t) == 2
    assert select_holdout(eligible, {}, seed=0) == ([], [])
    with pytest.raises(ValueError, match="Available: A, B, C, D, E"):
        select_holdout(eligible, {"unknown_classes": ["Z"]}, seed=0)
    with pytest.raises(ValueError, match="overlap"):
        select_holdout(eligible, {"unknown_classes": ["A"], "val_unknown_classes": ["A"]}, seed=0)
    with pytest.raises(ValueError, match="at least 2"):
        select_holdout(eligible, {"auto_count": 4}, seed=0)


def test_leakage_report_detects_problems():
    clean = [sample(0, "train", group="g1", sha="a"), sample(1, "train", group="g1", sha="b"),
             sample(2, "test", "unknown", group="g2", cls="H", sha="c")]
    rep = leakage_report(clean, [], {"species": ["A"], "holdout_unknown": ["H"], "val_unknown": []})
    assert rep["clean"]
    bad = clean + [sample(3, "val", group="g1", sha="a"), sample(4, "train", "unknown", group="g4", cls="H"),
                   sample(5, "train", group="g5", cls="V"), sample(6, "test", group="g6", sha="z")]
    rep = leakage_report(bad, [(0, 6, 1)], {"species": ["A", "H"], "holdout_unknown": ["H"], "val_unknown": ["V"]})
    assert not rep["clean"]
    assert rep["groups_across_splits"] == 1 and rep["sha256_across_splits"] == 1
    assert rep["near_duplicates_across_splits"] == 1 and rep["unknown_in_train"] == 1
    assert rep["val_unknown_outside_val"] == 1 and rep["holdout_in_known_species"] == 1


def test_read_split_file_with_and_without_header(tmp_path):
    (tmp_path / "a.tsv").write_text("train\tAlpha\t1_a.jpg\nval\tAlpha\t2_b.jpg\nexcluded\tAlpha\t3.jpg\n",
                                    encoding="utf-8")
    (tmp_path / "b.tsv").write_text("split\tclass\tfilename\tcategory\tgroup_id\ntest\tBeta\t4_c.jpg\tknown\tg\n",
                                    encoding="utf-8")
    mapping, info = read_split_file(tmp_path / "a.tsv")
    assert mapping == {("Alpha", "1_a.jpg"): "train", ("Alpha", "2_b.jpg"): "val"} and info["invalid_rows"] == 1
    assert read_split_file(tmp_path / "b.tsv")[0] == {("Beta", "4_c.jpg"): "test"}
    # header in another column order, capitalised split values
    (tmp_path / "c.tsv").write_text("class\tfilename\tsplit\nBeta\t4_c.jpg\tTest\n", encoding="utf-8")
    assert read_split_file(tmp_path / "c.tsv")[0] == {("Beta", "4_c.jpg"): "test"}


def test_apply_existing_split_refuses_species_missing_from_file(tmp_path):
    """A species folder without any row (renamed folder, malformed file) would stay a model output with 0 images."""
    (tmp_path / "s.tsv").write_text("train\tA\t0_x.jpg\nval\tA_renamed\t1_x.jpg\n", encoding="utf-8")
    samples = [sample(0, cls="A"), sample(1, cls="B")]
    with pytest.raises(ValueError, match=r"known species \['B'\]"):
        apply_existing_split(samples, tmp_path / "s.tsv")
    assert all(s.split == "train" and not s.exclude_reason for s in samples)  # nothing changed
    fixed, info = apply_existing_split([sample(0, cls="A"), sample(2, cls="A")], tmp_path / "s.tsv")
    assert fixed == {0: "train"} and info["unmatched_known_excluded"] == 1


def _row(i: int, relpath: str, sha: str = "", dh: str = "") -> Sample:
    return Sample(i, "species", relpath, relpath.split("/")[0], "known", "", "", 0, 1, "", sha or f"sha{i}", dh, 64, 64)


def test_duplicates_link_their_occurrences():
    """A removed duplicate copy still merges its occurrence (gbifID group) with the kept copy's group:
    otherwise the other photos of a re-published occurrence could land in another split."""
    samples = [_row(0, "A/100_p.jpg", sha="same"), _row(1, "A/200_copy.jpg", sha="same"), _row(2, "A/200_q.jpg"),
               # near duplicates: 3 ~ 4 (same class), 4 ~ 5 (other class -> 4 and 5 excluded); 6 = sibling of 4
               _row(3, "B/300_a.jpg", dh="0000000000000000"), _row(4, "B/400_b.jpg", dh="000000000000000f"),
               _row(5, "C/500_c.jpg", dh="00000000000000ff"), _row(6, "B/400_d.jpg", dh="ffff0000ffff0000")]
    dcfg = {"action": "group", "drop_label_conflicts": True, "near_duplicates": True, "max_hamming": 4, "hash_size": 8}
    links, near, _, stats = prepare_mod._deduplicate(samples, dcfg)
    assert [s.exclude_reason for s in samples] == ["", "exact_duplicate", "", "", "label_conflict", "label_conflict", ""]
    assert sorted(near) == [(3, 4, 4), (4, 5, 4)] and stats["near_label_conflict_pairs"] == 1
    groups = build_groups(samples, r"^(\d+)_", links)
    assert groups[0] == groups[1] == groups[2] == "species:100"
    assert groups[3] == groups[4] == groups[6] != groups[5]


# ---------------------------------------------------------------------------- prepare (synthetic)
@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    info = make_synthetic_dataset(root, seed=0)
    info["config"] = write_synthetic_data_config(info, root / "synthetic_data.yaml")
    return info


def synthetic_cfg(info: dict, out: Path, *overrides: str) -> dict:
    return load_config(info["config"], [f"output_dir={out.as_posix()}", *overrides])


@pytest.fixture(scope="module")
def prepared(synthetic, tmp_path_factory):
    out = tmp_path_factory.mktemp("prepared")
    summary = prepare_dataset(synthetic_cfg(synthetic, out, "num_workers=2"))  # process-pool path
    return summary, load_prepared(out)


def rows_by_rel(prep, source="species") -> dict[str, Sample]:
    return {s.relpath: s for s in prep.samples if s.source == source}


def test_synthetic_dataset_is_deterministic(tmp_path, synthetic):
    a = make_synthetic_dataset(tmp_path / "a", num_species=3, images_per_species=8, num_pest_free=4, num_other=2, seed=5)
    b = make_synthetic_dataset(tmp_path / "b", num_species=3, images_per_species=8, num_pest_free=4, num_other=2, seed=5)
    files_a = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(tmp_path / "b") for p in (tmp_path / "b").rglob("*") if p.is_file())
    assert files_a == files_b and a["defects"] == b["defects"]
    assert all((tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes() for f in files_a)
    gids = Counter(p.name.split("_")[0] for p in Path(synthetic["roots"]["species"]).rglob("*.jpg"))
    assert max(gids.values()) >= 2  # multi-photo occurrences exist
    with pytest.raises(FileExistsError):
        make_synthetic_dataset(tmp_path / "a")


def test_prepare_exclusion_reasons(prepared, synthetic):
    summary, prep = prepared
    d = synthetic["defects"]
    rows = rows_by_rel(prep)
    assert rows[d["truncated"]].exclude_reason == "corrupt"
    assert rows[d["zero_byte"]].exclude_reason == "corrupt"
    assert rows[d["too_small"]].exclude_reason == "too_small"
    assert rows[d["bad_aspect_ratio"]].exclude_reason == "bad_aspect_ratio"
    assert [rows[r].exclude_reason for r in d["label_conflict"]] == ["label_conflict"] * 2
    assert sorted(rows[r].exclude_reason for r in d["exact_duplicate"]) == ["", "exact_duplicate"]
    assert d["non_image"] not in rows and not any(r.endswith("desktop.ini") for r in rows)
    assert not any(s.source_class == d["unknown_named_like_known"] for s in prep.samples)
    assert all((s.split == EXCLUDED) == bool(s.exclude_reason) for s in prep.samples)
    assert set(summary["excluded_by_reason"]) == {"corrupt", "too_small", "bad_aspect_ratio", "label_conflict",
                                                  "exact_duplicate"}


def test_prepare_near_duplicate_grouped(prepared, synthetic):
    _, prep = prepared
    original, copy = (rows_by_rel(prep)[r] for r in synthetic["defects"]["near_duplicate"])
    assert original.split != EXCLUDED and copy.split != EXCLUDED
    assert original.group_id == copy.group_id and original.split == copy.split
    dup = list(csv.DictReader(open(prep.root / "duplicates.csv", encoding="utf-8")))
    near = [r for r in dup if r["kind"] == "near"]
    assert {r["relpath"] for r in near} == set(synthetic["defects"]["near_duplicate"])
    assert {r["action"] for r in near} == {"grouped"}


def test_prepare_class_map_and_categories(prepared, synthetic):
    summary, prep = prepared
    cm = prep.class_map
    assert len(cm["holdout_unknown"]) == 1 and cm["val_unknown"] == []
    assert cm["species"] == sorted(set(synthetic["species"]) - set(cm["holdout_unknown"]))
    assert cm["unknown_extra"] == synthetic["unknown_species"] and cm["other_classes"] == synthetic["other_classes"]
    assert cm["has_pest_free"] and cm["has_other"] and cm["dataset_name"] == "synthetic"
    assert cm["fingerprint"] == prep.fingerprint() == summary["fingerprint"]
    assert cm["split_mode"] == "generated" and cm["leakage"]["clean"] and cm["leakage"]["groups_across_splits"] == 0
    for s in prep.select():
        assert s.split in SPLITS
        assert s.presence == (0 if s.category == "pest_free" else 1)
        if s.category == "known":
            assert cm["species"][s.species_idx] == s.source_class
        else:
            assert s.species_idx == -1
        if s.category == "unknown":  # held-out and extra species: test only
            assert s.split == "test"
            assert s.source == "unknown_species" or s.source_class in cm["holdout_unknown"]
    for name in cm["species"]:
        assert {s.split for s in prep.select(categories=["known"]) if s.source_class == name} == set(SPLITS)
    assert {s.split for s in prep.select(categories=["pest_free"])} == set(SPLITS)


def test_prepare_groups_and_leakage(prepared):
    _, prep = prepared
    splits_of_group = defaultdict(set)
    for s in prep.select():
        splits_of_group[s.group_id].add(s.split)
    assert all(len(v) == 1 for v in splits_of_group.values())
    gbif = defaultdict(set)  # all photos of one occurrence share a split (the old split dirs leaked)
    for s in prep.select(categories=["known", "unknown"]):
        gbif[(s.source, s.filename.split("_")[0])].add(s.split)
    assert all(len(v) == 1 for v in gbif.values())
    near = find_near_duplicates([s.dhash if s.split != EXCLUDED else "" for s in prep.samples], 4)
    assert leakage_report(prep.samples, near, prep.class_map)["clean"]
    audit = json.loads((prep.root / "audit.json").read_text(encoding="utf-8"))
    assert audit["leakage"]["clean"] and audit["totals"]["scanned"] == len(prep.samples)


def test_prepare_outputs_and_manifest_roundtrip(prepared, tmp_path):
    _, prep = prepared
    root = prep.root
    for name in ("manifest.csv", "class_map.json", "sources.json", "splits.tsv", "duplicates.csv", "audit.json",
                 "audit.md", "data_config.yaml"):
        assert (root / name).is_file(), name
    assert [s.sample_id for s in prep.samples] == list(range(len(prep.samples)))
    write_manifest(read_manifest(root / "manifest.csv"), tmp_path / "m.csv")
    assert (tmp_path / "m.csv").read_bytes() == (root / "manifest.csv").read_bytes()
    assert "scripts/prepare_data.py" in (root / "audit.md").read_text(encoding="utf-8").splitlines()[2]
    with open(root / "splits.tsv", encoding="utf-8") as f:
        assert sum(1 for _ in f) - 1 == len(prep.select())
    assert load_config(root / "data_config.yaml")["name"] == "synthetic"
    assert all(Path(prep.image_path(s)).is_file() for s in prep.select())


def test_prepare_deterministic_serial_equals_parallel(prepared, synthetic, tmp_path):
    _, prep = prepared
    summary = prepare_dataset(synthetic_cfg(synthetic, tmp_path / "serial", "num_workers=0"))
    again = load_prepared(tmp_path / "serial")
    assert summary["fingerprint"] == prep.class_map["fingerprint"]
    assert again.samples == prep.samples


def test_prepare_holdout_options_drop_and_other_not_in_train(prepared, synthetic, tmp_path):
    _, prep = prepared
    usable = Counter(s.source_class for s in prep.samples if s.source == "species" and s.split != EXCLUDED)
    smallest = min(usable, key=lambda c: (usable[c], c))
    others = sorted(c for c in usable if c != smallest)
    assert all(usable[c] > usable[smallest] for c in others)
    test_u, val_u = others[0], others[1]
    summary = prepare_dataset(synthetic_cfg(
        synthetic, tmp_path / "p2", "num_workers=0", f"holdout.min_images_per_class={usable[smallest] + 1}",
        f"holdout.unknown_classes=['{test_u}']", f"holdout.val_unknown_classes=['{val_u}']",
        "split.other_organisms_in_train=false", "dedup.action=drop"))
    p2 = load_prepared(tmp_path / "p2")
    assert p2.class_map["excluded_classes"][smallest].startswith("class_too_small")
    small_rows = [s for s in p2.samples if s.source_class == smallest]
    assert all(s.split == EXCLUDED for s in small_rows)
    assert sum(s.exclude_reason == "class_too_small" for s in small_rows) == usable[smallest]
    assert p2.species_names == others[2:] and summary["val_unknown"] == [val_u]
    assert {s.split for s in p2.select(categories=["unknown"]) if s.source_class == val_u} == {"val"}
    assert {s.split for s in p2.select(categories=["unknown"]) if s.source_class == test_u} == {"test"}
    assert {s.split for s in p2.select(categories=["other"])} <= {"val", "test"}
    near = [rows_by_rel(p2)[r].exclude_reason for r in synthetic["defects"]["near_duplicate"]]
    assert sorted(near) == ["", "near_duplicate"]
    assert summary["leakage_clean"]


def test_prepare_raises_on_leaky_generated_split(synthetic, tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_mod, "assign_splits", lambda samples, *a, **k: {
        s.sample_id: "train" for s in samples if s.split != EXCLUDED})
    with pytest.raises(LeakageError, match="unknown_in_train"):
        prepare_dataset(synthetic_cfg(synthetic, tmp_path / "bad", "num_workers=0"))
    assert not (tmp_path / "bad" / "manifest.csv").exists()


def test_prepare_existing_split_file(synthetic, tmp_path):
    species_root = Path(synthetic["roots"]["species"])
    rows = sorted(p.relative_to(species_root).as_posix() for p in species_root.rglob("*.jpg"))
    dropped = next(r for r in rows if r.split("/")[1] == "Species E")
    lines = [f"{r.split('/')[0]}\t{r.split('/')[1]}\t{r.split('/')[-1]}" for r in rows if r != dropped]
    (tmp_path / "old_split.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = prepare_dataset(synthetic_cfg(
        synthetic, tmp_path / "p3", "num_workers=0", f"split.existing_split_file={(tmp_path / 'old_split.tsv').as_posix()}",
        "holdout.unknown_classes=['Species A']"))
    p3 = load_prepared(tmp_path / "p3")
    assert summary["split_mode"] == "existing_file"
    rows3 = rows_by_rel(p3)
    assert rows3[dropped].exclude_reason == "not_in_split_file"
    for s in p3.select(categories=["known"]):
        assert s.split == s.relpath.split("/")[0]  # split taken from the file (= old split folder)
    assert {s.split for s in p3.select(categories=["unknown"])} == {"test"}
    audit = json.loads((p3.root / "audit.json").read_text(encoding="utf-8"))
    assert not audit["leakage"]["clean"] and audit["leakage"]["groups_across_splits"] > 0  # old split leaks
    assert audit["split"]["existing_split"]["unmatched_known_excluded"] == 1
    # recorded in class_map.json, from where every evaluation report / run comparison flags it
    assert p3.class_map["split_mode"] == "existing_file" and p3.class_map["leakage"]["clean"] is False
    assert p3.class_map["leakage"]["groups_across_splits"] == audit["leakage"]["groups_across_splits"]
    # our own splits.tsv (with header) can be fed back in
    mapping, _ = read_split_file(p3.root / "splits.tsv")
    assert all(mapping[(s.source_class, s.filename)] == s.split for s in p3.select(categories=["known"]))


@pytest.fixture
def restore_logging():
    logger = logging.getLogger("pest_engine")
    state = (list(logger.handlers), logger.propagate, logger.level)
    yield
    for h in logger.handlers:
        if h not in state[0]:
            logger.removeHandler(h)
            h.close()
    logger.propagate, logger.level = state[1], state[2]


def test_logging_survives_a_console_that_cannot_encode_the_text(tmp_path):
    """Piped stdout on Windows is cp1252: non-ASCII folder names must not break logging or the final print."""
    import os
    import subprocess
    import sys

    code = ("import sys; sys.path.insert(0, sys.argv[1]); from pest_engine.utils import get_logger, setup_logging; "
            "setup_logging(sys.argv[2]); get_logger('t').info('folder D:/d\u0259r\u0259/\u015fəkil'); "
            "print('done \u0259')")
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    proc = subprocess.run([sys.executable, "-c", code, str(PROJECT_ROOT / "src"), str(tmp_path / "t.log")],
                          capture_output=True, env=env, timeout=120)
    assert proc.returncode == 0, proc.stderr.decode("cp1252", "replace")
    assert b"Logging error" not in proc.stderr and b"done \\u0259" in proc.stdout
    assert "d\u0259r\u0259" in (tmp_path / "t.log").read_text(encoding="utf-8")  # the log file keeps the real text


def test_scripts_end_to_end(tmp_path, restore_logging):
    scripts = PROJECT_ROOT / "scripts"
    make = runpy.run_path(str(scripts / "make_synthetic_dataset.py"), run_name="not_main")["main"]
    info = make(["--out", str(tmp_path / "ds"), "--num-species", "3", "--images-per-species", "10",
                 "--num-pest-free", "6", "--num-other", "4", "--seed", "3"])
    cfg_path = tmp_path / "ds" / "synthetic_data.yaml"
    cfg = load_config(cfg_path)
    assert cfg["holdout"]["auto_count"] == 1 and cfg["holdout"]["min_images_per_class"] == 5
    assert cfg["num_workers"] == 2 and Path(cfg["output_dir"]) == (tmp_path / "ds" / "prepared")
    assert cfg["sources"]["species"]["root"] == info["roots"]["species"].replace("\\", "/")
    prep_main = runpy.run_path(str(scripts / "prepare_data.py"), run_name="not_main")["main"]
    summary = prep_main(["--config", str(cfg_path), "--set", "num_workers=0"])
    assert summary["leakage_clean"] and len(summary["species"]) == 2
    assert (tmp_path / "ds" / "prepared" / "manifest.csv").is_file()
    assert (tmp_path / "ds" / "prepared" / "prepare.log").is_file()
