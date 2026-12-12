"""Prepared-dataset contract shared by every stage.

`scripts/prepare_data.py` writes into one folder:
    manifest.csv      one row per scanned file (also excluded ones, with the reason)
    class_map.json    known species in model output order + held-out / other class names, split
                      fingerprint, split mode (generated / existing_file) and the leakage check result
    sources.json      image root folder for every source (machine specific)
    splits.tsv        split, class, filename, category, group_id (non-excluded rows)
    audit.json / audit.md, duplicates.csv

Images are addressed as (source, relpath) so the manifest stays valid when the image roots move:
override them with `data.image_roots` in the training config.
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterable

from ..utils import load_json

# Sources = where an image came from (config `sources.*`).
SOURCES = ("species", "pest_free", "other_organisms", "unknown_species")
# Categories = what the image means for the model.
#   known      : a known pest species (species head target, presence = 1)
#   unknown    : a held-out / extra species never trained on (presence = 1, open-set test)
#   other      : non-target insect / other organism (presence = 1, never a species target)
#   pest_free  : no organism visible (presence = 0)
CATEGORIES = ("known", "unknown", "other", "pest_free")
CATEGORY_INDEX = {c: i for i, c in enumerate(CATEGORIES)}
SPLITS = ("train", "val", "test")
EXCLUDED = "excluded"  # value of `split` for unusable rows


@dataclass
class Sample:
    sample_id: int
    source: str            # one of SOURCES
    relpath: str           # path relative to the source root, '/' separated
    source_class: str      # sub-folder name (species / taxon) or '' for flat folders
    category: str          # one of CATEGORIES
    split: str             # train | val | test | excluded
    exclude_reason: str    # '' unless split == excluded
    species_idx: int       # index into class_map['species'] for known, else -1
    presence: int          # 1 = organism visible, 0 = pest-free
    group_id: str          # leakage group (e.g. GBIF occurrence + duplicate clusters)
    sha256: str
    dhash: str             # hex perceptual hash ('' if unreadable)
    width: int
    height: int

    @property
    def filename(self) -> str:
        return self.relpath.rsplit("/", 1)[-1]


MANIFEST_COLUMNS = [f.name for f in fields(Sample)]
_INT_FIELDS = {"sample_id", "species_idx", "presence", "width", "height"}


def write_manifest(samples: Iterable[Sample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        for s in samples:
            w.writerow(asdict(s))


def read_manifest(path: str | Path) -> list[Sample]:
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            kw = {k: (int(row[k]) if k in _INT_FIELDS else row[k]) for k in MANIFEST_COLUMNS}
            out.append(Sample(**kw))
    return out


def filter_samples(samples: Iterable[Sample], split: str | Iterable[str] | None = None,
                   categories: Iterable[str] | None = None, include_excluded: bool = False) -> list[Sample]:
    splits = {split} if isinstance(split, str) else (set(split) if split is not None else None)
    cats = set(categories) if categories is not None else None
    out = []
    for s in samples:
        if s.split == EXCLUDED and not include_excluded:
            continue
        if splits is not None and s.split not in splits:
            continue
        if cats is not None and s.category not in cats:
            continue
        out.append(s)
    return out


def split_fingerprint(samples: Iterable[Sample]) -> str:
    """Hash of the split assignment and of the image contents (SHA-256 of every file); identical for runs
    that used the same evaluation splits, and changes when an image is replaced under the same name."""
    rows = sorted((s.source, s.relpath, s.split, s.category, s.species_idx, s.sha256)
                  for s in samples if s.split != EXCLUDED)
    h = hashlib.sha256()
    for r in rows:
        h.update(("\t".join(map(str, r)) + "\n").encode("utf-8"))
    return h.hexdigest()


def write_splits_tsv(samples: Iterable[Sample], class_names: list[str], path: str | Path) -> None:
    """Human-readable split list (no images): split, class, filename, category, group_id."""
    path = Path(path)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["split", "class", "filename", "category", "group_id"])
        for s in sorted(samples, key=lambda s: (s.split, s.category, s.source_class, s.relpath)):
            if s.split == EXCLUDED:
                continue
            cls = class_names[s.species_idx] if s.species_idx >= 0 else (s.source_class or s.category)
            w.writerow([s.split, cls, s.filename, s.category, s.group_id])


@dataclass
class PreparedData:
    root: Path
    samples: list[Sample]
    class_map: dict
    image_roots: dict[str, str]

    @property
    def species_names(self) -> list[str]:
        return list(self.class_map["species"])

    @property
    def num_species(self) -> int:
        return len(self.class_map["species"])

    def select(self, split=None, categories=None) -> list[Sample]:
        return filter_samples(self.samples, split=split, categories=categories)

    def fingerprint(self) -> str:
        return split_fingerprint(self.samples)

    def image_path(self, sample: Sample) -> Path:
        return resolve_image_path(sample, self.image_roots)


def resolve_image_path(sample: Sample, image_roots: dict[str, str]) -> Path:
    root = image_roots.get(sample.source)
    if not root:
        raise KeyError(f"No image root configured for source '{sample.source}'")
    return Path(root) / sample.relpath


def load_prepared(prepared_dir: str | Path, image_roots_override: dict | None = None) -> PreparedData:
    """Load manifest + class map; `image_roots_override` (config data.image_roots) wins over sources.json."""
    prepared_dir = Path(prepared_dir)
    if not (prepared_dir / "manifest.csv").exists():
        raise FileNotFoundError(f"{prepared_dir / 'manifest.csv'} not found. Run scripts/prepare_data.py first.")
    roots = {k: v for k, v in load_json(prepared_dir / "sources.json").items() if v}
    roots.update({k: v for k, v in (image_roots_override or {}).items() if v})
    return PreparedData(
        root=prepared_dir,
        samples=read_manifest(prepared_dir / "manifest.csv"),
        class_map=load_json(prepared_dir / "class_map.json"),
        image_roots=roots,
    )
