"""Species knowledge for the zero-shot branch: who can be named, and with which text.

`knowledge.csv` (one row per species) -> prompts per species -> one text embedding per species
(mean of its normalised prompt embeddings, normalised again).

The *species universe* is the list of species the recogniser can name:
    1. known species of the prepared data (class_map["species"], in that order): photos + text
    2. text-only species: rows of knowledge.csv that are not known species
Held-out species of a benchmark split are dropped from the universe unless
knowledge.exclude_holdout is false, so that they stay genuine unknowns.
"""
from __future__ import annotations

import csv
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from ..utils import get_logger

log = get_logger("hybrid.knowledge")

REQUIRED_COLUMNS = ("class_name", "latin_name")
OPTIONAL_COLUMNS = ("common_name", "taxonomy", "description")


@dataclass
class SpeciesEntry:
    class_name: str
    latin_name: str
    common_name: str = ""
    taxonomy: str = ""
    description: str = ""

    def fields(self) -> dict[str, str]:
        return {"class_name": self.class_name, "latin_name": self.latin_name, "common_name": self.common_name,
                "taxonomy": self.taxonomy, "description": self.description}


def read_knowledge(path: str | Path) -> list[SpeciesEntry]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Create it with scripts/hybrid_make_knowledge.py and fill it in.")
    entries, seen = [], set()
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        for row in reader:
            name = (row.get("class_name") or "").strip()
            if not name or (row.get("include") or "yes").strip().lower() in ("no", "false", "0"):
                continue
            if name in seen:
                raise ValueError(f"{path}: duplicate class_name {name!r}")
            seen.add(name)
            entries.append(SpeciesEntry(**{k: (row.get(k) or "").strip()
                                           for k in REQUIRED_COLUMNS + OPTIONAL_COLUMNS}))
    if not entries:
        raise ValueError(f"{path}: no species rows")
    return entries


def _placeholders(template: str) -> list[str]:
    return [name for _, name, _, _ in string.Formatter().parse(template) if name]


def species_prompts(entry: SpeciesEntry, templates: Sequence[str]) -> list[str]:
    """Fill every template whose fields are all non-empty; always at least '{latin_name}'."""
    values = entry.fields()
    prompts = []
    for t in templates:
        names = _placeholders(t)
        if any(not values.get(n) for n in names):
            continue
        p = " ".join(t.format(**values).split())
        if p not in prompts:
            prompts.append(p)
    return prompts or [f"a photo of {entry.latin_name}."]


@dataclass
class SpeciesUniverse:
    names: list[str]                 # universe order = output order of every probability vector
    has_gallery: np.ndarray          # bool [U]: True for known species (photos), False for text-only
    entries: list[SpeciesEntry]
    excluded: list[str] = field(default_factory=list)   # knowledge rows dropped (held-out species)

    @property
    def size(self) -> int:
        return len(self.names)

    @property
    def gallery_index(self) -> np.ndarray:
        """Universe indices of the gallery species, in class_map order (= gallery column order)."""
        return np.flatnonzero(self.has_gallery)

    @property
    def text_only(self) -> list[str]:
        return [n for n, g in zip(self.names, self.has_gallery) if not g]

    def to_json(self) -> dict:
        return {"names": self.names, "has_gallery": self.has_gallery.tolist(), "excluded": self.excluded,
                "latin_names": [e.latin_name for e in self.entries]}


def build_universe(known_species: Sequence[str], entries: Sequence[SpeciesEntry],
                   holdout: Sequence[str] = (), exclude_holdout: bool = True) -> SpeciesUniverse:
    by_name = {e.class_name: e for e in entries}
    missing = [s for s in known_species if s not in by_name]
    if missing:
        raise ValueError("knowledge.csv has no row for these known species (class_name must match "
                         f"class_map.json exactly): {missing}")
    holdout = set(holdout)
    excluded = [e.class_name for e in entries if e.class_name in holdout and exclude_holdout]
    extra = [e for e in entries if e.class_name not in set(known_species) and e.class_name not in excluded]
    names = list(known_species) + [e.class_name for e in extra]
    has_gallery = np.array([True] * len(known_species) + [False] * len(extra), dtype=bool)
    ordered = [by_name[n] for n in names]
    if excluded:
        log.info("Held-out species kept as unknowns (no text): %s", excluded)
    if extra:
        log.info("Text-only species (%d): %s", len(extra), [e.class_name for e in extra])
    return SpeciesUniverse(names=names, has_gallery=has_gallery, entries=ordered, excluded=excluded)


def text_bank(encoder, universe: SpeciesUniverse, templates: Sequence[str], batch_size: int = 64) -> dict:
    """One normalised text embedding per universe species (mean over its prompts)."""
    prompts = [species_prompts(e, templates) for e in universe.entries]
    flat = [p for ps in prompts for p in ps]
    emb = encoder.encode_texts(flat, batch_size=batch_size)
    out, i = [], 0
    for ps in prompts:
        v = emb[i:i + len(ps)].mean(axis=0)
        out.append(v / max(np.linalg.norm(v), 1e-12))
        i += len(ps)
    return {"embeddings": np.stack(out).astype(np.float32), "prompts": prompts}
