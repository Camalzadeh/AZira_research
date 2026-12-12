"""Find the image files of every configured source and assign their source class (folder name).

Layouts (config `sources.*`):
    species          root/<class>/...  or  root/<train|val|test>/<class>/...  (split dirs are merged)
    pest_free        any layout; class = first-level sub-folder, '' for files directly in the root
    other_organisms  idem
    unknown_species  idem; first-level folders named like a known species are skipped
Every source skips the first-level folders listed in its `exclude_classes`.
Files deeper inside a class folder belong to that class.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from ..config import resolve_path
from ..utils import get_logger
from .manifest import SOURCES

log = get_logger("scan")

IGNORED_NAMES = {"desktop.ini", "thumbs.db", ".ds_store"}  # OS clutter, ignored silently
_MAX_EXAMPLES = 20


@dataclass(frozen=True)
class ScannedFile:
    source: str
    relpath: str        # posix path relative to the source root
    source_class: str   # species / taxon folder name, '' for flat folders
    abs_path: str


def normalize_name(name: str) -> str:
    """Case / underscore / whitespace-insensitive class name ('Tetranychus_urticae' == 'tetranychus urticae')."""
    return re.sub(r"\s+", " ", name.replace("_", " ")).strip().lower()


def _subdirs(directory: Path) -> list[Path]:
    return sorted((p for p in directory.iterdir() if p.is_dir() and not p.name.startswith(".")),
                  key=lambda p: p.name)


def _root_files(directory: Path) -> list[Path]:
    return sorted((p for p in directory.iterdir() if p.is_file()), key=lambda p: p.name)


def _tree_files(directory: Path) -> list[Path]:
    """Every file below `directory` (recursive, hidden folders skipped)."""
    out = []
    for dirpath, dirnames, filenames in os.walk(directory):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        out.extend(Path(dirpath) / f for f in filenames)
    return out


class _SourceScan:
    """Collects the files and statistics of one source."""

    def __init__(self, source: str, root: Path, extensions: set[str], warnings: list[str]):
        self.source, self.root, self.extensions, self.warnings = source, root, extensions, warnings
        self.files: list[ScannedFile] = []
        self.stats = {"root": str(root), "images": 0, "classes": {}, "non_image_files": 0,
                      "non_image_examples": [], "loose_files_ignored": 0, "skipped_classes": {}}

    def warn(self, msg: str) -> None:
        msg = f"[{self.source}] {msg}"
        log.warning("%s", msg)
        self.warnings.append(msg)

    def kind(self, path: Path) -> str:
        """'image', 'ignored' (OS clutter, hidden) or 'other' (non-image file, counted)."""
        if path.name.startswith(".") or path.name.lower() in IGNORED_NAMES:
            return "ignored"
        return "image" if path.suffix.lower() in self.extensions else "other"

    def add(self, path: Path, source_class: str) -> None:
        kind = self.kind(path)
        rel = path.relative_to(self.root).as_posix()
        if kind == "image":
            self.files.append(ScannedFile(self.source, rel, source_class, str(path)))
            self.stats["classes"][source_class] = self.stats["classes"].get(source_class, 0) + 1
            self.stats["images"] += 1
        elif kind == "other":
            self.stats["non_image_files"] += 1
            if len(self.stats["non_image_examples"]) < _MAX_EXAMPLES:
                self.stats["non_image_examples"].append(rel)

    def add_class_dir(self, directory: Path) -> None:
        for path in _tree_files(directory):
            self.add(path, directory.name)

    def ignore_loose(self, directory: Path) -> None:
        """Files directly in `directory` have no class: non-images are counted, images warned about."""
        loose = 0
        for path in _root_files(directory):
            if self.kind(path) == "image":
                loose += 1
            else:
                self.add(path, "")
        if loose:
            self.stats["loose_files_ignored"] += loose
            self.warn(f"{loose} image(s) directly in {directory} have no class folder and are ignored")

    def skip_class(self, name: str, reason: str) -> None:
        self.stats["skipped_classes"][name] = reason
        if reason != "exclude_classes":
            self.warn(f"class folder '{name}' skipped: {reason}")


def _scan_species(sc: _SourceScan, scfg: dict) -> list[str]:
    """Returns every class folder name found (also excluded ones)."""
    split_names = {str(s).lower() for s in scfg.get("split_subdirs") or []}
    excluded = set(scfg.get("exclude_classes") or [])
    first_level = _subdirs(sc.root)
    split_dirs = [d for d in first_level if d.name.lower() in split_names]
    sc.ignore_loose(sc.root)
    if split_dirs:
        for d in first_level:
            if d not in split_dirs:
                sc.warn(f"folder '{d.name}' is not a split folder {sorted(split_names)} and is ignored")
        class_dirs = []
        for split_dir in split_dirs:
            sc.ignore_loose(split_dir)
            class_dirs += _subdirs(split_dir)
    else:
        class_dirs = first_level
    names = sorted({d.name for d in class_dirs})
    for name in sorted(excluded - set(names)):
        sc.warn(f"exclude_classes entry '{name}' does not match any class folder")
    for d in class_dirs:
        if d.name in excluded:
            sc.skip_class(d.name, "exclude_classes")
        else:
            sc.add_class_dir(d)
    return names


def _scan_any_layout(sc: _SourceScan, skip: dict[str, str]) -> None:
    for d in _subdirs(sc.root):
        if d.name in skip:
            sc.skip_class(d.name, skip[d.name])
        else:
            sc.add_class_dir(d)
    for path in _root_files(sc.root):  # flat folder: files in the root have class ''
        sc.add(path, "")


def scan_sources(data_cfg: dict) -> tuple[list[ScannedFile], dict]:
    """Scan all sources of a data config. Returns files in deterministic order (source, relpath)
    and statistics {sources: {name: {...}}, warnings: [...]}. Unset or missing roots are skipped."""
    extensions = {("." + e.lower().lstrip(".")) for e in data_cfg["extensions"]}
    warnings: list[str] = []
    stats: dict = {"sources": {}, "warnings": warnings}
    files: list[ScannedFile] = []
    species_names: list[str] = []
    for source in SOURCES:
        scfg = data_cfg["sources"].get(source) or {}
        root = resolve_path(scfg.get("root"))
        if root is None:
            stats["sources"][source] = None
            continue
        sc = _SourceScan(source, root, extensions, warnings)
        stats["sources"][source] = sc.stats
        if not root.is_dir():
            sc.stats["missing"] = True
            sc.warn(f"root {root} does not exist; source skipped")
            continue
        if source == "species":
            species_names = _scan_species(sc, scfg)
        else:
            skip = {n: "exclude_classes" for n in scfg.get("exclude_classes") or []}
            if source == "unknown_species":
                known = {normalize_name(n) for n in species_names}
                skip.update({d.name: "named like a known species" for d in _subdirs(root)
                             if normalize_name(d.name) in known})
            _scan_any_layout(sc, skip)
        files += sorted(sc.files, key=lambda f: f.relpath)
        log.info("[%s] %d images in %d class folder(s) under %s (%d non-image files skipped)", source,
                 sc.stats["images"], len(sc.stats["classes"]), root, sc.stats["non_image_files"])
    return files, stats
