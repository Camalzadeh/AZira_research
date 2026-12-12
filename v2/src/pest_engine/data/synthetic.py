"""Procedural stand-in for the GBIF dataset: small JPEGs with the real folder layout and file naming,
multi-photo occurrences and planted defects. Used by tests and smoke runs; carries no real signal
beyond the drawn shapes, so nothing measured on it says anything about real pests.
"""
from __future__ import annotations

import io
import math
import random
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from ..config import PROJECT_ROOT
from .dedup import dhash

SPECIES_SHAPES = ("ellipse", "triangle", "star", "square", "diamond", "hexagon", "cross")
SPECIES_COLOURS = ((205, 35, 30), (240, 205, 25), (35, 70, 210), (205, 45, 205), (25, 205, 215),
                   (245, 135, 25), (25, 25, 25), (240, 240, 240))
UNKNOWN_COLOURS = ((140, 70, 180), (255, 150, 195), (120, 200, 255), (255, 255, 120))
OTHER_SHAPES = ("ring", "bar")
OTHER_COLOURS = ((90, 90, 90), (160, 120, 80), (60, 40, 20))
SPLIT_DIRS = (("train", 0.7), ("val", 0.15), ("test", 0.15))


def _name(prefix: str, i: int) -> str:
    return f"{prefix} {chr(65 + i)}" if i < 26 else f"{prefix} {i:02d}"


class _Writer:
    """Deterministic image painter / file writer."""

    def __init__(self, seed: int, size: tuple[int, int]):
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.size = size
        self.used_ids: set[int] = set()

    def gbif_id(self) -> int:
        while True:
            gid = self.rng.randrange(1_000_000_000, 5_000_000_000)
            if gid not in self.used_ids:
                self.used_ids.add(gid)
                return gid

    def filename(self, gid: int) -> str:
        return f"{gid}_{self.rng.getrandbits(32):08x}.jpg"

    def background(self, size: tuple[int, int] | None = None) -> Image.Image:
        """Leaf-like texture: green/brown base, smooth random blotches, fine noise, a few veins.
        The 6x8 blotch grid gives independent images independent dHashes (no false near-duplicates)."""
        w, h = size or self.size
        t = self.rng.random()
        base = (1 - t) * np.array([70.0, 135.0, 50.0]) + t * np.array([125.0, 100.0, 55.0])
        blotch = self.np_rng.integers(0, 256, size=(6, 8, 3), dtype=np.uint8)
        blotch = np.asarray(Image.fromarray(blotch).resize((w, h), Image.Resampling.BICUBIC), dtype=np.float64)
        arr = base + 0.5 * (blotch - 128.0) + self.np_rng.normal(0.0, 4.0, size=(h, w, 3))
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(img)
        for _ in range(self.rng.randint(2, 4)):
            pts = [(self.rng.uniform(0, w), self.rng.uniform(0, h)) for _ in range(2)]
            shade = tuple(int(min(255, c + 35)) for c in base)
            draw.line(pts, fill=shade, width=1)
        return img

    def draw_object(self, img: Image.Image, shape: str, colour: tuple[int, int, int]) -> None:
        w, h = img.size
        r = self.rng.uniform(0.15, 0.3) * min(w, h)
        cx, cy = self.rng.uniform(r, w - r), self.rng.uniform(r, h - r)
        angle = self.rng.uniform(0, 2 * math.pi)
        fill = tuple(int(np.clip(c + self.rng.randint(-15, 15), 0, 255)) for c in colour)
        draw = ImageDraw.Draw(img)
        if shape == "ring":
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=fill, width=max(2, int(r / 5)))
            return
        draw.polygon(_shape_points(shape, cx, cy, r, angle), fill=fill, outline=tuple(c // 2 for c in fill))

    def jpeg_bytes(self, img: Image.Image, quality: int | None = None) -> bytes:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=quality or self.rng.randint(85, 95))
        return buf.getvalue()


def _shape_points(shape: str, cx: float, cy: float, r: float, angle: float) -> list[tuple[float, float]]:
    if shape == "ellipse":
        pts = [(r * math.cos(a), 0.6 * r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
    elif shape == "star":
        pts = [((r if k % 2 == 0 else 0.45 * r) * math.cos(k * math.pi / 5),
                (r if k % 2 == 0 else 0.45 * r) * math.sin(k * math.pi / 5)) for k in range(10)]
    elif shape == "diamond":
        pts = [(r, 0), (0, 0.55 * r), (-r, 0), (0, -0.55 * r)]
    elif shape == "cross":
        a, b = r, 0.3 * r
        pts = [(b, a), (-b, a), (-b, b), (-a, b), (-a, -b), (-b, -b), (-b, -a), (b, -a), (b, -b), (a, -b), (a, b), (b, b)]
    elif shape == "bar":
        pts = [(r, 0.12 * r), (-r, 0.12 * r), (-r, -0.12 * r), (r, -0.12 * r)]
    else:  # regular polygons
        n = {"triangle": 3, "square": 4, "hexagon": 6}[shape]
        pts = [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    ca, sa = math.cos(angle), math.sin(angle)
    return [(cx + x * ca - y * sa, cy + x * sa + y * ca) for x, y in pts]


def _occurrence_sizes(rng: random.Random, n_images: int) -> list[int]:
    """Photos per GBIF occurrence: mostly 1, some 2-3 (multi-photo occurrences)."""
    sizes = []
    while sum(sizes) < n_images:
        sizes.append(min(rng.choice((1, 1, 1, 2, 3)), n_images - sum(sizes)))
    return sizes


def make_synthetic_dataset(root: str | Path, num_species: int = 5, images_per_species: int = 24,
                           num_unknown_species: int = 2, num_pest_free: int = 24, num_other: int = 16,
                           image_size: tuple[int, int] = (128, 96), split_subdirs: bool = True, seed: int = 0,
                           include_defects: bool = True) -> dict:
    """Write a synthetic dataset below `root` (species/, pest_free/, other_organisms/, unknown_species/).
    Deterministic for a seed. Returns source roots, class names and the planted defect files
    (relpaths relative to their source root)."""
    if num_species < 2 or images_per_species < 6:
        raise ValueError("need num_species >= 2 and images_per_species >= 6")
    root = Path(root)
    roots = {s: root / s for s in ("species", "pest_free", "other_organisms", "unknown_species")}
    for d in roots.values():
        if d.exists() and any(d.iterdir()):
            raise FileExistsError(f"{d} is not empty; choose a new output folder")
    wr = _Writer(seed, image_size)

    def write(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def occurrences(n: int, paint) -> list[tuple[str, bytes]]:
        out = []
        for size in _occurrence_sizes(wr.rng, n):
            gid = wr.gbif_id()
            out += [(wr.filename(gid), wr.jpeg_bytes(paint())) for _ in range(size)]
        return out

    def painter(shape: str | None, colour=None):
        def paint() -> Image.Image:
            img = wr.background()
            if shape is not None:
                wr.draw_object(img, shape, colour)
            return img
        return paint

    species = [_name("Species", i) for i in range(num_species)]
    unknown = [_name("Unknown", i) for i in range(num_unknown_species)]
    others = [_name("Other", i) for i in range(len(OTHER_SHAPES))]
    species_files: dict[str, list[str]] = {}  # relpaths below the species root
    for i, name in enumerate(species):
        imgs = occurrences(images_per_species, painter(SPECIES_SHAPES[i % len(SPECIES_SHAPES)],
                                                       SPECIES_COLOURS[i % len(SPECIES_COLOURS)]))
        order = list(range(len(imgs)))
        wr.rng.shuffle(order)  # old leaky split: photos of one occurrence land in different split dirs
        bounds = np.cumsum([r for _, r in SPLIT_DIRS]) * len(imgs)
        rels = []
        for rank, k in enumerate(order):
            split = SPLIT_DIRS[min(int(np.searchsorted(bounds, rank, side="right")), len(SPLIT_DIRS) - 1)][0]
            rel = f"{split}/{name}/{imgs[k][0]}" if split_subdirs else f"{name}/{imgs[k][0]}"
            write(roots["species"] / rel, imgs[k][1])
            rels.append(rel)
        species_files[name] = sorted(rels)
    for j, name in enumerate(unknown):  # colours never used by known species -> unique combinations
        paint = painter(SPECIES_SHAPES[(j + 3) % len(SPECIES_SHAPES)], UNKNOWN_COLOURS[j % len(UNKNOWN_COLOURS)])
        for fn, data in occurrences(max(6, images_per_species // 2), paint):
            write(roots["unknown_species"] / name / fn, data)
    for fn, data in occurrences(num_pest_free, painter(None)):
        write(roots["pest_free"] / fn, data)
    for k in range(num_other):
        t = k % len(OTHER_SHAPES)
        img = wr.background()
        wr.draw_object(img, OTHER_SHAPES[t], OTHER_COLOURS[k % len(OTHER_COLOURS)])
        write(roots["other_organisms"] / others[t] / wr.filename(wr.gbif_id()), wr.jpeg_bytes(img))

    defects: dict = {}
    if include_defects:
        defects = _plant_defects(wr, roots, species, species_files, split_subdirs)
    return {"root": str(root), "roots": {k: str(v) for k, v in roots.items()}, "species": species,
            "unknown_species": unknown, "other_classes": others, "defects": defects, "seed": seed}


def _plant_defects(wr: _Writer, roots: dict[str, Path], species: list[str], files: dict[str, list[str]],
                   split_subdirs: bool) -> dict:
    sroot = roots["species"]
    n = len(species)

    def rel(cls: str, fn: str, split: str = "train") -> str:
        return f"{split}/{cls}/{fn}" if split_subdirs else f"{cls}/{fn}"

    def put(relpath: str, data: bytes) -> str:
        (sroot / relpath).parent.mkdir(parents=True, exist_ok=True)
        (sroot / relpath).write_bytes(data)
        return relpath

    a, b, c, d = species[0], species[1 % n], species[2 % n], species[3 % n]
    good = wr.jpeg_bytes(wr.background())
    out = {
        "truncated": put(rel(a, wr.filename(wr.gbif_id())), good[: len(good) // 2]),
        "zero_byte": put(rel(a, wr.filename(wr.gbif_id()), "val"), b""),
        "too_small": put(rel(b, wr.filename(wr.gbif_id())), wr.jpeg_bytes(wr.background((16, 16)))),
        "bad_aspect_ratio": put(rel(b, wr.filename(wr.gbif_id())), wr.jpeg_bytes(wr.background((400, 40)))),
        "non_image": put(rel(a, "notes.txt"), b"collector notes\n"),
        "ignored": [put("desktop.ini", b"[.ShellClassInfo]\n"), put(rel(a, "desktop.ini"), b"[.ShellClassInfo]\n")],
    }
    roots["pest_free"].mkdir(parents=True, exist_ok=True)
    (roots["pest_free"] / "Thumbs.db").write_bytes(b"\0")
    original = files[c][0]  # same bytes under another gbifID in the same class
    out["exact_duplicate"] = [original, put(rel(c, wr.filename(wr.gbif_id()), "test"), (sroot / original).read_bytes())]
    original = files[b][2]  # same bytes in another species folder (c != b for any n >= 2)
    out["label_conflict"] = [original, put(rel(c, wr.filename(wr.gbif_id()), "test"), (sroot / original).read_bytes())]
    # near duplicate (re-encoded at quality 60 + 1 px crop) of the first unused image whose copy stays
    # within Hamming distance 2, so that it is detectable with the default dedup.max_hamming
    used = {out["exact_duplicate"][0], out["label_conflict"][0]}
    for original in (f for f in files[d] if f not in used):
        with Image.open(sroot / original) as im:
            im = im.convert("RGB")
        copy = wr.jpeg_bytes(im.crop((0, 0, im.width - 1, im.height - 1)), 60)
        with Image.open(io.BytesIO(copy)) as cim:
            if bin(int(dhash(im), 16) ^ int(dhash(cim), 16)).count("1") <= 2:
                break
    out["near_duplicate"] = [original, put(rel(d, wr.filename(wr.gbif_id()), "val"), copy)]
    # an unknown_species folder named like a known species (underscore / case variant) must be skipped
    folder = a.lower().replace(" ", "_")
    for _ in range(2):
        img = wr.background()
        wr.draw_object(img, SPECIES_SHAPES[0], SPECIES_COLOURS[0])
        (roots["unknown_species"] / folder).mkdir(parents=True, exist_ok=True)
        (roots["unknown_species"] / folder / wr.filename(wr.gbif_id())).write_bytes(wr.jpeg_bytes(img))
    out["unknown_named_like_known"] = folder
    return out


def synthetic_data_config(info: dict, output_dir: str | Path | None = None) -> dict:
    """Ready-to-use data config (configs/data/base.yaml schema) for a synthetic dataset."""
    return {
        "_base_": (PROJECT_ROOT / "configs" / "data" / "base.yaml").as_posix(),
        "name": "synthetic",
        "output_dir": Path(output_dir or Path(info["root"]) / "prepared").as_posix(),
        "num_workers": 2,
        "sources": {src: {"root": Path(r).as_posix() if Path(r).is_dir() else None}
                    for src, r in info["roots"].items()},
        "holdout": {"auto_count": 1, "min_images_per_class": 5},
    }


def write_synthetic_data_config(info: dict, path: str | Path, output_dir: str | Path | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Generated by scripts/make_synthetic_dataset.py (synthetic test data, not real images)\n")
        yaml.safe_dump(synthetic_data_config(info, output_dir), f, sort_keys=False, allow_unicode=True)
    return path
