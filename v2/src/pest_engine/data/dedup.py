"""Exact (SHA-256) and near (dHash + Hamming distance) duplicate detection, union-find helpers.

Near duplicates include mirrored / rotated copies: besides its own dHash, every image carries the
dHashes of its 7 other dihedral transforms (mirrors, rotations by 90 / 180 / 270 degrees, transpose,
transverse), and two images are near duplicates if the dHash of one is close to the dHash of the other
or of any of its transforms. Training augmentation flips and rotates by multiples of 90 degrees, so
such a copy would otherwise be an exact training view of a test image.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

_T = Image.Transpose
DIHEDRAL_TRANSFORMS = (_T.FLIP_LEFT_RIGHT, _T.FLIP_TOP_BOTTOM, _T.ROTATE_90, _T.ROTATE_180, _T.ROTATE_270,
                       _T.TRANSPOSE, _T.TRANSVERSE)  # the identity is the image's own dHash


def dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Difference hash (hash_size^2 bits, hex): sign of horizontal gradients of a tiny grey thumbnail.
    Robust to re-encoding, resizing and small crops."""
    small = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS, reducing_gap=3.0)
    px = np.asarray(small, dtype=np.int16)
    return np.packbits((px[:, 1:] > px[:, :-1]).ravel()).tobytes().hex()


def dihedral_dhashes(img: Image.Image, hash_size: int = 8) -> list[str]:
    """dHashes of the 7 non-identity dihedral transforms of `img` (order of DIHEDRAL_TRANSFORMS): what a
    mirrored / rotated copy of the image would hash to."""
    grey = img.convert("L")
    return [dhash(grey.transpose(t), hash_size) for t in DIHEDRAL_TRANSFORMS]


def find_exact_duplicates(sha256s: Sequence[str]) -> list[list[int]]:
    """Clusters (size >= 2) of indices with identical hashes; empty hashes are skipped."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, h in enumerate(sha256s):
        if h:
            groups[h].append(i)
    return sorted(g for g in groups.values() if len(g) >= 2)


def _hash_words(hashes: Sequence[str]) -> np.ndarray:
    """Hex hashes -> [N, W] uint64 words (zero padded)."""
    lengths = {len(h) for h in hashes}
    if len(lengths) != 1:
        raise ValueError(f"perceptual hashes have different lengths {sorted(lengths)}")
    n_words = -(-lengths.pop() // 16)
    raw = b"".join(bytes.fromhex(h.ljust(16 * n_words, "0")) for h in hashes)
    return np.frombuffer(raw, dtype=np.uint64).reshape(len(hashes), n_words)


def _hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between rows of a [R, W] and b [C, W] (uint64 words) -> [R, C]."""
    dist = np.zeros((len(a), len(b)), dtype=np.uint16)
    for w in range(a.shape[1]):
        dist += np.bitwise_count(a[:, None, w] ^ b[None, :, w])
    return dist


def find_near_duplicates(dhashes: Sequence[str], max_hamming: int, chunk_size: int = 256,
                         variants: Sequence[Sequence[str]] | None = None) -> list[tuple[int, int, int]]:
    """All pairs (i, j, distance) with i < j and Hamming distance <= max_hamming (empty hashes skipped).

    variants[i] (optional): dHashes of image i's dihedral transforms (dihedral_dhashes); the distance of a
    pair is then the smallest one between the dHash of i and the dHash or any variant of j, so mirrored
    and rotated copies are found too. Vectorized over uint64 words in row chunks: O(N^2 / 2) popcounts
    (times 8 with variants), fine for ~10^5 images."""
    idx = np.array([i for i, h in enumerate(dhashes) if h], dtype=np.int64)
    if len(idx) < 2:
        return []
    words = _hash_words([dhashes[i] for i in idx])
    variant_words = []
    if variants is not None:
        per_image = [list(variants[i]) for i in idx]
        counts = {len(v) for v in per_image}
        if len(counts) != 1:
            raise ValueError(f"every image needs the same number of dHash variants, got {sorted(counts)}")
        variant_words = [_hash_words([v[t] for v in per_image]) for t in range(counts.pop())]
    n = len(idx)
    pairs: list[tuple[int, int, int]] = []
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        dist = _hamming(words[start:stop], words[start:])
        for vw in variant_words:
            np.minimum(dist, _hamming(words[start:stop], vw[start:]), out=dist)
        rows, cols = np.nonzero(dist <= max_hamming)
        keep = cols > rows  # column offset c is sample start + c, row r is start + r
        for r, c in zip(rows[keep], cols[keep]):
            pairs.append((int(idx[start + r]), int(idx[start + c]), int(dist[r, c])))
    return sorted(pairs)


class UnionFind:
    """Disjoint sets over 0..n-1; the root of every set is its smallest member (deterministic)."""

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            ra, rb = min(ra, rb), max(ra, rb)
            self.parent[rb] = ra
        return ra


def connected_components(n: int, pairs: Iterable[Sequence[int]]) -> list[int]:
    """Component label (= smallest member index) of every node; pairs may carry extra fields."""
    uf = UnionFind(n)
    for p in pairs:
        uf.union(int(p[0]), int(p[1]))
    return [uf.find(i) for i in range(n)]
