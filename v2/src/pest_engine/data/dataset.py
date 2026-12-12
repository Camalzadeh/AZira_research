"""Torch dataset over manifest samples, class-balanced sampling and DataLoader construction."""
from __future__ import annotations

from collections import Counter
from typing import Callable, Sequence

import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ..utils import worker_init_fn
from .image_io import load_image
from .manifest import CATEGORY_INDEX, Sample, resolve_image_path


class ManifestDataset(Dataset):
    """Yields dict(image, presence, species, category, sample_id) for manifest samples.

    species = -1 for anything that is not a known species (masked out of the species loss).
    """

    def __init__(self, samples: Sequence[Sample], image_roots: dict[str, str], transform: Callable):
        self.samples = list(samples)
        self.image_roots = image_roots
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        s = self.samples[i]
        path = resolve_image_path(s, self.image_roots)
        try:
            img = load_image(path)
        except Exception as exc:
            raise RuntimeError(f"Failed to load {path} (sample {s.sample_id}); re-run prepare_data.py") from exc
        return {
            "image": self.transform(img),
            "presence": torch.tensor(float(s.presence), dtype=torch.float32),
            "species": torch.tensor(int(s.species_idx), dtype=torch.long),
            "category": torch.tensor(CATEGORY_INDEX[s.category], dtype=torch.long),
            "sample_id": torch.tensor(int(s.sample_id), dtype=torch.long),
        }


def label_key(s: Sample) -> str:
    """Stratum used for balancing: the species for known samples, otherwise the category."""
    return f"species:{s.species_idx}" if s.category == "known" else f"category:{s.category}"


def make_sampler(samples: Sequence[Sample], mode: str, seed: int) -> WeightedRandomSampler | None:
    if mode in (None, "none"):
        return None
    counts = Counter(label_key(s) for s in samples)
    power = {"class_balanced": 1.0, "sqrt_balanced": 0.5}[mode]
    weights = torch.tensor([1.0 / counts[label_key(s)] ** power for s in samples], dtype=torch.double)
    gen = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, num_samples=len(samples), replacement=True, generator=gen)


def make_loader(samples: Sequence[Sample], image_roots: dict[str, str], transform: Callable, batch_size: int,
                shuffle: bool = False, num_workers: int = 0, pin_memory: bool = False,
                persistent_workers: bool = False, seed: int = 0, sampler_mode: str = "none",
                drop_last: bool = False) -> DataLoader:
    ds = ManifestDataset(samples, image_roots, transform)
    sampler = make_sampler(samples, sampler_mode, seed) if shuffle else None
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle and sampler is None, sampler=sampler,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=persistent_workers and num_workers > 0,
        worker_init_fn=worker_init_fn, generator=gen, drop_last=drop_last,
    )
