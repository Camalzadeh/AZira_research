"""Shared fixtures: ONE synthetic dataset + prepared folder per test session, tiny run configs and one
fully processed tiny ViT run (train -> calibrate -> export -> benchmark -> evaluate).

Everything is CPU-only, random-init and synthetic: it proves that the pipeline runs and respects the
data protocol, never anything about model quality. Tests that build their own data are unaffected.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pest_engine.config import PROJECT_ROOT, load_config

TINY_BACKBONES = {
    "vit": ("configs/dinov3_vits16.yaml", "{depth: 2, embed_dim: 48, num_heads: 2}"),
    "convnext": ("configs/dinov3_convnext_tiny.yaml", "{depths: [1,1,1,1], dims: [16,32,48,64]}"),
}
# The CLS token of a random-init 2-block ViT hardly depends on the image (all embeddings ~identical, so
# every threshold sits within float noise of every score); average pooling gives usable spread.
TINY_EXTRA = {"vit": ["model.backbone.global_pool=avg"], "convnext": []}


def tiny_run_sets(arch: str, prepared_dir: Path, output_root: Path) -> list[str]:
    """--set overrides turning a real model config into a seconds-long CPU smoke run."""
    return [
        "model.backbone.pretrained=false", "model.backbone.allow_random_init=true",
        f"model.backbone.kwargs={TINY_BACKBONES[arch][1]}", *TINY_EXTRA[arch],
        "model.embedding_dim=32", "data.input_size=64",
        f"data.prepared_dir={Path(prepared_dir).as_posix()}", f"experiment.output_root={Path(output_root).as_posix()}",
        "data.num_workers=0", "data.pin_memory=false", "data.persistent_workers=false",
        "train.device=cpu", "train.amp=false", "train.tensorboard=false", "train.batch_size=8",
        "train.eval_batch_size=16", "train.max_steps_per_epoch=2",
        "train.stages.0.epochs=1", "train.stages.1.epochs=1", "train.stages.2.epochs=1",
        "quality.min_side=64",  # synthetic images are 128 x 96
        "benchmark.devices=[cpu]", "benchmark.batch_sizes=[1]", "benchmark.warmup=1", "benchmark.iters=2",
        "export.validate_samples=4", "export.quantize_static=false",
    ]


def tiny_config_path(arch: str) -> Path:
    return PROJECT_ROOT / TINY_BACKBONES[arch][0]


@pytest.fixture(scope="session")
def synthetic_prepared(tmp_path_factory) -> Path:
    """Synthetic GBIF-like dataset (5 species, 1 held out, 2 extra unknown species, pest-free, other
    organisms, planted defects) prepared with the real pipeline. Returns the prepared folder."""
    from pest_engine.data.prepare import prepare_dataset
    from pest_engine.data.synthetic import make_synthetic_dataset, write_synthetic_data_config

    root = tmp_path_factory.mktemp("synthetic_e2e")
    info = make_synthetic_dataset(root / "data", seed=0)
    cfg_path = write_synthetic_data_config(info, root / "synthetic_data.yaml", output_dir=root / "prepared")
    prepare_dataset(load_config(cfg_path, ["num_workers=0"]))
    return root / "prepared"


@pytest.fixture(scope="session")
def tiny_sets(synthetic_prepared, tmp_path_factory):
    """tiny_sets(arch, output_root=None) -> list of --set overrides (default output root: a session dir)."""
    default_root = tmp_path_factory.mktemp("runs")

    def make(arch: str, output_root: Path | None = None) -> list[str]:
        return tiny_run_sets(arch, synthetic_prepared, output_root or default_root)

    return make


@pytest.fixture(scope="session")
def tiny_config(tiny_sets):
    """tiny_config(arch, *extra_overrides, output_root=None) -> config dict."""
    def make(arch: str, *extra: str, output_root: Path | None = None) -> dict:
        return load_config(tiny_config_path(arch), [*tiny_sets(arch, output_root), *extra])

    return make


@pytest.fixture(scope="session")
def vit_run(tiny_config, tmp_path_factory) -> Path:
    """Tiny ViT run processed by the library steps (train -> calibrate -> export -> benchmark -> evaluate)."""
    from pest_engine import run_steps

    cfg = tiny_config("vit", output_root=tmp_path_factory.mktemp("vit_runs"))
    result = run_steps.train_run(cfg)
    assert result["status"] == "completed"
    run_dir = Path(result["run_dir"])
    run_steps.calibrate_run(run_dir)
    run_steps.export_run(run_dir)
    run_steps.benchmark_run(run_dir)
    run_steps.evaluate_run(run_dir)
    return run_dir
