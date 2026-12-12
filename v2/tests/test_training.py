"""Training: class weights, multi-task loss masking, freezing / param groups / schedule, Trainer + resume.

All models are tiny random-init backbones on CPU; the prepared dataset is a ~30-image synthetic
fixture written into tmp_path (no real data).
"""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from pest_engine.config import PROJECT_ROOT, load_config
from pest_engine.data.manifest import (CATEGORY_INDEX, EXCLUDED, SOURCES, Sample, load_prepared, write_manifest,
                                       write_splits_tsv)
from pest_engine.models.recognizer import build_model, load_model_checkpoint
from pest_engine.training.losses import MultiTaskLoss, compute_class_weights, supcon_loss
from pest_engine.training.optim import build_param_groups, build_scheduler, lr_factor, set_backbone_trainable
from pest_engine.training.trainer import Trainer
from pest_engine.utils import load_json, save_json, seed_everything, today

SPECIES = ["aphid", "beetle", "moth"]
COLORS = [(200, 40, 40), (40, 200, 40), (40, 40, 200)]
TINY = {
    "vit": ("configs/dinov3_vits16.yaml", "{depth: 2, embed_dim: 48, num_heads: 2}"),
    "convnext": ("configs/dinov3_convnext_tiny.yaml", "{depths: [1,1,1,1], dims: [16,32,48,64]}"),
}


def tiny_sets(arch: str = "vit") -> list[str]:
    return ["model.backbone.pretrained=false", "model.backbone.allow_random_init=true",
            f"model.backbone.kwargs={TINY[arch][1]}", "data.input_size=64", "model.embedding_dim=32",
            "data.num_workers=0", "data.pin_memory=false", "data.persistent_workers=false",
            "train.device=cpu", "train.amp=false", "train.batch_size=4", "train.eval_batch_size=8",
            "train.max_steps_per_epoch=2", "train.log_every_steps=1",
            "train.stages.0.epochs=1", "train.stages.1.epochs=1", "train.stages.2.epochs=1"]


def tiny_cfg(arch: str = "vit", *extra: str) -> dict:
    return load_config(PROJECT_ROOT / TINY[arch][0], [*tiny_sets(arch), *extra])


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"script_{name}", PROJECT_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny_model(arch: str = "vit", num_species: int = 3):
    cfg = tiny_cfg(arch)
    return build_model(cfg["model"], cfg["data"], num_species)[0]


# ----------------------------------------------------------------------------- fixture dataset
@pytest.fixture(scope="module")
def prepared_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny_data")
    images, out = root / "images", root / "prepared"
    out.mkdir()
    samples: list[Sample] = []

    def add(source, cls, category, split, species_idx, presence, color, reason=""):
        sid = len(samples)
        rel = f"{cls + '/' if cls else ''}{5000 + sid}_{sid:08x}.jpg"
        path = images / source / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(sid)
        arr = np.clip(np.array(color)[None, None] + rng.integers(-40, 40, (40, 48, 3)), 0, 255).astype(np.uint8)
        Image.fromarray(arr).save(path, quality=90)
        samples.append(Sample(sid, source, rel, cls, category, split, reason, species_idx, presence,
                              f"{source}:{5000 + sid}", f"{sid:064x}", "", 48, 40))

    for k, name in enumerate(SPECIES):
        for split, n in (("train", 4), ("val", 2)):
            for _ in range(n):
                add("species", name, "known", split, k, 1, COLORS[k])
    for split, n in (("train", 4), ("val", 2)):
        for _ in range(n):
            add("pest_free", "", "pest_free", split, -1, 0, (90, 120, 60))
    for split, n in (("train", 3), ("val", 1)):
        for _ in range(n):
            add("other_organisms", "spider", "other", split, -1, 1, (220, 220, 40))
    for _ in range(2):
        add("unknown_species", "weevil", "unknown", "test", -1, 1, (220, 40, 220))
    add("species", "aphid", "known", EXCLUDED, -1, 1, COLORS[0], reason="exact_duplicate")

    write_manifest(samples, out / "manifest.csv")
    save_json({"dataset_name": "tiny", "species": SPECIES, "holdout_unknown": [], "val_unknown": [],
               "unknown_extra": ["weevil"], "other_classes": ["spider"], "excluded_classes": {},
               "has_pest_free": True, "has_other": True}, out / "class_map.json")
    save_json({s: str(images / s) for s in SOURCES}, out / "sources.json")
    write_splits_tsv(samples, SPECIES, out / "splits.tsv")
    return out


def read_rows(run_dir):
    return [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]


# ----------------------------------------------------------------------------- losses
def test_class_weights():
    assert compute_class_weights([10, 40, 0], "none") is None
    w = compute_class_weights([10, 40, 0], "inverse")
    assert torch.allclose(w, torch.tensor([1.6, 0.4, 0.0]))
    w = compute_class_weights(np.array([10, 40, 0]), "sqrt_inverse")
    assert w[2] == 0 and math.isclose(w[:2].mean().item(), 1.0, rel_tol=1e-6) and w[0] > w[1]
    beta = 0.99
    w = compute_class_weights([10, 40, 0], "effective_number", beta)
    raw = np.array([(1 - beta) / (1 - beta ** 10), (1 - beta) / (1 - beta ** 40)])
    assert np.allclose(w[:2].numpy(), raw / raw.mean(), rtol=1e-6) and w[2] == 0
    with pytest.raises(ValueError):
        compute_class_weights([1, 2], "bogus")


def _loss_cfg(**kw) -> dict:
    cfg = load_config(PROJECT_ROOT / "configs/base.yaml")["loss"]
    cfg.update(kw)
    return cfg


def _batch(species, categories):
    return {"species": torch.tensor(species),
            "category": torch.tensor([CATEGORY_INDEX[c] for c in categories]),
            "presence": torch.tensor([0.0 if c == "pest_free" else 1.0 for c in categories])}


def _out(n, c=3, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"species_logits": torch.randn(n, c, generator=g).requires_grad_(),
            "presence_logit": torch.randn(n, generator=g).requires_grad_(),
            "embedding": torch.randn(n, d, generator=g).requires_grad_()}


MIXED = ([0, -1, 2, -1, 1, 0], ["known", "pest_free", "known", "other", "known", "known"])


def test_species_loss_ignores_masked_samples():
    crit = MultiTaskLoss(_loss_cfg(class_weighting="inverse"), 3, [4, 2, 1], presence_enabled=True,
                         presence_pos_weight=0.5)
    batch = _batch(*MIXED)
    out = _out(6)
    total, parts = crit(out, batch)
    changed = {k: v.detach().clone() for k, v in out.items()}
    changed["species_logits"][[1, 3]] = torch.tensor([[50.0, -9.0, 3.0], [-20.0, 7.0, 1.0]])
    total2, parts2 = crit(changed, batch)
    assert parts2["species"] == parts["species"] and total2.item() == total.item()
    # equals plain weighted CE on the known rows
    known = batch["species"] >= 0
    ref = torch.nn.functional.cross_entropy(out["species_logits"][known], batch["species"][known],
                                            weight=crit.class_weights, label_smoothing=0.1)
    assert math.isclose(parts["species"], ref.item(), rel_tol=1e-6)
    assert set(parts) == {"loss", "presence", "species", "oe", "supcon"}


def test_all_masked_batch_is_exact_zero():
    crit = MultiTaskLoss(_loss_cfg(presence_weight=0.0), 3, [4, 2, 1], presence_enabled=False)
    out = _out(3)
    total, parts = crit(out, _batch([-1, -1, -1], ["pest_free", "other", "pest_free"]))
    assert parts["species"] == 0.0 and parts["loss"] == 0.0 and total.item() == 0.0
    total.backward()  # graph is kept
    assert torch.all(out["species_logits"].grad == 0)


def test_zero_weight_class_batch_is_zero_not_huge():
    """Validation can hold a class with no train images (weight 0); such a batch must not divide by ~0."""
    crit = MultiTaskLoss(_loss_cfg(presence_weight=0.0, class_weighting="inverse"), 3, [10, 5, 0],
                         presence_enabled=False)
    out = _out(4)
    total, parts = crit(out, _batch([2, 2, -1, -1], ["known", "known", "pest_free", "pest_free"]))
    assert parts["species"] == 0.0 and math.isfinite(total.item())
    total.backward()
    assert torch.isfinite(out["species_logits"].grad).all()
    _, mixed = crit(_out(4), _batch([2, 0, 1, -1], ["known", "known", "known", "pest_free"]))
    assert 0 < mixed["species"] < 50


def test_presence_disabled_contributes_nothing():
    crit = MultiTaskLoss(_loss_cfg(), 3, [4, 2, 1], presence_enabled=False)
    out = _out(6)
    total, parts = crit(out, _batch(*MIXED))
    assert parts["presence"] == 0.0
    total.backward()
    assert out["presence_logit"].grad is None
    enabled = MultiTaskLoss(_loss_cfg(), 3, [4, 2, 1], presence_enabled=True, presence_pos_weight=2.0)
    _, parts_on = enabled(_out(6), _batch(*MIXED))
    assert parts_on["presence"] > 0


def test_outlier_exposure_only_on_other():
    crit = MultiTaskLoss(_loss_cfg(outlier_exposure_weight=1.0), 3, [4, 2, 1], presence_enabled=True)
    batch = _batch(*MIXED)
    out = _out(6)
    _, parts = crit(out, batch)
    pest_free_changed = {k: v.detach().clone() for k, v in out.items()}
    pest_free_changed["species_logits"][1] = torch.tensor([30.0, -30.0, 0.0])
    assert crit(pest_free_changed, batch)[1]["oe"] == parts["oe"]
    other_uniform = {k: v.detach().clone() for k, v in out.items()}
    other_uniform["species_logits"][3] = 0.0
    assert math.isclose(crit(other_uniform, batch)[1]["oe"], math.log(3), rel_tol=1e-6)  # minimum: log C
    _, no_other = crit(out, _batch([0, -1, 2, 1, 0, 2], ["known", "pest_free"] + ["known"] * 4))
    assert no_other["oe"] == 0.0


def test_supcon_finite_and_masked():
    labels = torch.tensor([0, 0, 1, 1, -1, 2])
    emb = torch.randn(6, 8, requires_grad=True)
    loss = supcon_loss(emb, labels, 0.1)
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    assert torch.isfinite(emb.grad).all() and torch.all(emb.grad[4] == 0)  # unlabeled sample untouched
    no_pos = supcon_loss(torch.randn(3, 8, requires_grad=True), torch.tensor([0, 1, -1]), 0.1)
    assert no_pos.item() == 0.0 and no_pos.requires_grad
    single = supcon_loss(torch.randn(1, 8, requires_grad=True), torch.tensor([0]), 0.1)
    assert single.item() == 0.0
    crit = MultiTaskLoss(_loss_cfg(supcon={"enabled": True, "weight": 0.5, "temperature": 0.1}), 3, [4, 2, 1],
                         presence_enabled=True)
    total, parts = crit(_out(6), _batch(*MIXED))
    assert math.isfinite(parts["supcon"]) and parts["supcon"] > 0 and torch.isfinite(total)


# ----------------------------------------------------------------------------- optim
@pytest.mark.parametrize("arch", ["vit", "convnext"])
def test_backbone_trainable_fractions(arch):
    model = tiny_model(arch)
    heads = [p for m in model.head_modules() for p in m.parameters()]
    info = set_backbone_trainable(model, 0.0)
    assert info["unfrozen_groups"] == 0 and not any(p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in heads) and info["trainable_params"] == sum(p.numel() for p in heads)
    info = set_backbone_trainable(model, 1.0)
    assert all(p.requires_grad for p in model.parameters()) and info["trainable_params"] == info["total_params"]
    info = set_backbone_trainable(model, 0.5)
    assert 0 < info["unfrozen_groups"] < info["num_groups"]
    first = dict(model.backbone.named_parameters())
    stem = "patch_embed.proj.weight" if arch == "vit" else "stem.0.weight"
    deep = "blocks.1.mlp.fc2.weight" if arch == "vit" else "head.norm.weight"
    assert not first[stem].requires_grad and first[deep].requires_grad
    assert all(p.requires_grad for p in heads)


def test_param_groups_layer_decay():
    model = tiny_model("vit")  # layer groups: [stem, block0, block1 + norm]
    set_backbone_trainable(model, 1.0)
    stage = {"name": "full", "lr": 1e-3, "backbone_lr_mult": 0.1, "layer_decay": 0.5, "weight_decay": 0.05,
             "epochs": 1, "warmup_epochs": 0, "min_lr_ratio": 0.0}
    groups = build_param_groups(model, stage)
    by_param = {id(p): g for g in groups for p in g["params"]}
    assert len(by_param) == sum(len(g["params"]) for g in groups)  # every tensor exactly once
    assert set(by_param) == {id(p) for p in model.parameters()}
    bb = dict(model.backbone.named_parameters())
    lr = lambda name: by_param[id(bb[name])]["lr"]  # noqa: E731
    assert math.isclose(lr("blocks.1.mlp.fc1.weight"), 1e-4) and math.isclose(lr("norm.weight"), 1e-4)
    assert math.isclose(lr("blocks.0.mlp.fc1.weight"), 5e-5)
    assert math.isclose(lr("patch_embed.proj.weight"), 2.5e-5) and math.isclose(lr("cls_token"), 2.5e-5)
    assert by_param[id(model.species_head.weight)]["lr"] == 1e-3
    wd = lambda p: by_param[id(p)]["weight_decay"]  # noqa: E731
    assert wd(bb["cls_token"]) == 0 and wd(bb["blocks.0.norm1.weight"]) == 0 and wd(bb["blocks.0.attn.proj.bias"]) == 0
    assert wd(bb["blocks.0.attn.qkv.weight"]) == 0.05 and wd(model.species_head.weight) == 0.05
    assert wd(model.species_head.bias) == 0
    assert all(g["initial_lr"] == g["lr"] for g in groups)

    # no layer decay: one backbone lr; frozen part or mult 0 -> excluded
    set_backbone_trainable(model, 0.5)
    groups = build_param_groups(model, {**stage, "layer_decay": None})
    names = {id(p) for g in groups for p in g["params"]}
    assert id(bb["patch_embed.proj.weight"]) not in names and id(bb["blocks.1.mlp.fc1.weight"]) in names
    assert {g["lr"] for g in groups if g["name"].startswith("backbone")} == {1e-4}
    groups = build_param_groups(model, {**stage, "backbone_lr_mult": 0.0})
    assert all(g["name"].startswith("heads") for g in groups)


def test_scheduler_shape():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = build_scheduler(opt, {"epochs": 3, "warmup_epochs": 1, "min_lr_ratio": 0.1}, steps_per_epoch=4)
    lrs = []
    for _ in range(12):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[:4] == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert lrs[4] == pytest.approx(1.0) and lrs[-1] == pytest.approx(0.1)
    assert all(a >= b for a, b in zip(lrs[4:], lrs[5:]))
    assert lr_factor(0, 10, 0, 0.0) == 1.0 and lr_factor(100, 10, 0, 0.2) == pytest.approx(0.2)


# ----------------------------------------------------------------------------- trainer
def test_trainer_three_stages(prepared_dir, tmp_path):
    cfg = tiny_cfg("vit", "loss.outlier_exposure_weight=0.1", "loss.supcon.enabled=true",
                   "loss.class_weighting=sqrt_inverse")
    prepared = load_prepared(prepared_dir)
    run = tmp_path / "run"
    trainer = Trainer(cfg, run, prepared)
    assert {s.category for s in trainer.train_samples} == {"known", "pest_free", "other"}
    assert {s.category for s in trainer.val_samples} == {"known", "pest_free", "other"}
    assert trainer.presence_enabled and trainer.pos_weight == pytest.approx(4 / 15)
    trainer._set_train_mode(0.0)
    assert not trainer.model.backbone.training and trainer.model.neck.training
    # the shuffle order must not depend on the worker base-seed draw a new DataLoader iterator makes
    # (made once per session with persistent workers, so a resumed run would otherwise see other batches)
    trainer._reseed_loader(0, 1)
    order = list(trainer.train_loader.sampler)
    trainer._reseed_loader(0, 1)
    torch.empty((), dtype=torch.int64).random_(generator=trainer.train_loader.generator)
    assert list(trainer.train_loader.sampler) == order

    result = trainer.fit()
    assert result["status"] == "completed"
    for name in ("config.yaml", "env.json", "state.json", "class_map.json", "splits.tsv", "train.log",
                 "metrics.jsonl", "metrics.csv", "checkpoints/last.pt", "checkpoints/best_heads.pt",
                 "checkpoints/best_partial.pt", "checkpoints/best_full.pt", "checkpoints/model.pt"):
        assert (run / name).exists(), name
    state = load_json(run / "state.json")
    assert state["status"] == "completed" and state["completed_stages"] == ["heads", "partial", "full"]
    rows = read_rows(run)
    assert [(r["stage"], r["epoch"], r["global_step"]) for r in rows] == [("heads", 1, 2), ("partial", 1, 4),
                                                                          ("full", 1, 6)]
    for key in ("train/loss", "train/supcon", "train/oe", "val/loss", "val/species_acc", "val/species_macro_f1",
                "val/presence_auroc", "val/presence_acc"):
        assert all(math.isfinite(r[key]) for r in rows), key
    env = load_json(run / "env.json")
    assert env["sample_counts"]["test"]["unknown"] == 2 and env["presence_trained"] is True

    model, meta = load_model_checkpoint(run / "checkpoints" / "model.pt")
    assert meta["class_names"] == SPECIES and meta["presence_trained"] is True and meta["stage"] == "full"
    assert meta["split_fingerprint"] == prepared.fingerprint() and len(meta["stage_history"]) == 3
    assert "val/species_macro_f1" in meta["val_metrics"] and meta["run_name"] == "run"
    best = torch.load(run / "checkpoints" / "best_full.pt", weights_only=False)["model_state"]
    assert all(torch.equal(best[k], v) for k, v in model.state_dict().items())
    # the heads stage kept the backbone frozen: its backbone equals the (seeded) initial weights
    seed_everything(cfg["experiment"]["seed"])
    init = build_model(cfg["model"], cfg["data"], 3)[0].state_dict()
    heads = torch.load(run / "checkpoints" / "best_heads.pt", weights_only=False)["model_state"]
    assert all(torch.equal(heads[k], init[k]) for k in init if k.startswith("backbone."))
    assert not torch.equal(heads["species_head.weight"], init["species_head.weight"])
    again = Trainer(cfg, run, prepared).fit()  # completed run: no-op with the same result structure
    assert again["status"] == "completed" and again["model_path"] == result["model_path"]
    assert again["stage_history"] == result["stage_history"] and again["global_step"] == result["global_step"]


def test_interrupt_and_resume_matches_uninterrupted(prepared_dir, tmp_path):
    cfg = tiny_cfg("vit", "train.stages.0.epochs=2")
    prepared = load_prepared(prepared_dir)
    run = tmp_path / "run"

    r1 = Trainer(cfg, run, prepared, max_epochs_this_session=1).fit()
    state = load_json(run / "state.json")
    assert r1["status"] == "running" and state["status"] == "running"
    assert (state["stage_name"], state["epoch_completed"], state["global_step"]) == ("heads", 1, 2)
    assert not (run / "checkpoints" / "model.pt").exists()

    r2 = Trainer(cfg, run, prepared, max_epochs_this_session=2).fit()  # heads epoch 2 + partial epoch 1
    state = load_json(run / "state.json")
    assert r2["status"] == "running" and (state["stage_name"], state["epoch_completed"]) == ("partial", 1)
    assert state["completed_stages"] == ["heads", "partial"]  # partial has a single epoch

    r3 = Trainer(cfg, run, prepared).fit()
    assert r3["status"] == "completed" and r3["global_step"] == 8
    rows = read_rows(run)
    assert [(r["stage"], r["epoch"], r["global_step"]) for r in rows] == [
        ("heads", 1, 2), ("heads", 2, 4), ("partial", 1, 6), ("full", 1, 8)]
    assert [h["epochs_completed"] for h in r3["stage_history"]] == [2, 1, 1]
    assert len(load_json(run / "env.json")["resumed_sessions"]) == 2

    ref = tmp_path / "ref"
    Trainer(cfg, ref, prepared).fit()
    ref_rows = read_rows(ref)
    assert [r["val/loss"] for r in rows] == [r["val/loss"] for r in ref_rows]
    a = torch.load(run / "checkpoints" / "model.pt", weights_only=False)["model_state"]
    b = torch.load(ref / "checkpoints" / "model.pt", weights_only=False)["model_state"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_resume_drops_metrics_rows_after_checkpoint(prepared_dir, tmp_path):
    cfg = tiny_cfg("vit", "train.stages.0.epochs=2", "train.stages.1.epochs=0", "train.stages.2.epochs=0")
    prepared = load_prepared(prepared_dir)
    run = tmp_path / "run"
    Trainer(cfg, run, prepared, max_epochs_this_session=1).fit()
    with open(run / "metrics.jsonl", "a", encoding="utf-8") as f:  # simulate a crash after logging epoch 2
        f.write(json.dumps({"stage": "heads", "stage_index": 0, "epoch": 2, "global_step": 4}) + "\n")
    result = Trainer(cfg, run, prepared).fit()
    assert result["status"] == "completed"
    assert [(r["stage"], r["epoch"]) for r in read_rows(run)] == [("heads", 1), ("heads", 2)]
    assert torch.load(run / "checkpoints" / "model.pt", weights_only=False)["stage"] == "heads"


def test_resume_at_stage_boundary_restores_grad_scaler(prepared_dir, tmp_path):
    """fp16 loss scale carries across stages; a resume between stages must not reset it (CPU GradScaler)."""
    cfg = tiny_cfg("vit", "train.stages.2.epochs=0")
    prepared = load_prepared(prepared_dir)
    run = tmp_path / "run"

    def scaler():
        return torch.amp.GradScaler("cpu", init_scale=4.0, growth_interval=1)  # doubles after every good step

    first = Trainer(cfg, run, prepared, max_epochs_this_session=1)
    first.scaler = scaler()
    first.fit()  # heads stage done (2 steps): scale 16
    assert first.scaler.get_scale() == 16.0
    second = Trainer(cfg, run, prepared, max_epochs_this_session=0)
    second.scaler = scaler()
    assert second.fit()["status"] == "running"  # restores, then stops before the partial stage
    assert second.scaler.get_scale() == 16.0


def test_crash_between_best_and_last_checkpoint_keeps_best_consistent(prepared_dir, tmp_path, monkeypatch):
    """An improved epoch whose last.pt was never written must not leave its weights in best_<stage>.pt: after
    the resume, model.pt holds the weights of the best epoch recorded in last.pt (here epoch 1)."""
    cfg = tiny_cfg("vit", "train.stages.0.epochs=3", "train.stages.1.epochs=0", "train.stages.2.epochs=0",
                   "train.early_stopping_patience=0")
    prepared = load_prepared(prepared_dir)
    run = tmp_path / "run"
    monitor = iter([0.5, 0.6, 0.4, 0.4])  # epochs 1, 2 (crashes before last.pt), redone 2, 3

    def fake_validate(self):
        return {"val/loss": 1.0, "val/species_macro_f1": next(monitor)}

    original_save_last = Trainer._save_last

    def crashing_save_last(self, si, st):
        if st["epoch"] == 2:
            raise OSError("disk full")
        return original_save_last(self, si, st)

    monkeypatch.setattr(Trainer, "_validate", fake_validate)
    monkeypatch.setattr(Trainer, "_save_last", crashing_save_last)
    with pytest.raises(OSError, match="disk full"):
        Trainer(cfg, run, prepared).fit()
    assert (run / "checkpoints" / "best_heads.pt.pending").exists()  # epoch 2 was never recorded as the best
    assert torch.load(run / "checkpoints" / "best_heads.pt", weights_only=False)["epoch"] == 1
    monkeypatch.setattr(Trainer, "_save_last", original_save_last)
    assert Trainer(cfg, run, prepared).fit()["status"] == "completed"
    assert not list((run / "checkpoints").glob("*.pending"))
    state = load_json(run / "state.json")
    best = torch.load(run / "checkpoints" / "best_heads.pt", weights_only=False)
    model = torch.load(run / "checkpoints" / "model.pt", weights_only=False)
    assert state["best"]["heads"]["epoch"] == best["epoch"] == model["epoch"] == 1
    assert all(torch.equal(model["model_state"][k], v) for k, v in best["model_state"].items())


def test_validation_loader_uses_half_the_workers(prepared_dir, tmp_path):
    """Persistent workers stay alive for the whole run, each a full process: validation gets half of them."""
    trainer = Trainer(tiny_cfg("vit", "data.num_workers=4"), tmp_path / "run", load_prepared(prepared_dir))
    assert trainer.train_loader.num_workers == 4 and trainer.val_loader.num_workers == 2
    assert Trainer(tiny_cfg("vit"), tmp_path / "run0", load_prepared(prepared_dir)).val_loader.num_workers == 0


def test_resolve_run_refuses_to_resume_a_run_of_other_data(prepared_dir, tmp_path):
    """The deployment-model command (same experiment name, other prepared folder) must not silently continue a
    paused benchmark run; an explicit --run-dir does resume it with its saved config."""
    from pest_engine.config import ConfigError, save_config
    from pest_engine.training.rundirs import RunSelectionError, resolve_run

    cfg = tiny_cfg("vit", f"experiment.output_root={tmp_path.as_posix()}",
                   f"data.prepared_dir={prepared_dir.as_posix()}")
    paused = tmp_path / f"{today()}_dinov3_vits16"
    save_config(cfg, paused / "config.yaml")
    save_json({"status": "running"}, paused / "state.json")
    other = {**cfg, "data": {**cfg["data"], "prepared_dir": (tmp_path / "all_known").as_posix()}}
    with pytest.raises(RunSelectionError, match="data.prepared_dir") as err:
        resolve_run(other, ["data.prepared_dir=all_known"])
    assert "--new" in str(err.value) and "--run-dir" in str(err.value)
    rd, used = resolve_run(other, [], run_dir=paused)  # explicit: resumed with the saved config
    assert rd == paused and used["data"]["prepared_dir"] == prepared_dir.as_posix()
    rd, used = resolve_run(other, [], new=True)
    assert rd != paused and used is other
    batch = {**cfg, "train": {**cfg["train"], "batch_size": 2}}  # not identity: resumed, saved value used
    assert resolve_run(batch)[1]["train"]["batch_size"] == cfg["train"]["batch_size"]
    assert not issubclass(RunSelectionError, ConfigError)


def test_train_without_prepared_data_leaves_no_run_folder(tmp_path):
    from pest_engine import run_steps

    cfg = tiny_cfg("vit", f"experiment.output_root={(tmp_path / 'runs').as_posix()}",
                   f"data.prepared_dir={(tmp_path / 'missing').as_posix()}")
    for _ in range(2):
        with pytest.raises(FileNotFoundError, match="prepare_data.py"):
            run_steps.train_run(cfg)
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())


def test_convnext_single_stage_channels_last(prepared_dir, tmp_path):
    """Only the middle stage trains (others have 0 epochs): no previous best, model.pt from that stage."""
    cfg = tiny_cfg("convnext", "train.stages.0.epochs=0", "train.stages.2.epochs=0", "train.channels_last=true",
                   "train.grad_accum_steps=2", "train.max_steps_per_epoch=1", "loss.presence_weight=0.0",
                   "train.monitor=val/presence_auroc", "train.tensorboard=true")
    result = Trainer(cfg, tmp_path / "run", load_prepared(prepared_dir)).fit()
    assert result["status"] == "completed"
    try:
        import torch.utils.tensorboard  # noqa: F401
        assert list((tmp_path / "run" / "tensorboard").glob("events.out.tfevents.*"))
    except ImportError:
        pass  # optional dependency
    _, meta = load_model_checkpoint(tmp_path / "run" / "checkpoints" / "model.pt")
    assert meta["stage"] == "partial" and meta["presence_trained"] is False
    assert meta["monitor"]["name"] == "val/loss"  # unavailable monitor -> fallback
    rows = read_rows(tmp_path / "run")
    assert [(r["stage"], r["global_step"]) for r in rows] == [("partial", 1)]  # 2 batches / accum 2


# ----------------------------------------------------------------------------- scripts
def test_train_script_run_dir_selection(tmp_path):
    from pest_engine.training import rundirs as train

    assert train.find_resumable(tmp_path / "missing", "exp") is None
    for name, status in [("2026-01-01_exp", "running"), ("2026-01-01_exp_2", "running"),
                         ("2026-01-02_exp", "completed"), ("2026-01-03_exp_other", "running")]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.yaml").write_text("{}\n", encoding="utf-8")
        save_json({"status": status}, tmp_path / name / "state.json")
    assert train.find_resumable(tmp_path, "exp") == tmp_path / "2026-01-01_exp_2"
    cfg = {"experiment": {"output_root": tmp_path.as_posix(), "name": "exp"}}
    assert train.select_run_dir(cfg) == tmp_path / "2026-01-01_exp_2"
    assert train.select_run_dir(cfg, run_dir=(tmp_path / "x").as_posix()) == tmp_path / "x"
    first = train.new_run_dir(tmp_path, "exp")
    assert first.name == f"{today()}_exp" and train.select_run_dir(cfg, new=True) == first
    first.mkdir()  # an empty folder (left by a start that failed before training) is reused
    assert train.new_run_dir(tmp_path, "exp") == first
    (first / "train.log").write_text("x", encoding="utf-8")
    assert train.new_run_dir(tmp_path, "exp").name == f"{today()}_exp_2"


def test_train_script_interrupt_then_resume(prepared_dir, tmp_path):
    runs = tmp_path / "runs"
    sets = tiny_sets("vit") + [f"data.prepared_dir={prepared_dir.as_posix()}", f"experiment.output_root={runs.as_posix()}"]
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "train.py"), "--config",
           str(PROJECT_ROOT / "configs" / "dinov3_vits16.yaml"), *[a for s in sets for a in ("--set", s)]]
    first = subprocess.run(cmd + ["--max-epochs-this-session", "1"], capture_output=True, text=True, timeout=300)
    assert first.returncode == 0, first.stderr[-3000:]
    run_dirs = list(runs.iterdir())
    assert [d.name for d in run_dirs] == [f"{today()}_dinov3_vits16"]
    assert load_json(run_dirs[0] / "state.json")["status"] == "running"
    second = subprocess.run(cmd, capture_output=True, text=True, timeout=300)  # resumes the same folder
    assert second.returncode == 0, second.stderr[-3000:]
    assert "ignoring --set" in second.stdout + second.stderr
    assert list(runs.iterdir()) == run_dirs and load_json(run_dirs[0] / "state.json")["status"] == "completed"
    assert [r["stage"] for r in read_rows(run_dirs[0])] == ["heads", "partial", "full"]


@pytest.mark.parametrize("arch", ["vit", "convnext"])
def test_verify_compare_official_plumbing(arch, monkeypatch):
    """The gated official model is replaced by a stand-in built on the timm backbone itself."""
    transformers = pytest.importorskip("transformers")
    verify = load_script("verify_checkpoints")
    cfg = tiny_cfg(arch)
    backbone = build_model(cfg["model"], cfg["data"], 3)[0].backbone.eval()

    class StandIn(torch.nn.Module):
        def forward(self, pixel_values):
            tokens = backbone.forward_features(pixel_values)
            pooled = backbone(pixel_values) + 0.01
            return SimpleNamespace(last_hidden_state=tokens, pooler_output=pooled)

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", classmethod(lambda cls, repo, **kw: StandIn()))
    res = verify.compare_official(backbone, cfg["model"]["backbone"], verify.probe_batch(64))
    assert "skipped" not in res and res["cosine_min"] > 0.99
    assert (res["max_abs_diff"] < 1e-6) if arch == "vit" else math.isclose(res["max_abs_diff"], 0.01, rel_tol=1e-3)
    assert verify.compare_official(backbone, {"name": "x", "official_repo": None}, None)["skipped"]

    class Broken(torch.nn.Module):
        def forward(self, pixel_values):
            raise RuntimeError("unexpected input")

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", classmethod(lambda cls, repo, **kw: Broken()))
    res = verify.compare_official(backbone, cfg["model"]["backbone"], verify.probe_batch(64))  # must not raise
    assert "unexpected input" in res["error"] and "cosine_min" not in res
