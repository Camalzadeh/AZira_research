"""Multi-stage fine-tuning with best / last checkpoints, early stopping and automatic resume.

Stages (config `train.stages`) run in order, e.g. heads only -> partial backbone -> full backbone.
Each stage gets a fresh optimizer + schedule and starts from the previous stage's best (or last)
weights. After every epoch `checkpoints/last.pt` holds the complete training state (model,
optimizer, scheduler, scaler, counters, RNG states); a new Trainer on the same run folder continues
from there unless `state.json` says the run is completed. The data order of an epoch depends only
on (seed, stage, epoch), so a resumed run sees the same batches as an uninterrupted one (augmentation
randomness inside persistent DataLoader workers is the one thing not restored bit-exactly).

Run folder: config.yaml env.json state.json class_map.json splits.tsv train.log metrics.jsonl
metrics.csv checkpoints/{last.pt, best_<stage>.pt, model.pt}. An improved epoch's best checkpoint is
first written as best_<stage>.pt.pending and only renamed after last.pt (which records it as the best
epoch) is saved, so best_<stage>.pt always matches the best-epoch record a resume restores.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import RandomSampler

from ..config import save_config
from ..data.dataset import make_loader
from ..data.manifest import EXCLUDED, PreparedData, write_splits_tsv
from ..data.transforms import build_eval_transform, build_train_transform
from ..models.recognizer import build_model, save_model_checkpoint
from ..utils import (amp_settings, environment_info, get_logger, load_json, now_iso, resolve_device, save_json,
                     seed_everything, setup_logging)
from .losses import MultiTaskLoss
from .optim import build_optimizer, build_scheduler, set_backbone_trainable

log = get_logger("trainer")


def _effective_fraction(stage: dict) -> float:
    """Backbone fraction actually trained: 0 when the backbone learning rate multiplier is 0."""
    if not float(stage.get("backbone_lr_mult") or 0.0):
        return 0.0
    return float(stage.get("backbone_trainable_fraction") or 0.0)

TRAIN_CATEGORIES = ("known", "pest_free", "other")  # 'unknown' is never trained on
STATE_FORMAT = "pest_engine.train_state.v1"
_LABEL_KEYS = ("presence", "species", "category")
PENDING_SUFFIX = ".pending"  # best_<stage>.pt.pending: best checkpoint not yet recorded in last.pt
GPU_MEMORY_WARN_FRACTION = 0.9


def _rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available() and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["cuda"])


class Trainer:
    def __init__(self, cfg: dict, run_dir: str | Path, prepared: PreparedData,
                 max_epochs_this_session: int | None = None):
        self.cfg = copy.deepcopy(cfg)
        self.tc = self.cfg["train"]
        self.stages = list(self.tc["stages"])
        names = [s["name"] for s in self.stages]
        if not self.stages or len(set(names)) != len(names) or sum(int(s["epochs"]) for s in self.stages) <= 0:
            raise ValueError(f"train.stages needs unique names and at least one epoch in total, got {names}")
        self.run_dir = Path(run_dir)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        setup_logging(self.run_dir / "train.log")
        self.prepared = prepared
        self.max_epochs_this_session = max_epochs_this_session
        self.seed = int(self.cfg["experiment"]["seed"])
        seed_everything(self.seed, bool(self.cfg["experiment"].get("deterministic")))
        self.device = resolve_device(self.tc.get("device", "auto"))

        # Data: unknown species are never used for training or model selection.
        self.train_samples = prepared.select("train", TRAIN_CATEGORIES)
        self.val_samples = prepared.select("val", TRAIN_CATEGORIES)
        if not any(s.category == "known" for s in self.train_samples):
            raise ValueError("No known-species samples in the train split")
        if not self.val_samples:
            raise ValueError("No validation samples (split val); cannot select checkpoints")
        self.class_names = prepared.species_names
        self.fingerprint = prepared.fingerprint()

        # Model.
        self.model, info = build_model(self.cfg["model"], self.cfg["data"], prepared.num_species, load_weights=True)
        self.backbone_info, self.data_config = info["backbone"], info["data_config"]
        self.channels_last = bool(self.tc.get("channels_last"))
        self.model.to(self.device)
        if self.channels_last:
            self.model.to(memory_format=torch.channels_last)

        # Loss: the presence head is only trained when train has both presence labels.
        lc = self.cfg["loss"]
        n_pos = sum(s.presence == 1 for s in self.train_samples)
        n_neg = len(self.train_samples) - n_pos
        self.presence_enabled = float(lc.get("presence_weight") or 0.0) > 0 and n_pos > 0 and n_neg > 0
        pos_weight = lc.get("presence_pos_weight", "auto")
        self.pos_weight = None
        if self.presence_enabled:
            self.pos_weight = n_neg / n_pos if pos_weight == "auto" else (1.0 if pos_weight is None else float(pos_weight))
        elif float(lc.get("presence_weight") or 0.0) > 0:
            log.warning("Presence head NOT trained: train split has no pest-free images (presence_trained=False)")
        self.species_counts = np.bincount([s.species_idx for s in self.train_samples if s.category == "known"],
                                          minlength=prepared.num_species)
        self.criterion = MultiTaskLoss(lc, prepared.num_species, self.species_counts, self.presence_enabled,
                                       self.pos_weight).to(self.device)

        self._build_loaders(prepared)

        # Optimisation settings.
        self.use_amp, self.amp_dtype = amp_settings(self.device, bool(self.tc.get("amp")), self.tc.get("amp_dtype") or "auto")
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.use_amp and self.amp_dtype == torch.float16)
        self.accum = max(1, int(self.tc.get("grad_accum_steps") or 1))
        self.grad_clip = float(self.tc.get("grad_clip_norm") or 0.0)
        self.log_every = int(self.tc.get("log_every_steps") or 0)
        n_batches = len(self.train_loader)
        if self.tc.get("max_steps_per_epoch"):
            n_batches = min(n_batches, int(self.tc["max_steps_per_epoch"]) * self.accum)
        self.batches_per_epoch = n_batches
        self.steps_per_epoch = math.ceil(n_batches / self.accum)
        self.monitor = self.tc.get("monitor") or "val/loss"
        self.monitor_mode = self.tc.get("monitor_mode") or "min"

        # Progress (restored on resume).
        self.global_step = 0
        self.best: dict[str, dict] = {}          # stage name -> best epoch record
        self.stage_history: list[dict] = []      # one record per finished stage
        self.session_epochs = 0
        self.optimizer = self.scheduler = self.tb = None
        self._pending_best: tuple[Path, Path] | None = None  # (best_<stage>.pt.pending, best_<stage>.pt)
        self._gpu_budget_mib = self._gpu_memory_budget()
        self._gpu_warned = False

    def _build_loaders(self, prepared: PreparedData) -> None:
        """Train loader (augmentation, shuffled) and validation loader. Every DataLoader worker is a separate
        process holding its own torch (spawned on Windows), and persistent workers stay alive for the whole
        run: validation, which only decodes and resizes, gets half of data.num_workers."""
        dc = self.cfg["data"]
        bs = int(self.tc["batch_size"])
        nw = int(dc.get("num_workers") or 0)
        common = dict(seed=self.seed, pin_memory=bool(dc.get("pin_memory")) and self.device.type == "cuda",
                      persistent_workers=bool(dc.get("persistent_workers")))
        self.train_loader = make_loader(self.train_samples, prepared.image_roots,
                                        build_train_transform(self.data_config, dc["augment"]), bs, shuffle=True,
                                        sampler_mode=dc.get("sampler") or "none",
                                        drop_last=len(self.train_samples) >= bs, num_workers=nw, **common)
        # The DataLoader draws its workers' base seed from loader.generator only when it creates an iterator
        # (every epoch, but only once per session with persistent workers). A shuffle sampler sharing that
        # generator would therefore see a different permutation after a resume; give it its own.
        sampler = self.train_loader.sampler
        if isinstance(sampler, RandomSampler) and sampler.generator is self.train_loader.generator:
            sampler.generator = torch.Generator()
        self.val_loader = make_loader(self.val_samples, prepared.image_roots, build_eval_transform(self.data_config),
                                      int(self.tc["eval_batch_size"]), shuffle=False,
                                      num_workers=max(1, nw // 2) if nw > 0 else 0, **common)

    def _gpu_memory_budget(self) -> float | None:
        """MiB this process can use on its GPU (free at start + already reserved by it); None on the CPU."""
        if self.device.type != "cuda":
            return None
        free, _ = torch.cuda.mem_get_info(self.device)
        return (free + torch.cuda.memory_reserved(self.device)) / 2**20

    def _gpu_memory(self) -> dict:
        """Peak reserved GPU memory of the epoch; warns once when it nears what was free at start (on Windows
        the driver may then silently spill to system memory instead of raising out-of-memory)."""
        if self._gpu_budget_mib is None:
            return {}
        peak = torch.cuda.max_memory_reserved(self.device) / 2**20
        torch.cuda.reset_peak_memory_stats(self.device)
        if peak > GPU_MEMORY_WARN_FRACTION * self._gpu_budget_mib and not self._gpu_warned:
            self._gpu_warned = True
            log.warning("Peak reserved GPU memory %.0f MiB is close to the %.0f MiB that were available at start: "
                        "training may slow down a lot (system-memory fallback) or fail; lower train.batch_size or "
                        "set model.backbone.grad_checkpointing=true", peak, self._gpu_budget_mib)
        return {"gpu/max_reserved_mib": peak}

    # ------------------------------------------------------------------ public
    def fit(self) -> dict:
        state = load_json(self.run_dir / "state.json") if (self.run_dir / "state.json").exists() else {}
        if state.get("status") == "completed":
            log.info("Run %s is already completed; nothing to do", self.run_dir)
            self.global_step = int(state.get("global_step") or 0)
            self.best, self.stage_history = state.get("best") or {}, state.get("stage_history") or []
            return self._summary("completed")
        last = self.ckpt_dir / "last.pt"
        resume = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else None
        if resume is None:  # files left by an attempt that crashed before its first checkpoint
            for name in ("metrics.jsonl", "metrics.csv"):
                (self.run_dir / name).unlink(missing_ok=True)
            for pending in self.ckpt_dir.glob(f"best_*.pt{PENDING_SUFFIX}"):
                pending.unlink()
        self._write_run_files(resumed=resume is not None)
        self._open_tensorboard()
        start, stage_resume = (0, None) if resume is None else self._restore(resume)
        try:
            for si in range(start, len(self.stages)):
                if self._budget_exhausted() or not self._run_stage(si, stage_resume if si == start else None):
                    return self._summary("running")
            return self._finish()
        finally:
            if self.tb is not None:
                self.tb.close()

    # ------------------------------------------------------------------ stages
    def _run_stage(self, si: int, resume: dict | None) -> bool:
        """Train one stage; returns False if the session budget stopped it early."""
        stage = self.stages[si]
        name, epochs = stage["name"], int(stage["epochs"])
        if epochs <= 0:
            log.info("Stage '%s': 0 epochs, skipped", name)
            return True
        if resume is None and si > 0:
            self._init_from_previous(si)
        if float(stage.get("backbone_trainable_fraction") or 0.0) > 0 and not float(stage.get("backbone_lr_mult") or 0.0):
            log.warning("Stage '%s': backbone_trainable_fraction > 0 but backbone_lr_mult is 0; "
                        "the backbone stays frozen", name)
        trainable = set_backbone_trainable(self.model, _effective_fraction(stage))
        self.optimizer = build_optimizer(self.model, stage)
        self.scheduler = build_scheduler(self.optimizer, stage, self.steps_per_epoch)
        if resume is not None:  # the scaler state is restored by _restore (it also spans stage boundaries)
            self.optimizer.load_state_dict(resume["optimizer_state"])
            self.scheduler.load_state_dict(resume["scheduler_state"])
            st = {k: resume[k] for k in ("epoch", "best_value", "best_epoch", "bad_epochs", "early_stopped")}
        else:
            st = {"epoch": 0, "best_value": None, "best_epoch": None, "bad_epochs": 0, "early_stopped": False}
        log.info("Stage %d/%d '%s': %d epochs x %d steps, backbone groups %d/%d unfrozen, trainable params %d/%d%s",
                 si + 1, len(self.stages), name, epochs, self.steps_per_epoch, trainable["unfrozen_groups"],
                 trainable["num_groups"], trainable["trainable_params"], trainable["total_params"],
                 f", resuming after epoch {st['epoch']}" if resume is not None else "")
        for g in self.optimizer.param_groups:
            log.info("  param group %-22s lr %.3g wd %.3g (%d tensors)", g["name"], g["initial_lr"],
                     g["weight_decay"], len(g["params"]))

        while st["epoch"] < epochs and not st["early_stopped"]:
            if self._budget_exhausted():
                return False
            t0 = time.time()
            train_m = self._train_epoch(si, stage, st["epoch"])
            val_m = self._validate()
            st["epoch"] += 1
            self.session_epochs += 1
            self._end_epoch(si, st, trainable, {**train_m, **val_m, **self._gpu_memory(),
                                                "time/epoch_s": time.time() - t0})
        return True

    def _end_epoch(self, si: int, st: dict, trainable: dict, metrics: dict) -> None:
        stage = self.stages[si]
        name = stage["name"]
        value = self._monitor_value(metrics)
        best = st["best_value"]
        delta = float(self.tc.get("early_stopping_min_delta") or 0.0)
        improved = (best is None or not math.isfinite(best)
                    or (value > best + delta if self.monitor_mode == "max" else value < best - delta))
        if improved:
            st.update(best_value=value, best_epoch=st["epoch"], bad_epochs=0)
            self._save_best(si, st["epoch"], value, metrics)
        else:
            st["bad_epochs"] += 1
            patience = int(self.tc.get("early_stopping_patience") or 0)
            if patience and st["bad_epochs"] >= patience:
                st["early_stopped"] = True
                log.info("Early stopping stage '%s' after epoch %d (no %s improvement for %d epochs)",
                         name, st["epoch"], self.monitor, patience)
        log.info("[%s] epoch %d/%d  train/loss %.4f  val/loss %.4f  %s %.4f%s  (%.0f s)", name, st["epoch"],
                 int(stage["epochs"]), metrics["train/loss"], metrics["val/loss"], self.monitor, value,
                 " *best*" if improved else "", metrics["time/epoch_s"])
        done = st["epoch"] >= int(stage["epochs"]) or st["early_stopped"]
        if done:
            self.stage_history.append({
                "name": name, "index": si, "epochs_completed": st["epoch"], "early_stopped": st["early_stopped"],
                "best_epoch": st["best_epoch"], "best_value": st["best_value"], "monitor": self.monitor,
                "backbone_trainable_fraction": float(stage.get("backbone_trainable_fraction") or 0.0),
                "trainable": trainable, "end_global_step": self.global_step})
        self._append_metrics({"stage": name, "stage_index": si, "epoch": st["epoch"], "global_step": self.global_step,
                              **metrics, "monitor": value, "improved": improved, "timestamp": now_iso()})
        self._save_last(si, st)
        if self._pending_best is not None:  # last.pt now records this epoch as the best: publish its weights
            os.replace(*self._pending_best)
            self._pending_best = None
        self._write_state("running", si, st["epoch"])

    def _init_from_previous(self, si: int) -> None:
        prev = next((self.stages[j]["name"] for j in range(si - 1, -1, -1) if self.stages[j]["name"] in self.best), None)
        if self.tc.get("init_from_previous", "best") == "best" and prev is not None:
            ckpt = torch.load(self.ckpt_dir / f"best_{prev}.pt", map_location="cpu", weights_only=False)
            self.model.load_state_dict(ckpt["model_state"])
            log.info("Stage '%s' starts from best_%s.pt (epoch %s)", self.stages[si]["name"], prev, ckpt.get("epoch"))
        else:
            log.info("Stage '%s' starts from the current (last) weights", self.stages[si]["name"])

    def _budget_exhausted(self) -> bool:
        if self.max_epochs_this_session is not None and self.session_epochs >= self.max_epochs_this_session:
            log.info("Stopping after %d epoch(s) this session; run again to resume", self.session_epochs)
            return True
        return False

    # ------------------------------------------------------------------ epochs
    def _set_train_mode(self, fraction: float) -> None:
        """Heads train mode; a fully frozen backbone stays in eval mode (no drop-path, fixed features)."""
        self.model.train()
        if fraction <= 0:
            self.model.backbone.eval()

    def _reseed_loader(self, si: int, epoch: int) -> None:
        """Data order depends only on (seed, stage, epoch) so that resumed runs see the same batches."""
        seed = self.seed + 1000 * si + epoch
        self.train_loader.generator.manual_seed(seed)
        sampler_gen = getattr(self.train_loader.sampler, "generator", None)
        if sampler_gen is not None:
            sampler_gen.manual_seed(seed)

    def _forward(self, batch: dict) -> tuple[dict, dict]:
        x = batch["image"].to(self.device, non_blocking=True)
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        labels = {k: batch[k].to(self.device, non_blocking=True) for k in _LABEL_KEYS}
        with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            out = self.model(x)
        return out, labels  # the loss casts to float32 itself (computed outside autocast)

    def _train_epoch(self, si: int, stage: dict, epoch: int) -> dict:
        self._set_train_mode(_effective_fraction(stage))
        self._reseed_loader(si, epoch)
        params = [p for g in self.optimizer.param_groups for p in g["params"]]
        sums, n_seen, t0 = defaultdict(float), 0, time.time()
        self.optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(self.train_loader):
            if i >= self.batches_per_epoch:
                break
            out, labels = self._forward(batch)
            loss, parts = self.criterion(out, labels)
            if not math.isfinite(parts["loss"]) and not self.scaler.is_enabled():
                raise FloatingPointError(f"Non-finite training loss at global step {self.global_step}: {parts}")
            self.scaler.scale(loss / self.accum).backward()
            bs = int(labels["species"].shape[0])
            n_seen += bs
            for k, v in parts.items():
                sums[k] += v * bs
            if (i + 1) % self.accum == 0 or i + 1 == self.batches_per_epoch:
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(params, self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.global_step += 1
                if self.log_every and self.global_step % self.log_every == 0:
                    lr = self.optimizer.param_groups[0]["lr"]
                    avg = {k: v / n_seen for k, v in sums.items()}  # running epoch averages
                    log.info("  step %d (%d/%d)  loss %.4f  %s  lr %.3g  %.1f img/s", self.global_step, i + 1,
                             self.batches_per_epoch, avg["loss"],
                             " ".join(f"{k} {v:.3f}" for k, v in avg.items() if k != "loss"), lr,
                             n_seen / max(time.time() - t0, 1e-9))
                    if self.tb is not None:
                        self.tb.add_scalar("step/loss", parts["loss"], self.global_step)
                        self.tb.add_scalar("step/lr", lr, self.global_step)
        elapsed = time.time() - t0
        metrics = {f"train/{k}": v / max(n_seen, 1) for k, v in sums.items()}
        metrics.update({"train/lr": self.optimizer.param_groups[0]["lr"], "train/images": n_seen,
                        "train/images_per_s": n_seen / max(elapsed, 1e-9)})
        return metrics

    @torch.no_grad()
    def _validate(self) -> dict:
        # imported here: spawned DataLoader workers re-import the training script, which should stay light
        from sklearn.metrics import f1_score, roc_auc_score

        self.model.eval()
        sums, n = defaultdict(float), 0
        logits, presence_logit, species, presence = [], [], [], []
        for batch in self.val_loader:
            out, labels = self._forward(batch)
            _, parts = self.criterion(out, labels)
            bs = int(labels["species"].shape[0])
            n += bs
            for k, v in parts.items():
                sums[k] += v * bs
            logits.append(out["species_logits"].float().cpu())
            presence_logit.append(out["presence_logit"].float().cpu())
            species.append(batch["species"])
            presence.append(batch["presence"])
        metrics = {f"val/{k}": v / max(n, 1) for k, v in sums.items()}
        logits, species = torch.cat(logits).numpy(), torch.cat(species).numpy()
        known = species >= 0
        if known.any():
            y, pred = species[known], logits[known].argmax(1)
            metrics["val/species_acc"] = float((pred == y).mean())
            metrics["val/species_macro_f1"] = float(f1_score(y, pred, labels=np.unique(y), average="macro",
                                                             zero_division=0))
        presence, presence_logit = torch.cat(presence).numpy(), torch.cat(presence_logit).numpy()
        if self.presence_enabled and len(np.unique(presence)) == 2:
            metrics["val/presence_auroc"] = float(roc_auc_score(presence, presence_logit))
            metrics["val/presence_acc"] = float(((presence_logit > 0) == (presence > 0.5)).mean())
        return metrics

    def _monitor_value(self, metrics: dict) -> float:
        value = metrics.get(self.monitor)
        if value is None or not math.isfinite(float(value)):
            if self.monitor != "val/loss":
                log.warning("Monitor '%s' is not available; falling back to val/loss (min)", self.monitor)
                self.monitor, self.monitor_mode = "val/loss", "min"
            value = metrics["val/loss"]
        return float(value)

    # ------------------------------------------------------------------ persistence
    def _base_meta(self) -> dict:
        return {"model_cfg": copy.deepcopy(self.cfg["model"]), "data_config": dict(self.data_config),
                "class_names": list(self.class_names), "presence_trained": self.presence_enabled,
                "backbone_info": copy.deepcopy(self.backbone_info), "split_fingerprint": self.fingerprint,
                "prepared_dir": str(self.prepared.root), "run_name": self.run_dir.name}

    def _save_best(self, si: int, epoch: int, value: float, metrics: dict) -> None:
        """Write the best checkpoint as best_<stage>.pt.pending; _end_epoch renames it once last.pt records
        this epoch as the best (a crash in between must not leave weights that disagree with that record)."""
        name = self.stages[si]["name"]
        val_metrics = {k: v for k, v in metrics.items() if k.startswith("val/")}
        path = self.ckpt_dir / f"best_{name}.pt"
        pending = path.with_name(path.name + PENDING_SUFFIX)
        monitor = {"name": self.monitor, "mode": self.monitor_mode, "value": value}
        save_model_checkpoint(pending, self.model, {**self._base_meta(), "stage": name, "stage_index": si,
                                                    "epoch": epoch, "global_step": self.global_step,
                                                    "val_metrics": val_metrics, "monitor": monitor})
        self._pending_best = (pending, path)
        self.best[name] = {**monitor, "epoch": epoch, "path": str(path.relative_to(self.run_dir).as_posix()),
                           "val_metrics": val_metrics}

    def _settle_pending_best(self) -> None:
        """After a crash: a pending best checkpoint whose epoch last.pt records as the stage's best is
        published, any other one (epoch not recorded, unreadable) is discarded."""
        for pending in sorted(self.ckpt_dir.glob(f"best_*.pt{PENDING_SUFFIX}")):
            final = pending.with_name(pending.name[: -len(PENDING_SUFFIX)])
            stage = final.stem[len("best_"):]
            try:
                epoch = torch.load(pending, map_location="cpu", weights_only=False).get("epoch")
            except Exception:  # noqa: BLE001 - a half-written file is simply discarded
                epoch = None
            record = self.best.get(stage)
            if record is not None and epoch is not None and record.get("epoch") == epoch:
                os.replace(pending, final)
                log.info("Published %s (epoch %s, recorded as the best in last.pt)", final.name, epoch)
            else:
                pending.unlink()
                log.info("Discarded %s (epoch %s is not the best epoch recorded in last.pt)", pending.name, epoch)

    def _save_last(self, si: int, st: dict) -> None:
        state = {
            "format": STATE_FORMAT, "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(), "scheduler_state": self.scheduler.state_dict(),
            "scaler_state": self.scaler.state_dict(), "stage_index": si, "stage_name": self.stages[si]["name"],
            **{k: st[k] for k in ("epoch", "best_value", "best_epoch", "bad_epochs", "early_stopped")},
            "global_step": self.global_step, "monitor": {"name": self.monitor, "mode": self.monitor_mode},
            "best_by_stage": self.best, "stage_history": self.stage_history,
            "split_fingerprint": self.fingerprint, "class_names": self.class_names, "rng": _rng_state(),
        }
        path = self.ckpt_dir / "last.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)

    def _restore(self, ckpt: dict) -> tuple[int, dict | None]:
        """Load last.pt; returns (stage index to run next, stage resume state or None for a fresh stage)."""
        if ckpt.get("format") != STATE_FORMAT:
            raise ValueError(f"{self.ckpt_dir / 'last.pt'} is not a {STATE_FORMAT} checkpoint")
        if ckpt["split_fingerprint"] != self.fingerprint or ckpt["class_names"] != self.class_names:
            raise RuntimeError("The prepared data (split fingerprint / class names) changed since this run started; "
                               "start a new run instead of resuming")
        si = int(ckpt["stage_index"])
        if si >= len(self.stages) or self.stages[si]["name"] != ckpt["stage_name"]:
            raise RuntimeError(f"Stage list changed since the run started (checkpoint stage '{ckpt['stage_name']}')")
        self.model.load_state_dict(ckpt["model_state"])
        if ckpt.get("scaler_state") and self.scaler.is_enabled():  # fp16 loss scale carries across stages
            self.scaler.load_state_dict(ckpt["scaler_state"])
        self.global_step = int(ckpt["global_step"])
        self.best, self.stage_history = ckpt["best_by_stage"], ckpt["stage_history"]
        self._settle_pending_best()
        self.monitor, self.monitor_mode = ckpt["monitor"]["name"], ckpt["monitor"]["mode"]
        self._truncate_metrics(si, int(ckpt["epoch"]))
        _set_rng_state(ckpt["rng"])
        stage_done = ckpt["early_stopped"] or ckpt["epoch"] >= int(self.stages[si]["epochs"])
        log.info("Resuming %s: stage '%s' epoch %d completed, global step %d", self.run_dir.name,
                 ckpt["stage_name"], ckpt["epoch"], self.global_step)
        return (si + 1, None) if stage_done else (si, ckpt)

    def _write_state(self, status: str, si: int, epoch: int) -> None:
        save_json({"status": status, "stage_index": si, "stage_name": self.stages[si]["name"],
                   "epoch_completed": epoch, "global_step": self.global_step,
                   "completed_stages": [h["name"] for h in self.stage_history],
                   "stage_history": self.stage_history, "best": self.best, "monitor": {"name": self.monitor, "mode": self.monitor_mode},
                   "updated": now_iso()}, self.run_dir / "state.json")

    def _write_run_files(self, resumed: bool) -> None:
        env_path = self.run_dir / "env.json"
        if resumed and env_path.exists():
            env = load_json(env_path)
            env.setdefault("resumed_sessions", []).append(environment_info())
            save_json(env, env_path)
            return
        save_config(self.cfg, self.run_dir / "config.yaml")
        counts: dict[str, Counter] = defaultdict(Counter)
        for s in self.prepared.samples:
            counts[s.split][s.category] += 1
        save_json({
            **environment_info(), "device": str(self.device),
            "amp": {"enabled": self.use_amp, "dtype": str(self.amp_dtype).replace("torch.", ""),
                    "grad_scaler": self.scaler.is_enabled()},
            "backbone": self.backbone_info, "data_config": self.data_config,
            "prepared_dir": str(self.prepared.root), "split_fingerprint": self.fingerprint,
            "sample_counts": {k: dict(v) for k, v in counts.items() if k != EXCLUDED},
            "excluded": sum(counts[EXCLUDED].values()),
            "train_samples": len(self.train_samples), "val_samples": len(self.val_samples),
            "species_train_counts": dict(zip(self.class_names, self.species_counts.tolist())),
            "presence_trained": self.presence_enabled, "presence_pos_weight": self.pos_weight,
            "batches_per_epoch": self.batches_per_epoch, "steps_per_epoch": self.steps_per_epoch,
        }, env_path)
        for name in ("class_map.json", "splits.tsv"):
            src = self.prepared.root / name
            if src.exists():
                shutil.copy2(src, self.run_dir / name)
        if not (self.run_dir / "class_map.json").exists():
            save_json(self.prepared.class_map, self.run_dir / "class_map.json")
        if not (self.run_dir / "splits.tsv").exists():
            write_splits_tsv(self.prepared.samples, self.class_names, self.run_dir / "splits.tsv")

    def _open_tensorboard(self) -> None:
        if not self.tc.get("tensorboard"):
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as exc:
            log.warning("train.tensorboard is true but TensorBoard is not installed (%s); skipping", exc)
            return
        self.tb = SummaryWriter(str(self.run_dir / "tensorboard"))

    # ------------------------------------------------------------------ metrics files
    def _read_metrics(self) -> list[dict]:
        path = self.run_dir / "metrics.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _write_metrics(self, rows: list[dict]) -> None:
        with open(self.run_dir / "metrics.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        columns = list(dict.fromkeys(k for r in rows for k in r))
        with open(self.run_dir / "metrics.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=columns)
            w.writeheader()
            w.writerows(rows)

    def _append_metrics(self, row: dict) -> None:
        with open(self.run_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        self._write_metrics(self._read_metrics())  # csv columns = union over all rows
        if self.tb is not None:
            for k, v in row.items():
                if "/" in k and isinstance(v, (int, float)):
                    self.tb.add_scalar(k, v, self.global_step)

    def _truncate_metrics(self, si: int, epoch: int) -> None:
        """Drop rows written after the restored checkpoint (crash between metrics and last.pt)."""
        rows = self._read_metrics()
        keep = [r for r in rows if (r["stage_index"], r["epoch"]) <= (si, epoch)]
        if len(keep) != len(rows):
            self._write_metrics(keep)

    # ------------------------------------------------------------------ finish
    def _summary(self, status: str) -> dict:
        model_path = self.ckpt_dir / "model.pt"
        return {"status": status, "run_dir": str(self.run_dir),
                "model_path": str(model_path) if status == "completed" else None,
                "global_step": self.global_step, "stage_history": self.stage_history, "best": self.best}

    def _finish(self) -> dict:
        """model.pt = best checkpoint of the last stage that trained."""
        final = next(s["name"] for s in reversed(self.stages) if s["name"] in self.best)
        best = self.best[final]
        ckpt = torch.load(self.run_dir / best["path"], map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        save_model_checkpoint(self.ckpt_dir / "model.pt", self.model, {
            **self._base_meta(), "stage": final, "epoch": best["epoch"], "val_metrics": best["val_metrics"],
            "monitor": {k: best[k] for k in ("name", "mode", "value")}, "stage_history": self.stage_history,
            "best_by_stage": {k: {kk: vv for kk, vv in v.items() if kk != "val_metrics"} for k, v in self.best.items()},
        })
        last = self.stage_history[-1]
        self._write_state("completed", last["index"], last["epochs_completed"])
        log.info("Training completed: checkpoints/model.pt = best_%s.pt (epoch %d, %s = %.4f)", final,
                 best["epoch"], best["name"], best["value"])
        return self._summary("completed")
