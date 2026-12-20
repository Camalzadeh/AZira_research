"""Phase 2: contrastive fine-tuning of the image tower against the species text embeddings.

The text tower stays frozen, so the text bank of every species (including text-only species that
have no photos) keeps its meaning; only the image side is pulled towards the right species text:

    loss = cross_entropy(logit_scale * z @ T_known^T, species)      T_known = text bank rows of known species

Only the last `trainable_fraction` of the visual transformer blocks (+ final norm / projection)
are trained. Early stopping on val zero-shot top-1 of the known species. Output: a checkpoint
{"visual": state_dict, ...} for encoder.visual_checkpoint; build a NEW hybrid run with it.
Held-out species never enter: they are not in class_map["species"] and their photos are not "known".
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..config import resolve_path, save_config
from ..data.dataset import make_loader
from ..data.transforms import build_eval_transform, build_train_transform
from ..utils import amp_settings, get_logger, now_iso, resolve_device, save_json, seed_everything
from .encoder import load_encoder
from .knowledge import build_universe, read_knowledge, text_bank

log = get_logger("hybrid.finetune")


def visual_blocks(visual: torch.nn.Module) -> list[torch.nn.Module]:
    """Transformer blocks of an open_clip VisionTransformer (or timm trunk)."""
    if hasattr(visual, "transformer") and hasattr(visual.transformer, "resblocks"):
        return list(visual.transformer.resblocks)
    if hasattr(visual, "trunk") and hasattr(visual.trunk, "blocks"):
        return list(visual.trunk.blocks)
    raise ValueError(f"Unsupported image tower {type(visual).__name__}: cannot find its transformer blocks")


def set_trainable(visual: torch.nn.Module, fraction: float) -> int:
    for p in visual.parameters():
        p.requires_grad_(False)
    blocks = visual_blocks(visual)
    n = max(1, int(math.ceil(len(blocks) * float(fraction))))
    for b in blocks[-n:]:
        for p in b.parameters():
            p.requires_grad_(True)
    for name in ("ln_post", "proj", "head"):
        m = getattr(visual, name, None)
        if isinstance(m, torch.nn.Parameter):
            m.requires_grad_(True)
        elif isinstance(m, torch.nn.Module):
            for p in m.parameters():
                p.requires_grad_(True)
    trainable = sum(p.numel() for p in visual.parameters() if p.requires_grad)
    log.info("Fine-tuning the last %d of %d blocks (%.1f M parameters)", n, len(blocks), trainable / 1e6)
    return n


def _lr_lambda(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    return f


@torch.no_grad()
def _zero_shot_accuracy(encoder, loader, text: torch.Tensor, device) -> float:
    encoder.eval()
    right = total = 0
    for batch in loader:
        z = encoder(batch["image"].to(device))
        pred = (z @ text.T).argmax(dim=1).cpu()
        right += int((pred == batch["species"]).sum())
        total += len(pred)
    return right / max(1, total)


def finetune(cfg: dict, out_dir: str | Path) -> Path:
    from ..data.manifest import load_prepared

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")
    seed = int(cfg["experiment"]["seed"])
    seed_everything(seed)
    ft, ecfg, dcfg = cfg["finetune"], dict(cfg["encoder"]), cfg["data"]
    ecfg["visual_checkpoint"] = None    # always start from the pretrained tower
    device = resolve_device(ecfg.get("device", "auto"))
    encoder = load_encoder(ecfg, device)
    prepared = load_prepared(resolve_path(dcfg["prepared_dir"]), dcfg.get("image_roots"))
    universe = build_universe(prepared.species_names, read_knowledge(resolve_path(cfg["knowledge"]["csv"])))
    known_text = torch.from_numpy(
        text_bank(encoder, universe, cfg["knowledge"]["templates"])["embeddings"][universe.gallery_index]).to(device)

    train = prepared.select("train", ["known"])
    val = prepared.select("val", ["known"])
    if not train or not val:
        raise ValueError("Fine-tuning needs known-species photos in train and val")
    dc = encoder.data_cfg
    nw = int(dcfg.get("num_workers") or 0)
    bs = int(ft["batch_size"])
    tl = make_loader(train, prepared.image_roots, build_train_transform(dc, ft["augment"]), bs, shuffle=True,
                     num_workers=nw, pin_memory=device.type == "cuda", seed=seed, sampler_mode="sqrt_balanced",
                     drop_last=True)
    vl = make_loader(val, prepared.image_roots, build_eval_transform(dc), bs, num_workers=nw)

    visual = encoder.visual
    for p in encoder.model.parameters():
        p.requires_grad_(False)
    n_blocks = set_trainable(visual, float(ft["trainable_fraction"]))
    params = [p for p in visual.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(ft["lr"]), weight_decay=float(ft["weight_decay"]))
    epochs = int(ft["epochs"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(int(ft["warmup_epochs"]) * len(tl), epochs * len(tl)))
    use_amp, dtype = amp_settings(device, bool(ecfg.get("amp")))
    scaler = torch.amp.GradScaler(enabled=use_amp and dtype == torch.float16)
    scale = float(ft["logit_scale"])

    best, best_epoch, history, patience = _zero_shot_accuracy(encoder, vl, known_text, device), 0, [], 0
    log.info("val zero-shot top-1 before fine-tuning: %.4f", best)
    ckpt = out_dir / "visual.pt"
    torch.save({"visual": visual.state_dict(), "epoch": 0, "val_zero_shot_top1": best}, ckpt)
    for epoch in range(1, epochs + 1):
        encoder.train()
        losses = []
        for batch in tl:
            x, y = batch["image"].to(device, non_blocking=True), batch["species"].to(device)
            with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
                z = encoder(x)
                loss = F.cross_entropy(scale * z.float() @ known_text.T, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss))
        acc = _zero_shot_accuracy(encoder, vl, known_text, device)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_zero_shot_top1": acc})
        log.info("epoch %d: loss %.4f, val zero-shot top-1 %.4f", epoch, history[-1]["train_loss"], acc)
        if acc > best:
            best, best_epoch, patience = acc, epoch, 0
            torch.save({"visual": visual.state_dict(), "epoch": epoch, "val_zero_shot_top1": acc}, ckpt)
        else:
            patience += 1
            if patience >= int(ft["early_stopping_patience"]):
                log.info("Early stopping after epoch %d", epoch)
                break
    save_json({"created": now_iso(), "encoder": encoder.meta, "trained_blocks": n_blocks, "best_epoch": best_epoch,
               "best_val_zero_shot_top1": best, "history": history, "split_fingerprint": prepared.fingerprint(),
               "checkpoint": str(ckpt)}, out_dir / "finetune.json")
    log.info("Best val zero-shot top-1 %.4f (epoch %d) -> %s", best, best_epoch, ckpt)
    return ckpt
