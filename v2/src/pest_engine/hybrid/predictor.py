"""Single-photo inference with a built + calibrated hybrid run (the Python reference of the phone app).

    p = HybridPredictor("runs/2026-12-21_hybrid_bioclip")
    p.predict("leaf.jpg")  ->  {"decision": "known_pest", "species": ..., "source": "photo", ...}

Pipeline: quality gate on the original -> optional detector crop -> encoder -> both branches ->
fusion -> HybridDecisionPolicy. Same steps and order as deployment_config.json describes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image

from ..data.image_io import load_image
from ..data.transforms import build_eval_transform
from ..models.quality import assess_quality
from ..utils import resolve_device
from .detector import best_crop, load_detector
from .encoder import load_encoder
from .fusion import branch_scores
from .steps import load_hybrid_run


class HybridPredictor:
    def __init__(self, run_dir: str | Path, device: str | torch.device = "auto"):
        self.run = load_hybrid_run(run_dir)
        self.calib = self.run.calibration()
        if self.calib.get("cache_key") != self.run.info["cache_key"]:
            raise ValueError("calibration.json does not match this run's encoder: re-run hybrid_calibrate.py")
        cfg = self.run.cfg
        self.encoder = load_encoder(cfg["encoder"], resolve_device(device if device != "auto"
                                                                    else cfg["encoder"].get("device", "auto")))
        self.transform = build_eval_transform(self.encoder.data_cfg)
        self.policy = self.run.policy(self.calib)
        self.detector = load_detector(cfg.get("detector"))
        self.gcfg = cfg["gallery"]
        self.qcfg = cfg["quality"]

    @torch.no_grad()
    def predict_batch(self, images: Iterable[str | Path | Image.Image]) -> list[dict]:
        imgs = [im if isinstance(im, Image.Image) else load_image(im) for im in images]
        quality = [assess_quality(im, self.qcfg) for im in imgs]
        crops, boxes = [], []
        for im in imgs:
            crop, box = best_crop(self.detector, im, self.run.cfg.get("detector") or {})
            crops.append(crop)
            boxes.append(box)
        x = torch.stack([self.transform(c) for c in crops]).to(self.encoder.device)
        z = self.encoder(x).cpu().numpy().astype(np.float32)
        scores = branch_scores(z, self.run.gallery, self.run.text_embeddings, self.gcfg["mode"], self.gcfg["knn_k"])
        presence = self.run.probe.prob(z) if (self.run.probe is not None and self.policy.presence_used) else None
        results = self.policy.decide_batch(scores, presence, quality)
        for r, box in zip(results, boxes):
            r["box"] = None if box is None else [box.x0, box.y0, box.x1, box.y1, box.score]
        return results

    def predict(self, image: str | Path | Image.Image) -> dict:
        return self.predict_batch([image])[0]
