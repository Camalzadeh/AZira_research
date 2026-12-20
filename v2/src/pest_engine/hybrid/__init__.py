"""Hybrid recogniser ("v2 combined" architecture, see ../../../architectures/v2-birlesmis/README.md).

One image-text encoder (BioCLIP-style, open_clip) feeds two branches over a species universe:
    few-shot  : cosine to the train photos of known species (gallery.py)          -> p_fs
    zero-shot : cosine to one text embedding per species (knowledge.py)            -> p_zs
fused as p = w * p_fs + (1 - w) * p_zs (fusion.py) and answered by the open-set decision policy
(decision.py) with the same five answers as pest_engine.decision. Species with text but no photos
can be named (source = "text") under a stricter, separately calibrated threshold.

Steps: steps.build_run -> steps.calibrate_run (val) -> steps.evaluate_run (test) -> export.export_run.
Heavy modules (encoder, finetune, export, predictor) import torch / open_clip; the numpy core
(gallery, fusion, decision, calibrate) does not need open_clip.
"""
