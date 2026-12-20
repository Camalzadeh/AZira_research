# Hybrid recogniser (`pest_engine.hybrid`)

Implementation of the combined architecture: one image-text encoder (BioCLIP-style, `open_clip`)
with a few-shot photo branch and a zero-shot species-text branch, inside the open-set decision of
`pest_engine`. Design: `../../architectures/v2-birlesmis/README.md`.

**Status: written, not run.** No hybrid run exists yet, so there are no numbers. Nothing in this
file is a result.

## Pipeline

```
photo -> quality gate (original image)                 --fail--> retake
      -> [detector crop, phase 3; off by default]
      -> encoder (image tower) -> z (L2-normalised)
           |-- few-shot : cosine to train photos of known species  (gallery, k-NN mean)  -> p_fs
           |-- zero-shot: cosine to one text embedding per species  (knowledge.csv)      -> p_zs
           '-- presence probe: logistic regression on z (only if pest-free photos exist)
      -> p = w * p_fs + (1 - w) * p_zs   over the species universe
      -> decision (first match wins)
           1 retake  2 no_pest / uncertain (presence)  3 unknown_organism (both branches far)
           4 uncertain (branches disagree)  5 uncertain (low confidence / margin)
           6 uncertain (text-only species below its own threshold)  7 known_pest (source photo | text)
```

The species universe is the known species of the prepared split (photos + text), followed by the
text-only species of `knowledge/species_knowledge.csv`. Held-out species of the benchmark split are
removed from it (`knowledge.exclude_holdout: true`) so that they stay genuine unknowns.

## Modules

| File | Role |
|---|---|
| `encoder.py` | open_clip model, pinned weights (revision + SHA-256), text encoding |
| `knowledge.py` | knowledge CSV, prompts, species universe, text bank |
| `extract.py` | image embeddings + quality metrics per split, cached as npz |
| `gallery.py` | few-shot gallery (prototype / k-NN mean / max), per-species cap |
| `fusion.py` | branch scores, temperature softmax, fusion |
| `presence.py` | presence probe |
| `calibrate.py` | everything fitted on val: temperatures, w, gates, thresholds, text-only simulation |
| `decision.py` | decision rules (`HybridDecisionPolicy`) |
| `evaluate.py` | metrics on test (comparable with the DINOv3 runs) + report |
| `steps.py` | build / calibrate / evaluate run folders |
| `predictor.py` | single-photo inference (Python reference of the app) |
| `detector.py` | detector interface, `NullDetector` (phase 3) |
| `finetune.py` | phase 2: contrastive fine-tuning of the image tower against species text |
| `export.py` | `encoder.onnx` (+ TFLite), `gallery.bin`, `text.bin`, `deployment_config.json` |

## Commands

```bash
pip install -e .[hybrid,export]

# 0. species list (draft already in knowledge/; regenerate only with --force)
python scripts/hybrid_make_knowledge.py --class-map prepared/gbif15_holdout3/class_map.json \
    --pests-csv ../../azira-mobile/assets/data/pests.csv

# 1. phase 0/1: frozen encoder
python scripts/hybrid_build.py     --config configs/hybrid/bioclip.yaml
python scripts/hybrid_calibrate.py --run runs/<date>_hybrid_bioclip
python scripts/hybrid_evaluate.py  --run runs/<date>_hybrid_bioclip
python scripts/hybrid_infer.py     --run runs/<date>_hybrid_bioclip --images photo.jpg

# 2. phase 2: fine-tuned image tower, then a NEW run with it
python scripts/hybrid_finetune.py --config configs/hybrid/bioclip.yaml
python scripts/hybrid_build.py    --config configs/hybrid/bioclip.yaml \
    --set encoder.visual_checkpoint=runs/<date>_hybrid_bioclip_finetune/visual.pt \
    --set experiment.name=hybrid_bioclip_ft

# phone files
python scripts/hybrid_export.py --run runs/<date>_hybrid_bioclip [--tflite]
```

## Before the first reported run

- Pin `encoder.revision` and `encoder.sha256` (the code warns while they are null).
- Fill `knowledge/species_knowledge.csv`: `taxonomy`, `common_name` and a short visual
  `description` for every row; check the 6 rows with `needs_review = yes` (genus only, common name
  instead of a Latin name, bacteria, a vole). Set `include = no` for anything that must not be named.
  The draft was made from `data/meta/classes.csv`; `class_name` must match `class_map.json` of the
  prepared split exactly (`build_universe` stops with the list of mismatches otherwise).
- Check the encoder's licence before shipping it in the app.

## What is measured (`evaluation/<split>/metrics.json`)

- Closed set: few-shot only, zero-shot only and fused top-1 / top-3, macro-F1.
- Unknown photos: AUROC / FPR at 95 % TPR of `s_fs`, `s_zs` and the combined gate.
- Decisions per category (same `open_set_metrics` as the DINOv3 runs).
- Text-only recognition: leave-one-species-out simulation on known species, and held-out species
  given text only (`--set knowledge.exclude_holdout=false`, a separate run).
