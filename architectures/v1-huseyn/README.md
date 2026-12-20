# Architecture v1 (Hüseyn): open-set recognition engine

![How one photo is processed](diagram.svg)

The implementation is the `pest_engine` package in [`../../v2/`](../../v2/), added in commit `e616f5d`
(2026-12-12). This page explains how it works. The diagrams were drawn from `v2/README.md`,
`v2/configs/base.yaml` and `v2/src/pest_engine/decision.py`. If the code and this page ever
disagree, the code is right.

> **Naming.** This architecture is "v1 (Hüseyn)" in the architecture series, but its code lives in the
> `v2/` folder, because it is the second model after the shipped FastViT (`v1-fastvit/`).

**Status:** the code runs end to end and has CPU tests, but **nothing has been trained on real pest
photos yet and no accuracy numbers exist** (`v2/README.md`, "Status").

## The idea in one paragraph

The shipped FastViT model always answers with one of its 15 species, because a softmax spreads 100 %
over the known classes. A photo of a species it never saw, a beneficial insect or an empty leaf
still gets a species name, often with high confidence. This engine separates three questions:

1. Is there an organism at all? (presence head)
2. Does it look like any species we trained on? (OOD scorer on the embedding)
3. If so, which one, and are we confident enough? (species head with a calibrated softmax)

Only when all three agree does it name a species. Otherwise it answers "unseen organism",
"nothing there", "not confident" or "take a new photo".

## Components

| # | Component | What it does | Code |
|---|---|---|---|
| 1 | Image-quality gate | Checks the original photo: minimum side, blur (variance of the Laplacian), brightness, clipping, contrast. If the photo fails, the answer is `retake`. The thresholds are heuristics and have not been tuned on farmer photos. | `models/quality.py`, `quality:` in `configs/base.yaml` |
| 2 | Preprocessing | Shorter side to 224 px (bicubic), center crop 224×224, ImageNet mean/std. The app must reproduce this exactly. | `data/transforms.py`, `docs/mobile_deployment.md` |
| 3 | Backbone | DINOv3 from timm. Weights are pinned to a revision and SHA-256 verified. Two candidates are compared on the same split: **ViT-S/16** (normalized CLS token, 384-d) and **ConvNeXt-Tiny** (pooled features, 768-d). | `models/backbone.py`, `configs/dinov3_*.yaml` |
| 4 | Neck | Linear → LayerNorm, giving a 256-d embedding (`model.embedding_dim`). | `models/recognizer.py` |
| 5 | Presence head | One logit: "is any organism visible?". Trained only if pest-free images exist. | `models/recognizer.py` |
| 6 | Species head | C logits for the known species (linear or cosine head). | `models/recognizer.py` |
| 7 | OOD scorers | Distance of the embedding to training statistics: **prototype** (cosine to class means, the default primary), Mahalanobis, kNN. Plus two logit-based scores, energy and max softmax. All are fitted and evaluated; only `ood.primary` (and optionally `ood.secondary`) decides. | `ood/scorers.py` |
| 8 | Calibration | Temperature scaling for the species and presence heads, and every threshold. All of them are fitted on **validation** only. | `calibration/` |
| 9 | Decision | Fixed rule order (below), five possible answers. | `decision.py` |

## Decision order

![Decision order](decision.svg)

The first matching rule wins:

1. `retake`: the quality gate failed.
2. `no_pest`: presence probability is below `presence_t_absent`.
3. `uncertain`: presence probability is between the two presence thresholds.
4. `unknown_organism`: the primary (or secondary) OOD score is below its threshold.
5. `uncertain`: the calibrated top-1 probability is below `confidence_threshold`, or top-1 minus top-2
   is below `min_margin`.
6. `known_pest`: in every other case. The species is the top-1 class.

Rules 2 and 3 apply only when `presence_used` is true, i.e. the presence head was trained and
validation has both pest and pest-free images. Non-finite outputs fail safe and give
`unknown_organism` or `uncertain`.

Default calibration targets (`calibration:` in `configs/base.yaml`):

| Target | Default |
|---|---|
| Known species accepted by the OOD gate (val) | 95 % (`ood_target_tpr`) |
| Accuracy among accepted species predictions (val) | ≥ 95 % (`species_target_selective_accuracy`) |
| Pest photos wrongly declared pest-free (val) | ≤ 2 % (`presence_target_recall: 0.98`) |
| Pest-free photos wrongly declared pest (val) | ≤ 5 % (`presence_target_fpr`) |

## Data protocol

The data protocol fixes the main flaw of the FastViT run: 40–55 % of its test images share a GBIF
occurrence with training images (`v1-fastvit/original/README.md`).

- **Sources**:
  - `species`: one folder per species, required.
  - `pest_free`: images with no organism; this trains the presence head.
  - `other_organisms`: other insects and organisms.
  - `unknown_species`: species never trained on.

  All sources except `species` are optional.
- **Deduplication**:
  - exact duplicates by SHA-256;
  - near duplicates by dHash, including mirrored and 90/180/270° rotated copies, since training flips
    and rotates.
- **Grouped split.** A group is one GBIF occurrence (the `gbifID` file-name prefix) merged with its
  duplicates. Whole groups go to one split, stratified per species.
- **Leakage check.** A generated split with leakage stops `prepare_data.py`.
- **Held-out species.** In the benchmark config `gbif15_holdout3`, 3 species are removed from training
  entirely. They appear only in test, as genuine unknowns.

| Split | Used for | Never used for |
|---|---|---|
| train | learning; OOD reference statistics (prototypes, covariance, kNN bank) | thresholds |
| val | best checkpoint, early stopping, temperatures, all thresholds | final numbers |
| test | final evaluation only (`evaluate.py`) | any choice or fit |

Every step checks the split fingerprint (the split assignment plus the SHA-256 of every image)
against the one the model was trained on.

There are two data configs:
- `gbif15_holdout3` (12 known species + 3 held out) compares the backbones fairly.
- `gbif15_all_known` trains the model that ships.

## Training

The model trains in three stages (`train.stages` in `configs/base.yaml`). Each stage starts from the
previous stage's best weights.

| Stage | Backbone trainable | Epochs | LR (heads) | Backbone LR | Layer decay |
|---|---|---|---|---|---|
| heads | 0 % (frozen) | 8 | 1e-3 | — | — |
| partial | last 35 % | 10 | 3e-4 | ×0.1 | — |
| full | 100 % | 15 | 1e-4 | ×0.1 | 0.75 |

Other training settings:
- **Loss:** species cross-entropy (label smoothing 0.1) plus a masked presence BCE. Outlier exposure
  and SupCon are optional and off by default.
- **Training loop:** AMP, gradient clipping, auto-resume from checkpoints, and early stopping on
  validation species macro-F1 (patience 4).
- **Augmentation** (aimed at phone photos):
  - random resized crop;
  - flips and 90° rotations;
  - mild colour jitter (hue kept small, because colour is a species cue);
  - blur, JPEG compression, noise, perspective and random erasing.

## Deployment

- **ONNX export.** Outputs are `embedding`, `presence_logit`, `species_logits` and
  `prototype_similarity`. `deployment_config.json` carries the preprocessing, class names,
  temperatures, thresholds and decision order.
- **TFLite.** The investigated path is PyTorch → ONNX → onnx2tf (`flatbuffer_direct`) → litert-quantizer
  with fp16 weights. File sizes (`docs/mobile_deployment.md`):
  - ViT-S/16: 51.9 MiB fp16, 83.1 MiB fp32;
  - ConvNeXt-Tiny: 53.7 MiB fp16, 107.1 MiB fp32.
- **Device-side OOD.** Only the prototype, energy and MSP scorers can run on the device. Mahalanobis and
  kNN need `ood_state.pt`.
- **Not yet measured:** on-device latency.
- **Licence.** The DINOv3 licence allows commercial use. Distributed derivatives must ship the licence,
  and the app credits should say "Built with DINOv3" (`v2/README.md`, "Licensing").

## Open issues

The source is `v2/README.md`, "Known limitations":

- No training on real data yet.
- `no_pest` cannot occur until pest-free images are collected; the GBIF data has none.
  `other_organisms` and `unknown_species` still have to be collected.
- The quality-gate thresholds are untuned heuristics.
- INT8 and TFLite fidelity were checked only on synthetic or random inputs.
- The comparison with Meta's official weights (`--compare-official`) needs an `HF_TOKEN`.
