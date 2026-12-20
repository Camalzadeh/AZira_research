# Architecture v2 (combined): team sketch + Hüseyn's engine

![Combined architecture](diagram.svg)

**This is the target architecture.** It keeps the two branches of the team sketch
([`../eskiz-bizim/`](../eskiz-bizim/)): few-shot comparison with photos and zero-shot comparison
with species knowledge. It runs them inside Hüseyn's open-set engine ([`../v1-huseyn/`](../v1-huseyn/)):
the quality gate, rejection of unknowns, calibration on validation only and the grouped data
protocol.

Status: **design only.** Nothing in this folder is implemented or measured. Phase 0 below decides
whether the design holds.

## Goals

1. Name a known pest correctly and say how sure we are.
2. Recognise species that have **no training photos**, using their name and description (zero-shot).
3. Add a new species **without retraining**: drop in a few photos (few-shot) or a description.
4. Say "I don't know", "nothing there" or "take a new photo" instead of guessing.
5. Run on the phone, offline.

## Where each part comes from

| Part | Source | Why |
|---|---|---|
| Image-quality gate → `retake` | Hüseyn | as is |
| Pest detector (find and crop) | sketch ("pest detection") | small pests fill little of the photo; phase 3 |
| Image encoder with a text tower | new | zero-shot needs images and text in one space; DINOv3 has no text side |
| Few-shot branch (gallery kNN / prototypes) | sketch | Hüseyn's `prototype` / `kNN` scorers, now also used to name the species |
| Zero-shot branch (text embeddings) | sketch | species without photos |
| Fusion of the two branches | new | the sketch leaves this open |
| Calibrated decision, 5 answers | Hüseyn | thresholds fitted on validation only |
| Grouped split, dedup, leakage checks, held-out species | Hüseyn | reused unchanged; they do not depend on the backbone |

## How one photo is processed

1. **Quality gate.** If the photo is too small, blurred, too dark or too bright, the answer is
   `retake`.
2. **Detector** (phase 3).
   - It finds the pest and crops it with some margin.
   - If it finds nothing, the answer is `no_pest`.
   - Until the detector exists, the full photo is center-cropped as in Hüseyn's preprocessing.
3. **Image encoder.** A BioCLIP-style model turns the crop into one normalised embedding `z`.
4. **Few-shot branch.**
   - `z` is compared by cosine similarity with the gallery: verified photos per species, stored as
     precomputed embeddings.
   - The score per species is either the similarity to its prototype (the mean embedding) or the mean
     of its top-k neighbours.
   - A temperature softmax over these scores gives `p_fs` for the species that have a gallery.
   - `s_fs` is the best raw similarity.
5. **Zero-shot branch.**
   - `z` is compared with one text embedding per species.
   - Each text embedding is built offline from prompts such as "a photo of *Halyomorpha halys*, a
     brown marmorated stink bug" and a short description from `pests.csv`.
   - A temperature softmax gives `p_zs` for **every** library species.
   - `s_zs` is the best raw similarity.
6. **Fusion.**
   - For species with a gallery: `p = w · p_fs + (1 − w) · p_zs`.
   - For text-only species: only `p_zs`, with a stricter threshold (below).
   - `w`, both temperatures and all thresholds are fitted on validation.
7. **Decision.** The first matching rule wins:

| # | Rule | Answer |
|---|---|---|
| 1 | quality gate failed | `retake` |
| 2 | detector found nothing (phase 3), or presence probability below the absent threshold | `no_pest` |
| 3 | `s_fs < t_fs` **and** `s_zs < t_zs`: neither branch is close to any species | `unknown_organism` |
| 4 | both branches are confident but name different species | `uncertain` (show the top 3) |
| 5 | fused top-1 below the confidence threshold, or top-1 minus top-2 below the margin | `uncertain` |
| 6 | the top-1 species has no gallery and its `p_zs` is below the stricter text-only threshold | `uncertain` |
| 7 | otherwise | `known_pest` + species + **source**: `photo` (gallery agreed) or `text` (zero-shot only) |

The app shows the source. A text-only match is labelled as not confirmed by photos, so farmers and
agronomists know how much to trust it.

## What ships in the app

| File | Content | Changes when |
|---|---|---|
| `encoder.tflite` | image encoder (+ detector later) | the model is retrained |
| `gallery.bin` | gallery embeddings per species | photos are added or removed |
| `text.bin` | text embeddings per species | a species or description is added |
| `deployment_config.json` | preprocessing, temperatures, `w`, thresholds, decision order | after each calibration |

Adding a species means updating `gallery.bin` and/or `text.bin` and re-checking the thresholds on
validation. The app model itself does not change. The text encoder never ships; text embeddings are
computed offline.

## Plan

**Phase 0: does the idea hold?** (no training, a few hours)
- Run a pretrained BioCLIP-style encoder frozen on the existing 15 species, on the grouped split from
  Hüseyn's `prepare_data.py`.
- Measure few-shot (gallery from train, test on test), zero-shot (names and descriptions only) and the
  fusion.
- Measure unknown rejection on the 3 held-out species.
- Compare with Hüseyn's DINOv3 numbers once those exist.
- Decision point: does one image–text encoder reach DINOv3-level few-shot accuracy? If not, consider
  DINOv3 for few-shot plus a separate image–text encoder for zero-shot. That means two encoders on
  the phone.

**Phase 1: frozen encoder + calibrated fusion.**
- Build the gallery and text files.
- Fit `w`, the temperatures and the thresholds on validation.
- Export the encoder to TFLite (the onnx2tf + litert-quantizer fp16 path from `v2/docs/mobile_deployment.md`).

**Phase 2: fine-tune.**
- Fine-tune the image encoder on our grouped training split with a contrastive loss against the text
  embeddings, so it keeps the text alignment.
- Reuse Hüseyn's staged training (heads → partial → full) and early stopping.

**Phase 3: detector.**
- Label bounding boxes on part of the data.
- Train a small detector.
- Feed crops to the encoder.

## How it is evaluated

Everything runs on Hüseyn's grouped split. Test is touched only at the end.

- **Known species.** Top-1 accuracy, per-class precision/recall/F1 and the confusion matrix for
  look-alike pairs.
- **Selective accuracy.** Accuracy among accepted answers, and the share of photos answered.
- **Text-only species.** Remove a species' gallery and check how often zero-shot still names it. This
  is the honest number for library species that have no photos.
- **Unknowns.** Rejection of the held-out species and of other organisms (AUROC, and the rate at the
  chosen threshold).
- **On the device.** Latency and memory on named phones, and agreement with the PyTorch outputs.

## Open decisions

- **Encoder choice.** This depends on phase 0. Licence and model size must also fit the app.
- **The fusion rule.** The rule above is the starting point. A learned fusion (logistic regression
  on validation) is the alternative.
- **Gallery source.** Which photos are verified enough to be the reference? They must not overlap
  test groups.
- **Pest-free and other-organism photos.** They still need to be collected. Without them, `no_pest`
  is impossible (as in Hüseyn's engine) and unknown rejection is tested only on the held-out species.
