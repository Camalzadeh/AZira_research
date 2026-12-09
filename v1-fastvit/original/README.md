# v1 original: FastViT-T12 classifier (May 2026)

Read-only record of the first model, the one shipped in the mobile app
(`AZira_mobile/assets/ai/`; the TFLite files there are byte-identical to `models/`).

## Setup (`results/training_args.json`)

`fastvit_t12.apple_dist_in1k` (timm, ImageNet-pretrained), 224 px, AdamW lr 3e-4, cosine to 1e-6,
weight decay 0.05, batch 32, 20 epochs, seed 42, plain cross-entropy, AMD RX 6700 XT via DirectML.
FastViT-T12 uses RepMixer in all four stages; it has no attention layers.

## Result (`results/summary.txt`, `results/metrics.csv`)

Train 14 391 / val 1 798 / test 1 797 images (80/10/10 re-split of 18 000, 14 unreadable dropped).
Test accuracy **98.55 %**, test loss 0.0563. Best val accuracy at epoch 18.

## Files

| Path | In git | What |
|---|---|---|
| `results/` | yes | `metrics.csv` (per epoch), `training_args.json`, `summary.txt`, `classes.txt` (class folder names, model output order). |
| `models/classes.txt` | yes | Display labels, same order. |
| `models/*.tflite` | no | fp16 (13 MB) and fp32 (26 MB) exports. Local copy here and in the mobile repo. |

## What is wrong or missing

- The test set leaks: 40–55 % of test images share a GBIF occurrence with train images
  (`data/reports/dataset_audit.md`). 98.55 % overstates accuracy on new observations.
- Missing: training script, augmentation settings, `best.pt`, the 80/10/10 re-split script and file
  lists, TFLite conversion script. All were on another machine
  (`C:\Users\User\PycharmProjects\Student_LED`).
- No per-class precision/recall, no confusion matrix, no baselines, no fp16-vs-fp32 accuracy check,
  no on-device latency.
- No field photos: every test image comes from GBIF.
