# AZira research: AI for pest recognition

Model research for the AZira app (pest recognition for Azerbaijani agriculture). Code,
experiments and results only. The paper is kept elsewhere; the mobile app is
[AZira_mobile](https://github.com/Camalzadeh/AZira_mobile).

## Layout

| Folder | What |
|---|---|
| `data/` | Dataset shared by all models: GBIF download/build scripts, split lists, class list, licences, audit. Images are **not** in git. See `data/README.md`. |
| `v1-fastvit/original/` | The first model (FastViT-T12, May 2026), as it was: results, training args, TFLite models (local only). Read-only. |
| `v1-fastvit/fix/` | Corrected v1: fixes the problems found in the audit (leaky split, no per-class metrics, no baselines). |
| `v2/` | The new architecture. This is the main line of work. |

## Where things stand (2026-12-09)

- **v1 result:** FastViT-T12, 15 classes, **98.55 % test accuracy** (`v1-fastvit/original/results/`).
  This number is too optimistic: 40–55 % of test images come from a GBIF observation that also has
  photos in train (`data/reports/dataset_audit.md`). The original training code and `best.pt` are
  not here (they were on another machine, `Student_LED`).
- **v1 fix:** not started. Task list in `v1-fastvit/fix/README.md`.
- **v2:** pipeline implemented, not trained yet (the images are not on the development machine).
  DINOv3 ViT-S/16 vs ConvNeXt-Tiny with open-set rejection, calibration and ONNX/TFLite export;
  architecture, data protocol and commands in `v2/README.md`. No v2 results exist yet.

## Rules

- Every number in a README or report must come from a file in this repo (a results file, log or
  script output). Do not type numbers by hand.
- One folder per experiment run under `<model>/runs/<date>_<name>/` with config, metrics and the
  exact split file used. Checkpoints, TFLite/ONNX and images stay out of git (see `.gitignore`).
- Splits are made **by GBIF occurrence** (gbifID) from now on, never at image level.
