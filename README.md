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
| `comparisons/` | Runs that test several models on the same photos. |
| `v2/` | The new architecture. This is the main line of work. |

## Where things stand (2026-12-25)

Step-by-step history: [`PROGRESS.md`](PROGRESS.md).

- **Old v1 (15 classes):** its test accuracy was inflated by a leaky split
  (`data/reports/dataset_audit.md`).
- **New v1 baseline:** 21 classes, field photos, split grouped by gbifID
  (`v1-fastvit/fix/runs/2026-12-25_fastvit_t12_field/results.txt`).
- **v1 vs v2:** compared on the same photos (`comparisons/2026-12-25_v1_vs_v2/`).
- **Current baseline:** v1 with an extra "other" class
  (`v1-fastvit/fix/runs/2026-12-25_fastvit_t12_other/`).

## Rules

- Every number in a README or report must come from a file in this repo (a results file, log or
  script output). Do not type numbers by hand.
- One folder per experiment run under `<model>/runs/<date>_<name>/` with config, metrics and the
  exact split file used. Checkpoints, TFLite/ONNX and images stay out of git (see `.gitignore`).
- Splits are made **by GBIF occurrence** (gbifID) from now on, never at image level.
