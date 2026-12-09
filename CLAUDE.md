# AZira research

The user writes in Azerbaijani; reply in Azerbaijani. Code, comments and docs in English.
Start from `README.md`.

- Scope: AI part only (data, training code, experiments, results). No paper here. The paper draft
  lives in `../../research/azira-pest-classification/` (local only, not pushed).
- `v1-fastvit/original/` is read-only: it records what the May 2026 run was. Corrections go in
  `v1-fastvit/fix/`. The new architecture goes in `v2/` and is the priority.
- Never quote a number without a source file in this repo. 98.55 % (v1 test accuracy) comes from
  `v1-fastvit/original/results/summary.txt` and is leaky (see `data/reports/dataset_audit.md`).
- Splits must be grouped by GBIF occurrence (gbifID = filename prefix before `_`). Never split at image level.
- Do not commit images, checkpoints (`*.pt`, `*.pth`, `*.ckpt`), exported models (`*.tflite`,
  `*.onnx`) or raw GBIF exports. They are git-ignored; their location is written in the folder README.
- Image licences: about 45 % of the GBIF images are non-commercial. Never publish images; release
  only file lists / gbifIDs (`data/meta/image_licences.csv`).
- Has a GitHub remote (Camalzadeh/AZira_research). Commit freely; push only when the user asks.
