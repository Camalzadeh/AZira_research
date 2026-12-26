# Progress log

One entry per step: what was done, the result, where the files are. Newest at the bottom.

## 2026-12-25: field-photo dataset
- Old 15-class images included museum specimens and microscope slides, so all classes were
  re-fetched from GBIF as field observations, and 7 pests were added (22 fetched).
- Script: `data/fetch_field_photos.py` (runs on Kaggle).

## 2026-12-25: clean V1 baseline
- FastViT-T12, 21 classes (Thrips tabaci dropped: too few field photos), split grouped by gbifID.
- Script: `v1-fastvit/fix/train.py`. Split: `v1-fastvit/fix/splits/`.
- Results: `v1-fastvit/fix/runs/2026-12-25_fastvit_t12_field/`.

## 2026-12-25: V1 vs V2 comparison
- Tested V1, V2-BioCLIP and V2-DINO on the same photos.
- Accuracy tied; rejecting non-pest photos is the weak point.
- Files: `comparisons/2026-12-25_v1_vs_v2/`.

## 2026-12-25: V1 retrained with an "other" class
- Far fewer non-pest photos are called a pest; pest accuracy unchanged within noise.
- Current baseline and interim app candidate; not a final architecture decision. Files: `v1-fastvit/fix/runs/2026-12-25_fastvit_t12_other/`.

## Next
- Reduce false pest names on look-alike insects.

## Open
- Some training photos have non-commercial licences; settle before a commercial release.
- The app still ships the old 15-class model.
- Save the rejection threshold when the new model is exported for the app.
