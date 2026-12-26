# FastViT-T12 on field photos, grouped split (25 Dec 2026)

Test accuracy 95.30%, macro F1 0.947 on 1,999 images, 21 classes. Train 16,057, val 2,005.

- Data: GBIF human-observation photos only (`data/fetch_field_photos.py`). The old list includes museum
  specimens and microscope slides.
- Split: 80/10/10 per class by observation (gbifID), so no observation is in two splits.
- Thrips tabaci is left out: only 12 field photos.
- Run on Kaggle (T4) with `v1-fastvit/fix/train.py`. Weights are not in git.

Not comparable with the old 98.55%: different data and classes, and the old split leaked.
The test photos are worldwide, not from Azerbaijani farms. The split is not grouped by photographer.

Settings differ from the original V1 run: 256 px input (not 224), class weights, best epoch by val macro F1.
Weights: `v1_baseline.pt` in the output of https://www.kaggle.com/code/smaylyusifli/notebookc152b49d7b (private).
