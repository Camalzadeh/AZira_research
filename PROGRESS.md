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

## 2026-12-26: more harmless relatives in "other"
- Fewer unknown photos called a pest (30.8% to 26.4%), but pest top-1 accuracy fell (94.7% to
  93.5%), plants got worse and dev unknowns barely moved.
- Not adopted; "V1 + other" stays the baseline. Files: `v1-fastvit/fix/runs/2026-12-26_fastvit_t12_lookalike/`.

## Licence check (2026-12-26)
- In the pest split 503 photos are not Creative Commons; 16,150 of the 20,111 manifest photos are
  non-commercial. Filter in the next split (source: `data/meta/field21_manifest.csv`).

## 2026-12-27: baseline seeds 43 and 44
- Same split, three training seeds: accuracy 95.30 / 94.55 / 95.20%, mean 95.0 +/- 0.4%;
  macro F1 0.944 +/- 0.004 (sample std). Files: `v1-fastvit/fix/runs/2026-12-27_fastvit_t12_field_seed43/` and `_seed44/`.

## 2026-12-28: baselines on the frozen split
| Model (seed 42, 256 px) | Accuracy | Macro F1 | Parameters |
|---|---|---|---|
| MobileNetV3-Large | 94.95% | 0.943 | 4.2 M |
| EfficientNet-B0 | 95.05% | 0.941 | 4.0 M |
| ResNet-50 | 95.45% | 0.948 | 23.6 M |

FastViT-T12 over seeds 42-44: 95.0 +/- 0.4%, macro F1 0.944. No model is clearly more accurate than
another; FastViT-T12 does not beat the baselines. Phone latency is not measured yet.

## 2026-12-28: TFLite export of the baseline
- fp32 26.11 MB and fp16 13.18 MB; both 95.30% on the 1,999 test photos, same answers as PyTorch.
- Files: `v1-fastvit/fix/runs/2026-12-28_fastvit_t12_field_tflite/`. Phone latency still to measure.

## Next
- Compare the two models without the unknown species that share a genus with the new training species.
- Reduce false pest names on look-alike insects.

## Open
- Some training photos have non-commercial licences; settle before a commercial release.
- The app still ships the old 15-class model.
- Ship the rejection threshold (`threshold.json`) with the model when it is exported for the app.

## 2026-12-31: training on CC0 / CC BY photos only
- Accuracy 95.30 -> 87.79%, macro F1 0.947 -> 0.853 on the same test split (seed 42, one run). Not adopted.
- Files: `v1-fastvit/fix/runs/2026-12-31_fastvit_t12_open_licence/`.

## 2026-12-31: GBIF source datasets (for a derived-dataset DOI)
- 15,089 of 15,091 occurrence records (field split and out-of-set photos) resolved to 17 datasets.
- Files: `data/gbif_source_datasets.py`, `data/meta/derived_dataset_counts.csv`, `data/meta/datasets_by_species.csv`.
