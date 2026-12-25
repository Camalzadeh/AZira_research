# v1 fix: corrected FastViT-T12 baseline

Goal: an honest v1 number that v2 can be compared against, on the same split.

## Tasks

Status 2026-12-25: a 21-class baseline on field photos is done (`runs/`, grouped by gbifID,
split in `splits/field21_seed42.csv`). Items below that it does not cover are still open.

1. [ ] Grouped split: 80/10/10 by GBIF occurrence (gbifID), stratified by class, fixed seed.
   Save the file list as `splits/grouped_seed42.tsv` and use it for v1 and v2 alike.
   Better still: group by observer (`recordedBy` from `occurrence.txt`, which is on Drive).
2. [ ] Training script (timm), same hyperparameters as `../original/results/training_args.json`.
   Write down the augmentations.
3. [ ] Retrain FastViT-T12 on the grouped split. Report the image-level (leaky) and the grouped number side by side.
4. [ ] Per-class precision/recall/F1 and a confusion matrix (look-alike pairs, e.g. *Helicoverpa
   armigera* vs *Spodoptera exigua*).
5. [ ] Baselines on the same split: MobileNetV3-L, EfficientNet-B0, ResNet-50.
6. [ ] TFLite export script; fp16 vs fp32 accuracy; latency on named phones.

## Layout (when work starts)

```
fix/
  train.py, eval.py, export_tflite.py
  runs/<date>_<name>/   config.json, metrics.csv, per_class.csv, confusion.png  (weights git-ignored)
```
