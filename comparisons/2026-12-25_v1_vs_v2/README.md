# V1 vs V2-BioCLIP vs V2-DINO (25 Dec 2026)

Same split (`v1-fastvit/fix/splits/field21_seed42.csv`), 21 classes, same test photos, plus photos
of things outside the 21 classes. Numbers: `comparison.txt` / `comparison.json`.

## Run it
Kaggle, GPU T4 x2, Internet on. Inputs: the data notebook (`azira22.zip`) and the V1 training
notebook (`v1_baseline.pt`, `split.csv`). Script: `compare.py` (clones branch `hybrid-architecture`).

Notebook (private): https://www.kaggle.com/code/smaylyusifli/notebookd207313f68

## Reading
- Accuracy on the 21 pests is a tie.
- All three often give a pest name to a non-pest photo.
- BioCLIP is the largest and slowest model; it was not fine-tuned here.

## Current proposal (not final)
Keep V1 and retrain it with an extra "other" class (plants, harmless insects). The unknown test
species stay out of that training.

## Limits
One training run per model. The full V2 decision logic was not tested. Photos are from GBIF, not
from Azerbaijani farms.
