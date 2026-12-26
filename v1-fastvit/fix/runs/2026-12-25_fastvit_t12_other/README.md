# V1 with an extra "other" class (25 Dec 2026)

FastViT-T12 trained on the 21 pests (same split as before) plus a 22nd class "other": GBIF photos
of crops and weeds, harmless insects and harmless relatives of the pests (`other_manifest.csv`).
Script: `v1-fastvit/fix/train_other.py`. Weights (`v1_other.pt`) are not in git.

Results against the old V1 on the same photos: `other_comparison.txt`.

- Non-pest photos are called a pest much less often, above all plants.
- Accuracy on the pests did not change beyond noise.
- Look-alike insects are still often named as a pest.

A photo is named as a pest only if the top class is not "other" and the `not_other` score passes a
threshold set on validation photos. The threshold value was not saved; recompute it before export.

The test photos are from GBIF, not from Azerbaijani farms.

Weights: `v1_other.pt` in the output of https://www.kaggle.com/code/smaylyusifli/notebookc1cc0facde (private).
The threshold passes 95% of validation pest photos; dev unknown photos only choose the score.
Some test unknown species share a genus with "other" training species; that analysis is still to do.
