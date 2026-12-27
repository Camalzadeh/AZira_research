# More harmless relatives in "other" (26 Dec 2026), experiment, not adopted

Same as the "other" run of 25 Dec, with 4,260 more "other" photos from 54 more relative species.
Script: `v1-fastvit/fix/train_lookalike.py`. Weights `v1_look.pt` are not in git; they are in the
output of the private Kaggle notebook `notebook3dca7fd7e9` (suggested name `azira-v1-lookalike`).

Results against "V1 + other": `other_comparison.txt`.

| | V1 + other | + relatives |
|---|---|---|
| Unknown test photos called a pest | 30.8% | 26.4% |
| Look-alikes called a pest | 58.7% | 45.3% |
| Plants called a pest | 4.2% | 9.2% |
| Pest top-1 accuracy | 94.7% | 93.5% |
| Pest photos accepted | 94.9% | 95.1% |
| Accuracy when accepted | 97.4% | 97.4% |
| Dev unknowns called a pest | 37.5% | 36.3% |

- The drop in unknown photos called a pest and the drop in top-1 accuracy are both outside noise.
- Accepted share and accuracy when accepted did not change.
- Dev unknowns barely improved.
- Genus overlap with the new species: 60 of 1,139 test unknowns (*Noctua pronuba*) and 80 of 520
  dev unknowns (*Aphis fabae*, *Curculio glandium*). Still to do: repeat the comparison without
  them. Until then the look-alike gain is not confirmed.

Threshold: `threshold.json`. Test photos are from GBIF, not from Azerbaijani farms. Some photos are
not Creative Commons and many are non-commercial (see `other_manifest.csv`).
