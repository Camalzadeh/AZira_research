# FastViT-T12 trained on CC0 / CC BY photos only (experiment, not adopted)

Script: `../../train_open.py`. Photos: `data/fetch_open_photos.py`, listed with licence and author in
`data/meta/open_manifest.csv` (CC BY needs that credit). Settings and seed 42 as in `train.py`.

Training uses 12,192 open photos. Validation (2,005) and test (1,999) are the frozen split, so the
result is comparable with the seed-42 baseline. No val/test occurrence is in training.

| | Baseline | Open licence only |
|---|---|---|
| Accuracy | 95.30% | 87.79% |
| Macro F1 | 0.947 | 0.853 |

Largest F1 drops: Grapholita funebrana 0.958 to 0.491 (11 training photos), Hyalopterus pruni
0.857 to 0.690, Aphis gossypii 0.914 to 0.771, Tuta absoluta 0.924 to 0.786, Calliptamus italicus
0.934 to 0.809, Agrotis segetum 0.970 to 0.861. The last two have more than 1,100 photos each, so
thin classes are not the only cause; the cause was not tested.

One run, one seed. The licence statement covers the training photos only: the ImageNet starting
weights have their own terms, and val/test include non-commercial photos.

Weights (`v1_open.pt`) are not in git: output of the Kaggle notebook `azira-v1-open` (account smaylyusifli).
