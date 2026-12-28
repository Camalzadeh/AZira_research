# FastViT-T12 baseline, training seed 44 (27 Dec 2026)

Test accuracy 95.20%, macro F1 0.946 on 1,999 images. Same split and settings as
`2026-12-25_fastvit_t12_field` (seed 42); only the training seed differs.

Script: `v1-fastvit/fix/train_seeds.py` (split seed stays 42; it stops if the split differs).
Weights: `v1_baseline.pt`, folder `seed44/` in the output of the private Kaggle notebook: 
