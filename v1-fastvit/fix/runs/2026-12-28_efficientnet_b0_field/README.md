# EfficientNet-B0 baseline (28 Dec 2026)

Test accuracy 95.05%, macro F1 0.941 on 1,999 images; 4,034,449 parameters. Same split, settings,
256 px input and seed (42) as `2026-12-25_fastvit_t12_field`; mean, std, crop and interpolation are
the model's timm defaults (`config.json`). One seed only.

Script: `v1-fastvit/fix/train_baselines.py`. Weights: `baseline.pt`, folder `efficientnet_b0/` in the output of
the private Kaggle notebook: 
