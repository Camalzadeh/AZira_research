# MobileNetV3-Large baseline (28 Dec 2026)

Test accuracy 94.95%, macro F1 0.943 on 1,999 images; 4,228,933 parameters. Same split, settings,
256 px input and seed (42) as `2026-12-25_fastvit_t12_field`; mean, std, crop and interpolation are
the model's timm defaults (`config.json`). One seed only.

Script: `v1-fastvit/fix/train_baselines.py`. Weights: `baseline.pt`, folder `mobilenetv3_large_100/` in the output of
the private Kaggle notebook: 
