# FastViT-T12 baseline exported to TFLite (28 Dec 2026)

`v1_baseline.pt` (seed 42) converted with litert-torch; fp16 stores the weights in float16. FastViT's
training branches are merged before export (same function, fewer layers).

| File | Size | Test accuracy | Same answer as PyTorch |
|---|---|---|---|
| fastvit_t12_fp32.tflite | 26.11 MB | 95.30% | 100% of 1,999 |
| fastvit_t12_fp16.tflite | 13.18 MB | 95.30% | 100% of 1,999 |

Input `[1, 256, 256, 3]` float32. Preprocessing is not in the model: see `export.json`.
Accuracy was measured with the LiteRT interpreter on a Kaggle CPU. Phone latency is not measured yet.

Script: `v1-fastvit/fix/export_tflite.py`. The .tflite files are not in git; they are in the output of
the private Kaggle notebook: 
