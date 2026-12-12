# Mobile deployment: PyTorch -> TFLite / LiteRT

How to get the v2 recognizer (DINOv3 backbone + projection neck + presence and species heads +
prototype similarity) into the AZira mobile app, which today ships TFLite fp16 / fp32 files of the
v1 FastViT-T12 model.

**Source of every number below:** `reports/tflite_investigation.json`, written by
`scripts/investigate_tflite.py` (argv `--all-methods --probe-pip litert-torch --probe-pip ai-edge-torch
--probe-pip litert-converter`, `environment.timestamp` 2026-12-12T07:59:10). Settings (field `settings`):
8 random normalized images, 15 species, 4 CPU threads, 5 warm-up + 30 timed runs, seed 0. The
results table is the script's own `summary_markdown` field, copied verbatim. Re-run the script
after any change and replace the numbers; do not edit them by hand. File sizes are MiB (2^20 bytes):
the `size_mb` fields hold MiB, and the table header of this run still says "size MB" (the script now
writes "size MiB").

## Summary

- **Works here (Windows 10, Python 3.14):** PyTorch -> ONNX (dynamo exporter, opset 18, batch 1) ->
  **onnx2tf 2.6.9, `flatbuffer_direct` backend** -> float32 `.tflite`, optionally followed by
  **litert-quantizer 0.12.0** (Google's LiteRT quantizer) for fp16 weights or dynamic-range int8.
  Works for both backbones; float32 matches PyTorch to a max abs diff of 4.95e-06 (ViT) and 2.62e-06
  (ConvNeXt) on the species logits.
- **litert-torch / ai-edge-torch** (Google's direct PyTorch -> LiteRT converter) cannot be installed
  on Windows: its dependency `litert-converter` has no Windows wheel (`install_probes`). Untested.
- **onnx2tf's own fp16 and int8 files are broken** at runtime, and onnx2tf's TensorFlow backend
  (`tf_converter`) fails to convert either backbone. Details below.
- **Recommendation:** ship the onnx2tf float32 graph quantized to **fp16 weights with
  litert-quantizer** (51.9 / 53.7 MiB vs 83.1 / 107.1 MiB float32 for ViT / ConvNeXt, output changes
  around 1e-3, see table). Use dynamic
  int8 only after an accuracy and threshold check on real validation images; for ConvNeXt it moves
  the embedding a lot.
- **On-device latency has not been measured.** Desktop CPU numbers here only rank the variants.

## Results

Backbones built from `configs/dinov3_vits16.yaml` and `configs/dinov3_convnext_tiny.yaml` with the
pinned pretrained weights (`backbones.*.pretrained` = true); neck and heads are randomly initialised,
which is enough to test conversion and numerics. Max abs diff and top-1 agreement are measured
against PyTorch fp32 on the same 8 images; "CPU median ms" is the LiteRT interpreter (XNNPACK, 4
threads, batch 1) on this desktop (`environment.cpu`: Intel64 Family 6 Model 151, 12 logical cores).

| backbone | method | precision | quantizer | status | size MB | max abs diff species logits | max abs diff embedding | top-1 agreement | CPU median ms |
|---|---|---|---|---|---|---|---|---|---|
| vit_small_patch16_dinov3.lvd1689m | litert_torch | fp32 | - | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| vit_small_patch16_dinov3.lvd1689m | litert_torch | fp16 | litert_quantizer | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| vit_small_patch16_dinov3.lvd1689m | litert_torch | fp16 | native | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| vit_small_patch16_dinov3.lvd1689m | litert_torch | dynamic_int8 | litert_quantizer | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| vit_small_patch16_dinov3.lvd1689m | litert_torch | dynamic_int8 | native | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| vit_small_patch16_dinov3.lvd1689m | onnx2tf | fp32 | - | ok | 83.1 | 4.95e-06 | 8.70e-06 | 1.000 | 66.8 |
| vit_small_patch16_dinov3.lvd1689m | onnx2tf | fp16 | litert_quantizer | ok | 51.9 | 5.72e-04 | 2.16e-03 | 1.000 | 66.7 |
| vit_small_patch16_dinov3.lvd1689m | onnx2tf | fp16 | native | failed (validate) | 41.6 | n/a | n/a | n/a | n/a |
| vit_small_patch16_dinov3.lvd1689m | onnx2tf | dynamic_int8 | litert_quantizer | ok | 21.6 | 8.66e-02 | 2.08e-01 | 1.000 | 45.4 |
| vit_small_patch16_dinov3.lvd1689m | onnx2tf | dynamic_int8 | native | failed (load) | 36.6 | n/a | n/a | n/a | n/a |
| vit_small_patch16_dinov3.lvd1689m | onnx2tf_tf | fp32 | - | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| vit_small_patch16_dinov3.lvd1689m | onnx2tf_tf | fp16 | litert_quantizer | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| vit_small_patch16_dinov3.lvd1689m | onnx2tf_tf | fp16 | native | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| vit_small_patch16_dinov3.lvd1689m | onnx2tf_tf | dynamic_int8 | litert_quantizer | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| vit_small_patch16_dinov3.lvd1689m | onnx2tf_tf | dynamic_int8 | native | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| convnext_tiny.dinov3_lvd1689m | litert_torch | fp32 | - | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| convnext_tiny.dinov3_lvd1689m | litert_torch | fp16 | litert_quantizer | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| convnext_tiny.dinov3_lvd1689m | litert_torch | fp16 | native | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| convnext_tiny.dinov3_lvd1689m | litert_torch | dynamic_int8 | litert_quantizer | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| convnext_tiny.dinov3_lvd1689m | litert_torch | dynamic_int8 | native | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| convnext_tiny.dinov3_lvd1689m | onnx2tf | fp32 | - | ok | 107.1 | 2.62e-06 | 5.42e-06 | 1.000 | 101.6 |
| convnext_tiny.dinov3_lvd1689m | onnx2tf | fp16 | litert_quantizer | ok | 53.7 | 1.16e-03 | 2.65e-03 | 1.000 | 101.5 |
| convnext_tiny.dinov3_lvd1689m | onnx2tf | fp16 | native | failed (validate) | 53.6 | n/a | n/a | n/a | n/a |
| convnext_tiny.dinov3_lvd1689m | onnx2tf | dynamic_int8 | litert_quantizer | ok | 27.5 | 6.29e-01 | 1.72e+00 | 1.000 | 334.4 |
| convnext_tiny.dinov3_lvd1689m | onnx2tf | dynamic_int8 | native | failed (load) | 27.6 | n/a | n/a | n/a | n/a |
| convnext_tiny.dinov3_lvd1689m | onnx2tf_tf | fp32 | - | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| convnext_tiny.dinov3_lvd1689m | onnx2tf_tf | fp16 | litert_quantizer | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| convnext_tiny.dinov3_lvd1689m | onnx2tf_tf | fp16 | native | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| convnext_tiny.dinov3_lvd1689m | onnx2tf_tf | dynamic_int8 | litert_quantizer | failed (convert) | n/a | n/a | n/a | n/a | n/a |
| convnext_tiny.dinov3_lvd1689m | onnx2tf_tf | dynamic_int8 | native | failed (convert) | n/a | n/a | n/a | n/a | n/a |

Further fields per result entry: max/mean abs diff of every output (presence logit, prototype
similarity too), `embedding_cosine_min`, p90 latency, input tensor spec, operator histogram and TF's
static GPU-delegate check (`analysis`), and the output tensors (`outputs`). Reference desktop latencies
of the same graph (eager PyTorch runs the export wrapper incl. prototype similarity; fp32, batch 1,
4 threads, `backbones.*.reference_latency`): ViT-S PyTorch 35.9 ms, ONNX Runtime 38.8 ms; ConvNeXt-T
PyTorch 37.2 ms, ONNX Runtime 33.1 ms.

## What works, what fails, and why

### litert-torch (formerly ai-edge-torch): not installable on Windows
`pip install litert-torch` fails to resolve: every release from 0.9.0 to 0.11.1 depends on
`litert-converter`, and 0.8.0 on `ai-edge-tensorflow`; pip reports *"No matching distribution found
for litert-converter"* (`install_probes.litert-converter`; the full resolver output is in
`install_probes.litert-torch`). The PyPI file list of `litert-converter` only has macOS arm64 and
Linux x86_64 wheels (checked on PyPI, not recorded by the script). `ai-edge-torch` now depends on
litert-torch, so it fails the same way (`install_probes.ai-edge-torch`).
`export_tflite(method="litert_torch")` is implemented against the litert-torch 0.11.1 API
(`litert_torch.convert`, `to_channel_last_io`, `generative.quantize.quant_recipes`) but has **not been
executed**; try it on Linux / WSL2 (Ubuntu) / macOS before relying on it.

### onnx2tf, `flatbuffer_direct` backend: works for float32
onnx2tf 2.x writes the TFLite flatbuffer itself (no TensorFlow graph). Conversion took 22.9 s (ViT)
and 18.9 s (ConvNeXt) (`convert_seconds`). The graph uses only builtin ops (ViT: 23 op types,
ConvNeXt: 19; `analysis.ops`): LayerNorm becomes MEAN/SUB/MUL/SQRT/DIV, the erf in GELU becomes an
ABS/SIGN/EXP approximation; no Flex/custom ops. TF's static analyzer reports both graphs as
GPU-delegate compatible (`analysis.gpu_delegate_check`), which does not guarantee runtime support.
Output tensors keep their ONNX names (`output_mapping` = `by_name`).

Its own quantized outputs are not usable:
- `model_float16.tflite` ("fp16 / native") converts *all* tensors including the input to float16
  (`input.dtype` = float16) and fails on the LiteRT CPU runtime: *"Unsupported datatype for sign
  output: FLOAT16 ... (SIGN) failed to invoke"* (the SIGN of the GELU approximation).
- `model_dynamic_range_quant.tflite` ("dynamic_int8 / native") does not even allocate:
  *"conv.cc:773 affine_quantization->quantized_dimension != 0 (3 != 0) ... (CONV_2D) failed to
  prepare"* (per-channel conv weights quantized along the wrong axis).

### onnx2tf, `tf_converter` backend (TensorFlow 2.22): fails on both backbones
- ViT-S: fails at `node_linalg_vector_norm` (the L2 normalization of the prototype-similarity
  output): `tf.norm` rejects `axis=np.int64(1)`.
- ConvNeXt-T: fails at `node_layer_norm` (channels-first LayerNorm after the NHWC transposition):
  *"Dimensions must be equal, but are 56 and 96 ... input shapes: [1,56,96,56], [96]"*.
onnx2tf 2.6.9 pins exact older versions (numpy 2.2.6, onnx 1.20.1, onnxruntime 1.26.0, TF 2.21;
`environment.requirements.onnx2tf`) that have no Python 3.14 Windows wheels, so it was installed with
`--no-deps` on newer versions (`environment.packages`; mismatches in `environment.pip_check`); the
TF-backend errors may partly come from that. Not pursued: the flatbuffer backend works.

### Quantization with litert-quantizer: works
Applied to the onnx2tf float32 file (`quantize_tflite`), both recipes load, run and keep float32
input/output:
- **fp16 (weight-only float16, `FLOAT_CASTING`):** 83.1 -> 51.9 MiB (ViT), 107.1 -> 53.7 MiB (ConvNeXt).
  Max abs diff of species logits 5.72e-04 / 1.16e-03, embedding cosine >= 0.9999997 / 0.9999996,
  top-1 agreement 1.000. Weights are stored in float16 and dequantized (DEQUANTIZE ops, 40 / 61), so
  CPU compute stays float32: desktop latency is unchanged (66.7 vs 66.8 ms ViT, 101.5 vs 101.6 ms
  ConvNeXt). The ViT file shrinks by less than half, presumably because FLOAT_CASTING only casts
  the weights of FULLY_CONNECTED / CONV-type ops and some ViT constants feed other ops (not
  verified). The GPU delegate can run fp16 compute regardless.
- **dynamic int8 (`dynamic_wi8_afp32`, int8 weights, activations quantized on the fly):** 21.6 MiB
  (ViT), 27.5 MiB (ConvNeXt). Output deviation is much larger: species logits max abs diff 8.66e-02
  (ViT) and 6.29e-01 (ConvNeXt); embedding cosine min 0.9978 (ViT) and **0.8865 (ConvNeXt)**;
  prototype-similarity max abs diff 8.67e-03 / 5.98e-02. Top-1 agreement stays 1.000 on these 8
  random images, which says little about accuracy. On this x86 desktop int8 is faster than float32
  for ViT (45.4 vs 66.8 ms) but **much slower** for ConvNeXt (334.4 vs 101.6 ms); ARM phones use
  different int8 kernels, so this must be re-measured there.

## Recommended path

Normally a single command does all of this for a trained and calibrated run (fp16 file, validation
on real validation images incl. the decision agreement with the run's thresholds, entry in
`deployment_config.json`; results in `export/export_report.json -> tflite`):

```powershell
d:\azira-pest\.venv-tflite\Scripts\python.exe scripts/export.py --run runs/<run> --tflite
```

The snippet below shows what it does:

```python
# in d:/azira-pest/.venv-tflite (see "Environment" below)
from pest_engine.export.tflite import export_tflite, validate_tflite
from pest_engine.models.recognizer import load_model_checkpoint

model, meta = load_model_checkpoint("runs/<run>/checkpoints/model.pt")
prototypes = ...  # [C, embedding_dim] class prototypes of the run (calibration/ood_state.pt)
size = meta["data_config"]["input_size"]
path = export_tflite(model, size, "runs/<run>/export/model_fp16.tflite", prototypes,
                     method="onnx2tf", quantization="fp16")      # quantizer="litert_quantizer"
report = validate_tflite(path, model, val_images, prototypes)     # real normalized val images
```

1. Export float32 with onnx2tf `flatbuffer_direct` (`method="onnx2tf"`), NHWC input (default).
2. Quantize to fp16 weights with litert-quantizer (`quantization="fp16"`, the default quantizer).
3. Validate on real validation images, not random ones: top-1 agreement, embedding cosine, and the
   decisions (known / unknown / no-pest) with the run's calibrated thresholds.
4. Keep the float32 file as the reference; measure on phones (below) before choosing int8.

## Model interface for the app

- **Input** `images`: float32, shape **[1, 224, 224, 3] (NHWC)**, batch fixed to 1
  (`results[*].input`). PyTorch and ONNX use NCHW [1, 3, 224, 224]; onnx2tf moves the channel axis
  last, which is the layout of an Android `Bitmap` / iOS `CVPixelBuffer` read as interleaved RGB, so
  the app writes pixels row by row as R, G, B floats. `nhwc=False` keeps NCHW (adds a transpose in the
  graph; only useful if the app already produces planar data).
- **Outputs** (names kept, float32; `results[*].outputs`, here with C = 15): `embedding` [1, 256],
  `presence_logit` [1], `species_logits` [1, C], `prototype_similarity` [1, C] (cosine of the
  L2-normalized embedding to each class prototype; the prototypes are baked into the file, so
  re-export whenever they change). All raw (uncalibrated).
- The app applies the calibrated post-processing of the run (`calibration/calibration.json`,
  exported as `deployment_config.json`): species `softmax(logits / T)`, presence `sigmoid(logit / T)`
  with the two presence thresholds, prototype OOD score = max of `prototype_similarity` vs its
  threshold (valid while `ood.primary` is `prototype`, the default in `configs/base.yaml`; an
  `ood.secondary` of `energy` or `msp` is computed from `species_logits` and checked against
  `ood_secondary_threshold`, the image is rejected if either gate rejects; Mahalanobis / kNN need
  extra state the app does not have, see `on_device_ood`), confidence threshold, then the decision
  order of `pest_engine/decision.py`
  (retake > no_pest > uncertain > unknown_organism > uncertain > known_pest).
- Thresholds were fitted on PyTorch float32 outputs. For any quantized file, re-check (better:
  re-fit) temperatures and thresholds with that file's outputs on the validation split.

## Preprocessing the app must replicate

From `backbones.*.data_config` (identical for both backbones): `input_size` 224, `crop_pct` 1.0,
`interpolation` bicubic, `mean` [0.485, 0.456, 0.406], `std` [0.229, 0.224, 0.225]. Same recipe as
`build_eval_transform` in `pest_engine/data/transforms.py`:

1. Decode the photo, apply the EXIF orientation, convert to RGB (not BGR, no alpha).
2. Resize so the **shorter side** = round(input_size / crop_pct) = 224 px, keeping the aspect ratio,
   with **bicubic** interpolation (torchvision uses antialiasing when downscaling).
3. **Center crop** 224 x 224.
4. Scale to [0, 1] (divide by 255), then per channel `(x - mean) / std`.
5. Write float32 values in NHWC order (H, W, then R, G, B).

Android `Bitmap.createScaledBitmap(..., filter=true)` is bilinear, not bicubic; small differences
are expected. Add a golden test: run 5-10 fixed photos through the Python pipeline and the app and
compare the outputs before release.

## Precision recommendations

- **Default: fp16 weights (litert-quantizer)**: 51.9 MiB instead of 83.1 MiB (ViT) and 53.7 MiB
  instead of 107.1 MiB (ConvNeXt) with output changes in the 1e-3 range (table). Matches what the
  app ships for v1 (fp16 + fp32). With the GPU delegate, allow fp16 precision for speed.
- **Do not use onnx2tf's native float16 / dynamic-range files** (fail on LiteRT, see above).
- **Dynamic int8**: smallest files; consider it for ViT-S only after measuring accuracy and OOD
  acceptance on the validation split. For ConvNeXt-T the embedding drift (cosine min 0.8865) would
  shift the prototype OOD threshold; avoid unless re-calibrated and re-evaluated.
- **Full-integer (static) int8**: not investigated (needs calibration images; transformer
  LayerNorm/softmax are usually sensitive). Only worth it for NPU delegates.

## On-device latency: still to be measured

The desktop numbers (x86, XNNPACK) only rank variants; on this machine the LiteRT interpreter is
slower than ONNX Runtime and PyTorch for the same graph (see Results). Measure on real phones,
with the phone model written down, for fp32, fp16 and (ViT) dynamic int8, CPU (XNNPACK, 4 threads)
and GPU delegate, using the LiteRT `benchmark_model` tool (warm median over >= 50 runs) plus the app's
end-to-end time including preprocessing:

| phone (model name) | SoC | OS | backbone | precision | delegate | threads | median ms | source |
|---|---|---|---|---|---|---|---|---|
| TODO: low-end Android used by AZira farmers | | | | | | | | |
| TODO: mid-range Android | | | | | | | | |
| TODO: iPhone | | | | | | | | |

## Environment

The converters live in a separate environment so the main `.venv` stays TF-free (the module imports
everything lazily; `tests/test_tflite.py` skips the conversion tests when they are missing):

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe" -m venv --system-site-packages d:\azira-pest\.venv-tflite
$py = "d:\azira-pest\.venv-tflite\Scripts\python.exe"
& $py -m pip install tensorflow==2.22.0 ai-edge-litert==2.4.1 litert-quantizer==0.12.0
& $py -m pip install --no-deps onnx2tf==2.6.9          # its exact pins have no py3.14 Windows wheels
& $py -m pip install tf-keras==2.22.0 sng4onnx==2.0.1 sne4onnx onnxsim==0.8.1 psutil tqdm
& $py -m pip install --no-deps torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install timm==1.0.32 onnxruntime==1.32.0 onnxscript==0.7.2 onnx-ir==1.2.0 pillow==13.0.0 pytest==9.2.0 matplotlib==3.11.2
```

(torch, numpy, scikit-learn, scipy and PyYAML come from the base interpreter via
`--system-site-packages`; the versions actually used are recorded in `environment.packages`, onnx2tf's
own pins in `environment.requirements.onnx2tf` and the resulting mismatches in `environment.pip_check`.)

Reproduce (from `v2/`; needs the pinned backbone weights, `--probe-pip` queries PyPI):

```powershell
d:\azira-pest\.venv-tflite\Scripts\python.exe scripts/investigate_tflite.py --all-methods --probe-pip litert-torch --probe-pip ai-edge-torch --probe-pip litert-converter
d:\azira-pest\.venv-tflite\Scripts\python.exe -m pytest tests/test_tflite.py -q
```

Without `--all-methods` the script follows the fallback order (litert_torch, then onnx2tf only if
it failed). Converted files go to `runs/<date>_tflite_investigation/` (`*.tflite` / `*.onnx` are
git-ignored).

Notes: onnx2tf sets `CUDA_VISIBLE_DEVICES=-1` inside the process, seeds Python's and NumPy's global
RNGs, silences all Python warnings and calls the `onnxsim` CLI (importing TensorFlow also changes the
warnings filters and Python's RNG). `convert_onnx2tf` puts the venv's `Scripts` folder on `PATH`, and
every converter call restores environment variables, warnings filters and both RNG states afterwards.
onnx2tf also rewrites its input ONNX file, so it works on a copy, and its onnxsim step leaves
staging copies of the weights behind, which are deleted.

## Limitations

- Heads are random and inputs are random normalized pixels: the numbers show conversion fidelity,
  not accuracy. Repeat `validate_tflite` (and the evaluation) with a trained checkpoint and real
  validation images before shipping.
- litert-torch path untested (not installable here). GPU-delegate compatibility is only TF's static
  check. No phone measurements yet.
