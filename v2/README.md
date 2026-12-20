# v2: open-set pest recognition engine (Guardian-X / AZira)

Package `pest_engine` (`src/pest_engine`), scripts in `scripts/`, configs in `configs/`. Two DINOv3
backbones are compared on the same grouped split: **ViT-S/16** (`configs/dinov3_vits16.yaml`) and
**ConvNeXt-Tiny** (`configs/dinov3_convnext_tiny.yaml`).

## Status

- **Nothing has been trained on the real dataset yet and no results exist.** The GBIF images are
  not on the development machine. Every run so far used procedurally generated synthetic images
  (`scripts/make_synthetic_dataset.py`) or random-init tiny models in the tests; numbers from those
  runs mean nothing about pest recognition and are not reported anywhere.
- The code path data preparation -> training -> calibration -> export -> benchmark -> evaluation ->
  inference -> comparison is implemented and covered by CPU tests (`pytest`, see Testing) and was run
  end to end on the GPU with the real pretrained backbones on synthetic data.
- The pinned backbone checkpoints are verified: `reports/checkpoint_verification.json`
  (`all_ok: true`, SHA-256 of both weight files and of the DINOv3 `LICENSE.md` at the pinned
  revisions, forward pass at 224 px). `--compare-official` (against Meta's gated `facebook/dinov3-*`
  repos) has not been run yet: it needs an `HF_TOKEN` with access.
- Mobile (TFLite) conversion was investigated: `docs/mobile_deployment.md`, numbers in
  `reports/tflite_investigation.json` (random heads, random inputs; conversion fidelity only).

Next step for the team: copy the dataset in, edit the data config roots, run the commands below.

A second recogniser, the hybrid image-text design (few-shot gallery + zero-shot species text on a
BioCLIP-style encoder), lives in `src/pest_engine/hybrid/`; see `docs/hybrid.md`. It is written
but has not been run.

## Architecture

```
photo (any size, EXIF orientation applied, RGB)
  |
  +--> image-quality gate on the ORIGINAL image (size, blur, exposure, clipping, contrast) --fail--> retake
  |
  v  evaluation preprocessing: resize shorter side to input_size / crop_pct (bicubic), center crop, normalize
DINOv3 backbone (timm, pinned + SHA-256-verified weights)
  |   ViT-S/16: normalized CLS token (384-d)   |   ConvNeXt-T: pooled, normalized features (768-d)
  v
neck: Linear -> LayerNorm  = embedding (model.embedding_dim, default 256)
  |-- presence head  -> presence_logit         "is any organism visible?" (only if pest-free images exist)
  |-- species head   -> species_logits [C]      known species
  '-- embedding ------> OOD scorers             prototype (cosine to class means) | Mahalanobis | kNN
                         (+ logit scorers)      energy | max softmax; reference statistics = TRAIN known species
  v
calibrated decision logic (temperatures + thresholds fitted on VALIDATION, calibration/calibration.json)
  -> known_pest | unknown_organism | no_pest | uncertain | retake
```

Decision order (`src/pest_engine/decision.py`, first matching rule wins):

1. `retake` - the quality gate failed (`decision.quality_check`, thresholds in `quality`).
2. `no_pest` - presence probability < `presence_t_absent` (only if `presence_used`, see below).
3. `uncertain` - presence probability in the band [`presence_t_absent`, `presence_t_present`) (idem).
4. `unknown_organism` - the primary OOD score, or the optional secondary one, is below its threshold.
5. `uncertain` - calibrated top-1 probability < `confidence_threshold` or top-1 minus top-2 <
   `min_margin`.
6. `known_pest` - otherwise; `species` = top-1 class.

`presence_used` (in `calibration/calibration.json`) is true only if the presence head was trained
(pest-free training images), the validation split has both pest and pest-free images, and
`decision.use_presence` is not `false`. OOD rejection never produces `no_pest` (it gives
`unknown_organism`); `no_pest` comes only from the presence gate, which is checked before the OOD
gate, so an image with presence probability < `presence_t_absent` is `no_pest` whatever its OOD score
(a pest-free photo is out of distribution for the species too). Non-finite outputs fail safe
(`unknown_organism` / `uncertain`).

**Why softmax alone is not used for rejection.** A softmax over the known species always sums to 1,
so a photo of an unseen species, a beneficial insect or an empty leaf is spread over the known
classes and is often assigned to one of them with high confidence. Rejection therefore uses
distances in the embedding space to statistics of the training images (prototype cosine by default,
`ood.primary`), a separate presence head for "nothing there", and a temperature-scaled softmax only
for the last question "is the known-species call confident enough". All OOD methods are fitted and
evaluated side by side; only the primary one decides.

## Data protocol

Sources (`configs/data/base.yaml`, all optional except `species`):

| source | category | use |
|---|---|---|
| `species` | known (or unknown if held out) | one folder per pest species; old `train/val/test` sub-folders are merged and re-split |
| `pest_free` | pest_free | images without any organism; trains the presence head |
| `other_organisms` | other | non-target insects / organisms; open-set evaluation (and training data for the presence head / optional outlier exposure) |
| `unknown_species` | unknown | extra species never trained on; open-set test only |

- **Grouping.** Files are named `<gbifID>_<hash>.<ext>`; the group of an image is its GBIF
  occurrence (`grouping.filename_regex`), merged with exact duplicates (SHA-256) and near duplicates
  (dHash, `dedup.max_hamming`; mirrored and 90 / 180 / 270 degree rotated copies count too, since
  training augmentation flips and rotates). Duplicate copies stay linked to the group also when they
  are dropped (`dedup.action: drop`). Whole groups go to one split, stratified per species.
  Duplicates with different labels are excluded.
- **Leakage check** (groups, hashes and near duplicates across splits, unknown images in train,
  held-out species in the known list, other organisms in train if `split.other_organisms_in_train`
  is false). A generated split must be clean or `prepare_data.py` fails. An imported split
  (`split.existing_split_file`) only warns; the result is stored in `class_map.json`, and every
  evaluation report and run comparison on such a split carries a leakage warning.
- **Held-out species = genuinely unseen.** `holdout.unknown_classes` (or `holdout.auto_count`, seeded)
  removes species from training entirely; their images go to test as `unknown`. They are never
  trained on and never used to choose thresholds. `holdout.val_unknown_classes` can put other held-out
  species into val for diagnostics only (they appear in `calibration.json -> diagnostics`; no
  temperature, threshold or static-INT8 calibration range is fitted on them).
- **Train / val / test roles.** OOD reference statistics are fitted on **train** images of known
  species only (`fit_scorers` refuses any other split). Temperatures and every threshold are chosen on
  **val** only (known, other and pest-free images). **Test** is read only by `evaluate.py`. Each step
  checks the split fingerprint of the prepared data (split assignment and SHA-256 of every image)
  against the one the model was trained on.
- **Without pest-free images** the presence head is not trained (`presence_trained: false` in
  `checkpoints/model.pt`), the presence gate is disabled and **no `no_pest` decision is possible**:
  an empty-leaf photo can only come out as `unknown_organism`, `uncertain`, `retake` or (wrongly)
  `known_pest`.
  The GBIF species dataset alone has no pest-free images.
- **Without other organisms** the `other` rows of the OOD / open-set metrics are `n/a` and outlier
  exposure (`loss.outlier_exposure_weight`) has nothing to work on.

### The two data configs

| config | protocol | use it for |
|---|---|---|
| `configs/data/gbif15_holdout3.yaml` | 3 species held out (`holdout.auto_count: 3`) as genuinely unseen test unknowns; 12 known | benchmarking: backbone comparison and open-set rejection on real unseen species |
| `configs/data/gbif15_all_known.yaml` | all species known (`holdout.auto_count: 0`); open-set data only from `unknown_species` / `other_organisms` roots | training the model that ships |

The model configs default to `data.prepared_dir: prepared/gbif15_holdout3`. Train the deployment
model as its own experiment, so that it gets its own run folders and is never confused with (or
resumed as) a benchmark run:

```powershell
python scripts/train.py --config configs/dinov3_vits16.yaml --set data.prepared_dir=prepared/gbif15_all_known --set experiment.name=dinov3_vits16_all_known
```

## Setup

Windows / PowerShell, Python 3.14 (`pyproject.toml` requires >= 3.10; only 3.14 has been used). From
the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e ".\v2[export,dev]"
```

Install torch **and torchvision together** from the CUDA wheel index first (`cu128` = CUDA 12.8
wheels, needed for RTX 50-series GPUs; pick the index matching your driver): if torchvision is
missing when the editable install runs, pip takes CPU wheels from PyPI, which replace the CUDA build
of torch. `requirements.txt` lists the same dependencies for `pip install -r`. Optional extras:
`tensorboard`, `official` (transformers, only for `verify_checkpoints.py --compare-official`). The
`export` extra installs the CPU build of ONNX Runtime; ONNX latency on CUDA needs `onnxruntime-gpu`
instead (otherwise the benchmark records the CUDA ONNX runs as skipped). With a CUDA GPU, training
uses AMP (bf16 when supported, else fp16; `train.amp`, `train.amp_dtype`); everything also runs on
CPU, slowly.

All commands below are run from `v2/` with the venv active (`..\.venv\Scripts\Activate.ps1`; if
PowerShell blocks scripts, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or replace
`python` by `..\.venv\Scripts\python.exe`). The scripts find `src/` themselves; the editable install
is needed for `import pest_engine` in your own code. Relative paths in configs are resolved against
`v2/`; `--config` and `--run` arguments against the current folder first, then against `v2/`.

## Commands

**Verify the pinned checkpoints** (downloads them once into the Hugging Face cache):

```powershell
python scripts/verify_checkpoints.py
```

This rewrites the committed `reports/checkpoint_verification.json` with your environment and time
stamps; `--out PATH` writes the report elsewhere.

**Prepare the data.** Edit the roots in `configs/data/gbif15_holdout3.yaml` (`sources.species.root`,
optionally `pest_free`, `other_organisms`, `unknown_species`), then:

```powershell
python scripts/prepare_data.py --config configs/data/gbif15_holdout3.yaml
```

Read `prepared/gbif15_holdout3/audit.md` (exclusions, duplicates, class balance, held-out species,
leakage check) before training.

**Train** (one run folder `runs/<date>_<experiment.name>/` per model):

```powershell
python scripts/train.py --config configs/dinov3_vits16.yaml
python scripts/train.py --config configs/dinov3_convnext_tiny.yaml
```

**Resume:** run the same command again; the latest unfinished run of that experiment is resumed from
`checkpoints/last.pt` with its saved `config.yaml` (`--set` and config-file changes are then ignored,
with a warning listing the differing keys). A run is only resumed automatically if the requested
config agrees with the saved one on the prepared data, input size, model, loss, stages and seed;
otherwise the command stops and asks for `--new` (better: a new `experiment.name`) or `--run-dir`.
`--run-dir runs/<date>_dinov3_vits16` picks a folder (and resumes it with its saved config), `--new`
forces a new one, `--max-epochs-this-session N` stops after N epochs.

**Calibrate, export, benchmark, evaluate** a finished run (in this order: the export goes before
the benchmark so that ONNX latency is measured, the evaluation report picks up the benchmark):

```powershell
python scripts/calibrate.py --run runs/<date>_dinov3_vits16
python scripts/export.py --run runs/<date>_dinov3_vits16
python scripts/benchmark.py --run runs/<date>_dinov3_vits16
python scripts/evaluate.py --run runs/<date>_dinov3_vits16
```

`benchmark.py` takes `--devices cpu cuda --batch-sizes 1 32 --iters N --warmup N`; `evaluate.py`
takes `--split val` (diagnostics, written to `eval_val/`; the default is the run's
`evaluation.split`, i.e. test) and `--no-quality`. These steps read their settings from
`<run>/config.yaml` and take no `--set`: to change the calibration, decision, quality or export
settings of a trained run, edit that file and re-run calibrate -> export -> benchmark -> evaluate.
A failing step writes its traceback to its log file (e.g. `calibration/calibrate.log`).

**Inference** (one JSON line per image, strict JSON; `--dir` scans recursively):

```powershell
python scripts/infer.py --run runs/<date>_dinov3_vits16 --images photo1.jpg photo2.jpg
python scripts/infer.py --run runs/<date>_dinov3_vits16 --images "field_photos/*.jpg"
python scripts/infer.py --run runs/<date>_dinov3_vits16 --dir field_photos --backend onnx --out results.jsonl
```

`--images` expands wildcards itself (PowerShell does not for native programs); a path or pattern
that matches no file stops the command before any image is processed. An unreadable image gives
`retake` with an `error` field.

From Python: `from pest_engine.inference import Predictor; Predictor("runs/<run>").predict("photo.jpg")`.

**Both models end to end + comparison** (train/resume -> calibrate -> export -> benchmark ->
evaluate for each config, then `reports/comparison_<date>.md` + `.json`):

```powershell
python scripts/run_experiment.py --config configs/dinov3_vits16.yaml --config configs/dinov3_convnext_tiny.yaml
```

Options: `--set k=v` (applies to every config), `--new`, `--run-dir DIR` (single config; for a finished
run only the post-training steps run again), `--skip-export`, `--skip-benchmark`, `--compare-out PATH`.
Run folders and the configs they will really use are resolved before anything trains (a refused
resume or configs with different prepared folders stop the command at once). If training finished
but a later step failed or was interrupted, the same command picks the run up again and only runs
the post-training steps (its evaluation is missing); `--new` starts new training runs instead. The
comparison uses each run's `evaluation.split`. Already evaluated runs can be compared with
`python scripts/compare_runs.py runs/<run A> runs/<run B> --out reports/comparison.md` (pass
`runs/<run>/eval_val/metrics.json` files for another split).

**Try everything on synthetic data first** with the real pretrained backbones (writes only below the
given folder; most of the time goes into the CPU latency grid, add `--skip-benchmark` to skip it):

```powershell
python scripts/make_synthetic_dataset.py --out D:/tmp/synth
python scripts/prepare_data.py --config D:/tmp/synth/synthetic_data.yaml
python scripts/run_experiment.py --config configs/dinov3_vits16.yaml --config configs/dinov3_convnext_tiny.yaml --set data.prepared_dir=D:/tmp/synth/prepared --set experiment.output_root=D:/tmp/synth/runs --set train.stages.0.epochs=1 --set train.stages.1.epochs=1 --set train.stages.2.epochs=1 --set train.max_steps_per_epoch=3 --set train.batch_size=16 --set data.num_workers=2 --set quality.min_side=64 --compare-out D:/tmp/synth/comparison.md
```

## Configuration guide

`configs/base.yaml` lists every key with its default; model configs only override keys that exist
there (typos fail). Override any key with `--set key.path=value` when training (`train.py`,
`run_experiment.py`; lists by index: `--set train.stages.0.epochs=2`). The run then keeps its
resolved config in `<run>/config.yaml`, which every later step reads: change post-training settings
(`calibration.*`, `ood.*`, `decision.*`, `quality.*`, `export.*`, `benchmark.*`, `evaluation.*`) of a
trained run by editing that file and re-running the steps from calibrate on.

| key | default | what |
|---|---|---|
| `data.prepared_dir` | `prepared/gbif15_holdout3` | output of `prepare_data.py`; the split every step uses |
| `data.input_size` | 224 | same for both backbones |
| `data.num_workers` | 4 | training loader processes (validation uses half); every worker is a separate process with its own copy of torch, so raise it only with enough free RAM |
| `data.sampler` | none | `class_balanced` / `sqrt_balanced` for imbalanced classes |
| `data.augment.*` | see file | phone-photo augmentation (rot90, blur, JPEG, noise, erasing ...) |
| `model.embedding_dim` | 256 | neck size = OOD embedding |
| `model.species_head` | linear | or `cosine` |
| `loss.class_weighting` | none | `inverse`, `sqrt_inverse`, `effective_number` |
| `loss.outlier_exposure_weight` | 0.0 | > 0 pushes `other` images to a uniform species distribution |
| `train.batch_size` / `train.amp` | 64 / true | lower the batch size (or set `model.backbone.grad_checkpointing`) when GPU memory runs short; see the note below the table |
| `train.stages` | heads: 8 epochs, backbone frozen; partial: 10 epochs, `backbone_trainable_fraction` 0.35; full: 15 epochs, `layer_decay` 0.75 | each stage starts from the previous stage's best checkpoint |
| `train.monitor` | `val/species_macro_f1` | best checkpoint and early stopping (`early_stopping_patience` 4) |
| `ood.methods` / `ood.primary` | all five / `prototype` | `ood.secondary` rejects if either method rejects (both thresholds go into `deployment_config.json`) |
| `calibration.ood_target_tpr` | 0.95 | share of known val images the OOD gate accepts |
| `calibration.species_target_selective_accuracy` | 0.95 | accuracy required among accepted known val images |
| `calibration.presence_target_recall` / `_fpr` | 0.98 / 0.05 | presence band on val |
| `calibration.overrides` | {} | hand-set thresholds, e.g. `{ood_threshold: 0.4}` (recorded in `overrides_applied`) |
| `decision.quality_check` / `decision.use_presence` / `decision.min_margin` | true / auto / 0.0 | decision policy switches (`quality_check` is the only on / off switch of the quality gate) |
| `quality.*` | see file | retake thresholds (heuristics; tune on real farmer photos) |
| `benchmark.*` | cpu + cuda, batch 1 and 32 | latency grid |
| `export.quantize_dynamic` / `export.int8_keep_mlp_down_proj_float` / `export.quantize_static` / `export.tflite` | true / true / false / false | export variants |

GPU memory on Windows: when training needs more GPU memory than is free, the NVIDIA driver may
silently fall back to system memory instead of raising an out-of-memory error, and training becomes
many times slower. The trainer logs the peak reserved GPU memory per epoch (`gpu/max_reserved_mib` in
`metrics.jsonl`) and warns when it nears what was free at the start. Setting *CUDA - Sysmem Fallback
Policy* to *Prefer No Sysmem Fallback* in the NVIDIA Control Panel turns such an overflow into a real
out-of-memory error.

**Fair-comparison rule:** both models must use the same `data.prepared_dir` (same split
fingerprint), the same `data.input_size` and the same stages / epochs / batch size. `compare_runs`
refuses runs with different split fingerprints or evaluation splits, or with different evaluation
settings (quality gate on / off and its thresholds, decision settings, calibration targets and
overrides, OOD methods), and flags runs on a split that failed the leakage check.
`run_experiment.py` checks the configs the runs will really use (a resumed run keeps its saved
config) before training anything: it refuses different prepared folders or evaluation settings and
warns when input size or stages differ.

## Outputs per run folder

```
runs/<date>_<name>/
  config.yaml env.json state.json        resolved config, environment + sample counts, training progress
  class_map.json splits.tsv              class order and the exact split used (copied from the prepared folder)
  train.log metrics.jsonl metrics.csv    per-epoch train / val metrics
  checkpoints/last.pt best_<stage>.pt model.pt      (git-ignored)
  calibration/calibration.json           temperatures, thresholds, targets, val diagnostics, fitted_on
  calibration/ood_state.pt               fitted OOD scorers (train known species)   (git-ignored)
  calibration/reliability_val.png
  export/model.onnx model_int8.onnx [model_int8_static.onnx] [model_fp16.tflite]   (git-ignored)
  export/deployment_config.json          everything the app needs besides the model file
  export/export_report.json              validation, INT8 / TFLite comparison + decision agreement, sizes
  export/DINOv3_LICENSE.md               licence copy shipped with the weights
  benchmark/benchmark.json               parameters, sizes, latency grid, environment
  eval/metrics.json report.md per_class.csv predictions.csv *.png    (eval_<split>/ for val / train)
  calibration/calibrate.log export/export.log benchmark/benchmark.log eval/evaluate.log
```

File sizes in the JSON outputs (`size_mb` keys) and reports are MiB (2^20 bytes).

Images (`*.jpg`, `*.png`, ...), `*.pt`, `*.onnx` and `*.tflite` are git-ignored (repository
`.gitignore`), so the figures linked from `report.md` stay local; the small JSON / Markdown / CSV /
YAML / log outputs are meant to be committed with the run.

## Metrics reported

`eval/metrics.json` and `report.md` (all computed on the test split; `n/a` when not computable):

- closed-set (known test images, argmax, no rejection): accuracy, balanced accuracy, macro / weighted
  precision, recall, F1, per-class table, confusion matrix;
- calibration before / after temperature scaling: ECE, MCE, NLL, Brier, reliability diagram;
- selective prediction: risk-coverage curve, AURC, accuracy at fixed coverages;
- OOD per method for unknown species, other organisms and both: AUROC, AUPR-in / -out, FPR at 95 % TPR;
- presence (if used): AUROC, average precision, FPR (pest-free declared present), FNR (pest declared
  absent), uncertain-band rate;
- open-set decisions per category: known acceptance rate and accuracy among accepted, unknown /
  other rejection, flagged-unknown and as-no-pest rates, pest-free no-pest / false-pest rates,
  decision matrix;
- operating point (the calibrated thresholds), image-quality retake rates and issue counts,
  parameters, file sizes and latency (from `benchmark/benchmark.json`).

The report warns when the backbone was randomly initialized, when the split failed the leakage
check, and when the evaluated split is not test. The comparison's headline table separates the
outcomes for unknown species: not accepted as `known_pest` at all, flagged `unknown_organism`,
declared `no_pest` (must stay near zero) and sent to retake.

## Deployment

- **ONNX** (`export/model.onnx`, fp32, opset 18, dynamic batch): input `images` float32 NCHW
  `[batch, 3, H, W]`, already preprocessed; outputs `embedding`, `presence_logit`, `species_logits`,
  `prototype_similarity` (cosine to the class prototypes, baked in). Validated against PyTorch
  (`export.atol`) and recorded in `export_report.json`. `deployment_config.json` holds the exact
  preprocessing, class names, calibrated temperatures and thresholds (with `ood.secondary` also
  `ood_secondary` / `ood_secondary_threshold`: reject if either gate rejects), the decision order, the
  quality thresholds and which OOD methods can run on the device (prototype, energy, MSP; Mahalanobis
  / kNN need `ood_state.pt`, a warning is written if one of them is primary or secondary).
- **INT8 caveat.** Dynamic INT8 (`model_int8.onnx`) quantizes MatMul / Gemm weights; heads and
  prototype similarity stay float. DINOv3's very large MLP activations make per-tensor INT8 of the
  GELU-fed MLP down projections inaccurate, so they are kept in float by default
  (`export.int8_keep_mlp_down_proj_float`; bigger file, closer to fp32). Thresholds were fitted on
  float outputs: check `export_report.json -> quantization.*.vs_fp32_onnx` (output differences and
  decision agreement) on the trained model before shipping INT8. Static QDQ INT8 is opt-in.
- **TFLite / mobile.** Conversion needs the separate environment `d:\azira-pest\.venv-tflite`
  (setup in `docs/mobile_deployment.md`); the recommended path is onnx2tf + litert-quantizer fp16
  weights. `d:\azira-pest\.venv-tflite\Scripts\python.exe scripts/export.py --run runs/<run> --tflite`
  writes `export/model_fp16.tflite` (NHWC `[1, H, W, 3]`, batch 1) and validates it on the validation
  images: output differences against PyTorch, and against the fp32 ONNX model the output differences
  plus the decision agreement with the run's thresholds (`export_report.json -> tflite.vs_fp32_onnx`,
  as for INT8). A file with missing or non-finite outputs gets status `failed_validation` and is not
  listed in `deployment_config.json`. In the main environment the TFLite step is recorded as skipped.
  On-device latency has not been measured.

## Licensing

- **DINOv3 weights** (timm mirrors of Meta's release, pinned in the model configs) are under the
  **DINOv3 License** (`license_name: dinov3-license` in `reports/checkpoint_verification.json`). It
  grants a royalty-free licence to use, modify and distribute the materials and derivatives, which
  allows commercial use. Anything DINOv3-derived that is distributed (fine-tuned checkpoints, ONNX /
  TFLite files in the app) must ship with a copy of the licence: `export.py` copies `LICENSE.md` of
  the pinned revision to `export/DINOv3_LICENSE.md`. Meta's website version of the licence also asks
  for a "Built with DINOv3" notice (put it in the app's credits). Prohibited: uses that violate
  trade controls (military / warfare, nuclear, espionage, weapons, ITAR), reverse engineering of the
  materials; publications must acknowledge DINOv3. Read the full text before release.
- **Do not use the `*.eupe_*` timm DINOv3 variants**: they are under a non-commercial research
  licence. `create_backbone` refuses them.
- **GBIF images** carry per-image licences (`../data/meta/image_licences.csv`); per
  `../data/README.md` about 45 % are non-commercial and some have no licence. Images are never
  committed; whether a model trained on them may ship commercially is a decision for the project lead.

## Testing

```powershell
python -m pytest -q
```

All tests run on the CPU with tiny random-init backbones and small synthetic images
(`tests/conftest.py` builds one synthetic dataset per session with the real preparation pipeline).
They check the data pipeline (scan, audit, dedup incl. mirrored / rotated copies, grouped split,
leakage), losses, freezing / resume (incl. a crash between the best and the last checkpoint), OOD
scorers, calibration, the decision order, metrics, ONNX export / INT8, benchmarking, and end to end:
train -> calibrate -> export -> benchmark -> evaluate (library and CLI), interrupted training resumed
through `run_experiment.py` (and refused for other prepared data), PyTorch vs ONNX predictor
agreement, the protocol guards (OOD reference fitted on train, calibration on val, held-out species in
val diagnostics only, warnings for random-init runs and leaky splits) and run comparison. TFLite
tests are skipped in the main environment (run them with `.venv-tflite`).

They prove that the pipeline runs and respects the data protocol. They do **not** say anything about
accuracy, calibration quality or OOD rejection on real pest photos: the models are random and the
images are drawn shapes.

## Known limitations / open issues

- No training on real data yet; all quality numbers are still to be produced by these scripts.
- The GBIF dataset has no pest-free images, so `no_pest` is impossible until a `pest_free` source is
  added; `other_organisms` and `unknown_species` sources are also still to be collected.
- Calibration, evaluation and the PyTorch `Predictor` run in fp32 (whatever `train.amp` says), the
  numerics of the exported ONNX model: bf16 autocast moved the OOD scores enough to flip decisions
  near the thresholds in the GPU smoke run. Quantized files (INT8, fp16 TFLite) change the outputs
  more: re-check the decision agreement (`export_report.json`), better re-fit the thresholds on their
  outputs, before shipping one.
- The quality-gate thresholds are heuristics, not tuned on farmer photos.
- INT8 and TFLite accuracy are only measured on synthetic / random inputs so far; on-device latency
  is unmeasured; litert-torch could not be installed on Windows (`docs/mobile_deployment.md`).
- `verify_checkpoints.py --compare-official` needs access to Meta's gated repos.
- `env.json` records `git_commit: null` when `git` is not on the PATH.
