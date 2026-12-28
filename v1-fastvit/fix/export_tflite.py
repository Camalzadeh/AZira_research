# Export the paper model (v1_baseline.pt, seed 42) to TFLite fp32 and fp16 and measure both on the frozen test split.
# Kaggle settings: Accelerator = None (CPU), Internet = ON.
# Inputs: azira22 data notebook output, baseline training notebook output (v1_baseline.pt).
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "litert-torch==0.12.0"], check=True)

import csv, importlib.metadata, io, json, urllib.request, zipfile
from pathlib import Path
import numpy as np, torch, timm
from PIL import Image
from timm.utils import reparameterize_model
from sklearn.metrics import classification_report, confusion_matrix
import litert_torch
from ai_edge_litert.interpreter import Interpreter
from litert_quantizer import algorithm_manager, qtyping, quantizer, recipe_manager

TEST = False  # True: quick check (32 test photos). False: all 1,999.

MODEL = "fastvit_t12.apple_dist_in1k"
INPUT, DATA, OUT = Path("/kaggle/input"), Path("/tmp/azira"), Path("/kaggle/working")
FROZEN = "https://raw.githubusercontent.com/Camalzadeh/AZira_research/main/v1-fastvit/fix/splits/field21_seed42.csv"
THREADS = 4


def data_root():
    zips = list(INPUT.rglob("azira22.zip"))
    if zips:
        if not (DATA / "manifest.csv").exists():
            zipfile.ZipFile(zips[0]).extractall(DATA)
        return DATA
    return next(INPUT.rglob("manifest.csv")).parent  # Kaggle already unzipped it


def test_rows():
    with urllib.request.urlopen(FROZEN) as r:
        rows = [x for x in csv.DictReader(io.StringIO(r.read().decode("utf-8"))) if x["split"] == "test"]
    assert len(rows) == 1999, len(rows)
    return rows


def quantize_fp16(src, dst):
    """Weight-only float16, float32 compute and I/O (same recipe as v2/src/pest_engine/export/tflite.py)."""
    manager = recipe_manager.RecipeManager()
    manager.add_weight_only_config(regex=".*", operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
                                   num_bits=16, algorithm_key=algorithm_manager.AlgorithmName.FLOAT_CASTING)
    result = quantizer.Quantizer(str(src), manager.get_quantization_recipe()).quantize()
    result.export_model(str(dst), overwrite=True)


def main():
    root = data_root()
    weights = next(INPUT.rglob("v1_baseline.pt"))
    ckpt = torch.load(weights, map_location="cpu")
    classes = ckpt["classes"]
    model = timm.create_model(MODEL, pretrained=False, num_classes=len(classes))
    model.load_state_dict(ckpt["model"])
    model.eval()
    cfg = timm.data.resolve_model_data_config(model)
    tf = timm.data.create_transform(**cfg, is_training=False)
    print("weights:", weights, "| classes:", len(classes), "| data config:", cfg)

    # Merge FastViT's training branches into single convolutions (same function, faster on a phone).
    deploy = reparameterize_model(model).eval()
    size = cfg["input_size"][-1]
    sample = torch.randn(1, 3, size, size, generator=torch.Generator().manual_seed(0))
    nhwc = litert_torch.to_channel_last_io(deploy, args=[0]).eval()
    paths = {p: OUT / f"fastvit_t12_{p}.tflite" for p in ("fp32", "fp16")}
    with torch.no_grad():
        litert_torch.convert(nhwc, (sample.permute(0, 2, 3, 1).contiguous(),)).export(str(paths["fp32"]))
    quantize_fp16(paths["fp32"], paths["fp16"])

    rows = test_rows()
    if TEST:
        rows = rows[::63]
    runs = {}
    for p, path in paths.items():
        it = Interpreter(model_path=str(path), num_threads=THREADS)
        it.allocate_tensors()
        runs[p] = (it, it.get_input_details()[0], it.get_output_details()[0])
    index = {c: i for i, c in enumerate(classes)}
    true, preds = [], {"torch": [], "fp32": [], "fp16": []}
    for n, r in enumerate(rows, 1):
        x = tf(Image.open(root / r["class"] / r["file"]).convert("RGB")).unsqueeze(0)
        true.append(index[r["class"]])
        with torch.no_grad():
            preds["torch"].append(int(model(x).argmax(1)))
        image = np.ascontiguousarray(x.permute(0, 2, 3, 1).numpy())
        for p, (it, inp, out) in runs.items():
            it.set_tensor(inp["index"], image)
            it.invoke()
            preds[p].append(int(it.get_tensor(out["index"]).argmax()))
        if n % 200 == 0:
            print(f"{n}/{len(rows)}", flush=True)

    true = np.array(true)
    labels = list(range(len(classes)))
    accuracy = {k: float(np.mean(np.array(v) == true)) for k, v in preds.items()}
    info = {"model": MODEL, "weights": "v1_baseline.pt", "test_images": len(rows), "reparameterized": True,
            "preprocessing": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
            "pytorch_accuracy": accuracy["torch"],
            "tools": {d: importlib.metadata.version(d) for d in
                      ("torch", "timm", "litert-torch", "litert-converter", "litert-quantizer", "ai-edge-litert")},
            "files": {}}
    for p, path in paths.items():
        report = classification_report(true, preds[p], labels=labels, target_names=classes, digits=3, zero_division=0)
        (OUT / f"results_{p}.txt").write_text(f"TEST accuracy {accuracy[p]:.4f}\n\n{report}")
        with open(OUT / f"confusion_{p}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["true \\ predicted"] + classes)
            w.writerows([c] + list(map(int, row))
                        for c, row in zip(classes, confusion_matrix(true, preds[p], labels=labels)))
        it, inp, _ = runs[p]
        info["files"][path.name] = {
            "size_mb": round(path.stat().st_size / 1e6, 2), "bytes": path.stat().st_size,
            "input_shape": [int(s) for s in inp["shape"]], "input_layout": "NHWC",
            "input_dtype": np.dtype(inp["dtype"]).name, "accuracy": accuracy[p],
            "same_answer_as_pytorch": float(np.mean(np.array(preds[p]) == np.array(preds["torch"])))}
    (OUT / "export.json").write_text(json.dumps(info, indent=2) + "\n")
    print("TEST =", TEST)
    print("accuracy:", {k: f"{v:.2%}" for k, v in accuracy.items()})
    for name, f in info["files"].items():
        print(name, f["size_mb"], "MB | same answer as PyTorch:", f"{f['same_answer_as_pytorch']:.2%}")


main()
