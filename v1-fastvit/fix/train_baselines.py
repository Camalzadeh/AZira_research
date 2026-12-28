# Baselines for the paper: same frozen split, settings and seed as train.py, only the model changes.
# Input is 256 px for every model (as for FastViT-T12); mean, std, crop and interpolation are each model's timm defaults.
# Kaggle settings: Accelerator = GPU T4 x2, Internet = ON. Input = the azira22 notebook output.
import collections, csv, io, json, random, time, urllib.request, zipfile
from pathlib import Path
import numpy as np, torch, timm
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score

TEST = False

MODELS = ["mobilenetv3_large_100.ra_in1k", "efficientnet_b0.ra_in1k", "resnet50.a1_in1k"]
SIZE, SEED = 256, 42
EPOCHS, BATCH, LR, MIN_LR, WD = 20, 32, 3e-4, 1e-6, 0.05
SPLIT_SEED = 42
FROZEN = "https://raw.githubusercontent.com/Camalzadeh/AZira_research/main/v1-fastvit/fix/splits/field21_seed42.csv"
PRETRAINED = True
SKIP = {"Thrips tabaci (Lindeman)"}  # only 12 field photos
INPUT, DATA, OUT = Path("/kaggle/input"), Path("/tmp/azira"), Path("/kaggle/working")


def load_rows():
    zips = list(INPUT.rglob("azira22.zip"))
    if zips:
        if not (DATA / "manifest.csv").exists():
            zipfile.ZipFile(zips[0]).extractall(DATA)
        root = DATA
    else:  # Kaggle already unzipped it
        root = next(INPUT.rglob("manifest.csv")).parent
    with open(root / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["class"] not in SKIP]
    good = []
    for r in rows:
        r["path"] = root / r["class"] / r["file"]
        try:
            with Image.open(r["path"]) as im:
                if min(im.size) >= 100:  # drops broken thin strips
                    good.append(r)
        except Exception:
            pass
    print(f"{len(good)} usable images, {len(rows) - len(good)} dropped")
    return good


def split_rows(rows):
    """80/10/10 per class. All photos of one observation stay in the same split."""
    obs = collections.defaultdict(set)
    for r in rows:
        obs[r["class"]].add(r["gbifID"])
    where = {}
    rng = random.Random(SPLIT_SEED)
    for cls in sorted(obs):
        ids = sorted(obs[cls])
        rng.shuffle(ids)
        n = len(ids) // 10
        for i, g in enumerate(ids):
            where[g] = "test" if i < n else "val" if i < 2 * n else "train"
    for r in rows:
        r["split"] = where[r["gbifID"]]
    return rows


class Photos(Dataset):
    def __init__(self, rows, index, tf):
        self.rows, self.index, self.tf = rows, index, tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return self.tf(Image.open(r["path"]).convert("RGB")), self.index[r["class"]]


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    true, pred = [], []
    for x, y in loader:
        pred += model(x.to(device)).argmax(1).cpu().tolist()
        true += y.tolist()
    return true, pred


def main(MODEL):
    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
    out = OUT / MODEL.split(".")[0]
    out.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "| model", MODEL, "| TEST =", TEST)
    rows = split_rows(load_rows())
    classes = sorted({r["class"] for r in rows})
    index = {c: i for i, c in enumerate(classes)}
    with urllib.request.urlopen(FROZEN) as r:
        frozen = {(x["class"], x["file"]): x["split"] for x in csv.DictReader(io.StringIO(r.read().decode("utf-8")))}
    assert frozen == {(r["class"], r["file"]): r["split"] for r in rows}, "split differs from the repo split, stop"
    print("split matches the repo split")
    with open(out / "split.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "file", "gbifID", "split"])
        w.writerows([r["class"], r["file"], r["gbifID"], r["split"]] for r in rows)

    parts = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    epochs = EPOCHS
    if TEST:
        epochs = 1
        parts = {s: random.sample(p, min(len(p), 320)) for s, p in parts.items()}
    print({s: len(p) for s, p in parts.items()}, len(classes), "classes")

    model = timm.create_model(MODEL, pretrained=PRETRAINED, num_classes=len(classes)).to(device)
    cfg = timm.data.resolve_model_data_config(model)
    cfg["input_size"] = (3, SIZE, SIZE)
    params = sum(p.numel() for p in model.parameters())
    print("parameters:", params, "| data config:", cfg)
    train_tf = timm.data.create_transform(**cfg, is_training=True)
    eval_tf = timm.data.create_transform(**cfg, is_training=False)
    loaders = {s: DataLoader(Photos(p, index, train_tf if s == "train" else eval_tf), BATCH,
                             shuffle=s == "train", num_workers=4, pin_memory=True)
               for s, p in parts.items()}

    # Rare classes count more in the loss.
    n = collections.Counter(index[r["class"]] for r in parts["train"])
    weight = torch.tensor([1 / max(n[i], 1) for i in range(len(classes))], dtype=torch.float)
    weight = (weight / weight.mean()).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loaders["train"]), eta_min=MIN_LR)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        true, pred = predict(model, loaders["val"], device)
        f1 = f1_score(true, pred, average="macro", zero_division=0)
        acc = np.mean(np.array(true) == np.array(pred))
        print(f"epoch {epoch}/{epochs} loss {total / len(loaders['train']):.3f} "
              f"val_acc {acc:.3f} val_f1 {f1:.3f} {time.time() - start:.0f}s", flush=True)
        if f1 > best:
            best = f1
            torch.save({"model": model.state_dict(), "classes": classes}, out / "baseline.pt")

    model.load_state_dict(torch.load(out / "baseline.pt", map_location=device)["model"])
    true, pred = predict(model, loaders["test"], device)
    labels = list(range(len(classes)))
    report = classification_report(true, pred, labels=labels, target_names=classes, digits=3, zero_division=0)
    report = f"TEST accuracy {np.mean(np.array(true) == np.array(pred)):.4f}\n\n{report}"
    print(report)
    (out / "results.txt").write_text(report)
    (out / "config.json").write_text(json.dumps({
        "model": MODEL, "pretrained": PRETRAINED, "classes": len(classes), "parameters": params,
        "epochs": epochs, "batch_size": BATCH, "lr": LR, "min_lr": MIN_LR, "weight_decay": WD, "seed": SEED,
        "split_seed": SPLIT_SEED, "input_size": SIZE, "crop_pct": cfg["crop_pct"], "interpolation": cfg["interpolation"],
        "mean": list(cfg["mean"]), "std": list(cfg["std"]), "optimizer": "AdamW", "scheduler": "cosine",
        "loss": "cross entropy, inverse class frequency weights",
        "augmentation": "timm create_transform defaults for training",
        "split": "../../splits/field21_seed42.csv"}, indent=2) + "\n")
    with open(out / "confusion.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true \\ predicted"] + classes)
        w.writerows([c] + list(map(int, row)) for c, row in zip(classes, confusion_matrix(true, pred, labels=labels)))


for m in MODELS:
    main(m)
