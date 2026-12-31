# FastViT-T12 trained ONLY on CC0 / CC BY photos, tested on the same frozen test split as the baseline.
# Same settings and seed as train.py. Val and test are the frozen ones (test photos are only measured on).
# Open photos of any frozen val/test observation are left out of training.
# Kaggle settings: Accelerator = GPU T4 x2, Internet = ON.
# Inputs: azira22 data notebook output, azira-open-photos notebook output.
import collections, csv, io, random, time, urllib.request, zipfile
from pathlib import Path
import numpy as np, torch, timm
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score

TEST = True  # True: quick check (1 epoch, few images). False: real training.

MODEL = "fastvit_t12.apple_dist_in1k"
EPOCHS, BATCH, LR, MIN_LR, WD, SEED = 20, 32, 3e-4, 1e-6, 0.05, 42
PRETRAINED = True
SKIP = {"Thrips tabaci (Lindeman)"}  # only 12 field photos
INPUT, DATA, OUT = Path("/kaggle/input"), Path("/tmp/azira"), Path("/kaggle/working")
FROZEN = "https://raw.githubusercontent.com/Camalzadeh/AZira_research/main/v1-fastvit/fix/splits/field21_seed42.csv"


def data_root(zip_name, is_open):
    """Folder of one photo set, whether or not Kaggle unzipped it."""
    zips = list(INPUT.rglob(zip_name))
    if zips:
        root = DATA / zip_name[:-4]
        if not (root / "manifest.csv").exists():
            zipfile.ZipFile(zips[0]).extractall(root)
        return root
    for m in INPUT.rglob("manifest.csv"):
        with open(m, encoding="utf-8", newline="") as f:
            first = next(csv.DictReader(f))
        if (first["source"] == "open") == is_open:
            return m.parent
    raise SystemExit(f"{zip_name} not found: add its notebook output as input")


def usable(root, rows):
    good = []
    for r in rows:
        r["path"] = root / r["class"] / r["file"]
        try:
            with Image.open(r["path"]) as im:
                if min(im.size) >= 100:  # drops broken thin strips
                    good.append(r)
        except Exception:
            pass
    print(f"{root.name}: {len(good)} usable images, {len(rows) - len(good)} dropped")
    return good


def manifest(root):
    with open(root / "manifest.csv", encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["class"] not in SKIP]


def load_parts():
    with urllib.request.urlopen(FROZEN) as resp:
        frozen = list(csv.DictReader(io.StringIO(resp.read().decode("utf-8"))))
    where = {(r["class"], r["file"]): r["split"] for r in frozen}
    held = {r["gbifID"] for r in frozen if r["split"] != "train"}
    old_root, open_root = data_root("azira22.zip", False), data_root("azira_open.zip", True)
    old = usable(old_root, [r for r in manifest(old_root) if where.get((r["class"], r["file"])) in ("val", "test")])
    train = usable(open_root, [r for r in manifest(open_root) if r["gbifID"] not in held])
    parts = {s: [r for r in old if where[(r["class"], r["file"])] == s] for s in ("val", "test")}
    assert len(parts["val"]) == 2005 and len(parts["test"]) == 1999, {s: len(p) for s, p in parts.items()}
    parts = {"train": train, **parts}
    for s, p in parts.items():
        for r in p:
            r["split"] = s
    return parts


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


def main():
    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    parts = load_parts()
    rows = [r for p in parts.values() for r in p]
    classes = sorted({r["class"] for r in parts["test"]})
    index = {c: i for i, c in enumerate(classes)}
    with open(OUT / "split.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "file", "gbifID", "split"])
        w.writerows([r["class"], r["file"], r["gbifID"], r["split"]] for r in rows)
    count = collections.Counter(r["class"] for r in parts["train"])
    print("training photos per class:", dict(sorted(count.items(), key=lambda x: x[1])))

    epochs = EPOCHS
    if TEST:
        epochs = 1
        parts = {s: random.sample(p, min(len(p), 320)) for s, p in parts.items()}
    print({s: len(p) for s, p in parts.items()}, len(classes), "classes")

    model = timm.create_model(MODEL, pretrained=PRETRAINED, num_classes=len(classes)).to(device)
    cfg = timm.data.resolve_model_data_config(model)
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
            torch.save({"model": model.state_dict(), "classes": classes}, OUT / "v1_open.pt")

    model.load_state_dict(torch.load(OUT / "v1_open.pt", map_location=device)["model"])
    true, pred = predict(model, loaders["test"], device)
    labels = list(range(len(classes)))
    report = classification_report(true, pred, labels=labels, target_names=classes, digits=3, zero_division=0)
    report = f"TEST accuracy {np.mean(np.array(true) == np.array(pred)):.4f}\n\n{report}"
    print(report)
    (OUT / "results.txt").write_text(report)
    with open(OUT / "confusion.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true \\ predicted"] + classes)
        w.writerows([c] + list(map(int, row)) for c, row in zip(classes, confusion_matrix(true, pred, labels=labels)))


main()
