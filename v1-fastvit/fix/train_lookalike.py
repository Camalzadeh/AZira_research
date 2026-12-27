# AZira: "other" class with many more harmless relatives of the pests, to reduce look-alike mistakes.
# Kaggle settings: Accelerator = GPU T4 x2, Internet = ON.
# Inputs: azira22 data notebook, V1 training notebook (split.csv), "other" training notebook (v1_other.pt).
import collections, csv, io, json, random, time, urllib.error, urllib.parse, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch, timm
from PIL import Image, ImageOps
from scipy.special import logsumexp, softmax
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

TEST = False

MODEL = "fastvit_t12.apple_dist_in1k"
EPOCHS, BATCH, LR, MIN_LR, WD, SEED = 20, 32, 3e-4, 1e-6, 0.05, 42  # same as V1
PRETRAINED = True
ACCEPT = 0.95  # threshold: 95% of known validation photos pass
PER_RELATIVE = 80  # observations per new relative species
INPUT, OUT, TMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/look")
UNKNOWN_URL = ("https://raw.githubusercontent.com/Camalzadeh/AZira_research/main/"
               "comparisons/2026-12-25_v1_vs_v2/unknown_manifest.csv")
OTHER_URL = ("https://raw.githubusercontent.com/Camalzadeh/AZira_research/main/"
             "v1-fastvit/fix/runs/2026-12-25_fastvit_t12_other/other_manifest.csv")  # last run's "other" photos
API = "https://api.gbif.org/v1/"
UA = {"User-Agent": "AZira-research/1.0"}

# New relatives of the pests. None is a pest class or a dev/test unknown species.
RELATIVES = """Noctua fimbriata,Xestia xanthographa,Orthosia cerasi,Agrochola circellaris,Conistra vaccinii,
    Acronicta rumicis,Mythimna ferrago,Apamea monoglypha,Hoplodrina ambigua,Caradrina clavipalpis,
    Archips podana,Celypha lacunana,Agapeta hamana,Pandemis cerasana,Epiblema foenella,
    Brachmia blandella,Helcystogramma rufescens,
    Arctia caja,Phragmatobia fuliginosa,Euproctis similis,Diaphora mendica,Eilema depressa,
    Pentatoma rufipes,Piezodorus lituratus,Eysarcoris venustissimus,Rhaphigaster nebulosa,Aelia acuminata,
    Odontotarsus purpureolineatus,Elasmucha grisea,
    Larinus planus,Phyllobius pomaceus,Lixus iridis,Liparus coronatus,Curculio venosus,
    Chrysolina fastuosa,Chrysolina americana,Chrysomela populi,Gastrophysa viridula,Clytra laeviuscula,
    Amara aenea,Poecilus cupreus,Anchomenus dorsalis,
    Aphis nerii,Aphis sambuci,Uroleucon sonchi,Drepanosiphum platanoidis,
    Pseudochorthippus parallelus,Acrida ungarica,Oedaleus decorus,Aiolopus strepens,Anacridium aegyptium,
    Anthomyia pluvialis,Scathophaga stercoraria,Trombidium holosericeum"""
NAMES = [n.strip() for n in RELATIVES.split(",")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410) or i == tries - 1:
                raise
        except Exception:
            if i == tries - 1:
                raise
        time.sleep(3 * 2 ** i)


def get_json(path, **params):
    return json.loads(get(API + path + ("?" + urllib.parse.urlencode(params) if params else "")))


def save_photo(row):
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(get(row["url"])))).convert("RGB")
        if min(img.size) < 100:
            return None
        img.thumbnail((768, 768))
        row["path"].parent.mkdir(parents=True, exist_ok=True)
        img.save(row["path"], quality=92)
        return row
    except Exception:
        return None


def download(rows):
    with ThreadPoolExecutor(6) as pool:
        return [r for r in pool.map(save_photo, rows) if r]


def fetch_unknown():
    """Exactly the photos used in the V1 vs V2 comparison."""
    rows = list(csv.DictReader(io.StringIO(get(UNKNOWN_URL).decode("utf-8"))))
    if TEST:
        by = collections.defaultdict(list)
        for r in rows:
            by[(r["part"], r["group"])].append(r)
        rows = [r for v in by.values() for r in v[:8]]
    for r in rows:
        r["path"] = TMP / "unknown" / f"{r['part']}_{r['group']}_{r['gbifID']}.jpg"
    got = download(rows)
    log(f"unknown photos: {len(got)} of {len(rows)}")
    return got


def fetch_other(exclude):
    """Last run's "other" photos (same split) plus the new relatives."""
    old = list(csv.DictReader(io.StringIO(get(OTHER_URL).decode("utf-8"))))
    if TEST:
        old = old[:60]
    for r in old:
        r["path"] = TMP / "train_other" / f"{r['gbifID']}.jpg"
    old = download(old)
    log(f"previous 'other' photos: {len(old)}")
    seen = exclude | {r["gbifID"] for r in old}
    jobs = []
    for species in NAMES[:4] if TEST else NAMES:
        try:
            match = get_json("species/match", name=species, strict="true")
            key = match.get("acceptedUsageKey") or match.get("usageKey")
            page = get_json("occurrence/search", taxonKey=key, mediaType="StillImage",
                            basisOfRecord="HUMAN_OBSERVATION", limit=10 if TEST else PER_RELATIVE) if key else None
        except Exception as e:
            log("skipped", species, e)
            continue
        if not page:
            log("no GBIF match for", species)
            continue
        for occ in page["results"]:  # one photo per observation
            still = [m for m in occ.get("media", []) if m.get("type") == "StillImage" and m.get("identifier")]
            if not still or str(occ["key"]) in seen:
                continue
            url = still[0]["identifier"]
            if "inaturalist" in url:
                url = url.replace("/original.", "/large.")
            jobs.append({"group": "relative_new", "species": species, "gbifID": str(occ["key"]), "url": url,
                         "license": still[0].get("license", occ.get("license", "")),
                         "path": TMP / "train_other" / f"{occ['key']}.jpg"})
    new = download(list({j["gbifID"]: j for j in jobs}.values()))
    random.Random(SEED).shuffle(new)
    for i, r in enumerate(new):
        r["split"] = "val" if i < len(new) // 10 else "train"
    log(f"new relative photos: {len(new)}")
    rows = old + new
    with open(OUT / "other_manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["split", "group", "species", "gbifID", "license", "url"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return rows


def load_pests():
    zips = list(INPUT.rglob("azira22.zip"))
    if zips:
        root = TMP / "data"
        if not (root / "manifest.csv").exists():
            zipfile.ZipFile(zips[0]).extractall(root)
    else:
        root = next(INPUT.rglob("manifest.csv")).parent
    with open(next(INPUT.rglob("split.csv")), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if TEST:
        rng, by = random.Random(0), collections.defaultdict(list)
        for r in rows:
            by[(r["class"], r["split"])].append(r)
        rows = [r for k in sorted(by) for r in rng.sample(by[k], min(len(by[k]), 16 if k[1] == "train" else 6))]
    for r in rows:
        r["path"] = root / r["class"] / r["file"]
    missing = [r for r in rows if not r["path"].exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} photos of split.csv are missing, e.g. {missing[0]['path']}")
    return rows


class Photos(Dataset):
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = paths, labels, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


@torch.no_grad()
def logits_of(model, paths, tf, device):
    model.eval()
    loader = DataLoader(Photos(paths, [0] * len(paths), tf), 64, num_workers=4)
    return np.concatenate([model(x.to(device)).float().cpu().numpy() for x, _ in loader])


def train(model, sets, train_tf, eval_tf, n_classes, classes, device):
    loader = DataLoader(Photos(sets["train"]["paths"], sets["train"]["y"], train_tf), BATCH, shuffle=True,
                        num_workers=4, pin_memory=True)
    n = collections.Counter(sets["train"]["y"])
    weight = torch.tensor([1 / max(n[i], 1) for i in range(n_classes)], dtype=torch.float)
    weight = (weight / weight.mean()).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    epochs = 1 if TEST else EPOCHS
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loader), eta_min=MIN_LR)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        pred = logits_of(model, sets["val"]["paths"], eval_tf, device).argmax(1)
        f1 = f1_score(sets["val"]["y"], pred, average="macro", zero_division=0)
        log(f"epoch {epoch}/{epochs} loss {total / len(loader):.3f} val_f1 {f1:.3f} {time.time() - start:.0f}s")
        if f1 > best:
            best = f1
            torch.save({"model": model.state_dict(), "classes": classes}, OUT / "v1_look.pt")
    model.load_state_dict(torch.load(OUT / "v1_look.pt", map_location=device)["model"])


def measure(name, logits, sets, n_pests, unknown):
    """logits: dict set -> array. Columns 0..n_pests-1 are pests, a last extra column is 'other'."""
    has_other = next(iter(logits.values())).shape[1] > n_pests
    prob = {s: softmax(l, axis=1) for s, l in logits.items()}
    scores = {"msp": {s: p[:, :n_pests].max(1) for s, p in prob.items()},
              "energy": {s: logsumexp(l[:, :n_pests], axis=1) for s, l in logits.items()}}
    if has_other:
        scores["not_other"] = {s: 1 - p[:, n_pests] for s, p in prob.items()}
    auroc = lambda s, part: roc_auc_score(np.r_[np.ones(len(s["val"])), np.zeros(len(s[part]))],
                                          np.r_[s["val"], s[part]])
    best = max(scores, key=lambda m: auroc(scores[m], "unk_dev"))
    score = scores[best]
    t = np.quantile(score["val"], 1 - ACCEPT)
    named = {s: (logits[s].argmax(1) < n_pests) & (score[s] >= t) for s in ("test", "unk_dev", "unk_test")}
    ok = logits["test"].argmax(1) == sets["test"]["y"]
    group = np.array([r["group"] for r in unknown["test"]])
    res = {"model": name, "rejection_method": best, "accuracy": float(ok.mean()),
           "macro_f1": float(f1_score(sets["test"]["y"], logits["test"].argmax(1), labels=list(range(n_pests)),
                                      average="macro", zero_division=0)),
           "known_accepted": float(named["test"].mean()),
           "accuracy_when_accepted": float(ok[named["test"]].mean()),
           "false_pest_rate": float(named["unk_test"].mean()), "threshold": float(t),
           "false_pest_rate_dev": float(named["unk_dev"].mean()),
           "false_pest_by_group": {g: float(named["unk_test"][group == g].mean()) for g in sorted(set(group))}}
    return res, ok, named["unk_test"]


def interval(a, b, ids, n=2000):
    """95% range of mean(a) - mean(b), resampling whole observations."""
    _, g = np.unique(ids, return_inverse=True)
    d, size = np.bincount(g, weights=a.astype(float) - b.astype(float)), np.bincount(g).astype(float)
    pick = np.random.default_rng(SEED).integers(0, len(d), (n, len(d)))
    return [float(x) for x in np.quantile(d[pick].sum(1) / size[pick].sum(1), [0.025, 0.975])]


def main():
    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log("device:", device, "| TEST =", TEST)
    TMP.mkdir(parents=True, exist_ok=True)
    pests = load_pests()
    classes = sorted({r["class"] for r in pests})
    index = {c: i for i, c in enumerate(classes)}
    n_pests = len(classes)
    old = torch.load(next(INPUT.rglob("v1_other.pt")), map_location="cpu")
    assert old["classes"] == classes + ["other"], "v1_other.pt was trained on different classes"

    unknown_rows = fetch_unknown()
    unknown = {p: [r for r in unknown_rows if r["part"] == p] for p in ("dev", "test")}
    test_species = {r["species"] for r in unknown_rows}
    mine = set(NAMES)
    assert not (mine & test_species), f"'other' species overlap the test species: {mine & test_species}"
    other = fetch_other(exclude={r["gbifID"] for r in unknown_rows} | {r["gbifID"] for r in pests})

    sets = {}
    for s in ("train", "val", "test"):
        part = [r for r in pests if r["split"] == s]
        sets[s] = {"paths": [r["path"] for r in part], "y": [index[r["class"]] for r in part],
                   "id": [r["gbifID"] for r in part]}
    paths = {"val": sets["val"]["paths"], "test": sets["test"]["paths"],  # known = pests only
             "unk_dev": [r["path"] for r in unknown["dev"]], "unk_test": [r["path"] for r in unknown["test"]]}
    with_other = {s: {"paths": sets[s]["paths"] + [r["path"] for r in other if r["split"] == s],
                      "y": sets[s]["y"] + [n_pests] * sum(r["split"] == s for r in other)}
                  for s in ("train", "val")}
    sets["test"]["y"] = np.array(sets["test"]["y"])
    log({s: len(d["paths"]) for s, d in with_other.items()}, "test", len(paths["test"]))

    model = timm.create_model(MODEL, pretrained=PRETRAINED, num_classes=n_pests + 1).to(device)
    cfg = timm.data.resolve_model_data_config(model)
    train_tf = timm.data.create_transform(**cfg, is_training=True)
    eval_tf = timm.data.create_transform(**cfg, is_training=False)
    train(model, with_other, train_tf, eval_tf, n_pests + 1, classes + ["other"], device)

    base = timm.create_model(MODEL, pretrained=False, num_classes=n_pests + 1)
    base.load_state_dict(old["model"])
    base.to(device)
    results, oks, namings = [], [], []
    for name, m in (("V1 + other", base), ("+ relatives", model)):
        logits = {s: logits_of(m, p, eval_tf, device) for s, p in paths.items()}
        res, ok, named = measure(name, logits, sets, n_pests, unknown)
        results.append(res), oks.append(ok), namings.append(named)
        if name == "+ relatives":
            pred = logits["test"].argmax(1)
            names = classes + ["other"]
            labels = list(range(len(names)))
            (OUT / "results.txt").write_text(
                f"TEST accuracy {ok.mean():.4f}\n\n" + classification_report(
                    sets["test"]["y"], pred, labels=labels[:n_pests], target_names=classes, digits=3, zero_division=0))
            with open(OUT / "confusion.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["true \\ predicted"] + names)
                w.writerows([c] + list(map(int, row)) for c, row in
                            zip(names, confusion_matrix(sets["test"]["y"], pred, labels=labels)))

    results[1]["accuracy_vs_old"] = interval(oks[1], oks[0], sets["test"]["id"])
    results[1]["false_pest_vs_old"] = interval(namings[1], namings[0], [r["gbifID"] for r in unknown["test"]])
    pct = lambda v: f"{100 * v:.1f}%"
    rows = [("known test photos: accuracy", "accuracy"), ("known photos accepted", "known_accepted"),
            ("accuracy when accepted", "accuracy_when_accepted"), ("unknown photo called a pest", "false_pest_rate"),
            ("same, on dev unknowns", "false_pest_rate_dev")]
    text = f"{'':34s}" + "".join(f"{r['model']:>16s}" for r in results)
    for title, key in rows:
        text += f"\n{title:34s}" + "".join(f"{pct(r[key]):>16s}" for r in results)
    for g in results[0]["false_pest_by_group"]:
        text += f"\n{'   ' + g:34s}" + "".join(f"{pct(r['false_pest_by_group'][g]):>16s}" for r in results)
    text += f"\n{'macro F1':34s}" + "".join(f"{r['macro_f1']:16.3f}" for r in results)
    text += f"\n{'rejection method':34s}" + "".join(f"{r['rejection_method']:>16s}" for r in results)
    for label, key in (("accuracy", "accuracy_vs_old"), ("unknown called a pest", "false_pest_vs_old")):
        lo, hi = results[1][key]
        text += f"\nnew minus old, {label} (95% range): {100 * lo:+.1f} to {100 * hi:+.1f}"
    text += (f"\nknown test {len(paths['test'])}, unknown test {len(unknown['test'])}, "
             f"'other' training photos {len(other)}{'  [QUICK TEST, numbers mean nothing]' if TEST else ''}")
    print("\n" + text)
    (OUT / "other_comparison.txt").write_text(text + "\n")
    (OUT / "other_comparison.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
