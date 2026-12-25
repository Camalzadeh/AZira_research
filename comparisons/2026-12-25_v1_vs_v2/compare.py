# AZira: V1 (FastViT) vs V2-DINO vs V2-BioCLIP on the same test photos.
# Kaggle settings: Accelerator = GPU T4 x2, Internet = ON.
# Inputs: the azira22 data notebook AND the V1 training notebook (v1_baseline.pt, split.csv).
import collections, csv, io, json, os, random, shutil, subprocess, sys, time, traceback
import urllib.error, urllib.parse, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TEST = False # True: quick check with few images. False: the real comparison.

INPUT, OUT, TMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/cmp")
REPO_URL, REPO_BRANCH = "https://github.com/Camalzadeh/AZira_research", "hybrid-architecture"
SKIP = "Thrips tabaci (Lindeman)"
SEED = 42
ACCEPT = 0.95           # each model must accept 95% of known validation photos
BIOCLIP_RELEASED = 2024  # BioCLIP came out in Dec 2023: it cannot have seen photos taken from 2024 on
EXTRA_TRAIN_SET = []    # extra "key=value" overrides for the DINO training
API = "https://api.gbif.org/v1/"
UA = {"User-Agent": "AZira-research/1.0"}

# folder name: (taxonomy, common name)
TAXA = {
    "Agrotis segetum": ("Insecta Lepidoptera Noctuidae", "turnip moth"),
    "Anthonomus pomorum (Linnaeus)": ("Insecta Coleoptera Curculionidae", "apple blossom weevil"),
    "Aphis gossypii": ("Insecta Hemiptera Aphididae", "cotton aphid"),
    "Calliptamus italicus": ("Insecta Orthoptera Acrididae", "Italian locust"),
    "Curculio nucum": ("Insecta Coleoptera Curculionidae", "nut weevil"),
    "Cydia pomonella": ("Insecta Lepidoptera Tortricidae", "codling moth"),
    "Delia platura": ("Insecta Diptera Anthomyiidae", "seedcorn maggot"),
    "Dociostaurus maroccanus": ("Insecta Orthoptera Acrididae", "Moroccan locust"),
    "Eriosoma lanigerum": ("Insecta Hemiptera Aphididae", "woolly apple aphid"),
    "Eurygaster integriceps": ("Insecta Hemiptera Scutelleridae", "sunn pest"),
    "Grapholita funebrana": ("Insecta Lepidoptera Tortricidae", "plum fruit moth"),
    "Halyomorpha halys": ("Insecta Hemiptera Pentatomidae", "brown marmorated stink bug"),
    "Helicoverpa armigera": ("Insecta Lepidoptera Noctuidae", "cotton bollworm"),
    "Hyalopterus pruni": ("Insecta Hemiptera Aphididae", "mealy plum aphid"),
    "Hyphantria cunea": ("Insecta Lepidoptera Erebidae", "fall webworm"),
    "Leptinotarsa decemlineata": ("Insecta Coleoptera Chrysomelidae", "Colorado potato beetle"),
    "Locusta migratoria L": ("Insecta Orthoptera Acrididae", "migratory locust"),
    "Spodoptera exigua": ("Insecta Lepidoptera Noctuidae", "beet armyworm"),
    "Tetranychus_urticae": ("Arachnida Trombidiformes Tetranychidae", "two-spotted spider mite"),
    "Tuta absoluta": ("Insecta Lepidoptera Gelechiidae", "tomato leafminer"),
    "Zabrus tenebrioides": ("Insecta Coleoptera Carabidae", "corn ground beetle"),
}

# Things no model was trained on. "dev" species choose each model's rejection method, "test" species
# (all different) give the reported numbers.
UNKNOWN = {
    ("dev", "lookalike"): ["Agrotis exclamationis", "Autographa gamma", "Eurygaster maura", "Dolycoris baccarum",
                           "Curculio glandium", "Aphis fabae", "Oedipoda caerulescens"],
    ("dev", "other_insect"): ["Coccinella septempunctata", "Episyrphus balteatus", "Pyrrhocoris apterus"],
    ("dev", "plant"): ["Solanum tuberosum", "Malus domestica", "Zea mays"],
    ("test", "lookalike"): ["Agrotis ipsilon", "Noctua pronuba", "Palomena prasina", "Nezara viridula",
                            "Macrosiphum rosae", "Chorthippus brunneus", "Harpalus rufipes", "Cydia splendana"],
    ("test", "other_insect"): ["Apis mellifera", "Chrysoperla carnea", "Harmonia axyridis", "Vespula germanica",
                               "Araneus diadematus"],
    ("test", "plant"): ["Solanum lycopersicum", "Triticum aestivum", "Vitis vinifera", "Gossypium hirsutum",
                        "Corylus avellana", "Prunus domestica"],
}
PER_UNKNOWN = {"dev": 40, "test": 60}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sh(cmd, cwd=None, keep=25):
    """Run a command, stream only epoch-level lines, show the tail if it fails."""
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = collections.deque(maxlen=60)
    for line in p.stdout:
        tail.append(line.rstrip())
        if any(k in line.lower() for k in ("epoch", "stage", "leakage", "excluded by", "totals")) and "step" not in line:
            print("   ", line.rstrip()[:260], flush=True)
    if p.wait():
        print("\n".join(list(tail)[-keep:]))
        raise RuntimeError(f"command failed: {' '.join(map(str, cmd))[:200]}")


# ------------------------------------------------------------------------------------------- GBIF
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


def fetch_unknown_one(job):
    from PIL import Image, ImageOps
    part, group, species, occ, url = job
    path = TMP / "unknown" / f"{part}_{group}" / species / f"{occ}.jpg"
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(get(url)))).convert("RGB")
        if min(img.size) < 100:
            return None
        img.thumbnail((768, 768))  # same size limit as the training photos
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path, quality=92)
    except Exception:
        return None
    return {"path": path, "part": part, "group": group, "species": species, "gbifID": occ, "url": url}


def fetch_unknown():
    jobs = []
    for (part, group), names in UNKNOWN.items():
        for species in names:
            match = get_json("species/match", name=species, strict="true")
            key = match.get("acceptedUsageKey") or match.get("usageKey")
            if not key:
                log("no GBIF match for", species)
                continue
            limit = 3 if TEST else PER_UNKNOWN[part]
            page = get_json("occurrence/search", taxonKey=key, mediaType="StillImage",
                            basisOfRecord="HUMAN_OBSERVATION", limit=limit)
            for occ in page["results"]:  # one photo per observation
                still = [m for m in occ.get("media", []) if m.get("type") == "StillImage" and m.get("identifier")]
                if still:
                    url = still[0]["identifier"]
                    if "inaturalist" in url:
                        url = url.replace("/original.", "/large.")
                    jobs.append((part, group, species, occ["key"], url))
    with ThreadPoolExecutor(6) as pool:
        rows = [r for r in pool.map(fetch_unknown_one, jobs) if r]
    log("unknown photos:", dict(collections.Counter((r["part"], r["group"]) for r in rows)))
    with open(OUT / "unknown_manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["part", "group", "species", "gbifID", "url"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return rows


def photo_years(ids):
    def one(g):
        try:
            return g, int(str(get_json(f"occurrence/{g}").get("eventDate", ""))[:4])
        except Exception:
            return g, 0
    with ThreadPoolExecutor(6) as pool:
        return dict(pool.map(one, sorted(ids)))


# ------------------------------------------------------------------------------------------- data
def load_data():
    zips = list(INPUT.rglob("azira22.zip"))
    if zips:
        root = TMP / "data"
        if not (root / "manifest.csv").exists():
            zipfile.ZipFile(zips[0]).extractall(root)
    else:
        root = next(INPUT.rglob("manifest.csv")).parent
    split_file = next(INPUT.rglob("split.csv"))
    with open(split_file, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if TEST:
        rng, by = random.Random(0), collections.defaultdict(list)
        for r in rows:
            by[(r["class"], r["split"])].append(r)
        rows = [r for k in sorted(by) for r in rng.sample(by[k], min(len(by[k]), 24 if k[1] == "train" else 6))]
    for r in rows:
        r["path"] = root / r["class"] / r["file"]
    missing = [r for r in rows if not r["path"].exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} photos of split.csv are not in the data input, e.g. {missing[0]['path']}. "
                                "Remove the data notebook from Input and add it again (it must be Version #2).")
    return root, rows


# --------------------------------------------------------------------------------- shared evaluation
def embed(fn, transform, paths, batch=64):
    """fn(images on GPU) -> (embedding, logits or None); returns numpy arrays in the order of `paths`."""
    import numpy as np, torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset

    class D(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            return transform(Image.open(paths[i]).convert("RGB"))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    zs, ls = [], []
    with torch.no_grad():
        for x in DataLoader(D(), batch, num_workers=os.cpu_count() or 2):
            z, l = fn(x.to(dev))
            zs.append(z.float().cpu().numpy())
            if l is not None:
                ls.append(l.float().cpu().numpy())
    return np.concatenate(zs), (np.concatenate(ls) if ls else None)


def evaluate(name, sets, emb, log_probs, extra_scores, info):
    """emb/log_probs: dict set -> array. The rejection method is chosen on 'dev' unknowns only."""
    import numpy as np
    from sklearn.metrics import f1_score, roc_auc_score
    from pest_engine.ood.scorers import KNNScorer, MahalanobisScorer, PrototypeScorer

    y = {s: sets[s]["y"] for s in ("train", "val", "test")}
    C = int(y["train"].max()) + 1
    scores = {k: dict(v) for k, v in extra_scores.items()}
    for m in (PrototypeScorer(), MahalanobisScorer(), KNNScorer(10)):
        m.fit(emb["train"], y["train"], C)
        scores[m.name] = {s: m.score(emb[s]) for s in ("val", "test", "unk_dev", "unk_test")}

    def auroc(known, unknown):
        return float(roc_auc_score(np.r_[np.ones(len(known)), np.zeros(len(unknown))], np.r_[known, unknown]))

    dev = {m: auroc(s["val"], s["unk_dev"]) for m, s in scores.items()}
    best = max(dev, key=dev.get)
    s = scores[best]
    t = float(np.quantile(s["val"], 1 - ACCEPT))
    pred = log_probs["test"].argmax(1)
    ok = pred == y["test"]
    recent = sets["test"]["year"] >= BIOCLIP_RELEASED
    clean = ~sets["test"]["copy"]
    accepted = s["test"] >= t
    group = sets["unk_test"]["group"]
    res = {
        "model": name, **info,
        "accuracy": float(ok.mean()), "macro_f1": float(f1_score(y["test"], pred, average="macro")),
        "accuracy_no_copies": float(ok[clean].mean()), "test_copies": int((~clean).sum()),
        "recent_photos": int(recent.sum()), "accuracy_recent": float(ok[recent].mean()) if recent.any() else None,
        "rejection_method": best, "auroc_dev_all_methods": dev,
        "auroc_unknown": auroc(s["test"], s["unk_test"]),
        "auroc_by_group": {g: auroc(s["test"], s["unk_test"][group == g]) for g in sorted(set(group))},
        "known_accepted": float(accepted.mean()), "accuracy_when_accepted": float(ok[accepted].mean()),
        "false_pest_rate": float((s["unk_test"] >= t).mean()),
        "false_pest_by_group": {g: float((s["unk_test"][group == g] >= t).mean()) for g in sorted(set(group))},
    }
    log(name, "done:", f"accuracy {res['accuracy']:.4f}", f"unknown AUROC {res['auroc_unknown']:.3f}",
        f"unknown called a pest {res['false_pest_rate']:.1%}")
    np.savez_compressed(OUT / f"scores_{name}.npz", pred=pred, y=y["test"], ok=ok, threshold=t, score_val=s["val"],
                        score_test=s["test"], score_unknown=s["unk_test"], unknown_group=group,
                        test_file=np.array([p.name for p in sets["test"]["paths"]]), copy=~clean,
                        year=sets["test"]["year"])
    return res, {"ok": ok, "accepted": accepted, "unk_named": s["unk_test"] >= t}


def logit_scores(logits):
    from scipy.special import logsumexp, softmax
    return {"msp": {s: softmax(l, axis=1).max(1) for s, l in logits.items() if s != "train"},
            "energy": {s: logsumexp(l, axis=1) for s, l in logits.items() if s != "train"}}


def speed_and_size(fn, params, size):
    import torch
    x = torch.randn(1, 3, size, size)
    with torch.no_grad():
        for _ in range(3):
            fn(x)
        t = time.time()
        for _ in range(10):
            fn(x)
    return {"image_model_params_m": round(sum(p.numel() for p in params) / 1e6, 1),
            "cpu_ms_per_photo": round((time.time() - t) * 100, 1), "input_size": size}


# ------------------------------------------------------------------------------------------ models
def run_v1(sets, classes, **_):
    import timm, torch
    ck = torch.load(next(INPUT.rglob("v1_baseline.pt")), map_location="cpu")
    assert ck["classes"] == classes, "V1 was trained on different classes"
    model = timm.create_model("fastvit_t12.apple_dist_in1k", pretrained=False, num_classes=len(classes))
    model.load_state_dict(ck["model"])
    model.eval()
    cfg = timm.data.resolve_model_data_config(model)
    tf = timm.data.create_transform(**cfg, is_training=False)

    def fn(x):
        f = model.forward_features(x)
        return model.forward_head(f, pre_logits=True), model.forward_head(f)

    info = speed_and_size(fn, model.parameters(), cfg["input_size"][-1])
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    out = {s: embed(fn, tf, d["paths"]) for s, d in sets.items()}
    logits = {s: o[1] for s, o in out.items()}
    return {s: o[0] for s, o in out.items()}, logits, logit_scores(logits), info


def prepare_split(root, rows, repo):
    """Hüseyn's data check on our split. Returns test photos that also exist (as a copy) in train or val."""
    v2 = repo / "v2"
    tsv = TMP / "split.tsv"
    with open(tsv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["split", "class", "filename"])
        w.writerows([r["split"], r["class"], r["file"]] for r in rows)
    prepared = TMP / "prepared"
    sh([sys.executable, "scripts/prepare_data.py", "--config", "configs/data/gbif15_all_known.yaml",
        "--set", f"sources.species.root={root}", "--set", "sources.unknown_species.root=null",
        "--set", f'sources.species.exclude_classes=["{SKIP}"]', "--set", f"output_dir={prepared}",
        "--set", f"split.existing_split_file={tsv}", "--set", "holdout.min_images_per_class=5",
        "--set", "num_workers=4"], cwd=v2)
    for f in ("audit.md", "duplicates.csv"):
        shutil.copy(prepared / f, OUT / f"dino_{f}")
    split = {f"{r['class']}/{r['file']}": r["split"] for r in rows}
    clusters = collections.defaultdict(list)
    with open(prepared / "duplicates.csv", encoding="utf-8", newline="") as f:
        for d in csv.DictReader(f):
            if d["relpath"] in split:
                clusters[d["cluster_id"]].append(d["relpath"])
    copies = {m for c in clusters.values() if {split[m] for m in c} & {"train", "val"} for m in c if split[m] == "test"}
    log(len(copies), "test photos have a copy or near-copy in train/val")
    return copies


def train_dino(repo):
    v2, prepared, runs = repo / "v2", TMP / "prepared", TMP / "runs"
    over = [f"data.prepared_dir={prepared}", f"experiment.output_root={runs}", "train.amp_dtype=float16"] + EXTRA_TRAIN_SET
    if TEST:
        over += [f"train.stages.{i}.epochs=1" for i in range(3)] + ["train.max_steps_per_epoch=3", "train.batch_size=16"]
    sh([sys.executable, "scripts/train.py", "--config", "configs/dinov3_vits16.yaml", "--new"]
       + [a for o in over for a in ("--set", o)], cwd=v2)
    run = max(runs.iterdir(), key=lambda p: p.stat().st_mtime)
    shutil.copy(run / "checkpoints" / "model.pt", OUT / "v2_dino.pt")
    for f in ("metrics.csv", "config.yaml"):
        if (run / f).exists():
            shutil.copy(run / f, OUT / f"dino_{f}")
    return OUT / "v2_dino.pt"


def run_dino(sets, classes, repo):
    import torch
    from pest_engine.data.transforms import build_eval_transform
    from pest_engine.models.recognizer import load_model_checkpoint
    model, meta = load_model_checkpoint(train_dino(repo))
    order = [meta["class_names"].index(c) for c in classes]

    def fn(x):
        o = model(x)
        return o["embedding"], o["species_logits"][:, order]

    info = speed_and_size(fn, model.backbone.parameters(), int(meta["data_config"]["input_size"]))
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    tf = build_eval_transform(meta["data_config"])
    out = {s: embed(fn, tf, d["paths"]) for s, d in sets.items()}
    logits = {s: o[1] for s, o in out.items()}
    return {s: o[0] for s, o in out.items()}, logits, logit_scores(logits), info


def load_bioclip():
    import open_clip
    model, preprocess = open_clip.create_model_from_pretrained("hf-hub:imageomics/bioclip")
    return model, preprocess, open_clip.get_tokenizer("hf-hub:imageomics/bioclip")


def run_bioclip(sets, classes, **_):
    """The diagram's recogniser without any training: photo gallery + species text, fused with the team's code."""
    import numpy as np, torch
    from pest_engine.calibration.temperature import fit_temperature
    from pest_engine.hybrid.calibrate import fit_weight
    from pest_engine.hybrid.fusion import branch_scores, fuse, stable_softmax
    from pest_engine.hybrid.gallery import Gallery
    model, preprocess, tok = load_bioclip()
    model.eval()
    fn = lambda x: (torch.nn.functional.normalize(model.encode_image(x), dim=-1), None)
    info = speed_and_size(fn, model.visual.parameters(), 224)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    text = []
    for c in classes:
        latin = c.replace("_", " ").split(" (")[0].removesuffix(" L")
        taxonomy, common = TAXA[c]
        prompts = [f"a photo of {latin}.", f"a photo of {common}.", f"a photo of {latin} with common name {common}.",
                   f"a photo of Animalia Arthropoda {taxonomy} {latin} with common name {common}."]
        with torch.no_grad():
            e = torch.nn.functional.normalize(model.encode_text(tok(prompts).to(dev)).float(), dim=-1).mean(0)
        text.append((e / e.norm()).cpu().numpy())
    text = np.stack(text)
    z = {s: embed(fn, preprocess, d["paths"])[0] for s, d in sets.items()}
    gallery = Gallery.build(z["train"], sets["train"]["y"], len(classes))
    b = {s: branch_scores(z[s], gallery, text, "knn_mean", 5) for s in z if s != "train"}
    yv, idx = sets["val"]["y"], np.arange(len(classes))
    tf, tz = fit_temperature(b["val"].fs, yv), fit_temperature(b["val"].zs, yv)
    p_fs = {s: stable_softmax(v.fs, tf) for s, v in b.items()}
    p_zs = {s: stable_softmax(v.zs, tz) for s, v in b.items()}
    w, _ = fit_weight(p_fs["val"], p_zs["val"], yv, idx, [i / 10 for i in range(11)])
    p = {s: fuse(p_fs[s], p_zs[s], idx, w) for s in b}
    yt = sets["test"]["y"]
    info.update(accuracy_photos_only=float((p_fs["test"].argmax(1) == yt).mean()),
                accuracy_text_only=float((p_zs["test"].argmax(1) == yt).mean()), photo_weight=w)
    extra = {"msp": {s: v.max(1) for s, v in p.items()}, "s_fs": {s: v.s_fs for s, v in b.items()},
             "s_zs": {s: v.s_zs for s, v in b.items()}}
    return z, p, extra, info


# -------------------------------------------------------------------------------------------- main
def paired_difference(a, b, groups, n=2000):
    """95% interval of accuracy(a) - accuracy(b), resampling whole observations."""
    import numpy as np
    _, g = np.unique(groups, return_inverse=True)
    d = np.bincount(g, weights=a.astype(float) - b.astype(float))
    size = np.bincount(g).astype(float)
    pick = np.random.default_rng(SEED).integers(0, len(d), (n, len(d)))
    return [float(x) for x in np.quantile(d[pick].sum(1) / size[pick].sum(1), [0.025, 0.975])]


def report(results, sets):
    pct = lambda v: "-" if v is None else f"{100 * v:.1f}%"
    names = [r["model"] for r in results]
    lines = [("known test photos: accuracy", lambda r: pct(r["accuracy"])),
             ("known test photos: macro F1", lambda r: f"{r['macro_f1']:.3f}"),
             ("accuracy without copied photos", lambda r: pct(r["accuracy_no_copies"])),
             (f"accuracy, photos from {BIOCLIP_RELEASED} on", lambda r: pct(r["accuracy_recent"])),
             ("accuracy minus V1 (95% range)", lambda r: "-" if "vs_v1" not in r else
              f"{100 * r['vs_v1'][0]:+.1f} to {100 * r['vs_v1'][1]:+.1f}"),
             ("unknown detection (AUROC)", lambda r: f"{r['auroc_unknown']:.3f}"),
             ("known photos accepted", lambda r: pct(r["known_accepted"])),
             ("accuracy when accepted", lambda r: pct(r["accuracy_when_accepted"])),
             ("unknown photo called a pest", lambda r: pct(r["false_pest_rate"]))]
    lines += [(f"   {g}", lambda r, g=g: pct(r["false_pest_by_group"][g])) for g in results[0]["false_pest_by_group"]]
    lines += [("rejection method", lambda r: r["rejection_method"]),
              ("image model, million params", lambda r: str(r["image_model_params_m"])),
              ("CPU ms per photo (Kaggle)", lambda r: str(r["cpu_ms_per_photo"]))]
    text = "\n".join([f"{'':34s}" + "".join(f"{n:>16s}" for n in names)]
                     + [f"{t:34s}" + "".join(f"{f(r):>16s}" for r in results) for t, f in lines])
    text += (f"\n\nknown test photos {len(sets['test']['y'])}, of which {results[0]['recent_photos']} from "
             f"{BIOCLIP_RELEASED} on and {results[0]['test_copies']} with a copy in train/val; unknown test photos {len(sets['unk_test']['group'])}")
    for r in results:
        if "accuracy_text_only" in r:
            text += (f"\nBioCLIP photos only {pct(r['accuracy_photos_only'])}, text only {pct(r['accuracy_text_only'])}, "
                     f"photo weight {r['photo_weight']}")
    return text


def main():
    import numpy as np
    TMP.mkdir(parents=True, exist_ok=True)
    repo = TMP / "repo"
    if not repo.exists():
        sh(["git", "clone", "-q", "--depth", "1", "-b", REPO_BRANCH, REPO_URL, str(repo)])
    sh([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch"])
    sys.path.insert(0, str(repo / "v2" / "src"))

    root, rows = load_data()
    classes = sorted({r["class"] for r in rows})
    index = {c: i for i, c in enumerate(classes)}
    log(len(classes), "classes", dict(collections.Counter(r["split"] for r in rows)))
    unknown = fetch_unknown()
    years = photo_years({r["gbifID"] for r in rows if r["split"] == "test"})
    copies = prepare_split(root, rows, repo)
    sets = {}
    for s in ("train", "val", "test"):
        part = [r for r in rows if r["split"] == s]
        sets[s] = {"paths": [r["path"] for r in part], "y": np.array([index[r["class"]] for r in part]),
                   "copy": np.array([f"{r['class']}/{r['file']}" in copies for r in part]),
                   "group_id": np.array([r["gbifID"] for r in part]),
                   "year": np.array([years.get(r["gbifID"], 0) for r in part])}
    for s in ("dev", "test"):
        part = [r for r in unknown if r["part"] == s]
        sets[f"unk_{s}"] = {"paths": [r["path"] for r in part], "group": np.array([r["group"] for r in part])}

    results, details = [], {}
    for name, fn in (("V1", run_v1), ("V2-BioCLIP", run_bioclip), ("V2-DINO", run_dino)):
        log("===", name)
        try:
            emb, probs, extra, info = fn(sets=sets, classes=classes, repo=repo)
            res, details[name] = evaluate(name, sets, emb, probs, extra, info)
            if name != "V1" and "V1" in details:
                res["vs_v1"] = paired_difference(details[name]["ok"], details["V1"]["ok"], sets["test"]["group_id"])
            results.append(res)
            (OUT / "comparison.json").write_text(json.dumps(results, indent=2, default=float))
        except Exception:  # one failing model must not lose the others
            log(name, "FAILED")
            traceback.print_exc()
    if results:
        text = report(results, sets)
        print("\n" + text)
        (OUT / "comparison.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
