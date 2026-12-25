# AZira: fetch all 22 classes from GBIF inside Kaggle. Needs Internet ON. No GPU needed.
import collections, csv, io, json, time, urllib.parse, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageOps

TEST = False # True: 3 observations per class. Set to False for the full run.

LIST_URL = "https://raw.githubusercontent.com/Camalzadeh/AZira_research/main/data/meta/image_files_by_split.tsv"
API = "https://api.gbif.org/v1/"
NEW = ["Leptinotarsa decemlineata", "Tuta absoluta", "Eurygaster integriceps",
       "Dociostaurus maroccanus", "Hyphantria cunea", "Curculio nucum", "Grapholita funebrana"]
MAX_NEW, PER_OBS, MAX_SIDE = 1200, 3, 768
# The 15 old classes are fetched again as field observations only, because the old list
# contains museum specimens and microscope slides. Folder name -> species searched on GBIF.
FIELD_INSTEAD = {
    "Helicoverpa armigera": "Helicoverpa armigera",
    "Cydia pomonella": "Cydia pomonella",
    "Tetranychus_urticae": "Tetranychus urticae",
    "Aphis gossypii": "Aphis gossypii",
    "Agrotis segetum": "Agrotis segetum",
    "Halyomorpha halys": "Halyomorpha halys",
    "Calliptamus italicus": "Calliptamus italicus",
    "Eriosoma lanigerum": "Eriosoma lanigerum",
    "Anthonomus pomorum (Linnaeus)": "Anthonomus pomorum",
    "Thrips tabaci (Lindeman)": "Thrips tabaci",
    "Zabrus tenebrioides": "Zabrus tenebrioides",
    "Hyalopterus pruni": "Hyalopterus pruni",
    "Locusta migratoria L": "Locusta migratoria",
    "Spodoptera exigua": "Spodoptera exigua",
    "Delia platura": "Delia platura",
}
OUT = Path("/tmp/azira22")
ZIP = Path("/kaggle/working/azira22.zip")
UA = {"User-Agent": "AZira-research/1.0"}
FIELDS = ["class", "file", "gbifID", "recordedBy", "country", "license", "rightsHolder", "url", "source"]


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


def stills(occ):
    return [(i, m) for i, m in enumerate(occ.get("media", []))
            if m.get("type") == "StillImage" and m.get("identifier")]


def save(cls, occ, i, m, source):
    """Download one photo, shrink it, return its manifest row (None if it fails)."""
    url = m["identifier"]
    if "inaturalist" in url:
        url = url.replace("/original.", "/large.")
    name = f"{occ['key']}_m{i:02d}.jpg"
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(get(url)))).convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        (OUT / cls).mkdir(parents=True, exist_ok=True)
        img.save(OUT / cls / name, quality=92)
    except Exception:
        return None
    return {"class": cls, "file": name, "gbifID": occ["key"], "recordedBy": occ.get("recordedBy", ""),
            "country": occ.get("countryCode", ""), "license": m.get("license") or occ.get("license", ""),
            "rightsHolder": m.get("rightsHolder", ""), "url": url, "source": source}


def fetch_old(item):
    (cls, gbif_id), count = item
    try:
        occ = get_json(f"occurrence/{gbif_id}")
    except Exception:
        return []
    return [save(cls, occ, i, m, "old15") for i, m in stills(occ)[:count]]


def new_jobs(cls, limit_obs, species=None):
    match = get_json("species/match", name=species or cls, strict="true")
    key = match.get("acceptedUsageKey") or match.get("usageKey")
    if not key or match.get("rank") != "SPECIES":
        print("SKIP, no species match:", cls)
        return []
    jobs, offset, seen = [], 0, 0
    while True:
        page = get_json("occurrence/search", taxonKey=key, mediaType="StillImage",
                        basisOfRecord="HUMAN_OBSERVATION", limit=300, offset=offset)
        for occ in page["results"]:
            jobs += [(cls, occ, i, m) for i, m in stills(occ)[:PER_OBS]]
            seen += 1
            if len(jobs) >= MAX_NEW or seen == limit_obs:
                return jobs[:MAX_NEW]
        offset += 300
        if page["endOfRecords"] or offset >= 99900:
            return jobs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = get(LIST_URL).decode("utf-8").splitlines()
    old = collections.Counter()
    for line in lines:
        split, cls, fname = line.split("\t")
        if split != "split" and cls not in FIELD_INSTEAD:
            old[(cls, fname.split("_")[0])] += 1
    items = list(old.items())
    if TEST:
        per_class = collections.defaultdict(list)
        for item in items:
            per_class[item[0][0]].append(item)
        items = [x for group in per_class.values() for x in group[:3]]
    print(len(items), "old observations to fetch")

    rows = []
    with ThreadPoolExecutor(6) as pool:
        lost = collections.Counter()
        for n, (item, result) in enumerate(zip(items, pool.map(fetch_old, items)), 1):
            got = [r for r in result if r]
            rows += got
            if not got:
                lost[item[0][0]] += 1
            if n % 500 == 0:
                print(f"old: {n}/{len(items)} observations, {len(rows)} images", flush=True)
        print("old observations with no image, per class:", dict(lost))
        extra = [(cls, None, "new7") for cls in NEW]
        extra += [(cls, species, "field") for cls, species in FIELD_INSTEAD.items()]
        for cls, species, source in extra:
            jobs = new_jobs(cls, 3 if TEST else None, species)
            got = [r for r in pool.map(lambda j: save(*j, source), jobs) if r]
            rows += got
            print(f"{cls}: {len(got)} images", flush=True)

    with (OUT / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(OUT))

    counts = collections.Counter(r["class"] for r in rows)
    for cls in sorted(counts):
        print(f"{counts[cls]:5d}  {cls}")
    print(f"TOTAL {len(rows)} images, {len(counts)} classes, {ZIP.stat().st_size / 1e9:.2f} GB")


main()
