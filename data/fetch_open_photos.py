# AZira: fetch only CC0 and CC BY field photos for all 22 species (licence checked on every photo).
# Kaggle settings: Accelerator = None, Internet = ON. No inputs needed.
import collections, csv, io, json, re, time, urllib.parse, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageOps

TEST = True  # True: up to 3 photos per species. False: the full download.

API = "https://api.gbif.org/v1/"
NEW = ["Leptinotarsa decemlineata", "Tuta absoluta", "Eurygaster integriceps",
       "Dociostaurus maroccanus", "Hyphantria cunea", "Curculio nucum", "Grapholita funebrana"]
MAX_PHOTOS, PER_OBS, MAX_SIDE = 1200, 3, 768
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
OUT = Path("/tmp/azira_open")
ZIP = Path("/kaggle/working/azira_open.zip")
REPORT = Path("/kaggle/working/open_counts.csv")
MANIFEST = Path("/kaggle/working/open_manifest.csv")
UA = {"User-Agent": "AZira-research/1.0"}
FIELDS = ["class", "file", "gbifID", "recordedBy", "country", "license", "rightsHolder", "url", "source"]
SKIP_HOSTS = ("xeno-canto.org", "vimeocdn.com")  # sound spectrograms and video frames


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


def is_open(licence):
    """Only CC0 and CC BY. NC, SA, ND, "all rights reserved" and empty values are rejected."""
    s = (licence or "").strip().lower()
    if "publicdomain/zero" in s or "creativecommons.org/licenses/by/" in s:
        return True
    return bool(re.fullmatch(r"cc0( 1\.0)?|cc[ -]by( [0-9]\.0)?", s))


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


def open_jobs(cls, species, limit):
    """Photos whose OWN licence is open. The observation licence is not used."""
    match = get_json("species/match", name=species, strict="true")
    key = match.get("acceptedUsageKey") or match.get("usageKey")
    if not key or match.get("rank") != "SPECIES":
        print("SKIP, no species match:", cls)
        return [], 0
    jobs, offset, looked = [], 0, 0
    while True:
        page = get_json("occurrence/search", taxonKey=key, mediaType="StillImage",
                        basisOfRecord="HUMAN_OBSERVATION", limit=300, offset=offset)
        for occ in page["results"]:
            looked += 1
            photos = [(i, m) for i, m in enumerate(occ.get("media", []))
                      if m.get("type") == "StillImage" and m.get("identifier")
                      and is_open(m.get("license")) and not any(h in m["identifier"] for h in SKIP_HOSTS)]
            jobs += [(cls, occ, i, m) for i, m in photos[:PER_OBS]]
            if len(jobs) >= limit:
                return jobs[:limit], looked
        offset += 300
        if page["endOfRecords"] or offset >= 99900:
            return jobs, looked


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    species = [(c, c) for c in NEW] + list(FIELD_INSTEAD.items())
    rows, report = [], []
    with ThreadPoolExecutor(6) as pool, zipfile.ZipFile(ZIP, "w", zipfile.ZIP_STORED) as z:
        for cls, name in species:
            start = time.time()
            try:
                jobs, looked = open_jobs(cls, name, 3 if TEST else MAX_PHOTOS)
                got = [r for r in pool.map(lambda j: save(*j, "open"), jobs) if r]
            except Exception as e:  # one species failing must not stop the night's run
                print("FAILED:", cls, repr(e), flush=True)
                report.append({"class": cls, "images": 0, "observations": 0, "note": "failed"})
                continue
            rows += got
            for r in got:
                z.write(OUT / cls / r["file"], f"{cls}/{r['file']}")
            report.append({"class": cls, "images": len(got), "observations": len({r["gbifID"] for r in got}),
                           "note": ""})
            print(f"{cls}: {len(got)} images ({looked} observations checked, {time.time() - start:.0f}s)", flush=True)
            for path, fields, data in ((REPORT, ["class", "images", "observations", "note"], report),
                                       (MANIFEST, FIELDS, rows)):
                with path.open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fields)
                    w.writeheader()
                    w.writerows(data)
        if MANIFEST.exists():
            z.write(MANIFEST, "manifest.csv")

    print("\nTEST =", TEST)
    for r in sorted(report, key=lambda r: r["images"]):
        print(f"{r['images']:5d}  {r['class']}  {r['note']}")
    print(f"TOTAL {len(rows)} images, {ZIP.stat().st_size / 1e9:.2f} GB")


main()
