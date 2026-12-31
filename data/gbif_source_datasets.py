# For the GBIF "derived dataset" DOI of paper 1: which GBIF datasets the photos came from, with record counts.
# Photos counted: the 20,061 field photos of the frozen split and the 1,659 out-of-set photos.
# Kaggle settings: Accelerator = None, Internet = ON. No inputs needed.
import collections, csv, io, json, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TEST = True  # True: 20 records only. False: all.

RAW = "https://raw.githubusercontent.com/Camalzadeh/AZira_research/main/"
LISTS = {"field": "v1-fastvit/fix/splits/field21_seed42.csv",
         "out_of_set": "comparisons/2026-12-25_v1_vs_v2/unknown_manifest.csv"}
API = "https://api.gbif.org/v1/occurrence/"
OUT = Path("/kaggle/working")
UA = {"User-Agent": "AZira-research/1.0"}


def get(url, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 410) or i == tries - 1:
                raise
        except Exception:
            if i == tries - 1:
                raise
        time.sleep(3 * 2 ** i)


def dataset_of(gbif_id):
    try:
        return gbif_id, json.loads(get(API + gbif_id))["datasetKey"]
    except Exception as e:
        return gbif_id, "FAILED " + type(e).__name__


def write(name, header, rows):
    with open(OUT / name, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    records = {}  # gbifID -> (part, species)
    for part, path in LISTS.items():
        for r in csv.DictReader(io.StringIO(get(RAW + path).decode("utf-8"))):
            records[r["gbifID"]] = (part, r.get("class") or r.get("species"))
    ids = sorted(records)
    print(len(ids), "occurrence records:", dict(collections.Counter(p for p, _ in records.values())))
    if TEST:
        ids = ids[::max(1, len(ids) // 20)][:20]
    found = {}
    with ThreadPoolExecutor(8) as pool:
        for n, (i, key) in enumerate(pool.map(dataset_of, ids), 1):
            found[i] = key
            if n % 1000 == 0:
                print(f"{n}/{len(ids)}", flush=True)
    failed = {i: k for i, k in found.items() if k.startswith("FAILED")}
    ok = {i: k for i, k in found.items() if i not in failed}
    total = collections.Counter(ok.values())
    by_species = collections.Counter((*records[i], k) for i, k in ok.items())
    write("derived_dataset_counts.csv", ["datasetKey", "count"], total.most_common())
    write("datasets_by_species.csv", ["part", "species", "datasetKey", "count"],
          [(*k, n) for k, n in sorted(by_species.items())])
    write("record_datasets.csv", ["gbifID", "datasetKey"], sorted(found.items()))
    print("TEST =", TEST)
    print(f"records resolved: {len(ok)} of {len(ids)} | failed: {len(failed)} | datasets: {len(total)}")
    for key, n in total.most_common(10):
        print(f"{n:6d}  {key}")


main()
