"""Draft knowledge/species_knowledge.csv for the hybrid recogniser (zero-shot branch).

    python scripts/hybrid_make_knowledge.py --class-map prepared/gbif15_holdout3/class_map.json \
        --pests-csv ../../azira-mobile/assets/data/pests.csv

Rows:
  * every known species of the class map (class_name copied EXACTLY, as build_universe requires);
  * every species of the app's pest library (pests.csv) that is not one of them: text-only species.
Latin names are cleaned automatically (authors, years, synonyms after '/' removed). Rows the script
cannot clean (no binomial, genus only, bacteria, vertebrates) get needs_review = yes. A person must
then fill `taxonomy`, `common_name` and a short VISUAL `description` (colour, shape, size, damage
pattern) and set include = no for anything that should not be named (pests.csv has no visual text).
The output is a draft: the script refuses to overwrite an existing file without --force.
"""
import sys; from pathlib import Path  # noqa: E702
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402

COLUMNS = ["class_name", "latin_name", "common_name", "taxonomy", "description", "include", "needs_review", "origin"]
_AUTHOR = re.compile(r"\s*\(.*$|\s+(L\.?|Linnaeus|Pall|Hb\.?|Goeze|Rond\.?|Treitschke|Danilevsky|Puta|Nal\.?|Piens\.?)\b.*$")


def clean_latin(name: str) -> tuple[str, bool]:
    """('Genus species', needs_review). Takes the first synonym and drops authors / years."""
    first = name.split("/")[0].replace("_", " ").strip().strip('"')
    first = _AUTHOR.sub("", first).strip().rstrip(",.")
    words = first.split()
    ok = (len(words) == 2 and words[0][:1].isupper() and words[0].isalpha() and words[1].islower()
          and words[1].isalpha() and words[1] != "spp")
    return (" ".join(words[:2]) if len(words) >= 2 else first), not ok


def known_species(path: Path) -> list[str]:
    if path.suffix == ".json":
        return list(json.loads(path.read_text(encoding="utf-8"))["species"])
    with open(path, encoding="utf-8", newline="") as f:   # data/meta/classes.csv (pest_name column)
        return [r["pest_name"] for r in csv.DictReader(f)]


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--class-map", required=True, help="prepared/<name>/class_map.json (or data/meta/classes.csv)")
    p.add_argument("--pests-csv", default=None, help="the app's pest library (azira-mobile assets/data/pests.csv)")
    p.add_argument("--out", default="knowledge/species_knowledge.csv", help="relative to v2/ unless absolute")
    p.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = p.parse_args(argv)

    from pest_engine.config import cli_path, resolve_path

    out = resolve_path(args.out)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; edit it by hand or pass --force")
    rows, latin_seen = [], {}
    for name in known_species(cli_path(args.class_map)):
        latin, review = clean_latin(name)
        latin_seen[latin.lower()] = name
        rows.append({"class_name": name, "latin_name": latin, "include": "yes",
                     "needs_review": "yes" if review else "", "origin": "class_map"})
    if args.pests_csv:
        with open(cli_path(args.pests_csv), encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                raw = (r.get("Pest Name (Scientific/Greek)") or "").strip()
                if not raw:
                    continue
                latin, review = clean_latin(raw)
                if latin.lower() in latin_seen:
                    continue
                latin_seen[latin.lower()] = latin
                rows.append({"class_name": latin, "latin_name": latin, "include": "yes",
                             "needs_review": "yes" if review else "", "origin": "pests.csv"})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLUMNS})
    n_review = sum(1 for r in rows if r["needs_review"])
    print(f"Wrote {len(rows)} species to {out} ({n_review} need review). Fill taxonomy / common_name / description.")
    return out


if __name__ == "__main__":
    main()
