"""Run a calibrated hybrid run on image files and print one JSON line per image.

    python scripts/hybrid_infer.py --run runs/2026-12-21_hybrid_bioclip --images leaf1.jpg leaf2.jpg
"""
import sys; from pathlib import Path  # noqa: E702
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402


def main(argv: list[str] | None = None) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="calibrated hybrid run folder")
    p.add_argument("--images", nargs="+", required=True, help="image files or wildcard patterns")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out", default=None, help="also write the results as JSON lines to this file")
    args = p.parse_args(argv)

    from pest_engine.hybrid.predictor import HybridPredictor
    from pest_engine.run_files import resolve_run_dir
    from pest_engine.utils import to_jsonable

    files = [f for pat in args.images for f in (sorted(glob.glob(pat)) or [pat])]
    predictor = HybridPredictor(resolve_run_dir(args.run), args.device)
    results = []
    for i in range(0, len(files), args.batch_size):
        chunk = files[i:i + args.batch_size]
        for f, r in zip(chunk, predictor.predict_batch(chunk)):
            r = {"image": f, **to_jsonable(r, strict=True)}
            results.append(r)
            print(json.dumps(r, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    return results


if __name__ == "__main__":
    main()
