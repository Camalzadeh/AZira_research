"""Side-by-side comparison of evaluated runs (e.g. DINOv3 ViT-S/16 vs ConvNeXt-Tiny).

    python scripts/compare_runs.py runs/2026-12-12_dinov3_vits16 runs/2026-12-12_dinov3_convnext_tiny \
        [--out reports/comparison.md] [--json reports/comparison.json] [--allow-mismatch]

Reads <run>/eval/metrics.json of every run (written by scripts/evaluate.py; pass
<run>/eval_<split>/metrics.json for another split). Refuses to compare runs evaluated on different
data or with different evaluation settings unless --allow-mismatch is given.
"""
from __future__ import annotations

import sys; from pathlib import Path  # noqa: E702
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402

from pest_engine.config import cli_path, resolve_path  # noqa: E402
from pest_engine.evaluation.report import compare_runs  # noqa: E402
from pest_engine.utils import setup_logging  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders (or metrics.json files)")
    ap.add_argument("--out", default="reports/comparison.md", help="markdown output (relative to v2/)")
    ap.add_argument("--json", default=None, help="json output (default: --out with .json suffix)")
    ap.add_argument("--allow-mismatch", action="store_true",
                    help="compare even if the evaluation data or settings differ (marked in the report)")
    args = ap.parse_args(argv)
    setup_logging()
    out_md = resolve_path(args.out)
    out_json = resolve_path(args.json) if args.json else out_md.with_suffix(".json")
    result = compare_runs([cli_path(r) for r in args.runs], out_md, out_json, allow_mismatch=args.allow_mismatch)
    print(f"Comparison of {len(result['runs'])} runs written to {out_md} and {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
