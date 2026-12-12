"""Evaluate a calibrated run (closed-set, calibration, OOD, presence, open-set decisions).

    python scripts/evaluate.py --run runs/2026-12-12_dinov3_vits16
    python scripts/evaluate.py --run runs/2026-12-12_dinov3_vits16 --split val     # diagnostics only

The split defaults to the run's evaluation.split (test). Writes <run>/eval/{metrics.json, report.md,
per_class.csv, predictions.csv, *.png} (eval_<split>/ for another split). Requires scripts/calibrate.py
first. RUN may be absolute or relative to the current folder or to v2/. Decision / quality settings come
from <run>/config.yaml: edit that file to change them.
"""
import sys; from pathlib import Path  # noqa: E702
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402  (pest_engine is imported in main(): spawned DataLoader workers re-import this file)


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="calibrated run folder")
    p.add_argument("--split", default=None, choices=["test", "val", "train"],
                   help="evaluation split (default: evaluation.split of the run, test; others are diagnostics "
                        "and go to eval_<split>/)")
    p.add_argument("--no-quality", action="store_true", help="skip the image-quality gate (no 'retake' decisions)")
    p.add_argument("--device", default="auto", help="auto (= the run's train.device) | cpu | cuda | cuda:0")
    args = p.parse_args(argv)

    from pest_engine.run_steps import eval_dir, evaluate_run, resolve_run_dir, run_eval_split
    from pest_engine.utils import log_failures, setup_logging

    run_dir = resolve_run_dir(args.run)
    split = args.split or run_eval_split(run_dir)
    out_dir = eval_dir(run_dir, split)
    setup_logging(out_dir / "evaluate.log")
    with log_failures("evaluate.py"):
        metrics = evaluate_run(run_dir, split, args.device, compute_quality=False if args.no_quality else None)
    print(f"Report: {out_dir / 'report.md'}")
    return metrics


if __name__ == "__main__":
    main()
