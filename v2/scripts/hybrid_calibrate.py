"""Calibrate a hybrid run on VALIDATION: temperatures, branch weight w, similarity gates, confidence
and text-only thresholds, presence thresholds. The test split is never read.

    python scripts/hybrid_calibrate.py --run runs/2026-12-21_hybrid_bioclip

Writes <run>/calibration/calibration.json. Settings: `calibration`, `fusion`, `decision` in <run>/config.yaml.
"""
import sys; from pathlib import Path  # noqa: E702
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="hybrid run folder (made by hybrid_build.py)")
    args = p.parse_args(argv)

    from pest_engine.hybrid.steps import calibrate_run
    from pest_engine.run_files import resolve_run_dir
    from pest_engine.utils import log_failures, setup_logging

    run_dir = resolve_run_dir(args.run)
    setup_logging(run_dir / "calibration" / "calibrate.log")
    with log_failures("hybrid_calibrate.py"):
        calib = calibrate_run(run_dir)
    print(f"Calibration written to {run_dir / 'calibration' / 'calibration.json'}")
    return calib


if __name__ == "__main__":
    main()
