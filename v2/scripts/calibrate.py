"""Calibrate a trained run: OOD reference on train (known species), temperatures + thresholds on val.

    python scripts/calibrate.py --run runs/2026-12-12_dinov3_vits16

Writes <run>/calibration/{calibration.json, ood_state.pt, reliability_val.png, calibrate.log}.
The test split is never read. RUN may be absolute or relative to the current folder or to v2/.
Settings come from <run>/config.yaml (`calibration`, `ood`, `decision`): edit that file to change them.
"""
import sys; from pathlib import Path  # noqa: E702
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402  (pest_engine is imported in main(): spawned DataLoader workers re-import this file)


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder (contains checkpoints/model.pt)")
    p.add_argument("--device", default="auto", help="auto (= the run's train.device) | cpu | cuda | cuda:0")
    p.add_argument("--batch-size", type=int, default=None, help="default: train.eval_batch_size")
    p.add_argument("--num-workers", type=int, default=None, help="default: data.num_workers")
    args = p.parse_args(argv)

    from pest_engine.run_steps import calibrate_run, resolve_run_dir
    from pest_engine.utils import log_failures, setup_logging

    run_dir = resolve_run_dir(args.run)
    setup_logging(run_dir / "calibration" / "calibrate.log")
    with log_failures("calibrate.py"):
        calib = calibrate_run(run_dir, args.device, args.batch_size, args.num_workers)
    print(f"Calibration written to {run_dir / 'calibration' / 'calibration.json'}")
    return calib


if __name__ == "__main__":
    main()
