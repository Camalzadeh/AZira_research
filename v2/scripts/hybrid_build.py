"""Build a hybrid run (combined architecture): encode train / val, gallery, species text bank, presence probe.

    python scripts/hybrid_build.py --config configs/hybrid/bioclip.yaml
    python scripts/hybrid_build.py --config configs/hybrid/bioclip.yaml --set gallery.max_per_class=20

No training: the open_clip encoder is used as downloaded (or with encoder.visual_checkpoint from
scripts/hybrid_finetune.py). Next steps: hybrid_calibrate.py, hybrid_evaluate.py, hybrid_export.py.
"""
import sys; from pathlib import Path  # noqa: E702
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="e.g. configs/hybrid/bioclip.yaml")
    p.add_argument("--run-dir", default=None, help="run folder (default: runs/<date>_<experiment.name>)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override (repeatable)")
    args = p.parse_args(argv)

    from pest_engine.config import cli_path, load_config, resolve_path
    from pest_engine.hybrid.steps import build_run
    from pest_engine.training.rundirs import new_run_dir
    from pest_engine.utils import log_failures, setup_logging

    cfg = load_config(cli_path(args.config), args.set)
    run_dir = Path(args.run_dir) if args.run_dir else new_run_dir(resolve_path(cfg["experiment"]["output_root"]),
                                                                  cfg["experiment"]["name"])
    setup_logging(run_dir / "build.log")
    with log_failures("hybrid_build.py"):
        build_run(cfg, run_dir)
    print(f"Hybrid run built: {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
