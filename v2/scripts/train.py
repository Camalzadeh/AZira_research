"""Train a pest recognizer (multi-stage fine-tuning with automatic resume).

    python scripts/train.py --config configs/dinov3_vits16.yaml [--set train.batch_size=32]
    python scripts/train.py --config configs/dinov3_vits16.yaml --new          # force a new run folder
    python scripts/train.py --config configs/dinov3_vits16.yaml --run-dir runs/2026-01-01_dinov3_vits16

Without --run-dir the latest unfinished `<output_root>/<date>_<experiment.name>[_N]` run is resumed,
otherwise a new `<output_root>/<today>_<name>` folder is created (suffix _2, _3 ... if taken). A
resumed run always uses its saved config.yaml; an automatically selected run whose data / model config
differs from the requested one is refused (use --new, ideally with another experiment.name, or
--run-dir). --config is relative to the current folder or to v2/.
"""
import sys; from pathlib import Path  # noqa: E702
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Only light imports at module level: DataLoader workers are spawned processes that re-import this
# script; the training stack (torch models, timm, sklearn) is imported inside main().
import argparse  # noqa: E402


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="training config, e.g. configs/dinov3_vits16.yaml")
    where = p.add_mutually_exclusive_group()
    where.add_argument("--run-dir", default=None, help="run folder to create or resume")
    where.add_argument("--new", action="store_true", help="always start a new run folder")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override (repeatable)")
    p.add_argument("--max-epochs-this-session", type=int, default=None,
                   help="stop after N epochs (resume later by running the same command)")
    args = p.parse_args(argv)

    from pest_engine.config import cli_path, load_config
    from pest_engine.run_steps import train_run
    from pest_engine.utils import get_logger, log_failures, setup_logging

    setup_logging()
    log = get_logger("train")
    with log_failures("train.py"):
        result = train_run(load_config(cli_path(args.config), args.set), args.set, args.run_dir, args.new,
                           args.max_epochs_this_session)
    if result["status"] == "completed":
        log.info("Done: %s", result["model_path"])
    else:
        log.info("Paused after this session; run the same command (or --run-dir %s) to resume", result["run_dir"])
    return result


if __name__ == "__main__":
    main()
