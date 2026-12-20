"""Phase 2: contrastive fine-tuning of the encoder's image tower against the species text embeddings.

    python scripts/hybrid_finetune.py --config configs/hybrid/bioclip.yaml --out runs/2026-12-21_bioclip_finetune

Then build a new hybrid run with the fine-tuned tower:
    python scripts/hybrid_build.py --config configs/hybrid/bioclip.yaml \
        --set encoder.visual_checkpoint=runs/2026-12-21_bioclip_finetune/visual.pt --set experiment.name=hybrid_bioclip_ft
"""
import sys; from pathlib import Path  # noqa: E702
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--out", default=None, help="output folder (default: runs/<date>_<experiment.name>_finetune)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override (repeatable)")
    args = p.parse_args(argv)

    from pest_engine.config import cli_path, load_config, resolve_path
    from pest_engine.hybrid.finetune import finetune
    from pest_engine.training.rundirs import new_run_dir
    from pest_engine.utils import log_failures, setup_logging

    cfg = load_config(cli_path(args.config), args.set)
    out = Path(args.out) if args.out else new_run_dir(resolve_path(cfg["experiment"]["output_root"]),
                                                      f"{cfg['experiment']['name']}_finetune")
    setup_logging(out / "finetune.log")
    with log_failures("hybrid_finetune.py"):
        ckpt = finetune(cfg, out)
    print(f"Fine-tuned image tower: {ckpt}")
    return ckpt


if __name__ == "__main__":
    main()
