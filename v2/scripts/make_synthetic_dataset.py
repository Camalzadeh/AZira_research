"""Write a small procedural dataset with the real folder layout (and planted defects) for smoke tests.

    python scripts/make_synthetic_dataset.py --out D:/tmp/synthetic
    python scripts/prepare_data.py --config D:/tmp/synthetic/synthetic_data.yaml

The images are synthetic shapes on leaf-like textures: results on them say nothing about real pests.
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402

from pest_engine.data.synthetic import make_synthetic_dataset, write_synthetic_data_config  # noqa: E402
from pest_engine.utils import get_logger, setup_logging  # noqa: E402


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output folder (created; must not contain a dataset yet)")
    p.add_argument("--num-species", type=int, default=5)
    p.add_argument("--images-per-species", type=int, default=24)
    p.add_argument("--num-unknown-species", type=int, default=2)
    p.add_argument("--num-pest-free", type=int, default=24)
    p.add_argument("--num-other", type=int, default=16)
    p.add_argument("--image-size", type=int, nargs=2, default=[128, 96], metavar=("W", "H"))
    p.add_argument("--flat", action="store_true", help="no train/val/test sub-folders in the species root")
    p.add_argument("--no-defects", action="store_true", help="do not plant corrupt / duplicate / tiny files")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    setup_logging()
    log = get_logger("make_synthetic_dataset")
    out = Path(args.out).resolve()
    info = make_synthetic_dataset(out, num_species=args.num_species, images_per_species=args.images_per_species,
                                  num_unknown_species=args.num_unknown_species, num_pest_free=args.num_pest_free,
                                  num_other=args.num_other, image_size=tuple(args.image_size),
                                  split_subdirs=not args.flat, seed=args.seed, include_defects=not args.no_defects)
    cfg_path = write_synthetic_data_config(info, out / "synthetic_data.yaml")
    log.info("Synthetic dataset in %s: species %s, unknown %s, other %s; planted defects: %s", out, info["species"],
             info["unknown_species"], info["other_classes"], sorted(info["defects"]))
    log.info("Data config: %s  ->  python scripts/prepare_data.py --config %s", cfg_path, cfg_path.as_posix())
    return info


if __name__ == "__main__":
    main()
