"""Prepare a dataset: scan image folders, audit, deduplicate, group by GBIF occurrence, split.

    python scripts/prepare_data.py --config configs/data/gbif15_holdout3.yaml
    python scripts/prepare_data.py --config configs/data/gbif15_holdout3.yaml --set num_workers=4

Writes manifest.csv, class_map.json, sources.json, splits.tsv, duplicates.csv, audit.{json,md},
data_config.yaml and prepare.log into the config's `output_dir`. --config is relative to the current
folder or to v2/.
"""
import sys; from pathlib import Path  # noqa: E702
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402

from pest_engine.config import cli_path, load_config, resolve_path  # noqa: E402
from pest_engine.data.prepare import prepare_dataset  # noqa: E402
from pest_engine.utils import get_logger, log_failures, setup_logging  # noqa: E402


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="data config, e.g. configs/data/gbif15_holdout3.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value (repeatable), e.g. --set holdout.auto_count=2")
    args = p.parse_args(argv)
    cfg_path = cli_path(args.config)
    cfg = load_config(cfg_path, args.overrides)
    setup_logging(resolve_path(cfg["output_dir"]) / "prepare.log")
    log = get_logger("prepare_data")
    log.info("Config: %s overrides: %s", cfg_path, args.overrides)
    with log_failures("prepare_data.py"):
        summary = prepare_dataset(cfg)
    log.info("Output: %s", summary["output_dir"])
    log.info("Totals: %s; excluded by reason: %s", summary["totals"], summary["excluded_by_reason"])
    for split, counts in summary["split_by_category"].items():
        log.info("  %-5s %s", split, counts)
    log.info("Known species (%d): %s", len(summary["species"]), summary["species"])
    log.info("Held out: test %s, val %s; split mode %s; leakage clean: %s", summary["holdout_unknown"],
             summary["val_unknown"], summary["split_mode"], summary["leakage_clean"])
    log.info("Split fingerprint: %s", summary["fingerprint"])
    return summary


if __name__ == "__main__":
    main()
