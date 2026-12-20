"""Evaluate a calibrated hybrid run (default: the test split).

    python scripts/hybrid_evaluate.py --run runs/2026-12-21_hybrid_bioclip [--split test]

Writes <run>/evaluation/<split>/{metrics.json, report.md, predictions.csv}.
"""
import sys; from pathlib import Path  # noqa: E702
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="calibrated hybrid run folder")
    p.add_argument("--split", default=None, help="default: evaluation.split of the run config (test)")
    args = p.parse_args(argv)

    from pest_engine.hybrid.steps import evaluate_run
    from pest_engine.run_files import resolve_run_dir
    from pest_engine.utils import log_failures, setup_logging

    run_dir = resolve_run_dir(args.run)
    setup_logging(run_dir / "evaluation" / "evaluate.log")
    with log_failures("hybrid_evaluate.py"):
        metrics = evaluate_run(run_dir, args.split)
    print(f"Evaluation written to {run_dir / 'evaluation' / metrics['split']}")
    return metrics


if __name__ == "__main__":
    main()
