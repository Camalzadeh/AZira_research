"""Benchmark a trained run: parameter counts, file sizes and latency (PyTorch + exported ONNX files).

    python scripts/benchmark.py --run runs/2026-12-12_dinov3_vits16
    python scripts/benchmark.py --run runs/2026-12-12_dinov3_vits16 --devices cpu --batch-sizes 1 --iters 100

Settings default to the run config's `benchmark` section. Run scripts/export.py first to include ONNX
Runtime latency. Writes <run>/benchmark/benchmark.json and refreshes eval/metrics.json + report.md
if they exist. RUN may be absolute or relative to the current folder or to v2/.
"""
import sys; from pathlib import Path  # noqa: E702
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402  (pest_engine is imported in main())


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder (contains checkpoints/model.pt)")
    p.add_argument("--device", default="auto", help="device the checkpoint is loaded on (auto = run's train.device)")
    p.add_argument("--devices", nargs="+", default=None, help="benchmark devices, e.g. cpu cuda")
    p.add_argument("--batch-sizes", nargs="+", type=int, default=None, help="e.g. 1 32")
    p.add_argument("--iters", type=int, default=None, help="timed iterations")
    p.add_argument("--warmup", type=int, default=None, help="untimed warm-up iterations")
    args = p.parse_args(argv)

    from pest_engine.run_steps import benchmark_run, resolve_run_dir
    from pest_engine.utils import log_failures, setup_logging

    run_dir = resolve_run_dir(args.run)
    setup_logging(run_dir / "benchmark" / "benchmark.log")
    overrides = {"devices": args.devices, "batch_sizes": args.batch_sizes, "iters": args.iters, "warmup": args.warmup}
    with log_failures("benchmark.py"):
        result = benchmark_run(run_dir, args.device, overrides)
    print(f"Benchmark written to {run_dir / 'benchmark' / 'benchmark.json'}")
    return result


if __name__ == "__main__":
    main()
