"""Full pipeline per model config: train -> calibrate -> export -> benchmark -> evaluate; then compare.

    python scripts/run_experiment.py --config configs/dinov3_vits16.yaml --config configs/dinov3_convnext_tiny.yaml
    python scripts/run_experiment.py --config configs/dinov3_vits16.yaml --set train.batch_size=32
    python scripts/run_experiment.py --config configs/dinov3_vits16.yaml --run-dir runs/2026-12-12_dinov3_vits16

Run-folder selection is the same as scripts/train.py: the latest unfinished run of each experiment is
resumed (with its saved config.yaml), else a new <output_root>/<today>_<name> folder is created. In
addition, a completed run that has not been evaluated yet (e.g. a crash or Ctrl-C during export /
benchmark / evaluation) is picked up again and only its post-training steps run. --new forces new
folders, --run-dir picks one (single config only; a completed run then only re-runs the post-training
steps). --set applies to every config. Every run folder and its effective config are resolved before
anything is trained, and with 2+ configs they must use the same prepared data and evaluation settings
(fail fast). Export runs before the benchmark so that ONNX latency is measured. With 2+ configs the evaluated runs are compared
side by side (metrics of each run's evaluation.split).
"""
import sys; from pathlib import Path  # noqa: E702
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Light imports only at module level (spawned DataLoader workers re-import this script); the pipeline
# itself is imported inside main().
import argparse  # noqa: E402

from pest_engine.config import cli_path, resolve_path  # noqa: E402
from pest_engine.utils import get_logger  # noqa: E402

log = get_logger("run_experiment")


CALIBRATION_TARGETS = ("ood_target_tpr", "species_target_selective_accuracy", "species_min_confidence",
                       "presence_target_recall", "presence_target_fpr")
# evaluation settings compare_runs requires to be equal (checked here before anything trains)
EVALUATION_SETTINGS = (
    ("quality gate", lambda c: (bool(c["decision"].get("quality_check", True)),
                                c["quality"] if c["decision"].get("quality_check", True) else None)),
    ("decision settings", lambda c: [c["decision"].get(k) for k in ("quality_check", "use_presence", "min_margin")]),
    ("calibration targets", lambda c: [c["calibration"].get(k) for k in CALIBRATION_TARGETS]),
    ("calibration overrides", lambda c: sorted(c["calibration"].get("overrides") or {})),
    ("OOD methods", lambda c: [c["ood"]["primary"], c["ood"].get("secondary")]),
    ("evaluation split", lambda c: c["evaluation"].get("split") or "test"),
)


def check_comparable(cfgs: list[dict], names: list[str]) -> None:
    """Fair comparison: one prepared dataset and the same evaluation settings for every config (raises);
    same input size / stages (warns). Pass the EFFECTIVE configs (a resumed run trains with its saved
    config.yaml)."""
    prepared = {str(resolve_path(c["data"]["prepared_dir"])) for c in cfgs}
    if len(prepared) > 1:
        raise ValueError(f"The configs use different data.prepared_dir {sorted(prepared)}; a comparison needs one "
                         "prepared dataset (same split fingerprint). Use --set data.prepared_dir=... (a resumed run "
                         "keeps the prepared folder of its saved config.yaml; use --new for new runs)")
    for label, get in EVALUATION_SETTINGS:
        values = [get(c) for c in cfgs]
        if any(v != values[0] for v in values):
            raise ValueError(f"The {label} differ between {names}: {values}; the comparison would not be fair "
                             "(compare_runs refuses it). Use the same settings for every config.")
    for key, get in (("data.input_size", lambda c: c["data"]["input_size"]),
                     ("train.stages", lambda c: [(s["name"], s["epochs"]) for s in c["train"]["stages"]])):
        values = [get(c) for c in cfgs]
        if any(v != values[0] for v in values):
            log.warning("%s differs between %s: %s (not a like-for-like comparison)", key, names, values)


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", action="append", required=True, help="model config (repeatable)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="config override applied to every config (repeatable)")
    where = p.add_mutually_exclusive_group()
    where.add_argument("--run-dir", default=None, help="run folder to create or resume (single --config only)")
    where.add_argument("--new", action="store_true", help="always start new run folders")
    p.add_argument("--skip-export", action="store_true", help="no ONNX / INT8 export (benchmark: PyTorch only)")
    p.add_argument("--skip-benchmark", action="store_true", help="no size / latency benchmark")
    p.add_argument("--compare-out", default=None,
                   help="comparison markdown (default reports/comparison_<date>.md; a .json is written next to it)")
    p.add_argument("--max-epochs-this-session", type=int, default=None,
                   help="stop training after N epochs (resume later with the same command)")
    args = p.parse_args(argv)
    if args.run_dir and len(args.config) > 1:
        p.error("--run-dir can only be used with a single --config")

    from pest_engine.config import load_config
    from pest_engine.evaluation.report import compare_runs
    from pest_engine.run_files import eval_dir
    from pest_engine.run_steps import (benchmark_run, calibrate_run, evaluate_run, export_run, free_memory,
                                       train_in_dir)
    from pest_engine.training.rundirs import is_completed, resolve_run
    from pest_engine.utils import log_failures, setup_logging, today

    setup_logging()
    paths = [cli_path(c) for c in args.config]
    # resolve every run folder + the config it will really be trained with before anything runs
    resolved = [resolve_run(load_config(path, args.set), args.set, args.run_dir, args.new, include_unevaluated=True)
                for path in paths]
    dirs = [rd for rd, _ in resolved]
    if len(set(dirs)) != len(dirs):
        raise ValueError(f"Two configs resolve to the same run folder {dirs}: give them different experiment.name")
    if len(resolved) > 1:
        check_comparable([c for _, c in resolved], [c["experiment"]["name"] for _, c in resolved])
    for _, cfg in resolved:
        manifest = resolve_path(cfg["data"]["prepared_dir"]) / "manifest.csv"
        if not manifest.exists():
            raise FileNotFoundError(f"{manifest} not found. Run scripts/prepare_data.py first.")

    runs = []
    for path, (run_dir, cfg) in zip(paths, resolved):
        setup_logging(run_dir / "train.log")  # from here on (incl. a failure before training starts) into the run
        log.info("===== %s -> %s", path, run_dir)
        if is_completed(run_dir):
            log.info("%s finished training but has no evaluation yet: only the post-training steps run "
                     "(--new starts a new training run)", run_dir)
        with log_failures("training"):
            result = train_in_dir(run_dir, cfg, args.max_epochs_this_session)
        entry = {"config": str(path), "run_dir": str(run_dir), "status": result["status"]}
        runs.append(entry)
        if result["status"] != "completed":
            log.warning("Training of %s paused before completion; run the same command again to resume", run_dir)
            continue
        split = cfg["evaluation"].get("split") or "test"
        steps = [("calibration", run_dir / "calibration" / "calibrate.log", lambda: calibrate_run(run_dir))]
        if not args.skip_export:
            steps.append(("export", run_dir / "export" / "export.log", lambda: export_run(run_dir)))
            entry["export"] = str(run_dir / "export")
        if not args.skip_benchmark:
            steps.append(("benchmark", run_dir / "benchmark" / "benchmark.log", lambda: benchmark_run(run_dir)))
        steps.append(("evaluation", eval_dir(run_dir, split) / "evaluate.log", lambda: evaluate_run(run_dir, split)))
        for name, log_file, step in steps:
            setup_logging(log_file)
            with log_failures(name):
                step()
            free_memory()
        entry["metrics"] = str(eval_dir(run_dir, split) / "metrics.json")
        entry["report"] = str(eval_dir(run_dir, split) / "report.md")

    summary: dict = {"runs": runs, "comparison": None}
    done = [r for r in runs if r["status"] == "completed"]
    if len(done) >= 2:
        out_md = resolve_path(args.compare_out or f"reports/comparison_{today()}.md")
        setup_logging()
        compare_runs([r["metrics"] for r in done], out_md, out_md.with_suffix(".json"))
        summary["comparison"] = str(out_md)
    for r in runs:
        print(f"{r['status']:9s} {r['run_dir']}" + (f"\n          report: {r['report']}" if r.get("report") else ""))
    if summary["comparison"]:
        print(f"comparison: {summary['comparison']}")
    return summary


if __name__ == "__main__":
    main()
