"""Export a calibrated run for deployment: ONNX fp32 (validated) + INT8, optional TFLite, licence,
deployment_config.json and export_report.json.

    python scripts/export.py --run runs/2026-12-12_dinov3_vits16
    d:\\azira-pest\\.venv-tflite\\Scripts\\python.exe scripts/export.py --run runs/<run> --tflite

TFLite conversion needs the separate TFLite environment (docs/mobile_deployment.md); in the main
environment it is recorded as skipped. Requires scripts/calibrate.py first (the class prototypes and
thresholds go into the exported files). RUN may be absolute or relative to the current folder or to v2/.
Export settings come from <run>/config.yaml (`export`): edit that file to change them.
"""
import sys; from pathlib import Path  # noqa: E702
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402  (pest_engine is imported in main(): keeps spawned worker processes light)


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="calibrated run folder")
    p.add_argument("--tflite", action="store_true", default=None,
                   help="also export fp16 TFLite (default: export.tflite of the run config)")
    p.add_argument("--device", default="auto", help="auto (= the run's train.device) | cpu | cuda | cuda:0")
    args = p.parse_args(argv)

    from pest_engine.run_steps import export_run, resolve_run_dir
    from pest_engine.utils import log_failures, setup_logging

    run_dir = resolve_run_dir(args.run)
    setup_logging(run_dir / "export" / "export.log")
    with log_failures("export.py"):
        report = export_run(run_dir, args.tflite, args.device)
    print(f"Export written to {run_dir / 'export'} (ONNX validation passed: {report['onnx']['validation']['passed']}, "
          f"TFLite: {report['tflite']['status']}, licence: {report['license']['status']})")
    return report


if __name__ == "__main__":
    main()
