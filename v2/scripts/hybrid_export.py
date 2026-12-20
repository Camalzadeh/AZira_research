"""Export a calibrated hybrid run for the phone: encoder.onnx (+ TFLite), gallery.bin, text.bin,
deployment_config.json in <run>/export/.

    python scripts/hybrid_export.py --run runs/2026-12-21_hybrid_bioclip [--tflite]

--tflite needs onnx2tf and litert-quantizer (see docs/mobile_deployment.md).
"""
import sys; from pathlib import Path  # noqa: E702
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="calibrated hybrid run folder")
    p.add_argument("--tflite", action="store_true", help="also convert to TFLite (fp32 + fp16 weights)")
    args = p.parse_args(argv)

    from pest_engine.hybrid.export import export_run
    from pest_engine.run_files import resolve_run_dir
    from pest_engine.utils import log_failures, setup_logging

    run_dir = resolve_run_dir(args.run)
    setup_logging(run_dir / "export" / "export.log")
    with log_failures("hybrid_export.py"):
        config = export_run(run_dir, tflite=args.tflite)
    print(f"Exported to {run_dir / 'export'}")
    return config


if __name__ == "__main__":
    main()
