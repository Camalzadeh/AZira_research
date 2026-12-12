"""Run the calibrated recognizer of a run on images; prints one JSON line per image.

    python scripts/infer.py --run runs/2026-12-12_dinov3_vits16 --images photo1.jpg photo2.jpg
    python scripts/infer.py --run runs/2026-12-12_dinov3_vits16 --images "field_photos/*.jpg"
    python scripts/infer.py --run runs/2026-12-12_dinov3_vits16 --dir field_photos/ --out results.jsonl
    python scripts/infer.py --run runs/2026-12-12_dinov3_vits16 --dir field_photos/ --backend onnx

--images accepts wildcards (expanded here, also where the shell does not expand them, e.g. PowerShell);
a path or pattern that matches no file is an error (exit code 2) before any image is processed. --dir
scans image files recursively (sorted). Decisions: known_pest | unknown_organism | no_pest | uncertain |
retake (unreadable files are reported as retake with an "error"). Output is strict JSON (non-finite
numbers of the fail-safe path become null). The onnx backend runs export/model.onnx (or --onnx PATH) on
the CPU with the same OOD scorers and thresholds.
"""
import sys; from pathlib import Path  # noqa: E702
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402

from pest_engine.inference import IMAGE_EXTENSIONS, Predictor  # noqa: E402
from pest_engine.utils import LOGGER_NAME, get_logger, to_jsonable  # noqa: E402

log = get_logger("infer")


def _log_to_stderr() -> None:
    """Warnings to stderr only: stdout carries nothing but the JSON lines."""
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.WARNING)
        logger.propagate = False


def find_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} is not a folder")
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def expand_images(items: list[str]) -> tuple[list[Path], list[str]]:
    """--images entries -> (files, entries matching nothing). Wildcard patterns are expanded (sorted)."""
    files, missing = [], []
    for item in items:
        if Path(item).is_file():
            files.append(Path(item))
        elif any(c in item for c in "*?["):
            matches = sorted(Path(m) for m in glob.glob(item, recursive=True) if Path(m).is_file())
            files += matches
            if not matches:
                missing.append(item)
        else:
            missing.append(item)
    return files, missing


def main(argv: list[str] | None = None) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="calibrated run folder")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", nargs="+", help="image files or wildcard patterns")
    src.add_argument("--dir", help="folder scanned recursively for images")
    p.add_argument("--backend", choices=["torch", "onnx"], default="torch")
    p.add_argument("--onnx", default=None, help="ONNX file for --backend onnx (default: <run>/export/model.onnx)")
    p.add_argument("--out", default=None, help="also write the results as JSON lines to this file")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="auto", help="torch backend: auto (= the run's train.device) | cpu | cuda")
    args = p.parse_args(argv)
    _log_to_stderr()

    if args.images:
        images, missing = expand_images(args.images)
        if missing:
            p.error(f"no such image file(s): {', '.join(missing)}")
    else:
        images = find_images(args.dir)
        if not images:
            log.warning("No image files (%s) found in %s", ", ".join(IMAGE_EXTENSIONS), args.dir)

    predictor = Predictor(args.run, device=args.device, backend=args.backend, onnx_path=args.onnx)
    results = predictor.predict_batch(images, batch_size=args.batch_size)
    # strict JSON (NaN / inf -> null) and ASCII-escaped: valid for any JSON parser, on any console encoding
    lines = [json.dumps(to_jsonable(r, strict=True), allow_nan=False) for r in results]
    for line in lines:
        print(line)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return results


if __name__ == "__main__":
    main()
