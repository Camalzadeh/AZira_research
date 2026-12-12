"""Run-folder contract shared by the pipeline steps (run_steps), inference and run selection.

File names inside a run folder, locating a run, the device / numerics the post-training steps use,
and loading the calibration. Kept light (torch and the OOD scorers are imported when used), so that
`pest_engine.inference` does not pull in the evaluation / plotting stack of run_steps.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Sequence

from .config import PROJECT_ROOT, load_config
from .utils import load_json, resolve_device

if TYPE_CHECKING:
    import torch

MODEL_FILE = Path("checkpoints") / "model.pt"
CALIBRATION_FILE = Path("calibration") / "calibration.json"
OOD_STATE_FILE = Path("calibration") / "ood_state.pt"
ONNX_FILES = {"fp32": "model.onnx", "int8": "model_int8.onnx", "int8_static": "model_int8_static.onnx"}  # in export/
# Calibration, evaluation and the Predictor run in strict fp32 (no autocast, no TF32), the numerics of the
# exported ONNX model: in the GPU smoke run bf16 autocast moved OOD scores enough to flip decisions near
# the thresholds, i.e. thresholds fitted on bf16 outputs would not fit the deployed model.
INFERENCE_PRECISION = "fp32"


def resolve_run_dir(run_dir: str | Path) -> Path:
    """A run folder given as an absolute path or relative to the current folder or to v2/."""
    p = Path(str(run_dir)).expanduser()
    for cand in ([p] if p.is_absolute() else [Path.cwd() / p, PROJECT_ROOT / p]):
        if cand.is_dir():
            return cand.resolve()
    raise FileNotFoundError(f"Run folder '{run_dir}' not found (also tried relative to {PROJECT_ROOT})")


def require_model(run_dir: Path) -> Path:
    """checkpoints/model.pt of a run, or a clear error if training has not completed."""
    path = Path(run_dir) / MODEL_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: training has not completed (python scripts/train.py ...)")
    return path


def run_device(device: str | torch.device | None, cfg: dict) -> torch.device:
    """'auto' / None = the run's train.device (itself 'auto' = CUDA if available)."""
    if device is None or str(device) == "auto":
        device = cfg["train"].get("device") or "auto"
    return resolve_device(str(device))


def eval_dir(run_dir: str | Path, split: str) -> Path:
    """Evaluation output folder: eval/ for the test split, eval_<split>/ otherwise."""
    return Path(run_dir) / ("eval" if split == "test" else f"eval_{split}")


def run_eval_split(run_dir: str | Path) -> str:
    """The run's evaluation.split (config.yaml), default test."""
    return load_config(Path(run_dir) / "config.yaml")["evaluation"].get("split") or "test"


@contextmanager
def strict_fp32() -> Iterator[None]:
    """True fp32 on CUDA for the duration (cuDNN convolutions default to TF32, which moved the ConvNeXt OOD
    scores ~1e-4 away from the CPU / ONNX values in the smoke run); the global flags are restored after."""
    import torch

    flags = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = flags


def load_calibration(run_dir: Path, class_names: Sequence[str] | None = None, split_fingerprint: str | None = None,
                     model_sha256: str | None = None) -> tuple[dict, dict, dict]:
    """calibration.json + fitted OOD scorers of a run; raises if missing or fitted for another model / data."""
    from .ood.scorers import load_ood_state

    cal_path, state_path = Path(run_dir) / CALIBRATION_FILE, Path(run_dir) / OOD_STATE_FILE
    if not cal_path.exists() or not state_path.exists():
        raise FileNotFoundError(f"{cal_path} / {state_path.name} not found: run "
                                f"python scripts/calibrate.py --run {run_dir} first")
    calib = load_json(cal_path)
    scorers, extra = load_ood_state(state_path)
    checks = (("class_names", list(class_names) if class_names is not None else None),
              ("split_fingerprint", split_fingerprint), ("model_sha256", model_sha256))
    for key, expected in checks:
        if expected is not None and calib.get(key) is not None and calib[key] != expected:
            raise RuntimeError(f"{cal_path} was fitted for a different {key}; re-run python scripts/calibrate.py "
                               f"--run {run_dir}")
    if extra.get("fitted_on") != "train" or calib.get("fitted_on", {}).get("ood_reference") != "train":
        raise RuntimeError(f"{state_path} was not fitted on the train split")
    return calib, scorers, extra
