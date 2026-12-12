"""Small shared helpers: seeding, device/AMP selection, logging, JSON IO, hashing, environment info.

torch is imported lazily inside the functions that need it, so light modules (image decoding,
dataset auditing) can run in worker processes without paying the torch import cost.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import math
import os
import platform
import random
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

import numpy as np

if TYPE_CHECKING:
    import torch

LOGGER_NAME = "pest_engine"


def get_logger(name: str | None = None) -> logging.Logger:
    return logging.getLogger(LOGGER_NAME if name is None else f"{LOGGER_NAME}.{name}")


class _LazyFileHandler(logging.FileHandler):
    """File handler that creates its folder and file with the first record, so a step that fails
    before logging anything leaves no empty folder or log behind."""

    def __init__(self, path: Path):
        super().__init__(path, encoding="utf-8", delay=True)

    def _open(self):
        Path(self.baseFilename).parent.mkdir(parents=True, exist_ok=True)
        return super()._open()


def setup_logging(log_file: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Console + optional file logging for the package logger. Safe to call repeatedly.

    Console streams replace characters their encoding cannot show (e.g. a cp1252 pipe on Windows and
    non-ASCII folder names) instead of failing; the log file is always UTF-8."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError, OSError):  # not a TextIOWrapper (e.g. replaced by a test harness)
            pass
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in logger.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    if log_file is not None:
        log_file = Path(log_file).resolve()
        for h in list(logger.handlers):  # one file handler at a time
            if isinstance(h, logging.FileHandler):
                logger.removeHandler(h)
                h.close()
        fh = _LazyFileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


@contextmanager
def log_failures(step: str) -> Iterator[None]:
    """Re-raise any exception after writing it with its traceback to the current log FILE (the one set by
    the last setup_logging(file); the console already gets Python's own traceback), so an unattended run
    leaves the error in the step's log."""
    try:
        yield
    except Exception as exc:
        logger = logging.getLogger(LOGGER_NAME)
        record = logger.makeRecord(logger.name, logging.ERROR, __file__, 0, "%s failed: %s: %s",
                                   (step, type(exc).__name__, exc), (type(exc), exc, exc.__traceback__))
        for h in logger.handlers:
            if isinstance(h, logging.FileHandler):
                h.handle(record)
        raise


def now_iso() -> str:
    """Local time stamp used in every JSON / Markdown output (seconds resolution)."""
    return _dt.datetime.now().isoformat(timespec="seconds")


def seed_everything(seed: int, deterministic: bool = False) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def worker_init_fn(worker_id: int) -> None:
    """Give every DataLoader worker its own reproducible numpy / random seed.

    Denormal floats are flushed to zero in the worker: the tail weights of the GaussianBlur augmentation
    kernel fall into the float32 denormal range for some sigmas, which makes the blur many times slower
    on the CPU (the values involved are below 1e-38, so the images do not change visibly)."""
    import torch

    torch.set_flush_denormal(True)
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def resolve_device(spec: str = "auto") -> "torch.device":
    import torch

    if spec in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(spec)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Device '{spec}' requested but CUDA is not available")
    return dev


def amp_settings(device: "torch.device", enabled: bool, dtype: str = "auto") -> tuple[bool, "torch.dtype"]:
    """Return (use_autocast, dtype). AMP is only used on CUDA; bf16 preferred when supported."""
    import torch

    if not enabled or device.type != "cuda":
        return False, torch.float32
    if dtype == "auto":
        return True, torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return True, {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]


def to_jsonable(obj: Any, strict: bool = False) -> Any:
    """Plain JSON types: numpy / torch values become Python values, NaN becomes null.

    strict=True also maps +-inf to null, so that json.dumps(..., allow_nan=False) never fails (output
    for other programs, e.g. infer.py's JSON lines). Without it, +-inf stays (json writes Infinity, which
    Python reads back): calibration files may hold an infinite threshold that must round-trip."""
    def bad(v: float) -> bool:
        return math.isnan(v) or (strict and math.isinf(v))

    if isinstance(obj, dict):
        return {str(k): to_jsonable(v, strict) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v, strict) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist(), strict) if strict else obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if bad(v) else v
    if isinstance(obj, Path):
        return str(obj)
    torch = sys.modules.get("torch")  # tensors can only exist if torch is already imported
    if torch is not None and isinstance(obj, torch.Tensor):
        values = obj.detach().cpu().tolist()
        return to_jsonable(values, strict) if strict else values
    return obj


def save_json(obj: Any, path: str | Path, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=indent, ensure_ascii=False)
    os.replace(tmp, path)  # atomic on the same volume


def load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def file_size_mib(path: str | Path, ndigits: int = 3) -> float:
    """File size in MiB (2**20 bytes), rounded; the `size_mb` keys of the JSON outputs hold these values."""
    return round(Path(path).stat().st_size / 2**20, ndigits)


def git_commit(cwd: str | Path | None = None) -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=10)
        return (out.stdout.strip() or None) if out.returncode == 0 else None
    except Exception:  # git missing or not a repository
        return None


def environment_info() -> dict:
    import torch

    info = {
        "timestamp": now_iso(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda": torch.version.cuda,
        "git_commit": git_commit(Path(__file__).parent),
    }
    try:
        import timm
        info["timm"] = timm.__version__
    except ImportError:
        info["timm"] = None
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def count_parameters(module: "torch.nn.Module", trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


def today() -> str:
    return _dt.date.today().isoformat()
