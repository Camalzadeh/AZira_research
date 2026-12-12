"""Run-folder selection shared by scripts/train.py and scripts/run_experiment.py.

Without an explicit folder the latest unfinished `<output_root>/<YYYY-MM-DD>_<name>[_N]` run of the
experiment is resumed (run_experiment.py also picks up a completed run that has no evaluation yet, so
that only its post-training steps run again), otherwise a new `<output_root>/<today>_<name>` folder is
created (suffix _2, _3 ... if a non-empty folder of that name exists). A resumed run always uses its
saved config.yaml. A run selected automatically is only resumed if the requested config agrees with
the saved one on the keys that define the model and its data (IDENTITY_KEYS): a command for another
prepared dataset or model never silently continues an unrelated run of the same experiment name.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

from ..config import load_config, resolve_path
from ..run_files import eval_dir, run_eval_split
from ..utils import get_logger, load_json, today

log = get_logger("rundirs")

# config keys (and everything below them) that must match before a run is resumed automatically
IDENTITY_KEYS = ("data.prepared_dir", "data.input_size", "model", "loss", "train.stages", "experiment.seed")
_PATH_KEYS = ("data.prepared_dir", "experiment.output_root")  # compared as resolved paths


class RunSelectionError(ValueError):
    """The automatically selected run folder was started with a different model / data config."""


def is_completed(run_dir: Path) -> bool:
    state = Path(run_dir) / "state.json"
    return state.exists() and load_json(state).get("status") == "completed"


def is_evaluated(run_dir: Path) -> bool:
    """eval*/metrics.json exists for the run's evaluation.split."""
    return (eval_dir(run_dir, run_eval_split(run_dir)) / "metrics.json").exists()


def find_resumable(output_root: Path, name: str, include_unevaluated: bool = False) -> Path | None:
    """Latest (by date, then suffix) unfinished run folder of this experiment, if any; with
    include_unevaluated also completed runs without evaluation metrics."""
    output_root = Path(output_root)
    pattern = re.compile(rf"^(\d{{4}}-\d{{2}}-\d{{2}})_{re.escape(name)}(?:_(\d+))?$")
    candidates = []
    for d in output_root.iterdir() if output_root.is_dir() else []:
        m = pattern.match(d.name)
        if not (m and d.is_dir() and (d / "config.yaml").exists()):
            continue
        if not is_completed(d) or (include_unevaluated and not is_evaluated(d)):
            candidates.append((m.group(1), int(m.group(2) or 1), d))
    return max(candidates)[2] if candidates else None


def new_run_dir(output_root: Path, name: str) -> Path:
    """<output_root>/<today>_<name>[_N]; an existing EMPTY folder (left by a failed start) is reused."""
    base = f"{today()}_{name}"
    output_root = Path(output_root)
    run_dir, k = output_root / base, 2
    while run_dir.exists() and (not run_dir.is_dir() or any(run_dir.iterdir())):
        run_dir, k = output_root / f"{base}_{k}", k + 1
    return run_dir


def select_run_dir(cfg: dict, run_dir: str | Path | None = None, new: bool = False,
                   include_unevaluated: bool = False) -> Path:
    """Explicit `run_dir` (relative to v2/) > `new` folder > latest resumable run > new folder."""
    if run_dir and new:
        raise ValueError("run_dir and new are mutually exclusive")
    output_root = resolve_path(cfg["experiment"]["output_root"])
    name = cfg["experiment"]["name"]
    if run_dir:
        return resolve_path(run_dir)
    if new:
        return new_run_dir(output_root, name)
    return find_resumable(output_root, name, include_unevaluated) or new_run_dir(output_root, name)


def _flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def config_differences(requested: dict, saved: dict) -> list[str]:
    """Dotted keys whose values differ between two configs (paths compared after resolving)."""
    a, b = _flatten(requested), _flatten(saved)
    diffs = []
    for key in sorted(set(a) | set(b)):
        va, vb = a.get(key), b.get(key)
        if key in _PATH_KEYS:
            va, vb = resolve_path(va), resolve_path(vb)
        if key not in a or key not in b or va != vb:
            diffs.append(key)
    return diffs


def _is_identity(key: str) -> bool:
    return any(key == k or key.startswith(k + ".") for k in IDENTITY_KEYS)


def run_config(cfg: dict, run_dir: Path, overrides: list[str] | None = None) -> dict:
    """Config to train `run_dir` with: its saved config.yaml when resuming (overrides are ignored)."""
    saved = Path(run_dir) / "config.yaml"
    if not saved.exists():
        log.info("New run %s", run_dir)
        return cfg
    if overrides:
        log.warning("Resuming %s with its saved config.yaml; ignoring --set %s", run_dir, " ".join(overrides))
    log.info("Resuming run %s", run_dir)
    return load_config(saved)


def resolve_run(cfg: dict, overrides: Sequence[str] | None = None, run_dir: str | Path | None = None,
                new: bool = False, include_unevaluated: bool = False) -> tuple[Path, dict]:
    """(run folder, config to train it with). See the module docstring for the selection rules.

    Raises RunSelectionError when the automatically selected run was started with other IDENTITY_KEYS
    values than `cfg` (pass new=True, or run_dir=<that folder> to resume it anyway)."""
    rd = select_run_dir(cfg, run_dir, new, include_unevaluated)
    saved_path = rd / "config.yaml"
    if saved_path.exists():
        saved = load_config(saved_path)
        diffs = config_differences(cfg, saved)
        blocking = [k for k in diffs if _is_identity(k)]
        if blocking and not run_dir:
            flat_req, flat_saved = _flatten(cfg), _flatten(saved)
            detail = "; ".join(f"{k}: saved {flat_saved.get(k)!r}, requested {flat_req.get(k)!r}" for k in blocking)
            state = "completed but not evaluated" if is_completed(rd) else "unfinished"
            raise RunSelectionError(
                f"The latest {state} run of experiment '{cfg['experiment']['name']}', {rd}, was started with a "
                f"different model / data config ({detail}). Pass --new to start a new run (preferably with its own "
                f"--set experiment.name=...), or --run-dir {rd} to continue that run with its saved config.yaml.")
        if diffs:
            log.warning("%s uses its saved config.yaml, which differs from the requested config in %s; the saved "
                        "values are used (to change post-training settings of a trained run, edit its config.yaml "
                        "and re-run calibrate / export / evaluate)", rd, ", ".join(diffs))
    return rd, run_config(cfg, rd, list(overrides or []))
