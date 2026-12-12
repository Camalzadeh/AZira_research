"""YAML configuration: `_base_` inheritance, strict keys and `--set key.path=value` overrides.

The root file of an inheritance chain (the one without `_base_`) is the schema: children may only
override keys that already exist there, so typos fail loudly. A base value that is an empty
mapping ({}) or null is free-form. Lists are replaced as a whole, but a `--set` override may
index into them (``train.stages.0.epochs=2``).
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # the v2/ folder


class ConfigError(KeyError):
    """Raised for unknown keys or malformed overrides."""


def _merge(base: dict, override: dict, path: str = "") -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        where = f"{path}.{key}" if path else str(key)
        if key not in out:
            raise ConfigError(f"Unknown config key '{where}' (not in the base config). Check for typos.")
        current = out[key]
        if isinstance(current, dict) and current and isinstance(value, dict):
            out[key] = _merge(current, value, where)
        else:  # scalars, lists, free-form ({} or null) entries are replaced
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8-sig") as f:  # tolerate a BOM (Windows editors)
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def _load_chain(path: Path) -> dict:
    data = _read_yaml(path)
    base_ref = data.pop("_base_", None)
    if base_ref is None:
        return data
    base = _load_chain((path.parent / base_ref).resolve())
    return _merge(base, data)


def _parse_override(item: str) -> tuple[list[str], Any]:
    if "=" not in item:
        raise ConfigError(f"Override '{item}' must look like key.path=value")
    key, raw = item.split("=", 1)
    return key.strip().split("."), yaml.safe_load(raw)


def set_by_path(cfg: dict, keys: list[str], value: Any) -> None:
    """Set a nested value; list elements are addressed by integer index. Keys must exist."""
    node: Any = cfg
    for i, key in enumerate(keys):
        last = i == len(keys) - 1
        where = ".".join(keys[: i + 1])
        if isinstance(node, list):
            try:
                idx = int(key)
                node[idx]  # noqa: B018 - bounds check
            except (ValueError, IndexError) as exc:
                raise ConfigError(f"Bad list index in override '{where}'") from exc
            if last:
                node[idx] = value
            else:
                node = node[idx]
        elif isinstance(node, dict):
            free_form = len(node) == 0
            if key not in node and not free_form:
                raise ConfigError(f"Unknown config key '{where}' in override")
            if last:
                node[key] = value
            else:
                if node.get(key) is None:
                    node[key] = {}
                node = node[key]
        else:
            raise ConfigError(f"Cannot descend into non-container at '{where}'")


def apply_overrides(cfg: dict, overrides: Iterable[str] | None) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        keys, value = _parse_override(item)
        set_by_path(cfg, keys, value)
    return cfg


def load_config(path: str | Path, overrides: Iterable[str] | None = None) -> dict:
    """Load a YAML config with inheritance and overrides. Returns a plain nested dict."""
    path = Path(path).resolve()
    cfg = _load_chain(path)
    return apply_overrides(cfg, overrides)


def save_config(cfg: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def resolve_path(p: str | Path | None, root: Path = PROJECT_ROOT) -> Path | None:
    """Absolute paths are kept; relative ones are resolved against the v2/ folder."""
    if p is None or p == "":
        return None
    p = Path(str(p)).expanduser()
    return p if p.is_absolute() else (root / p).resolve()


def cli_path(p: str | Path) -> Path:
    """Input path given on a command line: relative to the current folder if it exists there, else
    relative to the v2/ folder (so `--config configs/x.yaml` works from any folder)."""
    path = Path(str(p)).expanduser()
    return path.resolve() if path.exists() else resolve_path(path)
