"""Verify the pinned DINOv3 backbone checkpoints and record their provenance.

    python scripts/verify_checkpoints.py                       # both model configs
    python scripts/verify_checkpoints.py --config configs/dinov3_vits16.yaml --compare-official

Per backbone: pinned download + SHA-256, file size, timm version, parameter count, feature size,
timm pretrained config (input size / mean / std / interpolation / crop_pct), Hugging Face licence
metadata + gated flag (timm mirror and Meta's official repo), SHA-256 of LICENSE.md at the pinned
revision, and a forward pass at the configured input size. --compare-official additionally runs Meta's
transformers model on the same input (requires access to the gated repo; skipped with the reason
otherwise). Results go to reports/checkpoint_verification.json; nothing here ever raises per backbone.
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse

import timm
import torch
import torch.nn.functional as F

from pest_engine.config import PROJECT_ROOT, load_config, resolve_path
from pest_engine.models.backbone import create_backbone, resolve_data_config, resolve_weights_file
from pest_engine.utils import environment_info, get_logger, save_json, setup_logging, sha256_file

log = get_logger("verify_checkpoints")

DEFAULT_CONFIGS = ["configs/dinov3_vits16.yaml", "configs/dinov3_convnext_tiny.yaml"]
PCFG_KEYS = ("input_size", "mean", "std", "interpolation", "crop_pct", "crop_mode", "license")


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def repo_metadata(repo: str, revision: str | None = None) -> dict:
    """Licence fields and gated flag from the Hub (public metadata, works for gated repos too)."""
    from huggingface_hub import model_info

    info = model_info(repo, revision=revision)
    card = info.card_data.to_dict() if info.card_data else {}
    return {"repo": repo, "requested_revision": revision, "sha": info.sha, "gated": info.gated,
            "license": card.get("license"), "license_name": card.get("license_name"),
            "license_link": card.get("license_link"),
            "license_tags": [t for t in (info.tags or []) if t.startswith("license:")]}


def license_file(repo: str, revision: str | None) -> dict:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo, "LICENSE.md", revision=revision))
    return {"file": "LICENSE.md", "revision": revision, "sha256": sha256_file(path), "size_bytes": path.stat().st_size}


def probe_batch(input_size: int) -> torch.Tensor:
    """Deterministic, roughly normalized input batch [2, 3, S, S]."""
    return torch.randn(2, 3, input_size, input_size, generator=torch.Generator().manual_seed(0))


def compare_official(backbone: torch.nn.Module, bcfg: dict, x: torch.Tensor) -> dict:
    """timm features vs Meta's transformers model on the same input (cosine / max abs diff)."""
    repo = bcfg.get("official_repo")
    if not repo:
        return {"skipped": "model.backbone.official_repo is not set"}
    try:
        import transformers
        from transformers import AutoModel
    except ImportError as exc:
        return {"skipped": f"transformers not installed: {_error(exc)}"}
    try:
        official = AutoModel.from_pretrained(repo).float().eval()
    except Exception as exc:  # gated without accepted licence / no token / offline
        return {"repo": repo, "skipped": f"official model unavailable (gated repo needs an accepted licence and "
                                          f"HF_TOKEN): {_error(exc)}"}
    is_vit = bcfg["name"].split(".")[0].startswith("vit")
    try:
        with torch.no_grad():
            out = official(pixel_values=x)
            if is_vit:
                ours, ref = backbone.forward_features(x)[:, 0], out.last_hidden_state[:, 0]
                compared = "timm forward_features CLS token (after final norm) vs last_hidden_state[:, 0]"
            else:
                ours, ref = backbone(x), out.pooler_output
                compared = "timm pooled + normalized features vs pooler_output"
    except Exception as exc:  # the comparison must never mask the timm forward check
        return {"repo": repo, "transformers": transformers.__version__, "error": f"comparison failed: {_error(exc)}"}
    res = {"repo": repo, "transformers": transformers.__version__, "compared": compared,
           "timm_shape": list(ours.shape), "official_shape": list(ref.shape)}
    if ours.shape != ref.shape:
        return {**res, "skipped": "feature shapes differ"}
    cos = F.cosine_similarity(ours.float(), ref.float(), dim=-1)
    diff = (ours.float() - ref.float()).abs()
    return {**res, "cosine_min": float(cos.min()), "cosine_mean": float(cos.mean()),
            "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean())}


def verify(config_path: str, do_compare: bool) -> dict:
    cfg = load_config(resolve_path(config_path))
    bcfg = cfg["model"]["backbone"]
    res: dict = {"config": config_path, "name": bcfg["name"], "hf_repo": bcfg.get("hf_repo"),
                 "revision": bcfg.get("revision"), "filename": bcfg.get("filename"),
                 "expected_sha256": bcfg.get("sha256"), "timm": timm.__version__, "license_config": bcfg.get("license")}
    checks: dict[str, bool] = {}

    try:
        path = resolve_weights_file(bcfg, verify_hash=False)
        actual = sha256_file(path)
        res["weights"] = {"path": str(path), "size_bytes": path.stat().st_size,
                          "size_mb": round(path.stat().st_size / 2**20, 2), "sha256": actual}
        checks["sha256"] = actual == bcfg.get("sha256")
    except Exception as exc:
        res["weights"] = {"error": _error(exc)}
        checks["sha256"] = False

    for key, repo, rev in (("hf_metadata", bcfg.get("hf_repo"), bcfg.get("revision")),
                           ("official_metadata", bcfg.get("official_repo"), None)):
        try:
            res[key] = repo_metadata(repo, rev) if repo else {"skipped": "repo not configured"}
        except Exception as exc:
            res[key] = {"error": _error(exc)}
    try:
        res["license_file"] = license_file(bcfg["hf_repo"], bcfg.get("revision"))
    except Exception as exc:
        res["license_file"] = {"error": _error(exc)}

    if checks["sha256"]:
        try:
            backbone, info = create_backbone(bcfg, input_size=cfg["data"].get("input_size"), load_weights=True)
            backbone.eval()
            pcfg = dict(getattr(backbone, "pretrained_cfg", {}) or {})
            res.update(num_params=info["num_params"], num_features=info["num_features"],
                       timm_kwargs=info["timm_kwargs"],
                       pretrained_cfg={k: pcfg.get(k) for k in PCFG_KEYS},
                       data_config=resolve_data_config(cfg["data"], backbone))
            x = probe_batch(res["data_config"]["input_size"])
            with torch.no_grad():
                y = backbone(x)
            expected = [x.shape[0], info["num_features"]]
            res["forward"] = {"input_shape": list(x.shape), "output_shape": list(y.shape), "expected_shape": expected,
                              "finite": bool(torch.isfinite(y).all()), "output_std": float(y.std())}
            checks["forward"] = res["forward"]["finite"] and list(y.shape) == expected
        except Exception as exc:
            res["forward"] = {"error": _error(exc)}
            checks["forward"] = False
        if do_compare:  # informational; recorded separately, never changes the checks above
            try:
                res["official_comparison"] = (compare_official(backbone, bcfg, x) if "output_shape" in res["forward"]
                                              else {"skipped": "timm forward failed"})
            except Exception as exc:
                res["official_comparison"] = {"error": _error(exc)}
    else:
        res["forward"] = {"skipped": "weights missing or SHA-256 mismatch"}
        checks["forward"] = False
        if do_compare:
            res["official_comparison"] = {"skipped": "weights missing or SHA-256 mismatch"}
    checks["license_file"] = "sha256" in res["license_file"]
    res["checks"] = checks
    res["ok"] = all(checks.values())
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", action="append", default=None, help="model config (repeatable; default: both)")
    p.add_argument("--compare-official", action="store_true", help="compare with Meta's transformers model")
    p.add_argument("--out", default="reports/checkpoint_verification.json")
    args = p.parse_args()
    setup_logging()

    results = []
    for config_path in args.config or DEFAULT_CONFIGS:
        log.info("Verifying %s", config_path)
        res = verify(config_path, args.compare_official)
        log.info("%s: ok=%s checks=%s", res["name"], res["ok"], res["checks"])
        if "official_comparison" in res:
            log.info("  official comparison: %s", res["official_comparison"])
        results.append(res)
    out = resolve_path(args.out)
    save_json({"generated_by": "scripts/verify_checkpoints.py", "project_root": str(PROJECT_ROOT),
               "environment": environment_info(), "compare_official": args.compare_official,
               "all_ok": all(r["ok"] for r in results), "backbones": results}, out)
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()
