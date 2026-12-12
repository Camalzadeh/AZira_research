"""End-to-end smoke tests: train -> calibrate -> export -> benchmark -> evaluate -> inference -> compare.

Tiny random-init backbones on CPU and the session's synthetic dataset (tests/conftest.py). They prove
that the steps fit together and respect the data protocol (OOD reference on train, calibration on
val, test only for evaluation, no 'no_pest' for unknown organisms without the presence head saying
so); they prove nothing about accuracy. The ViT run uses the library functions (run_steps), the
ConvNeXt run the scripts' main() functions, run_experiment covers interruption + resume + comparison.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from pest_engine import run_steps
from pest_engine.config import PROJECT_ROOT, load_config, save_config
from pest_engine.data.manifest import PreparedData, load_prepared
from pest_engine.evaluation.report import compare_runs
from pest_engine.inference import Predictor
from pest_engine.ood.scorers import load_ood_state
from pest_engine.utils import load_json, save_json, today

pytestmark = pytest.mark.slow


def tiny_config_path(arch: str) -> Path:
    return PROJECT_ROOT / "configs" / {"vit": "dinov3_vits16.yaml", "convnext": "dinov3_convnext_tiny.yaml"}[arch]


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"e2e_script_{name}", PROJECT_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def set_args(sets: list[str]) -> list[str]:
    return [a for s in sets for a in ("--set", s)]


@pytest.fixture(scope="module")
def convnext_run(tiny_sets, tmp_path_factory) -> Path:
    """Tiny ConvNeXt run processed through the scripts' main() (CLI coverage), static INT8 enabled."""
    out = tmp_path_factory.mktemp("cli_runs")
    sets = tiny_sets("convnext", out) + ["export.quantize_static=true", "export.static_calibration_samples=8"]
    result = load_script("train").main(["--config", str(tiny_config_path("convnext")), *set_args(sets)])
    assert result["status"] == "completed"
    run_dir = Path(result["run_dir"])
    assert run_dir.parent == out and run_dir.name == f"{today()}_dinov3_convnext_tiny"
    load_script("calibrate").main(["--run", str(run_dir)])
    load_script("export").main(["--run", str(run_dir)])
    load_script("benchmark").main(["--run", str(run_dir), "--devices", "cpu", "--batch-sizes", "1", "--iters", "2",
                                   "--warmup", "1"])
    load_script("evaluate").main(["--run", str(run_dir)])
    return run_dir


@pytest.fixture(params=["vit", "convnext"])
def run_dir(request) -> Path:
    return request.getfixturevalue(f"{request.param}_run")


def _rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------------------------------ outputs
def test_run_folder_outputs(run_dir):
    for name in ("checkpoints/model.pt", "calibration/calibration.json", "calibration/ood_state.pt",
                 "calibration/reliability_val.png", "export/model.onnx", "export/model_int8.onnx",
                 "export/deployment_config.json", "export/export_report.json", "benchmark/benchmark.json",
                 "eval/metrics.json", "eval/report.md", "eval/per_class.csv", "eval/predictions.csv",
                 "eval/confusion.png", "eval/reliability.png", "eval/risk_coverage.png", "eval/ood_prototype.png",
                 "eval/decision_matrix.png"):
        assert (run_dir / name).exists(), name
    metrics = load_json(run_dir / "eval" / "metrics.json")
    for key in ("run", "counts", "closed_set", "calibration", "selective", "ood", "presence", "open_set",
                "operating_point", "benchmark", "quality"):
        assert key in metrics, key
    assert set(metrics["calibration"]) == {"before", "after"}
    assert set(metrics["ood"]) == {"prototype", "mahalanobis", "knn", "energy", "msp"}
    assert all(set(v) == {"unknown", "other", "all_novel"} for v in metrics["ood"].values())
    assert metrics["operating_point"]["ood_primary"] == "prototype"
    assert metrics["benchmark"]["latency"] and metrics["quality"]["computed"] is True
    assert metrics["closed_set"]["n"] == metrics["counts"]["known"] > 0
    preds = _rows(run_dir / "eval" / "predictions.csv")
    assert len(preds) == sum(metrics["counts"].values())
    assert {"prototype_score", "reasons", "candidate_species", "presence_probability"} <= set(preds[0])
    assert len(_rows(run_dir / "eval" / "per_class.csv")) == metrics["run"]["num_species"]
    report = (run_dir / "eval" / "report.md").read_text(encoding="utf-8")
    assert "![confusion](confusion.png)" in report and "Model size and speed" in report


def test_protocol_guards(run_dir, synthetic_prepared):
    prepared = load_prepared(synthetic_prepared)
    n_train_known = len(prepared.select("train", ["known"]))
    _, extra = load_ood_state(run_dir / "calibration" / "ood_state.pt")
    assert extra["fitted_on"] == "train" and extra["n_train"] == n_train_known
    calib = load_json(run_dir / "calibration" / "calibration.json")
    assert calib["fitted_on"] == {"ood_reference": "train", "calibration": "val"}
    assert calib["n_train_reference"] == n_train_known
    assert calib["split_fingerprint"] == prepared.fingerprint()
    assert calib["n_val"] == {c: len(prepared.select("val", [c])) for c in ("known", "unknown", "other", "pest_free")}
    assert calib["diagnostics"]["val_counts"] == calib["n_val"]  # calibration saw val only, every category
    assert calib["precision"] == "fp32"  # same numerics as the exported model, whatever train.amp says

    metrics = load_json(run_dir / "eval" / "metrics.json")
    assert metrics["run"]["random_init"] is True and metrics["run"]["pretrained"] is False
    assert metrics["run"]["eval_split"] == "test" and metrics["run"]["split_fingerprint"] == prepared.fingerprint()
    assert metrics["counts"] == {c: len(prepared.select("test", [c])) for c in ("known", "unknown", "other", "pest_free")}
    assert "WARNING" in (run_dir / "eval" / "report.md").read_text(encoding="utf-8")

    # held-out / extra species are evaluated as unknowns, and 'no_pest' only ever comes from the presence gate
    unknown = metrics["open_set"]["unknown"]
    assert unknown["n"] == metrics["counts"]["unknown"] > 0 and "rejection_rate" in unknown
    for row in _rows(run_dir / "eval" / "predictions.csv"):
        if row["decision"] == "no_pest":
            assert row["reasons"].startswith("presence probability"), row
        if row["category"] in ("unknown", "other") and row["decision"] == "unknown_organism":
            assert "ood:prototype" in row["reasons"]


def test_export_artifacts(run_dir):
    report = load_json(run_dir / "export" / "export_report.json")
    assert report["onnx"]["validation"]["passed"]
    assert report["onnx"]["outputs"] == ["embedding", "presence_logit", "species_logits", "prototype_similarity"]
    quant = report["quantization"]
    n_blocks = 2 if "vits16" in run_dir.name else 4  # tiny ViT depth 2, tiny ConvNeXt depths [1, 1, 1, 1]
    assert len(quant["kept_float_mlp_down_projections"]) == n_blocks
    dyn = quant["dynamic_int8"]["vs_fp32_onnx"]
    assert 0.0 <= dyn["decision_agreement"] <= 1.0 and dyn["num_images"] == 4
    assert report["tflite"]["status"] == "not_requested"
    assert report["license"]["status"] == "skipped"  # random-init: no DINOv3 weights shipped
    deploy = load_json(run_dir / "export" / "deployment_config.json")
    for key in ("format_version", "backbone", "files", "input", "outputs", "preprocessing", "class_names",
                "calibration", "on_device_ood", "decision_order", "quality", "license"):
        assert key in deploy, key
    assert deploy["input"]["shape"] == ["batch", 3, 64, 64] and deploy["preprocessing"]["center_crop"] == [64, 64]
    assert deploy["on_device_ood"]["supported_on_device"] and deploy["license"]["notice"] == "Built with DINOv3"
    assert "model.onnx" in deploy["files"] and len(deploy["files"]["model.onnx"]["sha256"]) == 64
    if "convnext" in run_dir.name:  # static INT8 enabled for this run
        assert (run_dir / "export" / "model_int8_static.onnx").exists() and "static_int8" in quant
        bench = load_json(run_dir / "benchmark" / "benchmark.json")
        assert {r["precision"] for r in bench["latency"] if r["backend"] == "onnxruntime"} == {"fp32", "int8",
                                                                                               "int8_static"}


# ------------------------------------------------------------------------------------------ inference
def _boundary_distance(res: dict, calib: dict) -> float:
    """Distance of one decision to its nearest threshold (decisions closer than float noise may differ)."""
    d = [abs(res["ood"]["score"] - res["ood"]["threshold"]), abs(res["confidence"] - calib["confidence_threshold"])]
    if calib["presence_used"]:
        d += [abs(res["presence_probability"] - calib["presence_t_absent"]),
              abs(res["presence_probability"] - calib["presence_t_present"])]
    return min(d)


def test_predictor_torch_and_onnx_agree(run_dir, synthetic_prepared):
    prepared = load_prepared(synthetic_prepared)
    samples = prepared.select("test")[::5]
    paths = [prepared.image_path(s) for s in samples]
    torch_res = Predictor(run_dir, device="cpu").predict_batch(paths, batch_size=4)
    onnx_res = Predictor(run_dir, backend="onnx").predict_batch(paths, batch_size=4)
    calib = load_json(run_dir / "calibration" / "calibration.json")
    clear = 0
    for a, b in zip(torch_res, onnx_res):
        assert a["image"] == b["image"]
        assert a["confidence"] == pytest.approx(b["confidence"], abs=1e-5)
        assert a["ood"]["score"] == pytest.approx(b["ood"]["score"], abs=1e-4)
        if _boundary_distance(a, calib) > 1e-4:
            clear += 1
            assert a["decision"] == b["decision"] and a["candidate_species"] == b["candidate_species"]
    assert clear >= len(paths) // 2
    json.dumps(torch_res + onnx_res)


def test_infer_script_dir_scan(vit_run, synthetic_prepared, tmp_path):
    prepared = load_prepared(synthetic_prepared)
    folder = tmp_path / "photos"
    (folder / "sub").mkdir(parents=True)
    for i, s in enumerate(prepared.select("test")[:3]):
        shutil.copyfile(prepared.image_path(s), folder / ("sub" if i else "") / f"img{i}.JPG")
    (folder / "broken.jpg").write_bytes(b"not a jpeg")
    (folder / "notes.txt").write_text("ignored", encoding="utf-8")
    out = tmp_path / "results.jsonl"
    load_script("infer").main(["--run", str(vit_run), "--dir", str(folder), "--out", str(out), "--device", "cpu"])
    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [Path(r["image"]).name for r in lines] == ["broken.jpg", "img0.JPG", "img1.JPG", "img2.JPG"]
    assert lines[0]["decision"] == "retake" and "error" in lines[0]
    onnx = tmp_path / "onnx.jsonl"
    load_script("infer").main(["--run", str(vit_run), "--images", str(folder / "img0.JPG"), "--backend", "onnx",
                               "--out", str(onnx)])
    assert json.loads(onnx.read_text(encoding="utf-8"))["candidate_species"] == lines[1]["candidate_species"]


# ------------------------------------------------------------------------------------------ guards
def test_steps_refuse_stale_inputs(vit_run, tmp_path, monkeypatch):
    bare = tmp_path / "bare_run"  # trained, never calibrated
    (bare / "checkpoints").mkdir(parents=True)
    shutil.copyfile(vit_run / "config.yaml", bare / "config.yaml")
    shutil.copyfile(vit_run / "checkpoints" / "model.pt", bare / "checkpoints" / "model.pt")
    with pytest.raises(FileNotFoundError, match="calibrate.py"):
        run_steps.evaluate_run(bare)
    with pytest.raises(FileNotFoundError, match="calibrate.py"):
        run_steps.export_run(bare)
    with pytest.raises(FileNotFoundError, match="model.pt"):
        run_steps.load_run(tmp_path)
    shutil.copytree(vit_run / "calibration", bare / "calibration")
    calib = load_json(bare / "calibration" / "calibration.json")
    save_json({**calib, "model_sha256": "0" * 64}, bare / "calibration" / "calibration.json")
    with pytest.raises(RuntimeError, match="different model_sha256"):
        Predictor(bare, device="cpu")
    monkeypatch.setattr(PreparedData, "fingerprint", lambda self: "changed")
    with pytest.raises(RuntimeError, match="changed since training"):
        run_steps.load_run(vit_run)


def test_failed_step_writes_its_traceback_to_the_step_log(vit_run, tmp_path):
    bare = tmp_path / "untrained"
    bare.mkdir()
    shutil.copyfile(vit_run / "config.yaml", bare / "config.yaml")
    with pytest.raises(FileNotFoundError, match="training has not completed"):
        load_script("calibrate").main(["--run", str(bare)])
    log_text = (bare / "calibration" / "calibrate.log").read_text(encoding="utf-8")
    assert "calibrate.py failed: FileNotFoundError" in log_text and "Traceback" in log_text
    with pytest.raises(FileNotFoundError, match="training has not completed"):
        Predictor(bare, device="cpu")
    with pytest.raises(FileNotFoundError, match="ONNX file") as err:
        Predictor(vit_run, backend="onnx", onnx_path=tmp_path / "nope.onnx")
    assert "export.py" not in str(err.value)


def test_deployment_config_carries_the_secondary_ood_gate(vit_run, tmp_path):
    """With ood.secondary the app must apply both thresholds, as the evaluated policy does."""
    run = tmp_path / "secondary_run"
    shutil.copytree(vit_run, run, ignore=shutil.ignore_patterns("export", "benchmark", "eval*"))
    cfg = load_config(run / "config.yaml")
    cfg["ood"]["secondary"] = "energy"
    save_config(cfg, run / "config.yaml")
    calib = run_steps.calibrate_run(run)
    run_steps.export_run(run)
    deploy = load_json(run / "export" / "deployment_config.json")
    c = deploy["calibration"]
    assert c["ood_primary"] == "prototype" and c["ood_threshold"] == calib["ood_thresholds"]["prototype"]
    assert c["ood_secondary"] == "energy" and c["ood_secondary_threshold"] == calib["ood_thresholds"]["energy"]
    assert "ood_secondary_threshold" in deploy["on_device_ood"]["rule"] and deploy["on_device_ood"]["supported_on_device"]
    assert load_json(vit_run / "export" / "deployment_config.json")["calibration"]["ood_secondary_threshold"] is None


def test_infer_strict_json_globs_and_missing_paths(vit_run, synthetic_prepared, tmp_path, monkeypatch):
    prepared = load_prepared(synthetic_prepared)
    folder = tmp_path / "photos"
    folder.mkdir()
    for i, s in enumerate(prepared.select("test")[:2]):
        shutil.copyfile(prepared.image_path(s), folder / f"p{i}.jpg")
    infer = load_script("infer")
    with pytest.raises(SystemExit) as exit_info:  # a typo is an error, not a 'retake' decision
        infer.main(["--run", str(vit_run), "--images", str(folder / "p0.jpg"), str(folder / "typo.jpg")])
    assert exit_info.value.code == 2

    def nan_forward(self, x):  # the documented fail-safe path for non-finite model outputs
        n = len(x)
        return {"embedding": np.full((n, self.model.embedding_dim), np.nan, np.float32),
                "presence_logit": np.full(n, np.nan, np.float32),
                "species_logits": np.full((n, len(self.class_names)), np.nan, np.float32)}

    monkeypatch.setattr(Predictor, "_forward", nan_forward)
    out = tmp_path / "nan.jsonl"
    infer.main(["--run", str(vit_run), "--images", str(folder / "*.jpg"), "--out", str(out), "--device", "cpu"])

    def reject(token):
        raise ValueError(f"non-standard JSON constant {token}")

    lines = [json.loads(x, parse_constant=reject) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [Path(r["image"]).name for r in lines] == ["p0.jpg", "p1.jpg"]  # wildcard expanded, sorted
    assert all(r["decision"] in ("unknown_organism", "uncertain") and r["confidence"] is None for r in lines)


def test_strict_fp32_restores_global_flags():
    import torch

    before = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    try:
        with run_steps.strict_fp32():
            assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
        assert torch.backends.cudnn.allow_tf32 and torch.backends.cuda.matmul.allow_tf32  # training keeps TF32
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = before


def test_tflite_step_never_crashes(monkeypatch, tmp_path):
    """Missing converters / ImportError -> skipped with the TFLite-environment hint; converter failure -> failed;
    a converted file is compared with the fp32 ONNX outputs (decision agreement) and only 'ok' if it validates."""
    from pest_engine.export import tflite

    monkeypatch.setattr(tflite, "tflite_converters_available", lambda: {
        "packages": {}, "methods": {"onnx2tf": False}, "quantizer": False, "interpreter": None})
    res = run_steps._export_tflite(None, None, None, tmp_path)
    assert res["status"] == "skipped" and "mobile_deployment.md" in res["reason"]
    monkeypatch.setattr(tflite, "tflite_converters_available", lambda: {
        "packages": {}, "methods": {"onnx2tf": True}, "quantizer": True, "interpreter": "ai_edge_litert"})
    ctx = type("Ctx", (), {"model": None, "data_config": {"input_size": 64}, "cfg": {"export": {"opset": 17}}})()
    for exc, status in ((ImportError("no onnx2tf"), "skipped"), (RuntimeError("conversion failed"), "failed")):
        def boom(*args, _exc=exc, **kwargs):
            raise _exc
        monkeypatch.setattr(tflite, "export_tflite", boom)
        res = run_steps._export_tflite(ctx, None, None, tmp_path)
        assert res["status"] == status, res
    assert "conversion failed" in res["error"]

    calls = {}

    def fake_export(model, size, path, protos, **kw):
        calls.update(kw)
        path.write_bytes(b"tflite")
        return path

    outputs = {"species_logits": np.zeros((2, 3))}
    monkeypatch.setattr(tflite, "export_tflite", fake_export)
    monkeypatch.setattr(tflite, "tflite_interpreter", lambda path: "interpreter")
    monkeypatch.setattr(tflite, "run_tflite", lambda interpreter, images: outputs)
    for passed, status in ((True, "ok"), (False, "failed_validation")):
        monkeypatch.setattr(tflite, "validate_tflite", lambda *a, _p=passed, **k: {"passed": _p, "input": None})
        res = run_steps._export_tflite(ctx, None, None, tmp_path, compare=lambda o: {"decision_agreement": 1.0,
                                                                                    "same": o is outputs})
        assert res["status"] == status and res["vs_fp32_onnx"] == {"decision_agreement": 1.0, "same": True}
    assert calls == {"method": "onnx2tf", "quantization": "fp16", "opset": 17}  # export.opset reaches the converter


# ------------------------------------------------------------------------------------------ comparison
def test_compare_runs_same_split_and_mismatch(vit_run, convnext_run, tmp_path):
    result = compare_runs([vit_run, convnext_run], tmp_path / "cmp.md", tmp_path / "cmp.json")
    assert result["comparable"] and len(result["runs"]) == 2
    assert "WARNING" in (tmp_path / "cmp.md").read_text(encoding="utf-8")  # random-init runs
    other = load_json(convnext_run / "eval" / "metrics.json")
    other["run"]["split_fingerprint"] = "another-split"
    save_json(other, tmp_path / "other" / "eval" / "metrics.json")
    with pytest.raises(ValueError, match="not comparable"):
        compare_runs([vit_run, tmp_path / "other"], tmp_path / "bad.md")


def test_run_experiment_resume_and_compare(tiny_config, tmp_path):
    """Two configs in one go, interrupted after one epoch each, then resumed to the end + comparison (on the
    configs' evaluation.split = val). A command for other prepared data is refused before anything trains; a
    completed run whose evaluation is missing is picked up again for the post-training steps only."""
    from pest_engine.training.rundirs import RunSelectionError

    exp = load_script("run_experiment")
    runs = tmp_path / "runs"
    configs = []
    for arch in ("vit", "convnext"):  # self-contained tiny configs: --set would apply to both models
        configs += ["--config", str(tmp_path / f"{arch}.yaml")]
        save_config(tiny_config(arch, "evaluation.split=val", output_root=runs), tmp_path / f"{arch}.yaml")
    out = tmp_path / "comparison.md"

    paused = exp.main([*configs, "--set", "benchmark.iters=1", "--max-epochs-this-session", "1",
                       "--compare-out", str(out)])
    assert [r["status"] for r in paused["runs"]] == ["running", "running"] and paused["comparison"] is None
    run_dirs = [Path(r["run_dir"]) for r in paused["runs"]]
    assert [d.name for d in run_dirs] == [f"{today()}_dinov3_vits16", f"{today()}_dinov3_convnext_tiny"]
    assert all(load_json(d / "state.json")["status"] == "running" and not (d / "calibration").exists()
               for d in run_dirs)
    assert load_config(run_dirs[0] / "config.yaml")["benchmark"]["iters"] == 1

    states = [(d / "state.json").read_text(encoding="utf-8") for d in run_dirs]
    with pytest.raises(RunSelectionError, match="data.prepared_dir"):  # e.g. the deployment-model data
        exp.main([*configs, "--set", f"data.prepared_dir={(tmp_path / 'all_known').as_posix()}"])
    assert [(d / "state.json").read_text(encoding="utf-8") for d in run_dirs] == states  # nothing trained
    assert sorted(runs.iterdir()) == sorted(run_dirs)

    done = exp.main([*configs, "--skip-export", "--compare-out", str(out)])  # resumes both folders
    assert [Path(r["run_dir"]) for r in done["runs"]] == run_dirs
    assert [r["status"] for r in done["runs"]] == ["completed", "completed"]
    for d in run_dirs:
        stages = [json.loads(x)["stage"] for x in (d / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        assert stages == ["heads", "partial", "full"]
        assert (d / "eval_val" / "report.md").exists() and not (d / "export" / "model.onnx").exists()
        assert not (d / "eval").exists()
        assert load_json(d / "eval_val" / "metrics.json")["benchmark"]["size_mb"]["onnx"] is None  # export skipped
    assert done["comparison"] == str(out) and out.exists() and out.with_suffix(".json").exists()
    comparison = load_json(out.with_suffix(".json"))
    assert comparison["comparable"] is True
    assert [Path(r["metrics_path"]) for r in comparison["runs"]] == [d / "eval_val" / "metrics.json" for d in run_dirs]

    # crash after training (e.g. during the evaluation): the same command redoes only the post-training steps
    (run_dirs[0] / "eval_val" / "metrics.json").unlink()
    step = load_json(run_dirs[0] / "state.json")["global_step"]
    again = exp.main([configs[0], configs[1], "--skip-export", "--skip-benchmark"])
    assert [Path(r["run_dir"]) for r in again["runs"]] == [run_dirs[0]] and again["runs"][0]["status"] == "completed"
    assert (run_dirs[0] / "eval_val" / "metrics.json").exists()
    assert load_json(run_dirs[0] / "state.json")["global_step"] == step and sorted(runs.iterdir()) == sorted(run_dirs)


def test_run_experiment_rejects_different_prepared_dirs():
    exp = load_script("run_experiment")
    a = load_config(tiny_config_path("vit"), ["data.prepared_dir=prepared/a"])
    b = load_config(tiny_config_path("convnext"), ["data.prepared_dir=prepared/b"])
    with pytest.raises(ValueError, match="different data.prepared_dir"):
        exp.check_comparable([a, b], ["a", "b"])
    exp.check_comparable([a, load_config(tiny_config_path("convnext"), ["data.prepared_dir=prepared/a"])], ["a", "c"])
    # evaluation settings compare_runs would refuse are caught before anything trains
    for extra, label in (("calibration.ood_target_tpr=0.9", "calibration targets"), ("decision.quality_check=false",
                                                                                      "quality gate"),
                         ("evaluation.split=val", "evaluation split")):
        d = load_config(tiny_config_path("convnext"), ["data.prepared_dir=prepared/a", extra])
        with pytest.raises(ValueError, match=label):
            exp.check_comparable([a, d], ["a", "d"])
