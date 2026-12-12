"""ONNX export, validation and ONNX Runtime INT8 quantization on tiny random-init DINOv3 models (CPU)."""
from __future__ import annotations

import copy
import json

import numpy as np
import onnx
import pytest
import torch

from pest_engine.config import PROJECT_ROOT, load_config
from pest_engine.export import onnx_export
from pest_engine.export.onnx_export import (INPUT_NAME, OUTPUT_NAMES, ExportWrapper, export_onnx, onnx_session,
                                            read_metadata, run_onnx, torch_outputs, validate_onnx)
from pest_engine.export.quantize import (compare_outputs, float_head_nodes, mlp_down_projection_nodes,
                                         quantize_dynamic_int8, quantize_static_int8)
from pest_engine.models.recognizer import build_model

SIZE = 64
NUM_SPECIES = 4
TINY = {
    "vit": ("dinov3_vits16.yaml", "{depth: 2, embed_dim: 48, num_heads: 2}"),
    "convnext": ("dinov3_convnext_tiny.yaml", "{depths: [1,1,1,1], dims: [16,32,48,64]}"),
}


def tiny_model(kind: str) -> torch.nn.Module:
    cfg_file, kwargs = TINY[kind]
    cfg = load_config(PROJECT_ROOT / "configs" / cfg_file, [
        "model.backbone.pretrained=false", "model.backbone.allow_random_init=true",
        f"model.backbone.kwargs={kwargs}", f"data.input_size={SIZE}"])
    torch.manual_seed(0)
    model, _ = build_model(cfg["model"], cfg["data"], NUM_SPECIES)
    return model.eval()


def images(n: int, seed: int = 1) -> torch.Tensor:
    return torch.randn(n, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(seed))


@pytest.fixture(scope="module", params=["vit", "convnext"])
def exported(request, tmp_path_factory):
    """(kind, model, prototypes, path of an fp32 ONNX export with prototypes)."""
    model = tiny_model(request.param)
    protos = np.random.default_rng(0).standard_normal((NUM_SPECIES, model.embedding_dim)).astype(np.float32)
    path = export_onnx(model, tmp_path_factory.mktemp(request.param) / "model.onnx", SIZE, prototypes=protos,
                       metadata={"class_names": [f"species_{i}" for i in range(NUM_SPECIES)], "note": "test"})
    return request.param, model, protos, path


def test_export_with_prototypes_validates(exported):
    kind, model, protos, path = exported
    proto = onnx.load(str(path))
    assert not any(t.data_location == onnx.TensorProto.EXTERNAL for t in proto.graph.initializer)
    assert [i.name for i in proto.graph.input] == [INPUT_NAME]
    dims = proto.graph.input[0].type.tensor_type.shape.dim
    assert dims[0].dim_param and [d.dim_value for d in dims[1:]] == [3, SIZE, SIZE]
    assert [o.name for o in proto.graph.output] == list(OUTPUT_NAMES)
    meta = read_metadata(path)
    assert json.loads(meta["class_names"])[0] == "species_0" and meta["note"] == "test"
    assert json.loads(meta["output_names"]) == list(OUTPUT_NAMES) and meta["input_layout"] == "NCHW"

    report = validate_onnx(path, model, protos, images(3), atol=1e-3)
    assert report["passed"], report
    assert report["num_images"] == 3 and set(report["outputs"]) == set(OUTPUT_NAMES)
    assert all(v["batch1_max_abs_diff"] <= 1e-3 for v in report["outputs"].values())
    assert report["species_argmax_agreement"] == 1.0 and report["embedding_cosine_min"] > 0.9999

    session = onnx_session(path)
    for n in (1, 3):
        out = run_onnx(session, images(n).numpy())
        assert out["embedding"].shape == (n, model.embedding_dim)
        assert out["presence_logit"].shape == (n,)
        assert out["species_logits"].shape == out["prototype_similarity"].shape == (n, NUM_SPECIES)
        assert np.all(np.abs(out["prototype_similarity"]) <= 1 + 1e-5)


@pytest.mark.parametrize("kind", ["vit", "convnext"])
def test_export_without_prototypes(kind, tmp_path):
    model = tiny_model(kind).train()
    model.backbone.eval()  # e.g. a frozen backbone kept in eval by the trainer
    before = {k: v.clone() for k, v in model.state_dict().items()}
    path = export_onnx(model, tmp_path / "plain.onnx", SIZE,
                       metadata={"threshold": np.float32(0.5), "mean": np.array([0.1, 0.2])})
    assert model.training and not model.backbone.training  # caller's per-module modes restored
    assert model.species_head.training
    assert json.loads(read_metadata(path)["threshold"]) == 0.5  # numpy values are JSON-encoded
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert [o.name for o in onnx.load(str(path)).graph.output] == list(OUTPUT_NAMES[:3])
    report = validate_onnx(path, model, None, images(3))
    assert report["passed"], report
    assert set(report["outputs"]) == set(OUTPUT_NAMES[:3])
    assert not model.backbone.training and model.training


def test_fixed_batch_export_runs_in_chunks(tmp_path):
    model = tiny_model("vit")
    path = export_onnx(model, tmp_path / "static.onnx", SIZE, dynamic_batch=False)
    assert onnx.load(str(path)).graph.input[0].type.tensor_type.shape.dim[0].dim_value == 1
    assert read_metadata(path)["dynamic_batch"] == "false"
    assert validate_onnx(path, model, None, images(3))["passed"]


def test_validate_detects_wrong_weights(exported):
    _, model, protos, path = exported
    other = copy.deepcopy(model)
    with torch.no_grad():
        other.species_head.bias.add_(0.5)
    report = validate_onnx(path, other, protos, images(2))
    assert not report["passed"]
    assert report["outputs"]["species_logits"]["max_abs_diff"] == pytest.approx(0.5, abs=1e-3)
    assert report["outputs"]["embedding"]["max_abs_diff"] <= 1e-3  # untouched part still agrees


def test_validate_checks_batch1_shapes(exported, monkeypatch):
    """A batch-1 output that only broadcasts against the reference (e.g. [1, 1] vs [1]) must fail."""
    _, model, protos, path = exported
    real_run = onnx_export.run_onnx

    def bad_run(session, x):
        out = real_run(session, x)
        if len(x) == 1:
            out["presence_logit"] = out["presence_logit"][:, None]
        return out

    monkeypatch.setattr(onnx_export, "run_onnx", bad_run)
    report = validate_onnx(path, model, protos, images(2))
    assert not report["passed"] and "error" in report["outputs"]["presence_logit"]


def test_wrapper_rejects_bad_prototypes():
    model = tiny_model("vit")
    with pytest.raises(ValueError):
        ExportWrapper(model, np.zeros((NUM_SPECIES, model.embedding_dim + 1), dtype=np.float32))
    wrapper = ExportWrapper(model, torch.eye(NUM_SPECIES, model.embedding_dim, dtype=torch.float64) * 5).eval()
    with torch.no_grad():
        emb, _, _, sim = wrapper(images(2))
    expected = torch.nn.functional.normalize(emb, dim=-1)[:, :NUM_SPECIES]  # unit prototypes = basis vectors
    torch.testing.assert_close(sim, expected)


QUANT_OPS = {"MatMulInteger", "ConvInteger", "QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear"}


def _downstream_ops(graph, tensor: str) -> set[str]:
    nodes, ops, todo, seen = list(graph.node), set(), [tensor], set()
    while todo:
        t = todo.pop()
        for i, n in enumerate(nodes):
            if t in n.input and i not in seen:
                seen.add(i)
                ops.add(n.op_type)
                todo.extend(n.output)
    return ops


def _int8_checks(path, kind_tag, ref, protos_present=True):
    meta = read_metadata(path)
    assert meta["quantization"] == kind_tag and json.loads(meta["class_names"])[1] == "species_1"
    graph = onnx.load(str(path)).graph
    ops = {n.op_type for n in graph.node}
    assert ops & QUANT_OPS
    # heads and prototype similarity (everything computed from the embedding) stay in float
    tail = _downstream_ops(graph, "embedding")
    assert {"Gemm", "MatMul"} & tail and not tail & QUANT_OPS, tail
    got = run_onnx(onnx_session(path), images(6, seed=7))
    assert all(np.isfinite(v).all() and v.shape == ref[k].shape for k, v in got.items())
    cmp = compare_outputs(ref, got)
    assert cmp["num_images"] == 6 and 0.0 <= cmp["species_top1_agreement"] <= 1.0
    assert -1.0 - 1e-9 <= cmp["embedding_cosine_min"] <= cmp["embedding_cosine_mean"] <= 1.0 + 1e-9
    assert np.isfinite([cmp["species_logits_max_abs_diff"], cmp["presence_logit_max_abs_diff"]]).all()
    assert ("prototype_similarity_max_abs_diff" in cmp) == protos_present
    return cmp


def test_dynamic_and_static_int8(exported, tmp_path):
    _, model, protos, path = exported
    ref = torch_outputs(model, protos, images(6, seed=7))
    dyn = quantize_dynamic_int8(path, tmp_path / "model_int8.onnx")
    _int8_checks(dyn, "dynamic_int8", ref)
    calib = images(8, seed=3).numpy()
    st = quantize_static_int8(path, tmp_path / "model_int8_static.onnx", calib, per_channel=True)
    _int8_checks(st, "static_int8_qdq", ref)


def test_mlp_down_projection_nodes_kept_float(exported, tmp_path):
    """One GELU-fed down projection per block (tiny ViT: 2 blocks, tiny ConvNeXt: 4), derived from the graph;
    excluding them keeps exactly those MatMuls in float while the other weight MatMuls are quantized."""
    kind, model, protos, path = exported
    nodes = mlp_down_projection_nodes(path)
    assert len(nodes) == {"vit": 2, "convnext": 4}[kind]
    graph = onnx.load(str(path)).graph
    producer = {o: n for n in graph.node for o in n.output}
    by_name = {n.name: n for n in graph.node}
    for name in nodes:
        node = by_name[name]
        assert node.op_type == "MatMul" and producer[node.input[0]].op_type == "Mul"  # x * 0.5 * (1 + erf(...))
    assert not set(nodes) & set(float_head_nodes(path))
    q = onnx.load(str(quantize_dynamic_int8(path, tmp_path / "int8.onnx", nodes_to_exclude=nodes))).graph
    q_ops = {n.name: n.op_type for n in q.node}
    assert all(q_ops.get(name) == "MatMul" for name in nodes)
    assert "MatMulInteger" in q_ops.values()  # the other weight MatMuls (qkv, fc1, ...) are still int8
    plain = onnx.load(str(quantize_dynamic_int8(path, tmp_path / "all.onnx"))).graph
    assert not any(n.name in nodes and n.op_type == "MatMul" for n in plain.node)


def test_compare_outputs_known_values():
    rng = np.random.default_rng(0)
    ref = {"embedding": rng.standard_normal((4, 8)), "presence_logit": np.zeros(4),
           "species_logits": np.array([[2.0, 1.0], [0.0, 1.0], [3.0, 0.0], [0.0, 5.0]])}
    same = compare_outputs(ref, ref)
    assert same["species_top1_agreement"] == 1.0 and same["species_logits_max_abs_diff"] == 0.0
    assert same["embedding_cosine_min"] == pytest.approx(1.0) and "prototype_similarity_max_abs_diff" not in same
    test = {"embedding": -ref["embedding"], "presence_logit": np.full(4, 0.5),
            "species_logits": ref["species_logits"] + np.array([[0.0, 2.0], [0, 0], [0, 0], [0, 0]])}
    cmp = compare_outputs(ref, test)
    assert cmp["species_top1_agreement"] == 0.75
    assert cmp["species_logits_max_abs_diff"] == 2.0 and cmp["species_logits_mean_abs_diff"] == 0.25
    assert cmp["embedding_cosine_mean"] == pytest.approx(-1.0) and cmp["presence_logit_max_abs_diff"] == 0.5
