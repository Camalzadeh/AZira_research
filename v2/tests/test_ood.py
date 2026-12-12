"""OOD scorers: separation on synthetic Gaussian blobs, fit-split guard, state round-trip."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.special import logsumexp

from pest_engine.config import PROJECT_ROOT, load_config
from pest_engine.evaluation.metrics import ood_metrics
from pest_engine.ood.scorers import (OOD_METHODS, EnergyScorer, KNNScorer, MahalanobisScorer, MSPScorer,
                                     PrototypeScorer, build_scorers, fit_scorers, load_ood_state,
                                     save_ood_state, score_all)

DIM, NUM_CLASSES = 16, 3


def blobs(n_per_class: int = 60, seed: int = 0):
    """Known classes = 3 tight clusters on different axes; OOD = a cluster on another axis."""
    rng = np.random.default_rng(seed)
    centers = np.eye(DIM)[:NUM_CLASSES] * 4.0
    emb = np.concatenate([c + rng.normal(0, 0.5, (n_per_class, DIM)) for c in centers])
    labels = np.repeat(np.arange(NUM_CLASSES), n_per_class)
    ood = np.eye(DIM)[5] * 4.0 + rng.normal(0, 0.5, (n_per_class, DIM))
    return emb, labels, ood


def fake_logits(emb: np.ndarray) -> np.ndarray:
    """Logits = projection onto the class axes (confident for ID, flat for OOD)."""
    return 2.0 * emb[:, :NUM_CLASSES]


def base_ood_cfg() -> dict:
    return load_config(PROJECT_ROOT / "configs" / "base.yaml")["ood"]


def test_build_scorers_from_config():
    scorers = build_scorers(base_ood_cfg())
    assert set(scorers) == set(OOD_METHODS)
    cfg = {"methods": ["msp"], "primary": "prototype", "secondary": "knn", "knn_k": 3}
    scorers = build_scorers(cfg)
    assert list(scorers) == ["msp", "prototype", "knn"] and scorers["knn"].k == 3
    with pytest.raises(ValueError, match="Unknown OOD method"):
        build_scorers({"methods": ["odin"], "primary": "prototype"})


def test_fit_refuses_non_train_split():
    emb, labels, _ = blobs(10)
    for split in ("val", "test", "Train"):
        with pytest.raises(ValueError, match="train split only"):
            fit_scorers(build_scorers(base_ood_cfg()), emb, labels, NUM_CLASSES, source_split=split)
    with pytest.raises(ValueError, match="known-species"):
        fit_scorers({"prototype": PrototypeScorer()}, emb, np.full(len(emb), -1), NUM_CLASSES, "train")


@pytest.mark.parametrize("method", OOD_METHODS)
def test_every_scorer_ranks_id_above_ood(method):
    emb, labels, ood = blobs()
    test_id, _, test_ood = blobs(seed=1)
    scorers = fit_scorers(build_scorers({"methods": [method], "primary": method, "knn_k": 5}),
                          emb, labels, NUM_CLASSES, "train")
    s_id = score_all(scorers, test_id, fake_logits(test_id))[method]
    s_ood = score_all(scorers, test_ood, fake_logits(test_ood))[method]
    assert s_id.shape == (len(test_id),) and np.isfinite(s_id).all()
    assert ood_metrics(s_id, s_ood)["auroc"] > 0.95


def test_prototype_and_mahalanobis_on_overlapping_gaussians():
    """Harder case: OOD blob between classes, anisotropic noise -> both still rank ID higher."""
    rng = np.random.default_rng(3)
    scale = np.linspace(0.2, 1.0, DIM)
    centers = rng.normal(0, 1, (NUM_CLASSES, DIM)) * 3
    emb = np.concatenate([c + rng.normal(0, 1, (200, DIM)) * scale for c in centers])
    labels = np.repeat(np.arange(NUM_CLASSES), 200)
    test_id = np.concatenate([c + rng.normal(0, 1, (50, DIM)) * scale for c in centers])
    test_ood = rng.normal(0, 1, (150, DIM)) * 3
    for scorer in (PrototypeScorer(), MahalanobisScorer("auto"), MahalanobisScorer(0.1)):
        scorer.fit(emb, labels, NUM_CLASSES)
        assert ood_metrics(scorer.score(test_id, None), scorer.score(test_ood, None))["auroc"] > 0.9


def test_prototype_details():
    emb, labels, _ = blobs()
    proto = PrototypeScorer().fit(emb, labels, NUM_CLASSES)
    assert np.allclose(np.linalg.norm(proto.prototypes, axis=1), 1.0)
    sims = proto.similarities(emb)
    assert sims.shape == (len(emb), NUM_CLASSES)
    assert (sims.argmax(1) == labels).mean() > 0.99
    assert np.allclose(proto.score(emb, None), sims.max(1))
    # a class without data gets a zero prototype instead of NaNs, and it does not floor the score at 0
    partial = PrototypeScorer().fit(emb[labels < 2], labels[labels < 2], NUM_CLASSES)
    assert np.all(partial.prototypes[2] == 0) and np.isfinite(partial.score(emb, None)).all()
    anti = -(partial.prototypes[0] + partial.prototypes[1])[None]  # negative cosine to both real prototypes
    assert partial.score(anti, None)[0] < 0
    assert np.allclose(partial.score(emb, None), partial.similarities(emb)[:, :2].max(1))


def test_mahalanobis_matches_explicit_formula():
    emb, labels, ood = blobs(40)
    m = MahalanobisScorer(0.2).fit(emb, labels, NUM_CLASSES)
    z = ood / np.linalg.norm(ood, axis=1, keepdims=True)
    d2 = np.stack([np.einsum("ij,jk,ik->i", z - mu, m.precision, z - mu) for mu in m.means], axis=1)
    assert np.allclose(m.score(ood, None), -d2.min(1))
    assert m.shrinkage_used == 0.2
    auto = MahalanobisScorer("auto").fit(emb, labels, NUM_CLASSES)
    assert 0.0 <= auto.shrinkage_used <= 1.0
    with pytest.raises(ValueError):
        MahalanobisScorer(1.5)


def test_knn_kth_neighbour_and_logit_scorers():
    bank = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    knn = KNNScorer(k=2, chunk_size=1).fit(bank, np.zeros(3, int), 1)
    q = np.array([[1.0, 0.0], [1.0, 1.0]])
    # cosines of q0: 1, 0, -1 -> 2nd largest 0; q1: .707, .707, -.707 -> .707
    assert np.allclose(knn.score(q, None), [0.0, np.sqrt(0.5)])
    assert np.allclose(KNNScorer(k=50).fit(bank, np.zeros(3, int), 1).score(q, None), [-1.0, -np.sqrt(0.5)])

    logits = np.array([[2.0, 0.0, -1.0], [0.0, 0.0, 0.0]])
    assert np.allclose(EnergyScorer(1.0).score(None, logits), logsumexp(logits, axis=1))
    assert np.allclose(EnergyScorer(2.0).score(None, logits), 2.0 * logsumexp(logits / 2.0, axis=1))
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    assert np.allclose(MSPScorer().score(None, logits), p.max(1))
    with pytest.raises(RuntimeError, match="not fitted"):
        PrototypeScorer().score(q, None)


def test_max_samples_subsampling_is_deterministic():
    emb, labels, ood = blobs()
    a = fit_scorers({"knn": KNNScorer(3)}, emb, labels, NUM_CLASSES, "train", max_samples=50, seed=7)["knn"]
    b = fit_scorers({"knn": KNNScorer(3)}, emb, labels, NUM_CLASSES, "train", max_samples=50, seed=7)["knn"]
    assert a.bank.shape == (50, DIM) and np.array_equal(a.bank, b.bank)


def test_state_round_trip(tmp_path):
    emb, labels, ood = blobs()
    scorers = fit_scorers(build_scorers(base_ood_cfg()), emb, labels, NUM_CLASSES, "train")
    path = tmp_path / "calibration" / "ood_state.pt"
    extra = {"num_classes": NUM_CLASSES, "fit_split": "train", "n_fit": np.int64(len(emb)),
             "class_counts": np.bincount(labels), "class_names": np.array(["a", "b", "c"])}
    save_ood_state(path, scorers, extra)
    # plain tensors / python types only -> loadable with the safe loader
    assert torch.load(path, weights_only=True)["format"] == "pest_engine.ood.v1"
    loaded, extra2 = load_ood_state(path)
    assert set(loaded) == set(scorers)
    assert extra2["fit_split"] == "train" and extra2["n_fit"] == len(emb)
    assert np.array_equal(extra2["class_counts"], np.bincount(labels))
    assert extra2["class_names"] == ["a", "b", "c"]  # non-numeric arrays are stored as lists
    before = score_all(scorers, ood, fake_logits(ood))
    after = score_all(loaded, ood, fake_logits(ood))
    for m in scorers:
        assert np.allclose(before[m], after[m]), m
    assert loaded["knn"].k == scorers["knn"].k
    assert loaded["mahalanobis"].shrinkage == "auto"


def test_empty_inputs_score_to_empty():
    emb, labels, _ = blobs(10)
    scorers = fit_scorers(build_scorers(base_ood_cfg()), emb, labels, NUM_CLASSES, "train")
    out = score_all(scorers, np.zeros((0, DIM)), np.zeros((0, NUM_CLASSES)))
    assert all(v.shape == (0,) for v in out.values())
