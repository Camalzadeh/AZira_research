"""Hybrid recogniser numpy core: gallery scores, fusion, decision rules, calibration helpers, knowledge."""
from __future__ import annotations

import numpy as np
import pytest

from pest_engine.hybrid.calibrate import fit_weight, simulate_text_only
from pest_engine.hybrid.decision import HybridDecisionPolicy
from pest_engine.hybrid.fusion import BranchScores, FusionParams, branch_scores, fuse, stable_softmax
from pest_engine.hybrid.gallery import Gallery
from pest_engine.hybrid.knowledge import SpeciesEntry, build_universe, species_prompts

D = 8
RNG = np.random.default_rng(0)


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def toy_gallery(n_per=5, num_classes=3, noise=0.05):
    centers = unit(np.eye(D)[:num_classes])
    z = np.concatenate([centers[c] + noise * RNG.standard_normal((n_per, D)) for c in range(num_classes)])
    y = np.repeat(np.arange(num_classes), n_per)
    return Gallery.build(z, y, num_classes), centers


def calib(t_fs=0.5, t_zs=0.5, conf=0.5, text=0.7, w=0.5, presence=None):
    return {"fusion": {"t_fs": 0.05, "t_zs": 0.05, "w": w},
            "thresholds": {"t_fs": t_fs, "t_zs": t_zs, "confidence_threshold": conf, "text_only_threshold": text},
            "presence": presence or {"used": False}}


# ------------------------------------------------------------------------------------------ gallery
@pytest.mark.parametrize("mode", ["prototype", "knn_mean", "max"])
def test_gallery_scores_pick_the_right_class(mode):
    g, centers = toy_gallery()
    s = g.scores(centers, mode=mode, k=3)
    assert s.shape == (3, 3)
    assert (s.argmax(axis=1) == np.arange(3)).all()


def test_gallery_drop_classes_sets_minus_inf():
    g, centers = toy_gallery()
    s = g.scores(centers, drop_classes=np.array([1]))
    assert np.isneginf(s[:, 1]).all() and np.isfinite(s[:, [0, 2]]).all()


def test_gallery_cap_per_class_and_roundtrip(tmp_path):
    g, _ = toy_gallery(n_per=10)
    capped = Gallery.build(g.embeddings, g.labels, 3, max_per_class=4, selection="spread")
    assert (capped.counts == 4).all()
    capped.save(tmp_path / "g.npz")
    back = Gallery.load(tmp_path / "g.npz")
    np.testing.assert_allclose(back.embeddings, capped.embeddings, atol=1e-6)


def test_gallery_rejects_empty_class():
    with pytest.raises(ValueError):
        Gallery(unit(np.eye(D)[:2]), np.array([0, 0]), 2)


# ------------------------------------------------------------------------------------------- fusion
def test_stable_softmax_handles_minus_inf():
    p = stable_softmax(np.array([[1.0, -np.inf], [-np.inf, -np.inf]]), 1.0)
    np.testing.assert_allclose(p, [[1.0, 0.0], [0.0, 0.0]])


def test_fuse_scatters_gallery_into_universe_and_sums_to_one():
    p_fs = np.array([[0.9, 0.1]])
    p_zs = np.array([[0.2, 0.2, 0.6]])
    p = fuse(p_fs, p_zs, np.array([0, 1]), 0.5)
    np.testing.assert_allclose(p, [[0.55, 0.15, 0.3]])
    np.testing.assert_allclose(p.sum(), 1.0)


def test_fuse_falls_back_to_text_when_gallery_is_empty():
    p = fuse(np.zeros((1, 2)), np.array([[0.2, 0.2, 0.6]]), np.array([0, 1]), 0.7)
    np.testing.assert_allclose(p, [[0.2, 0.2, 0.6]])


# ----------------------------------------------------------------------------------------- decision
def policy(c=None, names=("a", "b", "c", "t"), has_gallery=(True, True, True, False), **dcfg):
    return HybridDecisionPolicy(c or calib(), list(names), list(has_gallery),
                                {"quality_check": True, "disagreement_min_prob": 0.5, "min_margin": 0.0, **dcfg})


def scores(fs, zs):
    return BranchScores(fs=np.asarray([fs], np.float32), zs=np.asarray([zs], np.float32))


def test_known_pest_from_photo():
    r = policy().decide_batch(scores([0.9, 0.1, 0.1], [0.8, 0.1, 0.1, 0.1]))[0]
    assert r["decision"] == "known_pest" and r["species"] == "a" and r["source"] == "photo"


def test_retake_wins_over_everything():
    r = policy().decide_batch(scores([0.9, 0.1, 0.1], [0.8, 0.1, 0.1, 0.1]),
                              quality=[{"ok": False, "issues": ["blurry"]}])[0]
    assert r["decision"] == "retake" and r["reasons"] == ["quality:blurry"]


def test_unknown_when_both_branches_are_far():
    r = policy().decide_batch(scores([0.2, 0.1, 0.1], [0.2, 0.1, 0.1, 0.1]))[0]
    assert r["decision"] == "unknown_organism"


def test_one_close_branch_is_enough_to_not_be_unknown():
    r = policy().decide_batch(scores([0.2, 0.1, 0.1], [0.9, 0.1, 0.1, 0.1]))[0]
    assert r["decision"] != "unknown_organism"


def test_branches_disagree_gives_uncertain():
    r = policy().decide_batch(scores([0.9, 0.1, 0.1], [0.1, 0.9, 0.1, 0.1]))[0]
    assert r["decision"] == "uncertain" and "disagree" in r["reasons"][0]


def test_text_only_species_needs_its_own_threshold():
    s = scores([0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.9])
    strict = policy(calib(t_fs=0.5, conf=0.3, text=0.99)).decide_batch(s)[0]
    assert strict["decision"] == "uncertain" and "text-only" in strict["reasons"][0]
    loose = policy(calib(t_fs=0.5, conf=0.3, text=0.3)).decide_batch(s)[0]
    assert loose["decision"] == "known_pest" and loose["species"] == "t" and loose["source"] == "text"


def test_presence_rules():
    c = calib(presence={"used": True, "t_absent": 0.2, "t_present": 0.6})
    s = BranchScores(fs=np.tile([0.9, 0.1, 0.1], (3, 1)).astype(np.float32),
                     zs=np.tile([0.8, 0.1, 0.1, 0.1], (3, 1)).astype(np.float32))
    out = policy(c, use_presence="auto").decide_batch(s, presence_prob=np.array([0.1, 0.4, 0.9]))
    assert [r["decision"] for r in out] == ["no_pest", "uncertain", "known_pest"]


def test_nan_never_becomes_known_pest():
    r = policy().decide_batch(scores([np.nan, np.nan, np.nan], [np.nan] * 4))[0]
    assert r["decision"] != "known_pest"


# -------------------------------------------------------------------------------------- calibration
def test_fit_weight_prefers_the_informative_branch():
    y = np.array([0, 1, 2, 0])
    p_fs = np.eye(3)[y] * 0.9 + 0.1 / 3
    p_zs = np.full((4, 3), 1 / 3)
    w, table = fit_weight(p_fs, p_zs, y, np.arange(3), [0.0, 0.5, 1.0])
    assert w == 1.0 and table[1.0] < table[0.0]


def test_text_only_simulation_shapes():
    g, centers = toy_gallery()
    text = unit(centers + 0.01)
    sim = simulate_text_only(centers, np.arange(3), g, text, FusionParams(0.05, 0.05, 0.5), np.arange(3),
                             {"mode": "knn_mean", "knn_k": 3})
    assert set(sim["recall"]) == {0, 1, 2}
    assert len(sim["confidence"]) == len(sim["correct"])
    assert all(r == 1.0 for r in sim["recall"].values())   # text alone still finds each species


def test_branch_scores_shapes():
    g, centers = toy_gallery()
    s = branch_scores(centers, g, unit(np.eye(D)[:4]), "prototype", 1)
    assert s.fs.shape == (3, 3) and s.zs.shape == (3, 4) and s.s_fs.shape == (3,)


# ---------------------------------------------------------------------------------------- knowledge
def test_universe_order_and_holdout_exclusion():
    entries = [SpeciesEntry("b", "B b"), SpeciesEntry("a", "A a"), SpeciesEntry("x", "X x"), SpeciesEntry("h", "H h")]
    u = build_universe(["a", "b"], entries, holdout=["h"], exclude_holdout=True)
    assert u.names == ["a", "b", "x"] and u.has_gallery.tolist() == [True, True, False]
    assert u.excluded == ["h"] and u.gallery_index.tolist() == [0, 1]
    with pytest.raises(ValueError):
        build_universe(["a", "missing"], entries)


def test_prompts_skip_templates_with_empty_fields():
    e = SpeciesEntry("a", "Aphis gossypii", taxonomy="Hemiptera Aphididae")
    ps = species_prompts(e, ["a photo of {latin_name}.", "a photo of {taxonomy} {latin_name}.",
                             "{latin_name}, {common_name}."])
    assert ps == ["a photo of Aphis gossypii.", "a photo of Hemiptera Aphididae Aphis gossypii."]
