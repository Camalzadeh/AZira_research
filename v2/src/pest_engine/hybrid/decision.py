"""Decision policy of the hybrid recogniser. The five answers are pest_engine.decision.Decision.

Rule order (first match wins):
    1. retake            the image-quality gate failed
    2. no_pest           presence probability < t_absent           (only if the presence probe is used)
       uncertain         presence probability < t_present          (idem)
    3. unknown_organism  s_fs < t_fs AND s_zs < t_zs: neither branch is close to any species
    4. uncertain         both branches are at least `disagreement_min_prob` sure of different species
    5. uncertain         fused top-1 < confidence_threshold, or top-1 minus top-2 < min_margin
    6. uncertain         top-1 is a text-only species and its fused probability < text_only_threshold
    7. known_pest        species = fused top-1, source = "photo" (has a gallery) or "text" (text only)
Comparisons are written so that NaN fails safe (never known_pest).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..decision import Decision
from .fusion import BranchScores, FusionParams, fused_probs

HYBRID_DECISION_ORDER = [
    "retake: the image-quality gate failed (decision.quality_check, thresholds in 'quality')",
    "no_pest / uncertain: presence probability below t_absent / t_present (only if presence_used)",
    "unknown_organism: best gallery similarity < t_fs AND best text similarity < t_zs",
    "uncertain: both branches >= disagreement_min_prob sure of different species",
    "uncertain: fused top-1 < confidence_threshold or top-1 minus top-2 < min_margin",
    "uncertain: top-1 is text-only and its fused probability < text_only_threshold",
    "known_pest: otherwise (species = fused top-1; source photo | text)",
]


class HybridDecisionPolicy:
    def __init__(self, calibration: dict, universe_names: Sequence[str], has_gallery: Sequence[bool],
                 decision_cfg: dict | None = None):
        dcfg = decision_cfg or {}
        self.names = list(universe_names)
        self.has_gallery = np.asarray(has_gallery, dtype=bool)
        self.gallery_index = np.flatnonzero(self.has_gallery)
        f = calibration["fusion"]
        self.params = FusionParams(t_fs=float(f["t_fs"]), t_zs=float(f["t_zs"]), w=float(f["w"]))
        th = calibration["thresholds"]
        self.t_fs, self.t_zs = float(th["t_fs"]), float(th["t_zs"])
        self.confidence_threshold = float(th["confidence_threshold"])
        self.text_only_threshold = float(th["text_only_threshold"])
        pres = calibration.get("presence") or {}
        self.presence_used = bool(pres.get("used")) and dcfg.get("use_presence", "auto") is not False
        self.t_absent = float(pres.get("t_absent", 0.0))
        self.t_present = float(pres.get("t_present", 0.0))
        self.quality_check = bool(dcfg.get("quality_check", True))
        self.disagreement_min_prob = float(dcfg.get("disagreement_min_prob", 0.5))
        self.min_margin = float(dcfg.get("min_margin", 0.0))
        self.top_k = int(dcfg.get("top_k", 3))

    def decide_batch(self, scores: BranchScores, presence_prob: np.ndarray | None = None,
                     quality: Sequence[dict | None] | None = None) -> list[dict]:
        probs = fused_probs(scores, self.params, self.gallery_index)
        s_fs, s_zs = scores.s_fs, scores.s_zs
        out = []
        for i in range(len(scores.zs)):
            out.append(self._decide_one(
                p=probs["p"][i], p_fs=probs["p_fs"][i], p_zs=probs["p_zs"][i], s_fs=float(s_fs[i]),
                s_zs=float(s_zs[i]), presence=None if presence_prob is None else float(presence_prob[i]),
                quality=None if quality is None else quality[i]))
        return out

    def _decide_one(self, p, p_fs, p_zs, s_fs, s_zs, presence, quality) -> dict:
        order = np.argsort(-p, kind="stable")
        top1, conf = int(order[0]), float(p[order[0]])
        margin = conf - float(p[order[1]]) if len(p) > 1 else conf
        fs_top = int(self.gallery_index[int(np.argmax(p_fs))]) if p_fs.sum() > 0 else -1
        zs_top = int(np.argmax(p_zs))
        result = {
            "species": None, "source": None, "confidence": conf, "margin": margin,
            "top_k": [(self.names[j], float(p[j])) for j in order[:self.top_k]],
            "few_shot": {"species": self.names[fs_top] if fs_top >= 0 else None,
                         "prob": float(p_fs.max()) if p_fs.size else 0.0, "similarity": s_fs},
            "zero_shot": {"species": self.names[zs_top], "prob": float(p_zs[zs_top]), "similarity": s_zs},
            "presence_prob": presence, "quality": quality, "reasons": [],
        }

        def done(decision: Decision, *reasons: str) -> dict:
            result["decision"] = decision.value
            result["reasons"] = list(reasons)
            return result

        if self.quality_check and quality is not None and not quality.get("ok", True):
            return done(Decision.RETAKE, *[f"quality:{q}" for q in quality.get("issues", [])])
        if self.presence_used and presence is not None:
            if not presence >= self.t_absent:
                return done(Decision.NO_PEST, f"presence {presence:.3f} < t_absent {self.t_absent:.3f}")
            if not presence >= self.t_present:
                return done(Decision.UNCERTAIN, f"presence {presence:.3f} < t_present {self.t_present:.3f}")
        if not s_fs >= self.t_fs and not s_zs >= self.t_zs:
            return done(Decision.UNKNOWN, f"s_fs {s_fs:.3f} < {self.t_fs:.3f} and s_zs {s_zs:.3f} < {self.t_zs:.3f}")
        if (fs_top >= 0 and fs_top != zs_top and result["few_shot"]["prob"] >= self.disagreement_min_prob
                and result["zero_shot"]["prob"] >= self.disagreement_min_prob):
            return done(Decision.UNCERTAIN, f"branches disagree: photo says {self.names[fs_top]}, "
                                            f"text says {self.names[zs_top]}")
        if not conf >= self.confidence_threshold or not margin >= self.min_margin:
            return done(Decision.UNCERTAIN, f"confidence {conf:.3f} (threshold {self.confidence_threshold:.3f}), "
                                            f"margin {margin:.3f}")
        if not self.has_gallery[top1] and not conf >= self.text_only_threshold:
            return done(Decision.UNCERTAIN, f"text-only species at {conf:.3f} < {self.text_only_threshold:.3f}")
        result["species"] = self.names[top1]
        result["source"] = "photo" if self.has_gallery[top1] else "text"
        return done(Decision.KNOWN_PEST)
