"""Open-set decision policy: one image's model outputs -> known_pest | unknown_organism | no_pest |
uncertain | retake, with calibrated probabilities and human-readable reasons.

Order (first matching rule wins), also exported as DECISION_ORDER into deployment_config.json:
  1. quality gate failed (and decision.quality_check)            -> retake
  2. presence (only if presence_used): p < t_absent                -> no_pest
                                       p < t_present              -> uncertain
  3. OOD primary (or secondary) score < its threshold             -> unknown_organism
  4. calibrated top-1 < confidence threshold or margin < min_margin -> uncertain
  5. otherwise                                                    -> known_pest
presence_used = the presence head was trained (pest-free training images), validation had both
presence labels and decision.use_presence is not false (calibration.json `presence_used`).
The OOD gate never produces no_pest (a rejected image is unknown_organism); no_pest only comes from
the presence gate, which is checked first, so an image with presence probability < t_absent is no_pest
whatever its OOD score (pest-free photos are out of distribution for the species too).
Non-finite (NaN) outputs fail safe: unknown_organism / uncertain, never known_pest or no_pest.
numpy + scipy.special (via calibration.temperature); thresholds come from calibration.json (fitted on
validation).
"""
from __future__ import annotations

from enum import Enum
from typing import Sequence

import numpy as np

from .calibration.temperature import sigmoid, softmax


class Decision(str, Enum):
    KNOWN_PEST = "known_pest"
    UNKNOWN = "unknown_organism"
    NO_PEST = "no_pest"
    UNCERTAIN = "uncertain"
    RETAKE = "retake"


DECISIONS = tuple(d.value for d in Decision)
DECISION_ORDER = [
    "retake: the image-quality gate failed (decision.quality_check, thresholds in 'quality')",
    "no_pest: presence probability < presence_t_absent (only if presence_used)",
    "uncertain: presence probability < presence_t_present (only if presence_used)",
    "unknown_organism: OOD score of ood_primary (or ood_secondary) < its threshold",
    "uncertain: calibrated top-1 probability < confidence_threshold or top-1 minus top-2 < min_margin",
    "known_pest: otherwise (species = top-1 class)",
]


def presence_allowed(decision_cfg: dict | None) -> bool:
    """decision.use_presence: auto / true -> allowed (if the head was trained); false -> never."""
    value = (decision_cfg or {}).get("use_presence", "auto")
    return not (value is False or str(value).strip().lower() in ("false", "no", "off", "0"))


class DecisionPolicy:
    def __init__(self, calibration: dict, class_names: Sequence[str], decision_cfg: dict | None = None):
        dcfg = decision_cfg or {}
        self.class_names = list(class_names)
        self.species_temperature = float(calibration["species_temperature"])
        self.presence_used = bool(calibration.get("presence_used")) and presence_allowed(dcfg)
        self.presence_temperature = float(calibration.get("presence_temperature") or 1.0)
        self.t_absent = calibration.get("presence_t_absent")
        self.t_present = calibration.get("presence_t_present")
        if self.presence_used and (self.t_absent is None or self.t_present is None):
            raise ValueError("calibration says presence_used but presence thresholds are missing")
        self.primary = calibration["ood_primary"]
        self.secondary = calibration.get("ood_secondary") or None
        self.ood_thresholds = {k: float(v) for k, v in calibration["ood_thresholds"].items()}
        for m in filter(None, (self.primary, self.secondary)):
            if m not in self.ood_thresholds:
                raise ValueError(f"no OOD threshold for method '{m}' in calibration")
        self.confidence_threshold = float(calibration["confidence_threshold"])
        self.min_margin = float(dcfg.get("min_margin", calibration.get("min_margin")) or 0.0)
        self.quality_check = bool(dcfg.get("quality_check", True))
        self.top_k = int(dcfg.get("top_k", 3))

    def decide(self, species_logits: np.ndarray, presence_logit: float | None = None,
               ood_scores: dict[str, float] | None = None, quality: dict | None = None) -> dict:
        """Decision for one image (species_logits [C]). See the module docstring for the rule order."""
        probs = softmax(np.asarray(species_logits, dtype=np.float64).reshape(-1), self.species_temperature)
        if len(probs) != len(self.class_names):
            raise ValueError(f"{len(probs)} species logits but {len(self.class_names)} class names")
        order = np.argsort(-probs, kind="stable")
        top1, conf = int(order[0]), float(probs[order[0]])
        margin = conf - float(probs[order[1]]) if len(probs) > 1 else conf

        scores = {m: float(v) for m, v in (ood_scores or {}).items()}
        missing = [m for m in filter(None, (self.primary, self.secondary)) if m not in scores]
        if missing:
            raise ValueError(f"OOD score(s) {missing} required by the decision policy were not provided")
        gates = [(m, scores[m], self.ood_thresholds[m]) for m in filter(None, (self.primary, self.secondary))]
        # comparisons are written so that NaN fails safe (rejected / uncertain), never known_pest
        rejected = [(m, s, t) for m, s, t in gates if not s >= t]

        p_presence = None
        if self.presence_used and presence_logit is not None:
            p_presence = float(sigmoid(presence_logit, self.presence_temperature))

        reasons: list[str] = []
        if self.quality_check and quality is not None and not quality.get("ok", True):
            decision = Decision.RETAKE
            reasons = [f"quality:{issue}" for issue in quality.get("issues", [])] or ["quality:failed"]
        elif p_presence is not None and p_presence < self.t_absent:
            decision = Decision.NO_PEST
            reasons.append(f"presence probability {p_presence:.3f} < absent threshold {self.t_absent:.3f}")
        elif p_presence is not None and not p_presence >= self.t_present:
            decision = Decision.UNCERTAIN
            reasons.append(f"presence probability {p_presence:.3f} in the uncertain band "
                           f"[{self.t_absent:.3f}, {self.t_present:.3f})")
        elif rejected:
            decision = Decision.UNKNOWN
            reasons = [f"ood:{m} score {s:.4f} < threshold {t:.4f} (not like any known species)"
                       for m, s, t in rejected]
        elif not conf >= self.confidence_threshold or not margin >= self.min_margin:
            decision = Decision.UNCERTAIN
            if not conf >= self.confidence_threshold:
                reasons.append(f"confidence {conf:.3f} < threshold {self.confidence_threshold:.3f}")
            if not margin >= self.min_margin:
                reasons.append(f"top-1/top-2 margin {margin:.3f} < {self.min_margin:.3f}")
        else:
            decision = Decision.KNOWN_PEST
            reasons.append(f"{self.class_names[top1]} with calibrated confidence {conf:.3f}")

        primary_score, primary_t = scores[self.primary], self.ood_thresholds[self.primary]
        ood = {"method": self.primary, "score": primary_score, "threshold": primary_t,
               "is_ood": bool(rejected), "scores": scores}
        if self.secondary:
            ood["secondary"] = {"method": self.secondary, "score": scores[self.secondary],
                                "threshold": self.ood_thresholds[self.secondary]}
        known = decision is Decision.KNOWN_PEST
        return {
            "decision": decision.value,
            "species": self.class_names[top1] if known else None,
            "species_index": top1 if known else None,
            "candidate_species": self.class_names[top1],
            "confidence": conf,
            "margin": margin,
            "top_k": [{"species": self.class_names[int(i)], "probability": float(probs[i])}
                      for i in order[:self.top_k]],
            "presence_probability": p_presence,
            "ood": ood,
            "quality": quality,
            "reasons": reasons,
        }

    def decide_batch(self, species_logits: np.ndarray, presence_logits: np.ndarray | None = None,
                     ood_scores: dict[str, np.ndarray] | None = None,
                     qualities: Sequence[dict | None] | None = None) -> list[dict]:
        logits = np.asarray(species_logits, dtype=np.float64)
        n = len(logits)
        scores = {m: np.asarray(v, dtype=np.float64).reshape(-1) for m, v in (ood_scores or {}).items()}
        presence = None if presence_logits is None else np.asarray(presence_logits, dtype=np.float64).reshape(-1)
        for name, arr in [*scores.items(), ("presence_logits", presence), ("qualities", qualities)]:
            if arr is not None and len(arr) != n:
                raise ValueError(f"{name} has {len(arr)} entries, expected {n}")
        return [self.decide(logits[i], None if presence is None else float(presence[i]),
                            {m: s[i] for m, s in scores.items()}, None if qualities is None else qualities[i])
                for i in range(n)]
