"""Temperature scaling (Guo et al. 2017) for the species softmax and the presence sigmoid.

A single scalar T divides the logits; it is fitted by minimizing the validation NLL over log T
with L-BFGS (float64), bounded to [T_MIN, T_MAX]. Argmax predictions do not change.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from ..utils import get_logger

log = get_logger("calibration")

T_MIN, T_MAX = 0.05, 20.0


def softmax(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    """Numerically stable softmax over the last axis of logits / T (float64)."""
    z = np.asarray(logits, dtype=np.float64) / float(T)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def sigmoid(x: np.ndarray | float, T: float = 1.0) -> np.ndarray:
    return expit(np.asarray(x, dtype=np.float64) / float(T))


def _optimize_log_t(nll_and_grad: Callable[[float], tuple[float, float]]) -> float:
    """Minimize NLL(log T) with L-BFGS-B from T = 1; returns T clamped to [T_MIN, T_MAX]."""
    def fun(v: np.ndarray) -> tuple[float, np.ndarray]:
        f, g = nll_and_grad(float(v[0]))
        return f, np.array([g])

    res = minimize(fun, x0=np.zeros(1), jac=True, method="L-BFGS-B",
                   bounds=[(np.log(T_MIN), np.log(T_MAX))])
    return float(np.clip(np.exp(res.x[0]), T_MIN, T_MAX))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Multiclass temperature minimizing NLL of softmax(logits / T) on (logits [N, C], labels [N])."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if len(z) == 0:
        log.warning("fit_temperature: no samples, using T = 1")
        return 1.0
    zy = z[np.arange(len(y)), y]

    def nll_and_grad(log_t: float) -> tuple[float, float]:
        t = np.exp(log_t)
        lse = logsumexp(z / t, axis=1)
        p = np.exp(z / t - lse[:, None])
        nll = np.mean(lse - zy / t)
        return float(nll), float(np.mean(zy - (p * z).sum(axis=1)) / t)  # d NLL / d log T

    t = _optimize_log_t(nll_and_grad)
    log.info("species temperature %.4f (val NLL %.4f -> %.4f)", t, nll_and_grad(0.0)[0], nll_and_grad(np.log(t))[0])
    return t


def fit_binary_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Binary temperature minimizing the BCE of sigmoid(logit / T) on (logits [N], labels [N] in {0, 1})."""
    x = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if len(x) == 0 or len(np.unique(y)) < 2:
        log.warning("fit_binary_temperature: need both labels, using T = 1")
        return 1.0

    def nll_and_grad(log_t: float) -> tuple[float, float]:
        s = x / np.exp(log_t)
        nll = np.mean(np.logaddexp(0.0, s) - y * s)
        return float(nll), float(-np.mean((expit(s) - y) * s))  # d NLL / d log T

    t = _optimize_log_t(nll_and_grad)
    log.info("presence temperature %.4f (val NLL %.4f -> %.4f)", t, nll_and_grad(0.0)[0], nll_and_grad(np.log(t))[0])
    return t
