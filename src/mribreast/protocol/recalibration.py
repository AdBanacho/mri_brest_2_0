"""Logistic (Platt) recalibration of binary probabilities (``recalibration=platt``; docs/protocol.md section 4.1).

``logit(p_recalibrated) = intercept + slope * logit(p_raw)``, one model per fold and per branch (image, tabular, and
the fused probability), fitted on the threshold rows of the fold in the report unit. Class-balanced losses move the raw
probabilities towards 0.5-centred odds, so they are not risks at the prevalence of the cohort.

Fit: maximum likelihood with Platt's smoothed targets ``(n1 + 1) / (n1 + 2)`` and ``1 / (n0 + 2)``, which keeps the
solution finite when the rows are perfectly separated. Fitting uses logits clipped to ``FIT_CLIP`` so that one saturated
probability cannot dominate.

The map must never reverse a ranking. If the fitted slope is not positive (``<= MIN_SLOPE``: the scores carry no usable
signal on the inner rows, or the wrong direction) or all scores are equal, the slope is fixed at 1 and only the intercept
is fitted (``method = intercept_only``). The raw AUC, including one below 0.5, therefore stays what it is.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

MIN_SLOPE = 1e-3
FIT_CLIP = 1e-6
_LOW, _HIGH = np.finfo(np.float64).tiny, 1.0 - np.finfo(np.float64).epsneg


class RecalibrationError(ValueError):
    """The inner rows cannot support a recalibration (one class only, invalid probabilities)."""


def _logit(p: np.ndarray, low: float, high: float) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), low, high)
    return np.log(p) - np.log1p(-p)


@dataclass(frozen=True)
class PlattModel:
    method: str                    # platt | intercept_only
    intercept: float
    slope: float
    reason: str                    # why the slope was not used ("" for platt)
    fitted_slope: float            # slope of the two-parameter fit (NaN when it was not identifiable)
    n: int
    n_positive: int

    def apply(self, p_positive: np.ndarray) -> np.ndarray:
        """Recalibrated probability of the positive class: non-decreasing in ``p_positive``, equal for equal input."""
        p = np.asarray(p_positive, dtype=np.float64)
        if p.ndim != 1 or not np.isfinite(p).all():
            raise RecalibrationError("recalibration needs a 1-D array of finite probabilities")
        if not len(p):
            return p.copy()
        values, inverse = np.unique(p, return_inverse=True)
        mapped = expit(self.intercept + self.slope * _logit(values, _LOW, _HIGH))
        return np.maximum.accumulate(mapped)[inverse]      # rounding can never invert two neighbours

    def apply_matrix(self, probs: np.ndarray, positive_class: int) -> np.ndarray:
        """``[n, 2]`` probabilities in class order."""
        probs = np.asarray(probs, dtype=np.float64)
        if probs.ndim != 2 or probs.shape[1] != 2:
            raise RecalibrationError(f"recalibration is binary, got probabilities of shape {probs.shape}")
        out = np.empty_like(probs)
        out[:, positive_class] = self.apply(probs[:, positive_class])
        out[:, 1 - positive_class] = 1.0 - out[:, positive_class]
        return out

    def to_json(self) -> dict[str, Any]:
        return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in asdict(self).items()}


def fit_platt(labels: np.ndarray, p_positive: np.ndarray) -> PlattModel:
    """``labels``: 1 = positive class. The caller passes inner rows only."""
    y = np.asarray(labels)
    p = np.asarray(p_positive, dtype=np.float64)
    if y.ndim != 1 or y.shape != p.shape:
        raise RecalibrationError("labels and probabilities must be aligned 1-D arrays")
    if not np.isfinite(p).all():
        raise RecalibrationError("probabilities must be finite")
    if not np.array_equal(np.unique(y), [0, 1]):
        raise RecalibrationError(f"recalibration needs both classes on the inner rows, got {np.unique(y).tolist()} "
                                 f"({len(y)} rows)")
    x = _logit(p, FIT_CLIP, 1 - FIT_CLIP)
    n, n1 = len(y), int(y.sum())
    target = np.where(y == 1, (n1 + 1.0) / (n1 + 2.0), 1.0 / (n - n1 + 2.0))

    def solve(design: np.ndarray, offset: np.ndarray) -> np.ndarray:
        def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
            z = offset + design @ w
            return float(np.mean(np.logaddexp(0.0, z) - target * z)), design.T @ (expit(z) - target) / n

        def hessian(w: np.ndarray) -> np.ndarray:
            q = expit(offset + design @ w)
            return (design * (q * (1 - q))[:, None]).T @ design / n

        fit = minimize(loss, np.zeros(design.shape[1]), jac=True, hess=hessian, method="trust-exact",
                       options={"gtol": 1e-9, "maxiter": 500})
        if not np.isfinite(fit.x).all() or np.abs(loss(fit.x)[1]).max() > 1e-6:
            raise RecalibrationError(f"the recalibration fit did not converge: {fit.message}")
        return fit.x

    slope, reason = float("nan"), "constant_scores"
    centre, scale = float(x.mean()), float(x.std())
    if scale > 1e-9:
        a, b = solve(np.column_stack([np.ones(n), (x - centre) / scale]), np.zeros(n))
        slope = float(b / scale)
        if slope > MIN_SLOPE:
            return PlattModel("platt", float(a - slope * centre), slope, "", slope, n, n1)
        reason = "non_positive_slope"
    shift = float(solve(np.ones((n, 1)), x)[0])
    return PlattModel("intercept_only", shift, 1.0, reason, slope, n, n1)


__all__ = ["FIT_CLIP", "MIN_SLOPE", "PlattModel", "RecalibrationError", "fit_platt"]
