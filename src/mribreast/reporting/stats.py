"""Statistics for the manuscript (binary task, out-of-fold predictions).

Everything here works on pooled outer-fold predictions: one row per evaluated
unit (patient or study), the label, the positive-class probability and the
decision made with that fold's own threshold.

* **Bootstrap** resamples *patients* (cluster bootstrap): with ``report_unit=study``
  every study of a drawn patient enters together. One index set per seed is shared
  by every statistic, so bootstrap intervals of different branches are paired.
* **DeLong** (fast midrank algorithm of Sun & Xu 2014) gives AUC standard errors
  and paired AUC comparisons on the same units. It assumes independent units, so
  it is meant for ``report_unit=patient``.
* **Calibration**: Brier score, calibration-in-the-large (intercept with
  ``logit(p)`` as offset) and calibration slope (logistic recalibration), as
  TRIPOD+AI asks.
* **Decision curves**: net benefit ``TP/n − FP/n · t/(1−t)`` against treat-all and
  treat-none (Vickers & Elkin 2006).
* **Rule-out operating points**: the threshold that reaches a target sensitivity is
  tuned on a *different* set of patients (the fold's threshold role) and applied to
  the outer fold, so no operating point is chosen on the data it is reported on.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

EPS = 1e-6


# ----------------------------------------------------------------------------- AUC
def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC via the Mann–Whitney statistic (ties count 1/2). NaN with one class."""
    y = np.asarray(labels).astype(bool)
    s = np.asarray(scores, dtype=np.float64)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = sps.rankdata(s)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _delong_parts(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """AUCs and their covariance for ``scores`` of shape [k, n] (Sun & Xu 2014)."""
    y = np.asarray(labels).astype(bool)
    s = np.atleast_2d(np.asarray(scores, dtype=np.float64))
    pos, neg = s[:, y], s[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    if m < 2 or n < 2:
        k = s.shape[0]
        return np.full(k, np.nan), np.full((k, k), np.nan)
    tx = np.apply_along_axis(sps.rankdata, 1, pos)
    ty = np.apply_along_axis(sps.rankdata, 1, neg)
    tz = np.apply_along_axis(sps.rankdata, 1, np.concatenate([pos, neg], axis=1))
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def delong_ci(labels: np.ndarray, scores: np.ndarray, level: float = 0.95) -> tuple[float, float, float, float]:
    """(auc, se, lo, hi) with a normal-approximation DeLong interval clipped to [0, 1]."""
    aucs, cov = _delong_parts(labels, scores)
    a, se = float(aucs[0]), float(math.sqrt(cov[0, 0])) if np.isfinite(cov[0, 0]) else float("nan")
    z = sps.norm.ppf(0.5 + level / 2)
    return a, se, max(0.0, a - z * se), min(1.0, a + z * se)


def delong_paired(labels: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray, level: float = 0.95) -> dict[str, float]:
    """Paired DeLong test of AUC(a) − AUC(b) on the same units (two-sided)."""
    aucs, cov = _delong_parts(labels, np.vstack([scores_a, scores_b]))
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    z_crit = sps.norm.ppf(0.5 + level / 2)
    if not np.isfinite(var):
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "delta": diff, "se": float("nan"),
                "delta_lo": float("nan"), "delta_hi": float("nan"), "z": float("nan"), "p": float("nan")}
    se = math.sqrt(max(var, 0.0))
    if se == 0.0:  # identical scores (e.g. fusion at alpha=1 vs image)
        z, p = 0.0, 1.0
    else:
        z = diff / se
        p = float(2 * sps.norm.sf(abs(z)))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "delta": diff, "se": se,
            "delta_lo": diff - z_crit * se, "delta_hi": diff + z_crit * se, "z": float(z), "p": p}


def benjamini_hochberg(pvalues: Sequence[float]) -> np.ndarray:
    """BH-adjusted q-values; NaN p-values stay NaN and do not count towards m."""
    p = np.asarray(pvalues, dtype=np.float64)
    q = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if not len(ok):
        return q
    order = ok[np.argsort(p[ok])]
    m = len(order)
    ranked = p[order] * m / np.arange(1, m + 1)
    q[order] = np.minimum(1.0, np.minimum.accumulate(ranked[::-1])[::-1])
    return q


# ----------------------------------------------------------------------------- bootstrap
def bootstrap_indices(groups: Sequence[str], n_boot: int, seed: int) -> list[np.ndarray]:
    """Row-index arrays of ``n_boot`` cluster-bootstrap samples (clusters = ``groups``)."""
    codes, uniques = pd.factorize(pd.Series(list(groups)).astype(str), sort=True)
    rng = np.random.default_rng(seed)
    n_groups = len(uniques)
    if n_groups == len(codes):
        order = np.argsort(codes)  # row of group g, independent of row order
        return [order[rng.integers(0, n_groups, n_groups)] for _ in range(n_boot)]
    members = [np.flatnonzero(codes == g) for g in range(n_groups)]
    return [np.concatenate([members[g] for g in rng.integers(0, n_groups, n_groups)]) for _ in range(n_boot)]


def bootstrap_ci(statistic: Callable[[np.ndarray], float], n_rows: int, indices: Sequence[np.ndarray],
                 level: float = 0.95) -> tuple[float, float, float]:
    """(estimate on all rows, percentile lo, percentile hi). Non-finite replicates are dropped."""
    estimate = float(statistic(np.arange(n_rows)))
    values = np.array([statistic(idx) for idx in indices], dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) < 10:
        return estimate, float("nan"), float("nan")
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(values, [tail, 100 - tail])
    return estimate, float(lo), float(hi)


def wilson_ci(successes: int, total: int, level: float = 0.95) -> tuple[float, float, float]:
    if total <= 0:
        return float("nan"), float("nan"), float("nan")
    z = sps.norm.ppf(0.5 + level / 2)
    phat = successes / total
    denom = 1 + z * z / total
    centre = (phat + z * z / (2 * total)) / denom
    half = z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denom
    return phat, max(0.0, centre - half), min(1.0, centre + half)


# ----------------------------------------------------------------------------- confusion-based
def confusion_counts(labels: np.ndarray, decisions: np.ndarray) -> dict[str, int]:
    y = np.asarray(labels).astype(bool)
    d = np.asarray(decisions).astype(bool)
    return {"tp": int(np.sum(y & d)), "fn": int(np.sum(y & ~d)), "tn": int(np.sum(~y & ~d)), "fp": int(np.sum(~y & d))}


def operating_point(labels: np.ndarray, decisions: np.ndarray, level: float = 0.95) -> dict[str, float]:
    """Sensitivity, specificity, PPV, NPV with Wilson CIs and counts."""
    c = confusion_counts(labels, decisions)
    out: dict[str, float] = dict(c)
    for name, num, den in (("sensitivity", c["tp"], c["tp"] + c["fn"]), ("specificity", c["tn"], c["tn"] + c["fp"]),
                           ("ppv", c["tp"], c["tp"] + c["fp"]), ("npv", c["tn"], c["tn"] + c["fn"])):
        est, lo, hi = wilson_ci(num, den, level)
        out.update({name: est, f"{name}_lo": lo, f"{name}_hi": hi, f"{name}_num": num, f"{name}_den": den})
    n = sum(c.values())
    out["test_negative_fraction"] = (c["tn"] + c["fn"]) / n if n else float("nan")
    return out


def threshold_for_sensitivity(labels: np.ndarray, prob: np.ndarray, target: float) -> float:
    """Largest threshold ``t`` with sensitivity(p >= t) >= ``target`` on these units (NaN without positives)."""
    if not 0.0 < target <= 1.0:
        raise ValueError("target sensitivity must be within (0, 1]")
    pos = np.sort(np.asarray(prob, dtype=np.float64)[np.asarray(labels).astype(bool)])
    if not len(pos):
        return float("nan")
    k = int(math.floor((1.0 - target) * len(pos) + 1e-9))
    return float(pos[min(k, len(pos) - 1)])


# ----------------------------------------------------------------------------- calibration
def brier(labels: np.ndarray, prob: np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(prob, dtype=np.float64)
    return float(np.mean((p - y) ** 2)) if len(y) else float("nan")


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _logistic(x: np.ndarray, y: np.ndarray, offset: np.ndarray, max_iter: int = 100) -> np.ndarray:
    """Unpenalised logistic regression by Newton–Raphson; NaNs if it does not converge."""
    beta = np.zeros(x.shape[1])
    for _ in range(max_iter):
        eta = np.clip(x @ beta + offset, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        w = mu * (1 - mu)
        hess = x.T @ (x * w[:, None])
        try:
            step = np.linalg.solve(hess, x.T @ (y - mu))
        except np.linalg.LinAlgError:
            return np.full(x.shape[1], np.nan)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            return beta if np.all(np.isfinite(beta)) and np.max(np.abs(beta)) < 50 else np.full(x.shape[1], np.nan)
    return np.full(x.shape[1], np.nan)


def calibration_intercept_slope(labels: np.ndarray, prob: np.ndarray) -> tuple[float, float]:
    """(calibration-in-the-large, calibration slope). Ideal: (0, 1)."""
    y = np.asarray(labels, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    lp = _logit(prob)
    ones = np.ones((len(y), 1))
    intercept = _logistic(ones, y, lp)[0]
    slope = _logistic(np.column_stack([ones, lp]), y, np.zeros(len(y)))[1]
    return float(intercept), float(slope)


def recalibration_curve(labels: np.ndarray, prob: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Observed risk as a function of predicted risk from the logistic recalibration fit."""
    y = np.asarray(labels, dtype=np.float64)
    lp = _logit(prob)
    beta = _logistic(np.column_stack([np.ones(len(y)), lp]), y, np.zeros(len(y)))
    return 1 / (1 + np.exp(-(beta[0] + beta[1] * _logit(grid))))


def binned_calibration(labels: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Quantile bins: mean predicted, observed fraction with Wilson CI, count."""
    y = np.asarray(labels).astype(int)
    p = np.asarray(prob, dtype=np.float64)
    n_bins = max(1, min(n_bins, len(p) // 10 or 1))
    order = np.argsort(p, kind="mergesort")
    rows = []
    for chunk in np.array_split(order, n_bins):
        if not len(chunk):
            continue
        obs, lo, hi = wilson_ci(int(y[chunk].sum()), len(chunk))
        rows.append({"predicted": float(p[chunk].mean()), "observed": obs, "observed_lo": lo, "observed_hi": hi,
                     "n": len(chunk)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- decision curves
def net_benefit(labels: np.ndarray, prob: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    y = np.asarray(labels).astype(bool)
    p = np.asarray(prob, dtype=np.float64)
    n = len(y)
    out = []
    for t in np.asarray(thresholds, dtype=np.float64):
        d = p >= t
        out.append(np.sum(d & y) / n - np.sum(d & ~y) / n * t / (1 - t))
    return np.asarray(out)


def net_benefit_treat_all(labels: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    prevalence = float(np.mean(np.asarray(labels).astype(bool)))
    t = np.asarray(thresholds, dtype=np.float64)
    return prevalence - (1 - prevalence) * t / (1 - t)


# ----------------------------------------------------------------------------- ROC band
def roc_band(labels: np.ndarray, prob: np.ndarray, indices: Sequence[np.ndarray], grid: np.ndarray,
             level: float = 0.95) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pointwise (vertical) bootstrap band of TPR over a fixed FPR grid: (tpr, lo, hi)."""
    from sklearn.metrics import roc_curve

    y = np.asarray(labels).astype(int)
    p = np.asarray(prob, dtype=np.float64)

    def curve(idx: np.ndarray) -> np.ndarray | None:
        if len(np.unique(y[idx])) < 2:
            return None
        fpr, tpr, _ = roc_curve(y[idx], p[idx], drop_intermediate=False)
        return np.interp(grid, fpr, tpr)

    main = curve(np.arange(len(y)))
    reps = [c for c in (curve(idx) for idx in indices) if c is not None]
    if main is None or len(reps) < 10:
        nan = np.full(len(grid), np.nan)
        return (main if main is not None else nan), nan, nan
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(np.vstack(reps), [tail, 100 - tail], axis=0)
    return main, lo, hi


# ----------------------------------------------------------------------------- formatting
def format_p(p: float) -> str:
    """European Radiology style without the ``p``: ``< 0.001``, 3 decimals below 0.01 or near 0.05, else 2."""
    if p is None or not np.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "< 0.001"
    if p < 0.01 or 0.045 <= p < 0.055:
        return f"{p:.3f}"
    return f"{p:.2f}"


def p_phrase(p: float) -> str:
    """Inline form for running text: ``*p* < 0.001`` / ``*p* = 0.03``."""
    text = format_p(p)
    if text == "n/a":
        return "*p* = n/a"
    return f"*p* {text}" if text.startswith("<") else f"*p* = {text}"


def format_ci(estimate: float, lo: float, hi: float, digits: int = 2) -> str:
    """``0.71 (0.65–0.77)``; with a negative bound ``−0.03 (−0.18 to 0.12)``; ``n/a`` when not finite."""
    def f(v: float) -> str:
        return f"{v:.{digits}f}".replace("-", "−") if v is not None and np.isfinite(v) else "n/a"
    negative = any(v is not None and np.isfinite(v) and v < 0 for v in (lo, hi))
    return f"{f(estimate)} ({f(lo)}{' to ' if negative else '–'}{f(hi)})"


def format_proportion(num: int, den: int, est: float, lo: float, hi: float) -> str:
    """``85.7% (60/70; 75.2–93.1)``."""
    if not den:
        return "n/a"
    return f"{100 * est:.1f}% ({num}/{den}; {100 * lo:.1f}–{100 * hi:.1f})"
