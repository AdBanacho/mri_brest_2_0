"""Random-effects summary of per-collection estimates (DerSimonian-Laird) and one-sample AUC tests.

The pooled papers summarise *estimates* of the held-out collections, never their pooled predictions
(docs/research/pooled-design.md section 5.1). With ``k`` = 3 collections the between-collection variance is hardly
estimable: every summary carries ``k``, and the 95 % prediction interval uses the t distribution with ``k - 2`` degrees
of freedom (Higgins 2009), i.e. 1 at ``k`` = 3 (t = 12.7). It is undefined for ``k`` < 3.

AUCs are combined on the logit scale (delta-method standard errors) and transformed back, so the intervals stay within
0-1 (Snell 2018, Debray 2017); differences of AUCs are combined on their own scale."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats as sps

SMALL_K_NOTE = ("Random effects: DerSimonian-Laird; {k} collections, so the between-collection variance, I² and the "
                "pooled interval are very uncertain. Prediction interval: t distribution with k − 2 = {df} degree(s) of "
                "freedom.")


def random_effects(estimates: Sequence[float], ses: Sequence[float], level: float = 0.95) -> dict[str, float]:
    """DerSimonian-Laird summary. Non-finite estimates and non-positive standard errors are an error: the caller
    decides what an unavailable collection means."""
    y, se = np.asarray(estimates, dtype=float), np.asarray(ses, dtype=float)
    if len(y) < 2 or len(y) != len(se) or not (np.isfinite(y).all() and np.isfinite(se).all() and (se > 0).all()):
        raise ValueError("random_effects needs at least two finite estimates with positive standard errors")
    k = len(y)
    w = 1 / se ** 2
    fixed = float((w * y).sum() / w.sum())
    q = float((w * (y - fixed) ** 2).sum())
    c = float(w.sum() - (w ** 2).sum() / w.sum())
    tau2 = max(0.0, (q - (k - 1)) / c)
    ws = 1 / (se ** 2 + tau2)
    mu, se_mu = float((ws * y).sum() / ws.sum()), float(math.sqrt(1 / ws.sum()))
    z = float(sps.norm.ppf(0.5 + level / 2))
    half = (float(sps.t.ppf(0.5 + level / 2, k - 2)) * math.sqrt(tau2 + se_mu ** 2)) if k > 2 else math.nan
    return {"k": k, "q": q, "q_p": float(sps.chi2.sf(q, k - 1)), "tau2": tau2,
            "i2": max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0, "estimate": mu, "se": se_mu,
            "lo": mu - z * se_mu, "hi": mu + z * se_mu, "pi_lo": mu - half, "pi_hi": mu + half, "pi_df": k - 2}


def random_effects_auc(aucs: Sequence[float], ses: Sequence[float], level: float = 0.95) -> dict[str, float]:
    """:func:`random_effects` on ``logit(AUC)``; estimate and intervals transformed back, ``tau2`` stays on the logit
    scale. An AUC of exactly 0 or 1 has no logit and raises ``ValueError``."""
    a, se = np.asarray(aucs, dtype=float), np.asarray(ses, dtype=float)
    if not ((a > 0) & (a < 1)).all():
        raise ValueError("an AUC of 0 or 1 cannot be combined on the logit scale")
    out = random_effects(np.log(a / (1 - a)), se / (a * (1 - a)), level)
    for key in ("estimate", "lo", "hi", "pi_lo", "pi_hi"):
        out[key] = float(1 / (1 + math.exp(-min(max(out[key], -700), 700)))) if np.isfinite(out[key]) else math.nan
    return out


def auc_against(auc: float, se: float, reference: float = 0.5) -> dict[str, float]:
    """Two-sided z test of one AUC against a fixed value with its DeLong standard error."""
    if not (np.isfinite(auc) and np.isfinite(se)) or se <= 0:
        return {"z": math.nan, "p": math.nan}
    z = (auc - reference) / se
    return {"z": float(z), "p": float(2 * sps.norm.sf(abs(z)))}


def note(summary: Mapping[str, Any]) -> str:
    return SMALL_K_NOTE.format(k=int(summary["k"]), df=int(summary["pi_df"]))
