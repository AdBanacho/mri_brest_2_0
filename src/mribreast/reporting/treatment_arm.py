"""Side analysis of paper A (plan section 4, A.5): does the I-SPY2 treatment arm add to the receptor baseline?

``T0`` (HR, HER2, age) against ``T0+arm``, inside I-SPY2 only: patient-grouped cross-validation, penalised logistic
regression, CPU. The arm comes from the TCIA clinical table and stays in this module: no other model, cohort table or
policy file sees it (``data/allowed_predictors_v2.json`` allows no such column). The arm is assigned after the MRI and
depends on the subtype (adaptive randomisation), so ``T0+arm`` is no pre-treatment predictor; it shows how much of the
pCR variation the drug explains. Reported in ESM S6 without a q value.

Arms are handled by one rule, applied to the fit rows of every fold only: an arm with fewer than ``min_arm`` fit
patients, or one that the fit rows do not hold, becomes ``pooled small arms``; a missing arm is the level ``arm not
recorded``, never a guess."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast.reporting import stats

SMALL, NOT_RECORDED = "pooled small arms", "arm not recorded"
FOLDS, MIN_ARM, SEED = 5, 30, 20261201


def read_arms(clinical_file: Path) -> pd.DataFrame:
    """One row per I-SPY2 patient: canonical ``patient_id``, arm (NaN = not recorded), hr, her2, age, pcr."""
    from mribreast.data.pooled import canonical_patient_key
    from mribreast.prepare.ispy2 import read_clinical

    raw = read_clinical(clinical_file)
    out = pd.DataFrame({"patient_id": [canonical_patient_key("ISPY2", p) for p in raw["patient_id"]],
                        "arm": raw["arm"].replace("", pd.NA).astype(object)})
    for key in ("hr", "her2", "age", "pcr"):
        out[key] = raw[key].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
    if out["patient_id"].duplicated().any():
        raise ValueError(f"{clinical_file}: two rows for one patient")
    return out


def arm_levels(arms: pd.Series, min_arm: int) -> list[str]:
    """Levels learnt from the fit rows: arms with at least ``min_arm`` patients, plus the two catch-all levels in use."""
    counts = arms.dropna().value_counts()
    keep = sorted(str(a) for a in counts.index[counts >= min_arm])
    return keep + ([SMALL] if (counts < min_arm).any() else []) + ([NOT_RECORDED] if arms.isna().any() else [])


def arm_matrix(arms: pd.Series, levels: Sequence[str]) -> np.ndarray:
    """One column per level. A level that the fit rows did not hold gives a row of zeros (no arm information)."""
    named = [NOT_RECORDED if pd.isna(a) else str(a) if str(a) in levels else SMALL for a in arms]
    return np.array([[float(n == level) for level in levels] for n in named]).reshape(len(named), len(levels))


def _design(fit: pd.DataFrame, rows: pd.DataFrame, levels: Sequence[str]) -> np.ndarray:
    age = fit["age"].astype(float)
    centre, scale = float(age.median()), float(age.std()) or 1.0
    base = np.column_stack([rows["hr"], rows["her2"], (rows["age"].fillna(centre) - centre) / scale]).astype(float)
    return np.hstack([base, arm_matrix(rows["arm"], levels)]) if levels else base


def cross_validate(frame: pd.DataFrame, folds: int = FOLDS, min_arm: int = MIN_ARM, seed: int = SEED
                   ) -> tuple[pd.DataFrame, dict[int, list[str]]]:
    """Out-of-fold probabilities of both models on the same folds (one row per patient, so folds are patient-grouped),
    and the arm levels of every fold."""
    from sklearn.model_selection import StratifiedKFold

    from mribreast.tabular.models import GroupedCVLogisticRegression

    if frame["patient_id"].duplicated().any():
        raise ValueError("one row per patient needed")
    y, out, used = frame["pcr"].astype(int).to_numpy(), frame[["patient_id"]].copy(), {}
    out["y"], out["fold"], out["T0"], out["T0+arm"] = y, 0, np.nan, np.nan
    for k, (train, test) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(y, y), 1):
        fit, held = frame.iloc[train], frame.iloc[test]
        used[k] = arm_levels(fit["arm"], min_arm)
        for name, levels in (("T0", []), ("T0+arm", used[k])):
            model = GroupedCVLogisticRegression(random_state=seed % 2 ** 31).fit(
                _design(fit, fit, levels), y[train], groups=fit["patient_id"])
            out.iloc[test, out.columns.get_loc(name)] = model.predict_proba(_design(fit, held, levels))[:, 1]
        out.iloc[test, out.columns.get_loc("fold")] = k
    return out, used


def analyse(clinical_file: Path, patients: Mapping[str, int] | None = None, folds: int = FOLDS, min_arm: int = MIN_ARM,
            seed: int = SEED) -> dict[str, Any]:
    """Both AUCs with DeLong intervals, the paired difference, and patients per arm. ``patients`` (canonical id -> pCR
    label) limits the analysis to the I-SPY2 patients of the main model and must agree with the clinical table."""
    frame, excluded = read_arms(Path(clinical_file)), {}
    if patients is not None:
        excluded["not evaluated by the main model"] = int((~frame["patient_id"].isin(set(patients))).sum())
        frame = frame[frame["patient_id"].isin(set(patients))]
        lost = len(patients) - len(frame)
        if lost:
            raise ValueError(f"{lost} I-SPY2 patients of the main model are not in {clinical_file}")
        known = frame[frame["pcr"].notna()]
        wrong = int((known["patient_id"].map(patients).astype(int) != known["pcr"].astype(int)).sum())
        if wrong:
            raise ValueError(f"{wrong} patients have another pCR label in {clinical_file} than in the main model")
    for reason, bad in (("pCR missing", frame["pcr"].isna()), ("HR or HER2 missing", frame[["hr", "her2"]].isna().any(axis=1))):
        excluded[reason] = int((bad & frame["pcr"].notna()).sum() if reason != "pCR missing" else bad.sum())
    frame = frame.dropna(subset=["pcr", "hr", "her2"]).sort_values("patient_id").reset_index(drop=True)
    smallest = int(frame["pcr"].value_counts().reindex([0.0, 1.0], fill_value=0).min())
    if smallest < 2 * folds:
        raise ValueError(f"only {smallest} patients in the smaller class: too few for {folds} folds")
    pred, used = cross_validate(frame, folds, min_arm, seed)
    y = pred["y"].to_numpy()
    d = stats.delong_paired(y, pred["T0+arm"].to_numpy(), pred["T0"].to_numpy())
    aucs = {m: dict(zip(("auc", "se", "lo", "hi"), map(float, stats.delong_ci(y, pred[m].to_numpy())))) for m in ("T0", "T0+arm")}
    arms = frame["arm"].astype(object).where(frame["arm"].notna(), NOT_RECORDED)
    table = [{"arm": str(a), "patients": int((arms == a).sum()), "pcr": int(y[(arms == a).to_numpy()].sum()),
              "folds_with_own_level": sum(str(a) in levels for levels in used.values())} for a in arms.value_counts().index]
    return {"n": len(pred), "events": int(y.sum()), "models": aucs, "folds": folds, "min_arm": min_arm, "seed": seed,
            "difference": {"estimate": float(d["delta"]), "lo": float(d["delta_lo"]), "hi": float(d["delta_hi"]), "p": float(d["p"])},
            "missing_arm": int((arms == NOT_RECORDED).sum()), "excluded": excluded, "arms": table}


def main(argv: Sequence[str] | None = None) -> int:
    from mribreast.artifacts import write_json_atomic

    p = argparse.ArgumentParser(description="I-SPY2 treatment arm added to the receptor baseline (CPU, side analysis)")
    p.add_argument("--clinical_file", required=True, type=Path, help="ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx (or CSV)")
    p.add_argument("--out", required=True, type=Path, help="JSON file (aggregates only)")
    p.add_argument("--min_arm", type=int, default=MIN_ARM)
    a = p.parse_args(argv)
    result = analyse(a.clinical_file, min_arm=a.min_arm)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(a.out, result)
    d = result["difference"]
    print(f"T0+arm - T0: {d['estimate']:.3f} ({d['lo']:.3f}, {d['hi']:.3f}), {result['n']} patients -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
