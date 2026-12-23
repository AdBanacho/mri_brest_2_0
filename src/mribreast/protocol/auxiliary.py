"""Leakage guard of the multi-task labels (pooled design section 4, "label masking").

The composition root loads the labels of every development patient for the extra heads
(:class:`mribreast.contracts.AuxiliaryTable`). This module is the only place that hands them on: per outer fold it
selects the rows a trainer may fit on. Labels of calibration, selection, threshold and outer_eval patients, of the
held-out collection and of external_test patients are never part of the result, for any head.
"""

from __future__ import annotations

import pandas as pd

from mribreast.contracts import (AUX_ONLY, COHORT_ROLE, COLLECTION_GROUP, FOLD, PATIENT_ID, ROLE, STUDY_ID,
                                 AuxiliaryTable, target_column)
from mribreast.protocol import splits
from mribreast.protocol.manifests import text_fingerprint


class AuxiliaryLeakageError(RuntimeError):
    """An auxiliary row belongs to a patient that must not influence this fold's fit."""


def auxiliary_fit_rows(table: AuxiliaryTable, plan: pd.DataFrame, cohort: pd.DataFrame, fold: int) -> pd.DataFrame:
    """Auxiliary rows usable for fitting ``fold``: the fold's ``fit`` studies (``aux_only=False``) and studies whose
    patient has no main-target label at all (``aux_only=True``), outside the fold's held-out collection group and, with
    ``loco_train_groups``, inside the training groups.

    A patient of the cohort in any other role is left out even if another of its studies is not in the plan."""
    part = plan[plan[FOLD] == fold]
    fit = part[part[ROLE] == "fit"]
    fit_studies = set(fit[STUDY_ID].astype(str))
    held_groups = set(splits.held_out_groups(part).values())
    frame = table.frame
    in_fit = frame[STUDY_ID].astype(str).isin(fit_studies)
    in_cohort = frame[PATIENT_ID].astype(str).isin(set(cohort[PATIENT_ID].astype(str)))
    held = frame[COLLECTION_GROUP].astype(str).isin(held_groups)
    allowed = _in_train_groups(frame, part)
    out = frame[in_fit | (~in_cohort & ~held & allowed)].copy()
    out[AUX_ONLY] = ~in_fit[out.index]
    out = out.reset_index(drop=True)
    check_auxiliary_rows(out, part, cohort)
    return out


def _in_train_groups(rows: pd.DataFrame, part: pd.DataFrame) -> pd.Series:
    """Rows of the training groups of a restricted leave_collection_out plan (every row without a restriction)."""
    groups = splits.train_groups_of(part)
    return rows[COLLECTION_GROUP].astype(str).isin(groups) if groups else pd.Series(True, index=rows.index)


def check_auxiliary_rows(rows: pd.DataFrame, part: pd.DataFrame, cohort: pd.DataFrame) -> None:
    """Independent re-check on the final rows; ``part`` = the plan rows of one fold."""
    other = set(part.loc[part[ROLE] != "fit", PATIENT_ID].astype(str))
    fit = set(part.loc[part[ROLE] == "fit", PATIENT_ID].astype(str))
    patients = rows[PATIENT_ID].astype(str)
    problems = sorted(set(patients) & other)
    problems += sorted(set(patients[~rows[AUX_ONLY]]) - fit)
    problems += sorted(set(patients[rows[AUX_ONLY]]) & set(cohort[PATIENT_ID].astype(str)))
    if COHORT_ROLE in rows.columns:
        problems += sorted(set(patients[rows[COHORT_ROLE].astype(str) != "development"]))
    held_groups = set(splits.held_out_groups(part).values())
    problems += sorted(set(patients[rows[COLLECTION_GROUP].astype(str).isin(held_groups)]))
    problems += sorted(set(patients[~_in_train_groups(rows, part)]))
    if problems:
        raise AuxiliaryLeakageError(f"auxiliary labels of patients outside the fit role: {problems[:5]}")


def auxiliary_fingerprint(table: AuxiliaryTable) -> str:
    """Content hash of the extra labels (study id + one column per target), recorded in the train manifest."""
    columns = [STUDY_ID, *(target_column(t) for t in table.targets)]
    ordered = table.frame[columns].sort_values(STUDY_ID, kind="stable")
    return text_fingerprint(ordered.to_csv(index=False, lineterminator="\n"))


def auxiliary_summary(rows: pd.DataFrame, targets: tuple[str, ...]) -> dict[str, object]:
    return {"rows": int(len(rows)), "aux_only_rows": int(rows[AUX_ONLY].sum()),
            "labelled": {t: int(rows[target_column(t)].notna().sum()) for t in targets}}


__all__ = ["AuxiliaryLeakageError", "auxiliary_fingerprint", "auxiliary_fit_rows", "auxiliary_summary",
           "check_auxiliary_rows"]
