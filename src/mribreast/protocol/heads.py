"""Evaluating an extra head of a multi-task training (``eval_head``, docs/protocol.md section 1.8).

One network carries a head per target; its checkpoint is selected on the main target. For another head only the labels
change, and with them the patients: some have the head's label and no main label. Those patients are not in the split
plan, and most of them trained the shared network (``aux_only`` rows of :mod:`.auxiliary`). This module decides, per
fold, which labelled rows of the head may play which role:

=============  ==========================================================================================
outer          leave_collection_out: every labelled development row of the held-out collection group, with or without
               a main label (the group is never in the fold's fit or auxiliary rows). final: every labelled
               external_test row. per_run: patients in the fold's ``outer_eval`` role only; a patient without a main
               label trained every fold's network and is never evaluated (audited)
threshold      patients in the threshold roles of the plan
selection      patients in the selection roles (early stopping of a tabular partner that needs it)
fit            the rows whose label entered the head's loss: fit patients and ``aux_only`` patients
=============  ==========================================================================================

:func:`check_head_fold` repeats the exclusion on the final rows, by patient and for the labels of every head."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mribreast.contracts import (COHORT_ROLE, COLLECTION_GROUP, LABEL, PATIENT_ID, ROLE, STUDY_ID, AuxiliaryTable,
                                 BranchTrainer, CohortTable, target_column)
from mribreast.protocol import splits
from mribreast.protocol.auxiliary import AuxiliaryLeakageError, auxiliary_fit_rows

TRAINED_EVERY_FOLD = "no label for the main target: its other labels trained every fold's network"


@dataclass(frozen=True)
class HeadInputs:
    """What the composition root supplies to evaluate head ``target`` of a multi-task training."""
    target: str
    cohort: CohortTable              # rows labelled for the head, with the predictors its policy allows
    auxiliary: AuxiliaryTable        # the extra labels the training used (recomputed; checked by fingerprint)
    tabular: BranchTrainer | None    # partner model (T0 / AGE) for the head's target, fitted here


@dataclass
class HeadFold:
    fit: pd.DataFrame
    selection: pd.DataFrame
    threshold: pd.DataFrame
    outer: pd.DataFrame
    without_main_label: int = 0      # evaluated studies whose patient has no main label
    trained: set[str] = field(default_factory=set)       # every patient that trained this fold's network


def head_fold(inputs: HeadInputs, frame: pd.DataFrame, plan: pd.DataFrame, main: pd.DataFrame, fold: int, mode: str
              ) -> HeadFold:
    """Rows of ``frame`` (the head's prepared cohort) per role of ``fold``; ``main`` = the main target's cohort."""
    part = plan[plan["fold"] == fold]
    roles = part.drop_duplicates([PATIENT_ID, ROLE]).set_index(PATIENT_ID)[ROLE]
    if roles.index.duplicated().any():
        raise AuxiliaryLeakageError(f"fold {fold}: a patient has several roles")
    trained_rows = auxiliary_fit_rows(inputs.auxiliary, plan, main, fold)
    patient = frame[PATIENT_ID].astype(str)
    role = patient.map(roles)
    development = (frame[COHORT_ROLE].astype(str) == "development" if COHORT_ROLE in frame
                   else pd.Series(True, index=frame.index))
    if splits.is_final_plan(plan):
        outer = ~development
    elif splits.is_loco_plan(plan):
        outer = development & (frame[COLLECTION_GROUP].astype(str) == splits.held_out_groups(plan)[fold])
    else:
        outer = role == "outer_eval"
    labelled = trained_rows[trained_rows[target_column(inputs.target)].notna()].set_index(STUDY_ID)
    fit = frame[STUDY_ID].isin(labelled.index)
    if int(fit.sum()) != len(labelled) or not np.array_equal(
            frame.loc[fit, LABEL].to_numpy(dtype=float),
            labelled.loc[frame.loc[fit, STUDY_ID], target_column(inputs.target)].to_numpy(dtype=float)):
        raise AuxiliaryLeakageError(f"fold {fold}: the {inputs.target} labels of the cohort and of the training differ")

    def rows(mask: pd.Series) -> pd.DataFrame:
        return frame[mask].reset_index(drop=True)

    out = HeadFold(fit=rows(fit), selection=rows(role.isin(splits.selection_roles(mode))),
                   threshold=rows(role.isin(splits.threshold_roles(mode))), outer=rows(outer),
                   without_main_label=int((outer & ~patient.isin(set(main[PATIENT_ID].astype(str)))).sum()),
                   trained=set(trained_rows[PATIENT_ID].astype(str))
                   | set(part.loc[part[ROLE] == "fit", PATIENT_ID].astype(str)))
    check_head_fold(out, part)
    return out


def check_head_fold(rows: HeadFold, part: pd.DataFrame) -> None:
    """No patient that trained the network (any head) or the checkpoint choice is evaluated or tunes a threshold; the
    threshold patients are not evaluated. ``part`` = the plan rows of the fold."""
    def patients(frame: pd.DataFrame) -> set[str]:
        return set(frame[PATIENT_ID].astype(str))

    outer, threshold = patients(rows.outer), patients(rows.threshold)
    inner = set(part.loc[part[ROLE] != "outer_eval", PATIENT_ID].astype(str))
    problems = {"evaluated patients that trained a head": outer & rows.trained,
                "evaluated patients in an inner role": outer & inner,
                "threshold patients that trained a head": threshold & rows.trained,
                "evaluated patients that tune thresholds": outer & threshold,
                "partner model fitted on held-out patients": patients(rows.fit) & (outer | threshold)}
    found = {k: sorted(v)[:3] for k, v in problems.items() if v}
    if found:
        raise AuxiliaryLeakageError(f"head evaluation: {found}")


def never_evaluated(frame: pd.DataFrame, plan: pd.DataFrame, main: pd.DataFrame) -> pd.DataFrame:
    """Labelled development studies of the head that no fold may evaluate (internal CV: patients without main label)."""
    if splits.is_final_plan(plan) or splits.is_loco_plan(plan):
        return frame.iloc[:0]
    return frame[~frame[PATIENT_ID].astype(str).isin(set(main[PATIENT_ID].astype(str)))]


__all__ = ["HeadFold", "HeadInputs", "TRAINED_EVERY_FOLD", "check_head_fold", "head_fold", "never_evaluated"]
