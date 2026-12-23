"""Patient-grouped split plan: outer StratifiedGroupKFold + inner fit/calibration split.

Compatibility guarantees (see docs/protocol.md):

* :func:`make_inner_calibration_split` is a verbatim port of the legacy
  ``mriBreastDuke/threshold_tuning.py::make_inner_calibration_split`` and returns
  bit-identical indices for identical inputs.
* :func:`make_split_plan` reproduces the legacy fold loop
  (``n_fold_cv_run.py::run_5fold_cv`` and
  ``validate_configurable_imaging_features_fusion.py::run_validation``):
  ``StratifiedGroupKFold(n_splits=num_folds, shuffle=True, random_state=seed)``
  over the cohort rows in their given order, grouped by ``patient_id``; the
  inner split of fold ``k`` uses ``random_state = seed + k`` on the outer-train
  rows (kept in cohort order).

The plan is a long table (one row per (fold, study)) with columns
:data:`SPLIT_COLUMNS`. It is frozen on disk (``split_manifest.csv``) and its
content hash (:func:`split_hash`) identifies it in every manifest.

``split_scheme=master`` (opt-in, multi-target design section 3.1): the outer fold of
each patient comes from the cohort column ``master_fold`` (one table of every workbook
patient, :func:`make_master_table`), so every target of a patient uses the same fold;
the inner split stays per run, exactly as above.

``split_scheme=leave_collection_out`` (pooled design section 5.1, task P4): one outer fold per development
``collection_group`` (sorted by name, so DUKE=1, ISPY2=2, UCSF_SAGITTAL=3 for the full pooled cohort); the held-out
group is ``outer_eval`` only. Inside the other groups the inner split is patient-grouped StratifiedGroupKFold
stratified by ``collection`` x label (:func:`make_inner_stratified_split`). ``cohort_role=external_test`` rows (TCGA)
are never in the plan. LOCO plans carry the extra columns :data:`LOCO_COLUMNS`, so the collection assignment is part
of the split hash; plans of the other schemes keep exactly :data:`SPLIT_COLUMNS` (their hashes are unchanged).
``loco_train_groups`` (task P5c) keeps the held-out groups but trains on the named groups only; such plans also carry
:data:`TRAIN_GROUPS`.

``split_scheme=final`` (task P5): one fold. Every ``cohort_role=development`` patient goes to fit / calibration (/
selection / threshold) with the same collection x label stratified inner split as leave_collection_out; ``outer_eval``
is exactly the ``cohort_role=external_test`` rows (TCGA). Its plans carry :data:`FINAL_COLUMNS`, so the role of every
row is part of the split hash and is checked against the cohort whenever the plan is loaded.
"""

from __future__ import annotations

import hashlib
import io
import warnings
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from mribreast.artifacts import write_text_atomic
from mribreast.contracts import (COHORT_ROLE, COLLECTION, COLLECTION_GROUP, FOLD, LABEL, PATIENT_ID, ROLE, ROLES,
                                 STUDY_ID)

SPLIT_META_COLUMNS = ("requested_inner_folds", "effective_inner_folds", "outer_seed", "inner_seed")
SPLIT_COLUMNS = (FOLD, PATIENT_ID, STUDY_ID, LABEL, ROLE) + SPLIT_META_COLUMNS
SELECTION_SPLITS = ("shared", "separate", "outer")
LEAVE_COLLECTION_OUT = "leave_collection_out"
FINAL_SPLIT = "final"
SPLIT_SCHEMES = ("per_run", "master", LEAVE_COLLECTION_OUT, FINAL_SPLIT)
#: plan column naming the held-out collection group of each fold (leave_collection_out only)
HELD_OUT_GROUP = "held_out_group"
#: extra plan columns written only by leave_collection_out (collection assignment enters the split hash)
LOCO_COLUMNS = (COLLECTION, COLLECTION_GROUP, HELD_OUT_GROUP)
#: extra plan columns of split_scheme=final (cohort_role marks the plan and which rows are external_test)
FINAL_COLUMNS = LOCO_COLUMNS + (COHORT_ROLE,)
#: plan column of leave_collection_out runs restricted to some training groups (``loco_train_groups``, "+"-joined)
TRAIN_GROUPS = "loco_train_groups"
#: every optional text column of a plan
_TEXT_COLUMNS = FINAL_COLUMNS + (TRAIN_GROUPS,)
#: Offset added to ``seed + fold`` for the second (selection/threshold) split in ``separate`` mode.
SEPARATE_SEED_OFFSET = 1000
#: Cohort column with the master-split outer fold (split_scheme=master).
MASTER_FOLD = "master_fold"
#: Strata with fewer patients than folds are pooled under this name before StratifiedKFold.
RARE_STRATUM = "rare"
#: Role order inside one fold of the written manifest.
_ROLE_ORDER = {role: index for index, role in enumerate(("fit", "calibration", "selection", "threshold", "outer_eval"))}


class SplitError(ValueError):
    """The cohort cannot be split under the requested protocol, or a plan is invalid."""


# --------------------------------------------------------------------------- legacy port
def make_inner_calibration_split(labels, groups=None, requested_folds=5, random_state=42):
    """Split outer-training rows into fit and calibration indices (legacy, bit-identical).

    The first deterministic fold is held out. With ``groups`` no group crosses
    the split. Returns ``(fit_indices, calibration_indices, effective_folds)``
    where ``effective_folds = min(requested_folds, smallest #groups per class)``.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("labels must be a non-empty one-dimensional array.")
    if requested_folds < 2:
        raise ValueError("requested_folds must be at least 2.")

    classes = np.unique(labels)
    if classes.size < 2:
        raise ValueError("Inner calibration requires at least two classes.")

    placeholder = np.zeros(labels.size, dtype=np.uint8)
    if groups is None:
        class_counts = np.array([np.sum(labels == value) for value in classes])
        effective_folds = min(int(requested_folds), int(class_counts.min()))
        if effective_folds < 2:
            raise ValueError("Every class needs at least two rows for inner calibration.")
        splitter = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_state)
        fit_indices, calibration_indices = next(splitter.split(placeholder, labels))
    else:
        groups = np.asarray(groups)
        if groups.shape != labels.shape:
            raise ValueError("groups must align with labels.")
        if pd.isna(groups).any():
            raise ValueError("groups cannot contain missing values.")

        group_labels = pd.DataFrame({"group": groups, "label": labels})
        labels_per_group = group_labels.groupby("group", sort=False)["label"].nunique()
        if (labels_per_group > 1).any():
            raise ValueError("Each group must have exactly one label.")
        unique_groups = group_labels.drop_duplicates()
        groups_per_class = np.array(
            [unique_groups.loc[unique_groups["label"] == value, "group"].nunique() for value in classes]
        )
        effective_folds = min(int(requested_folds), int(groups_per_class.min()))
        if effective_folds < 2:
            raise ValueError("Every class needs at least two patient groups for inner calibration.")
        splitter = StratifiedGroupKFold(n_splits=effective_folds, shuffle=True, random_state=random_state)
        fit_indices, calibration_indices = next(splitter.split(placeholder, labels, groups))
        overlap = set(groups[fit_indices]).intersection(groups[calibration_indices])
        if overlap:
            raise RuntimeError("Patient-group leakage detected in inner calibration.")

    for name, indices in (("fit", fit_indices), ("calibration", calibration_indices)):
        present_classes = np.unique(labels[indices])
        if not np.array_equal(present_classes, classes):
            raise ValueError(
                f"The inner {name} split is missing a class: "
                f"received {present_classes.tolist()}, expected {classes.tolist()}."
            )

    return fit_indices, calibration_indices, effective_folds


def make_inner_stratified_split(labels, strata, groups, requested_folds=5, random_state=42):
    """Patient-grouped fit/calibration split stratified by ``strata`` x label (leave_collection_out inner split).

    Same contract as :func:`make_inner_calibration_split` (first deterministic fold held out, ``effective_folds =
    min(requested_folds, smallest #patients per class)``, every class on both sides, no patient on both sides).
    Every patient has one label and one stratum (its collection), so the split is made on the patients themselves
    (first-appearance order): ``StratifiedKFold(effective_folds, shuffle=True, random_state)`` over the composite
    ``<stratum>|<label>``, then mapped back to rows. This is exact per stratum, which sklearn's greedy
    StratifiedGroupKFold is not when every group has one class. Strata with fewer patients than folds are pooled per
    label (``rare|<label>``).
    """
    labels = np.asarray(labels)
    strata = np.asarray(strata).astype(str)
    groups = np.asarray(groups).astype(str)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("labels must be a non-empty one-dimensional array.")
    if strata.shape != labels.shape or groups.shape != labels.shape:
        raise ValueError("strata and groups must align with labels.")
    if requested_folds < 2:
        raise ValueError("requested_folds must be at least 2.")
    classes = np.unique(labels)
    if classes.size < 2:
        raise ValueError("Inner calibration requires at least two classes.")
    rows = pd.DataFrame({"group": groups, "label": labels, "stratum": strata})
    per_group = rows.groupby("group", sort=False).nunique()
    if (per_group["label"] > 1).any():
        raise ValueError("Each group must have exactly one label.")
    if (per_group["stratum"] > 1).any():
        raise ValueError("Each group must have exactly one stratum.")
    patients = rows.drop_duplicates("group").reset_index(drop=True)
    groups_per_class = np.array([(patients["label"] == v).sum() for v in classes])
    effective_folds = min(int(requested_folds), int(groups_per_class.min()))
    if effective_folds < 2:
        raise ValueError("Every class needs at least two patient groups for inner calibration.")
    key = patients["stratum"] + "|" + patients["label"].astype(str)
    counts = key.value_counts()
    rare = key.map(counts) < effective_folds
    key = key.where(~rare, "rare|" + patients["label"].astype(str))
    splitter = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_state)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)   # a pooled rare stratum may still be smaller than the folds
        _, cal_patients = next(splitter.split(np.zeros(len(patients)), key.to_numpy()))
    is_cal = np.isin(groups, patients.loc[cal_patients, "group"].to_numpy())
    fit_indices, calibration_indices = np.flatnonzero(~is_cal), np.flatnonzero(is_cal)
    for name, indices in (("fit", fit_indices), ("calibration", calibration_indices)):
        present = np.unique(labels[indices])
        if not np.array_equal(present, classes):
            raise ValueError(f"The inner {name} split is missing a class: received {present.tolist()}, "
                             f"expected {classes.tolist()}.")
    return fit_indices, calibration_indices, effective_folds


# --------------------------------------------------------------------------- plan
def _check_cohort(frame: pd.DataFrame, num_folds: int) -> np.ndarray:
    missing = [c for c in (PATIENT_ID, STUDY_ID, LABEL) if c not in frame.columns]
    if missing:
        raise SplitError(f"cohort frame is missing columns {missing}")
    if len(frame) == 0:
        raise SplitError("cohort frame is empty")
    for column in (PATIENT_ID, STUDY_ID, LABEL):
        if frame[column].isna().any():
            raise SplitError(f"cohort column {column!r} contains missing values")
    if frame[STUDY_ID].astype(str).duplicated().any():
        dup = frame.loc[frame[STUDY_ID].astype(str).duplicated(), STUDY_ID].astype(str).tolist()[:5]
        raise SplitError(f"duplicate study_id values in cohort: {dup}")
    labels = frame[LABEL].to_numpy()
    integer = labels.astype(np.int64)
    if not np.array_equal(labels, integer):
        raise SplitError("labels must be integers 0..C-1")
    classes = np.unique(integer)
    if classes.size < 2 or not np.array_equal(classes, np.arange(classes.size)):
        raise SplitError(f"labels must be contiguous 0..C-1 with >= 2 classes, got {classes.tolist()}")
    per_patient = frame.groupby(frame[PATIENT_ID].astype(str), sort=False)[LABEL].nunique()
    if (per_patient > 1).any():
        raise SplitError(f"patients with more than one label: {per_patient[per_patient > 1].index.tolist()[:5]}")
    groups_per_class = (frame.assign(_p=frame[PATIENT_ID].astype(str))[["_p", LABEL]].drop_duplicates()
                        .groupby(LABEL)["_p"].nunique().reindex(classes, fill_value=0).to_numpy())
    if np.any(groups_per_class < num_folds):
        raise SplitError(f"every class needs >= num_folds distinct patients; counts={groups_per_class.tolist()}, "
                         f"num_folds={num_folds}")
    return integer


def make_split_plan(frame: pd.DataFrame, cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Build the frozen split plan (architecture §4) for ``frame`` (one row per study).

    Uses ``cfg`` keys ``num_folds``, ``threshold_calibration_folds``, ``seed``,
    ``selection_split``, ``split_scheme``. Row order of ``frame`` matters (legacy splitters are
    order dependent); grouping is always by ``patient_id`` so that every study,
    phase, slice and variant of one person stays on one side of every split.
    ``split_scheme=leave_collection_out`` ignores ``num_folds`` (one fold per collection group) and splits only the
    ``cohort_role=development`` rows.
    """
    num_folds = int(cfg["num_folds"])
    requested = int(cfg["threshold_calibration_folds"])
    seed = int(cfg["seed"])
    mode = cfg.get("selection_split", "shared")
    scheme = cfg.get("split_scheme", "per_run")
    if mode not in SELECTION_SPLITS:
        raise SplitError(f"unknown selection_split {mode!r}")
    if scheme not in SPLIT_SCHEMES:
        raise SplitError(f"unknown split_scheme {scheme!r}")
    loco = scheme == LEAVE_COLLECTION_OUT
    final = scheme == FINAL_SPLIT
    if (loco or final) and mode == "outer":
        raise SplitError("selection_split=outer would select checkpoints and thresholds on the held-out collection; "
                         f"{scheme} needs shared or separate")
    train_groups = tuple(sorted(cfg.get(TRAIN_GROUPS) or ()))
    if train_groups and not loco:
        raise SplitError(f"{TRAIN_GROUPS} needs split_scheme={LEAVE_COLLECTION_OUT}")
    if num_folds < 2 and not (loco or final):
        raise SplitError("num_folds must be at least 2")
    original = frame
    if loco:
        frame = development_rows(frame)
    if final:
        frame = _final_rows(frame)
    frame = frame.reset_index(drop=True)
    labels = _check_cohort(frame, 2 if (loco or final) else num_folds)
    groups = frame[PATIENT_ID].astype(str).to_numpy()
    studies = frame[STUDY_ID].astype(str).to_numpy()

    strata = None
    held_out: list[str] = []
    if scheme == "master":
        outer_splits = _master_outer_splits(frame, num_folds)
    elif scheme == "per_run":
        outer_splits = StratifiedGroupKFold(n_splits=num_folds, shuffle=True, random_state=seed).split(
            frame, labels, groups)
    elif final:
        external = frame[COHORT_ROLE].astype(str).to_numpy() == "external_test"
        held_out = ["+".join(sorted(set(frame.loc[external, COLLECTION_GROUP].astype(str))))]
        outer_splits = [(np.flatnonzero(~external), np.flatnonzero(external))]
        strata = _collection_values(frame)
    else:
        held_out, outer_splits = _loco_outer_splits(frame, train_groups)
        strata = _collection_values(frame)

    def inner(idx: np.ndarray, folds: int, random_state: int):
        if strata is None:
            return make_inner_calibration_split(labels[idx], groups=groups[idx], requested_folds=folds,
                                                random_state=random_state)
        return make_inner_stratified_split(labels[idx], strata[idx], groups[idx], requested_folds=folds,
                                           random_state=random_state)

    parts: list[pd.DataFrame] = []
    for fold, (train_idx, eval_idx) in enumerate(outer_splits, start=1):
        roles: list[tuple[str, np.ndarray]] = []
        inner_seed = seed + fold
        if mode == "outer":
            roles.append(("fit", train_idx))
            req, eff, inner_seed = 0, 0, -1
        else:
            try:
                fit_local, cal_local, eff = inner(train_idx, requested, inner_seed)
            except ValueError as exc:
                raise SplitError(f"fold {fold}: inner fit/calibration split failed: {exc}") from exc
            req = requested
            fit_idx, cal_idx = train_idx[fit_local], train_idx[cal_local]
            roles.append(("fit", fit_idx))
            if mode == "shared":
                roles.append(("calibration", cal_idx))
            else:
                try:
                    sel_local, thr_local, _ = inner(cal_idx, 2, inner_seed + SEPARATE_SEED_OFFSET)
                except ValueError as exc:
                    raise SplitError(
                        f"fold {fold}: selection_split=separate needs >= 2 calibration patients per class "
                        f"to split selection/threshold ({exc}); lower threshold_calibration_folds or use shared"
                    ) from exc
                roles.append(("selection", cal_idx[sel_local]))
                roles.append(("threshold", cal_idx[thr_local]))
        roles.append(("outer_eval", eval_idx))
        for role, idx in roles:
            part = pd.DataFrame({
                FOLD: fold, PATIENT_ID: groups[idx], STUDY_ID: studies[idx], LABEL: labels[idx], ROLE: role,
                "requested_inner_folds": req, "effective_inner_folds": eff, "outer_seed": seed,
                "inner_seed": inner_seed,
            })
            if loco or final:
                part[COLLECTION] = strata[idx]
                part[COLLECTION_GROUP] = frame[COLLECTION_GROUP].astype(str).to_numpy()[idx]
                part[HELD_OUT_GROUP] = held_out[fold - 1]
            if train_groups:
                part[TRAIN_GROUPS] = "+".join(train_groups)
            if final:
                part[COHORT_ROLE] = frame[COHORT_ROLE].astype(str).to_numpy()[idx]
            parts.append(part)
    plan = pd.concat(parts, ignore_index=True)[plan_columns(loco, final, bool(train_groups))]
    validate_split_plan(plan, original)
    return plan


# --------------------------------------------------------------------------- leave collection out
def development_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows a split may use: ``cohort_role=development`` (all rows when the column is absent)."""
    if COHORT_ROLE not in frame.columns:
        return frame
    return frame[frame[COHORT_ROLE].astype(str) == "development"]


def plan_columns(loco: bool, final: bool = False, restricted: bool = False) -> list[str]:
    return list(SPLIT_COLUMNS) + (list(FINAL_COLUMNS) if final else list(LOCO_COLUMNS) if loco else []) + (
        [TRAIN_GROUPS] if restricted else [])


def columns_of(plan: pd.DataFrame) -> list[str]:
    """Canonical columns of an existing plan (decided by the extra columns it carries)."""
    return plan_columns(is_loco_plan(plan), is_final_plan(plan), TRAIN_GROUPS in plan.columns)


def is_loco_plan(plan: pd.DataFrame) -> bool:
    """The plan names a held-out collection group per fold (leave_collection_out, and final)."""
    return all(c in plan.columns for c in LOCO_COLUMNS)


def is_final_plan(plan: pd.DataFrame) -> bool:
    return all(c in plan.columns for c in FINAL_COLUMNS)


def _final_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Development + external_test rows, checked for split_scheme=final."""
    lacking = [c for c in (COHORT_ROLE, COLLECTION_GROUP) if c not in frame.columns]
    if lacking:
        raise SplitError(f"split_scheme={FINAL_SPLIT} needs the cohort columns {lacking} (cohort_profile=pooled)")
    roles = frame[COHORT_ROLE].astype(str)
    unknown = sorted(set(roles) - {"development", "external_test"})
    if unknown:
        raise SplitError(f"split_scheme={FINAL_SPLIT}: unknown cohort roles {unknown}")
    if set(roles) != {"development", "external_test"}:
        raise SplitError(f"split_scheme={FINAL_SPLIT} needs labelled development and external_test (TCGA) studies")
    if (frame.assign(_r=roles).groupby(frame[PATIENT_ID].astype(str))["_r"].nunique() > 1).any():
        raise SplitError("a patient is both development and external_test")
    if set(frame.loc[roles == "development", COLLECTION_GROUP].astype(str)) & set(
            frame.loc[roles == "external_test", COLLECTION_GROUP].astype(str)):
        raise SplitError("a collection group is both development and external_test")
    return frame


def _validate_final(plan: pd.DataFrame, frame: pd.DataFrame | None) -> None:
    """outer_eval = exactly the external_test rows; no external_test row in any training role; roles = cohort roles."""
    if fold_numbers(plan) != [1]:
        raise SplitError(f"split_scheme={FINAL_SPLIT} has one fold, got {fold_numbers(plan)}")
    external = plan[COHORT_ROLE].astype(str) == "external_test"
    wrong = plan[external != (plan[ROLE] == "outer_eval")]
    if len(wrong):
        raise SplitError("external_test rows must be outer_eval and only outer_eval: "
                         f"{wrong[[STUDY_ID, ROLE, COHORT_ROLE]].head(5).to_dict('records')}")
    if plan[HELD_OUT_GROUP].astype(str).nunique() != 1:
        raise SplitError("split_scheme=final: several held_out_group values")
    if set(plan.loc[external, COLLECTION_GROUP].astype(str)) & set(plan.loc[~external, COLLECTION_GROUP].astype(str)):
        raise SplitError("a collection group is both development and external_test")
    if frame is not None:
        lacking = [c for c in (COHORT_ROLE, COLLECTION_GROUP) if c not in frame.columns]
        if lacking:
            raise SplitError(f"cohort lacks the columns {lacking} of a split_scheme=final plan")
        cohort = frame.assign(_s=frame[STUDY_ID].astype(str)).drop_duplicates("_s").set_index("_s")
        missing = sorted(set(plan[STUDY_ID].astype(str)) - set(cohort.index))
        if missing:
            raise SplitError(f"split plan studies not in the cohort: {missing[:5]}")
        joined = cohort.loc[plan[STUDY_ID].astype(str)]
        for column in (COHORT_ROLE, COLLECTION_GROUP):
            if not np.array_equal(joined[column].astype(str).to_numpy(), plan[column].astype(str).to_numpy()):
                raise SplitError(f"split plan {column} values differ from the cohort")
        if not np.array_equal(_collection_values(joined), plan[COLLECTION].astype(str).to_numpy()):
            raise SplitError("split plan collections differ from the cohort (collection assignment changed)")


def _collection_values(frame: pd.DataFrame) -> np.ndarray:
    """Per-row collection (``collection``, else ``collection_group``): the stratum of the LOCO inner split."""
    column = COLLECTION if COLLECTION in frame.columns else COLLECTION_GROUP
    return frame[column].astype(str).to_numpy()


def collection_groups(frame: pd.DataFrame) -> list[str]:
    """Sorted development collection groups of ``frame`` = the leave_collection_out folds 1..K in order."""
    if COLLECTION_GROUP not in frame.columns:
        raise SplitError(f"split_scheme={LEAVE_COLLECTION_OUT} needs the cohort column {COLLECTION_GROUP!r} "
                         "(cohort_profile=pooled)")
    dev = development_rows(frame)
    if dev[COLLECTION_GROUP].isna().any():
        raise SplitError(f"split_scheme={LEAVE_COLLECTION_OUT}: some studies have no {COLLECTION_GROUP}")
    return sorted(dev[COLLECTION_GROUP].astype(str).unique())


def _held_out_names(groups: Iterable[str], train_groups: Iterable[str]) -> list[str]:
    """Held-out groups (= folds, sorted): every group for which a training group other than itself is left."""
    training = set(train_groups)
    return [g for g in sorted(groups) if not training or training - {g}]


def train_groups_of(plan: pd.DataFrame) -> tuple[str, ...]:
    """``loco_train_groups`` of a restricted leave_collection_out plan, else ``()`` (no restriction)."""
    if TRAIN_GROUPS not in plan.columns:
        return ()
    values = plan[TRAIN_GROUPS].astype(str).unique()
    if len(values) != 1 or not values[0]:
        raise SplitError(f"split plan has several or empty {TRAIN_GROUPS} values {values.tolist()[:3]}")
    return tuple(values[0].split("+"))


def expected_fold_numbers(cfg: Mapping[str, Any], frame: pd.DataFrame) -> list[int]:
    """Fold numbers a plan for ``cfg`` must have: 1..num_folds, or 1..#collection groups for leave_collection_out."""
    if cfg.get("split_scheme", "per_run") == LEAVE_COLLECTION_OUT:
        return list(range(1, len(_held_out_names(collection_groups(frame), cfg.get(TRAIN_GROUPS) or ())) + 1))
    if cfg.get("split_scheme", "per_run") == FINAL_SPLIT:
        return [1]
    return list(range(1, int(cfg["num_folds"]) + 1))


def _loco_outer_splits(frame: pd.DataFrame, train_groups: tuple[str, ...] = ()
                       ) -> tuple[list[str], list[tuple[np.ndarray, np.ndarray]]]:
    names = collection_groups(frame)
    if len(names) < 2:
        raise SplitError(f"split_scheme={LEAVE_COLLECTION_OUT} needs >= 2 development collection groups, got {names}")
    values = frame[COLLECTION_GROUP].astype(str).to_numpy()
    per_patient = pd.Series(values).groupby(frame[PATIENT_ID].astype(str).to_numpy()).nunique()
    if (per_patient > 1).any():
        raise SplitError(f"patients in several collection groups: {per_patient[per_patient > 1].index.tolist()[:5]}")
    absent = sorted(set(train_groups) - set(names))
    if absent:
        raise SplitError(f"{TRAIN_GROUPS} {absent} have no labelled development study (groups {names})")
    trains = np.isin(values, train_groups) if train_groups else np.ones(len(values), dtype=bool)
    held = _held_out_names(names, train_groups)
    return held, [(np.flatnonzero(trains & (values != name)), np.flatnonzero(values == name)) for name in held]


def held_out_groups(plan: pd.DataFrame) -> dict[int, str]:
    """``{fold: held-out collection group}`` of a leave_collection_out plan (empty for other schemes)."""
    if not is_loco_plan(plan):
        return {}
    return {int(f): str(g) for f, g in plan.drop_duplicates(FOLD)[[FOLD, HELD_OUT_GROUP]].itertuples(index=False)}


def _validate_loco(plan: pd.DataFrame, frame: pd.DataFrame | None) -> None:
    """Leave-collection-out invariants: one held-out group per fold, present only in outer_eval, never in a training
    role; one collection group per patient; held-out groups distinct across folds; collection columns = cohort."""
    group = plan[COLLECTION_GROUP].astype(str)
    held = plan[HELD_OUT_GROUP].astype(str)
    per_fold = plan.assign(_h=held).groupby(FOLD)["_h"].nunique()
    if (per_fold != 1).any():
        raise SplitError(f"folds {per_fold[per_fold != 1].index.tolist()} have several held_out_group values")
    if (plan.assign(_g=group).groupby(plan[PATIENT_ID].astype(str))["_g"].nunique() > 1).any():
        raise SplitError("a patient is in more than one collection group")
    is_eval = plan[ROLE] == "outer_eval"
    leaked = plan[~is_eval & (group == held)]
    if len(leaked):
        bad = leaked[[FOLD, STUDY_ID, ROLE]].head(5).to_dict("records")
        raise SplitError(f"held-out collection rows in a training role: {bad}")
    wrong = plan[is_eval & (group != held)]
    if len(wrong):
        bad = wrong[[FOLD, STUDY_ID]].head(5).to_dict("records")
        raise SplitError(f"outer_eval rows outside the held-out collection: {bad}")
    train_groups = train_groups_of(plan)
    if train_groups:
        foreign = plan[~is_eval & ~group.isin(train_groups)]
        if len(foreign):
            raise SplitError(f"rows outside {TRAIN_GROUPS}={'+'.join(train_groups)} in a training role: "
                             f"{foreign[[FOLD, STUDY_ID, ROLE]].head(5).to_dict('records')}")
    order = plan.drop_duplicates(FOLD).sort_values(FOLD)[HELD_OUT_GROUP].astype(str).tolist()
    if order != sorted(set(order)):
        raise SplitError(f"held-out groups must be distinct and in sorted order, got {order}")
    if frame is not None and COLLECTION_GROUP in frame.columns:
        dev = development_rows(frame)
        cohort = dev.assign(_s=dev[STUDY_ID].astype(str)).drop_duplicates("_s").set_index("_s")
        missing = sorted(set(plan[STUDY_ID].astype(str)) - set(cohort.index))
        if missing:
            raise SplitError(f"split plan studies not in the development cohort: {missing[:5]}")
        joined = cohort.loc[plan[STUDY_ID].astype(str)]
        if not np.array_equal(joined[COLLECTION_GROUP].astype(str).to_numpy(), group.to_numpy()):
            raise SplitError("split plan collection groups differ from the cohort (collection assignment changed)")
        if not np.array_equal(_collection_values(joined), plan[COLLECTION].astype(str).to_numpy()):
            raise SplitError("split plan collections differ from the cohort (collection assignment changed)")
        expected = _held_out_names(collection_groups(frame), train_groups)
        if order != expected:
            raise SplitError(f"split plan held-out groups {order} != cohort collection groups {expected}")


# --------------------------------------------------------------------------- master split
def make_master_table(strata: pd.DataFrame, *, num_folds: int, seed: int) -> pd.DataFrame:
    """One outer fold per patient for every patient of ``strata`` (``patient_id``, ``stratum``).

    Patients are sorted by id (independent of any cohort's row order), strata smaller than ``num_folds`` are pooled
    (:data:`RARE_STRATUM`), and ``StratifiedKFold(num_folds, shuffle=True, random_state=seed)`` assigns folds 1..K.
    The table depends only on the patients, their strata, ``num_folds`` and ``seed``: never on a target.
    """
    if num_folds < 2:
        raise SplitError("num_folds must be at least 2")
    table = pd.DataFrame({PATIENT_ID: strata[PATIENT_ID].astype(str).to_numpy(),
                          "stratum": strata["stratum"].astype(str).to_numpy()})
    if table[PATIENT_ID].duplicated().any():
        raise SplitError(f"master table: duplicate patients {table.loc[table[PATIENT_ID].duplicated(), PATIENT_ID].tolist()[:5]}")
    if len(table) < num_folds:
        raise SplitError(f"master table: {len(table)} patients for {num_folds} folds")
    table = table.sort_values(PATIENT_ID, kind="mergesort").reset_index(drop=True)
    counts = table["stratum"].value_counts()
    rare = set(counts[counts < num_folds].index)
    table["stratum"] = table["stratum"].where(~table["stratum"].isin(rare), RARE_STRATUM)
    if (table["stratum"] == RARE_STRATUM).sum() and (table["stratum"] == RARE_STRATUM).sum() < num_folds:
        # pooled rare patients still too few: merge them into the largest stratum
        table.loc[table["stratum"] == RARE_STRATUM, "stratum"] = counts.idxmax()
    table[MASTER_FOLD] = 0
    splitter = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    for fold, (_, eval_idx) in enumerate(splitter.split(np.zeros(len(table)), table["stratum"]), start=1):
        table.loc[eval_idx, MASTER_FOLD] = fold
    table[MASTER_FOLD] = table[MASTER_FOLD].astype(np.int64)
    return table[[PATIENT_ID, MASTER_FOLD, "stratum"]]


def master_table_hash(table: pd.DataFrame) -> str:
    """``sha256:<hex>`` of the canonical ``patient_id,master_fold`` CSV."""
    buffer = io.StringIO()
    table[[PATIENT_ID, MASTER_FOLD]].to_csv(buffer, index=False, lineterminator="\n")
    return "sha256:" + hashlib.sha256(buffer.getvalue().encode("utf-8")).hexdigest()


def _master_outer_splits(frame: pd.DataFrame, num_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train, eval) row indices per fold from ``frame[master_fold]`` (cohort order kept inside each part)."""
    if MASTER_FOLD not in frame.columns:
        raise SplitError(f"split_scheme=master needs the cohort column {MASTER_FOLD!r} (set by the cohort source)")
    folds = pd.to_numeric(frame[MASTER_FOLD], errors="coerce")
    if folds.isna().any():
        raise SplitError("split_scheme=master: some studies have no master fold")
    per_patient = frame.assign(_f=folds).groupby(frame[PATIENT_ID].astype(str))["_f"].nunique()
    if (per_patient > 1).any():
        raise SplitError(f"split_scheme=master: patients in several folds {per_patient[per_patient > 1].index.tolist()[:5]}")
    values = folds.astype(int).to_numpy()
    if set(values) - set(range(1, num_folds + 1)):
        raise SplitError(f"split_scheme=master: folds {sorted(set(values))} do not fit num_folds={num_folds}")
    out = []
    for fold in range(1, num_folds + 1):
        eval_idx = np.flatnonzero(values == fold)
        if not len(eval_idx):
            raise SplitError(f"split_scheme=master: outer fold {fold} has no study of this cohort")
        out.append((np.flatnonzero(values != fold), eval_idx))
    return out


# --------------------------------------------------------------------------- validation
def validate_split_plan(plan: pd.DataFrame, frame: pd.DataFrame | None = None, *,
                        check_labels: bool = True) -> None:
    """Raise :class:`SplitError` unless the plan is leakage-free and complete.

    * columns present, roles known, each (fold, study) exactly once;
    * patients disjoint across roles inside each fold;
    * each study is ``outer_eval`` in exactly one fold, outer-eval folds disjoint by patient;
    * every class present in ``fit`` and in each inner held-out role
      (``calibration``/``selection``/``threshold``) - required by threshold tuning;
    * one label per patient;
    * with ``frame``: the plan covers exactly the cohort studies with the same
      patient ids (and the same labels when ``check_labels``); ``cohort_role=external_test`` rows of ``frame``
      are never in a plan (the plan covers exactly the development rows);
    * leave_collection_out plans (:data:`LOCO_COLUMNS` present): see :func:`_validate_loco`; with
      :data:`TRAIN_GROUPS` a fold holds exactly the studies of its held-out group and of the training groups, and a
      group that is the only training group is never evaluated;
    * final plans (:data:`FINAL_COLUMNS` present): outer_eval is exactly the external_test rows and the plan covers
      development and external_test rows (:func:`_validate_final`).
    """
    missing = [c for c in SPLIT_COLUMNS if c not in plan.columns]
    if missing:
        raise SplitError(f"split plan is missing columns {missing}")
    bad_roles = set(plan[ROLE]).difference(ROLES)
    if bad_roles:
        raise SplitError(f"unknown roles {sorted(bad_roles)}")
    pid = plan[PATIENT_ID].astype(str)
    sid = plan[STUDY_ID].astype(str)
    if pd.DataFrame({"f": plan[FOLD], "s": sid}).duplicated().any():
        raise SplitError("a study appears twice in one fold")
    per_patient = plan.groupby(pid)[LABEL].nunique()
    if (per_patient > 1).any():
        raise SplitError(f"patients with more than one label: {per_patient[per_patient > 1].index.tolist()[:5]}")
    classes = np.sort(plan[LABEL].astype(int).unique())
    all_studies = set(sid)
    folds = sorted(plan[FOLD].unique())
    if folds != list(range(1, len(folds) + 1)):
        raise SplitError(f"folds must be 1..K, got {folds}")
    train_groups = train_groups_of(plan) if is_loco_plan(plan) else ()
    group_of = dict(zip(sid, plan[COLLECTION_GROUP].astype(str))) if train_groups else {}
    eval_seen: dict[str, int] = {}
    for fold in folds:
        part = plan[plan[FOLD] == fold]
        wanted = all_studies
        if train_groups:
            used = {*train_groups, str(part[HELD_OUT_GROUP].iloc[0])}
            wanted = {s for s in all_studies if group_of[s] in used}
        if set(part[STUDY_ID].astype(str)) != wanted:
            raise SplitError(f"fold {fold} does not assign every study exactly once")
        role_patients = {role: set(g[PATIENT_ID].astype(str)) for role, g in part.groupby(ROLE)}
        names = sorted(role_patients)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                overlap = role_patients[a] & role_patients[b]
                if overlap:
                    raise SplitError(f"fold {fold}: patients {sorted(overlap)[:5]} in both {a} and {b}")
        if "fit" not in role_patients or "outer_eval" not in role_patients:
            raise SplitError(f"fold {fold} needs fit and outer_eval roles")
        for role in ("fit", "calibration", "selection", "threshold"):
            if role not in role_patients:
                continue
            present = np.sort(part.loc[part[ROLE] == role, LABEL].astype(int).unique())
            if not np.array_equal(present, classes):
                raise SplitError(f"fold {fold}: role {role} has classes {present.tolist()}, expected {classes.tolist()}")
        for study in part.loc[part[ROLE] == "outer_eval", STUDY_ID].astype(str):
            if study in eval_seen:
                raise SplitError(f"study {study} is outer_eval in folds {eval_seen[study]} and {fold}")
            eval_seen[study] = fold
    final = is_final_plan(plan)
    if train_groups:
        evaluated = {s for s in all_studies if set(train_groups) != {group_of[s]}}
    else:
        evaluated = all_studies
    if set(eval_seen) != evaluated and not final:
        raise SplitError("some studies are never in outer_eval")
    if final:
        _validate_final(plan, frame)
    elif is_loco_plan(plan):
        _validate_loco(plan, frame)
    if frame is not None:
        frame = frame if final else development_rows(frame)
        cohort = pd.DataFrame({"s": frame[STUDY_ID].astype(str), "p": frame[PATIENT_ID].astype(str),
                               "y": frame[LABEL].astype(int)}).set_index("s")
        if set(cohort.index) != all_studies:
            extra = sorted(all_studies - set(cohort.index))[:5]
            absent = sorted(set(cohort.index) - all_studies)[:5]
            raise SplitError(f"split plan does not match cohort studies (not in cohort: {extra}; not in plan: {absent})")
        # Every fold row is checked (not only fold 1): a hand-edited/stale plan could otherwise relabel a
        # patient in a later fold and put the same person into fit and outer_eval.
        joined = cohort.loc[plan[STUDY_ID].astype(str)]
        wrong_patient = joined["p"].to_numpy() != plan[PATIENT_ID].astype(str).to_numpy()
        if wrong_patient.any():
            bad = plan.loc[wrong_patient, [FOLD, STUDY_ID]].head(5).to_dict("records")
            raise SplitError(f"split plan patient ids differ from cohort: {bad}")
        if check_labels and not np.array_equal(joined["y"].to_numpy(), plan[LABEL].astype(int).to_numpy()):
            raise SplitError("split plan labels differ from cohort labels")


def check_plan_classes(plan: pd.DataFrame, frame: pd.DataFrame) -> None:
    """Re-run the class-presence checks with the *current* cohort labels (frozen plans)."""
    relabelled = plan.drop(columns=[LABEL]).merge(
        pd.DataFrame({STUDY_ID: frame[STUDY_ID].astype(str), LABEL: frame[LABEL].astype(int)}),
        on=STUDY_ID, how="left", validate="many_to_one")
    validate_split_plan(relabelled[columns_of(plan)], frame, check_labels=True)


# --------------------------------------------------------------------------- persistence
def _canonical_csv(plan: pd.DataFrame) -> str:
    plan = plan[columns_of(plan)].copy()
    for column in (c for c in _TEXT_COLUMNS if c in plan.columns):
        plan[column] = plan[column].astype(str)
    for column in (FOLD, LABEL) + SPLIT_META_COLUMNS:
        plan[column] = plan[column].astype(np.int64)
    plan[PATIENT_ID] = plan[PATIENT_ID].astype(str)
    plan[STUDY_ID] = plan[STUDY_ID].astype(str)
    buffer = io.StringIO()
    plan.to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue()


def split_hash(plan: pd.DataFrame) -> str:
    """``sha256:<hex>`` of the canonical CSV; equals ``file_fingerprint(split_manifest.csv)``."""
    return "sha256:" + hashlib.sha256(_canonical_csv(plan).encode("utf-8")).hexdigest()


def save_split_plan(plan: pd.DataFrame, path: str | Path) -> str:
    """Write the canonical CSV atomically and return its :func:`split_hash`."""
    text = _canonical_csv(plan)
    write_text_atomic(path, text)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_split_plan(path: str | Path) -> pd.DataFrame:
    plan = pd.read_csv(path, dtype={PATIENT_ID: str, STUDY_ID: str, ROLE: str, **{c: str for c in _TEXT_COLUMNS}},
                       keep_default_na=False)
    missing = [c for c in SPLIT_COLUMNS if c not in plan.columns]
    if missing:
        raise SplitError(f"{path}: split manifest is missing columns {missing}")
    for column in (FOLD, LABEL) + SPLIT_META_COLUMNS:
        plan[column] = plan[column].astype(np.int64)
    return plan[columns_of(plan)]


# --------------------------------------------------------------------------- helpers
def fold_numbers(plan: pd.DataFrame) -> list[int]:
    return [int(f) for f in sorted(plan[FOLD].unique())]


def role_rows(plan: pd.DataFrame, fold: int, roles: Iterable[str]) -> pd.DataFrame:
    roles = tuple(roles)
    part = plan[(plan[FOLD] == fold) & plan[ROLE].isin(roles)]
    return part


def role_frame(plan: pd.DataFrame, frame: pd.DataFrame, fold: int, roles: Iterable[str]) -> pd.DataFrame:
    """Cohort rows (all columns) of ``fold`` with one of ``roles``, in cohort order."""
    wanted = set(role_rows(plan, fold, roles)[STUDY_ID].astype(str))
    mask = frame[STUDY_ID].astype(str).isin(wanted).to_numpy()
    return frame.loc[mask].reset_index(drop=True)


def selection_roles(mode: str) -> tuple[str, ...]:
    """Roles a branch may use for checkpoint selection / early stopping."""
    return {"shared": ("calibration",), "separate": ("selection",), "outer": ("outer_eval",)}[mode]


def threshold_roles(mode: str) -> tuple[str, ...]:
    """Roles on which decision thresholds are tuned."""
    return {"shared": ("calibration",), "separate": ("threshold",), "outer": ("outer_eval",)}[mode]


def inner_heldout_roles() -> tuple[str, ...]:
    return ("calibration", "selection", "threshold")


def fold_meta(plan: pd.DataFrame, fold: int) -> dict[str, int]:
    part = plan[plan[FOLD] == fold]
    row = part.iloc[0]
    counts = part[ROLE].value_counts().to_dict()
    meta = {"requested_inner_folds": int(row["requested_inner_folds"]),
            "effective_inner_folds": int(row["effective_inner_folds"]),
            "outer_seed": int(row["outer_seed"]), "inner_seed": int(row["inner_seed"]),
            **{f"{role}_rows": int(counts.get(role, 0)) for role in ROLES}}
    if is_loco_plan(part):
        meta[HELD_OUT_GROUP] = str(row[HELD_OUT_GROUP])
    return meta


def sort_plan(plan: pd.DataFrame) -> pd.DataFrame:
    """Stable fold/role ordering (keeps within-role order)."""
    key = plan[ROLE].map(_ROLE_ORDER)
    return plan.assign(_k=key).sort_values([FOLD, "_k"], kind="stable").drop(columns="_k").reset_index(drop=True)
