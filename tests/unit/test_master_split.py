"""split_scheme=master: one outer fold per patient, shared by every target; the default per-run split is unchanged."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mribreast.contracts import LABEL, PATIENT_ID, STUDY_ID
from mribreast.protocol.splits import (
    MASTER_FOLD, SplitError, make_master_table, make_split_plan, master_table_hash, split_hash, validate_split_plan,
)
from tests.fakes import make_cfg, make_fake_cohort


def _strata(n=90, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({PATIENT_ID: [f"Breast_MRI_{i:03d}" for i in range(n)],
                         "stratum": rng.choice(["er+|g3|rs", "er+|g12|no_rs", "er-|g3|no_rs", "er?|g?|no_rs"], n,
                                               p=[0.4, 0.4, 0.17, 0.03])})


def test_master_table_is_order_free_balanced_and_pools_rare_strata():
    strata = _strata()
    table = make_master_table(strata, num_folds=5, seed=42)
    shuffled = make_master_table(strata.sample(frac=1, random_state=1), num_folds=5, seed=42)
    assert table.equals(shuffled) and master_table_hash(table) == master_table_hash(shuffled)
    assert sorted(table[MASTER_FOLD].unique()) == [1, 2, 3, 4, 5]
    assert table[MASTER_FOLD].value_counts().max() - table[MASTER_FOLD].value_counts().min() <= 2
    assert master_table_hash(make_master_table(strata, num_folds=5, seed=7)) != master_table_hash(table)
    with pytest.raises(SplitError, match="duplicate"):
        make_master_table(pd.concat([strata, strata.head(1)]), num_folds=5, seed=42)


def _with_master(cohort, folds):
    frame = cohort.frame.copy()
    frame[MASTER_FOLD] = frame[PATIENT_ID].map(folds)
    return frame


def test_two_targets_share_the_outer_folds():
    cohort = make_fake_cohort(60, multi_study=True)
    patients = sorted(cohort.frame[PATIENT_ID].unique())
    table = make_master_table(pd.DataFrame({PATIENT_ID: patients, "stratum": "all"}), num_folds=3, seed=42)
    folds = dict(zip(table[PATIENT_ID], table[MASTER_FOLD]))
    cfg = make_cfg("train", split_scheme="master", profile="general", phase_order="explicit")
    a = _with_master(cohort, folds)
    b = a.copy()
    b[LABEL] = np.random.default_rng(3).permutation(b.groupby(PATIENT_ID)[LABEL].transform("first").to_numpy())
    b[LABEL] = b.groupby(PATIENT_ID)[LABEL].transform("first")          # another target: other labels, same patients
    b = b[b[PATIENT_ID] != patients[0]]                                  # ... and one patient without a label
    plans = [make_split_plan(f, cfg) for f in (a, b)]
    for plan, frame in zip(plans, (a, b)):
        validate_split_plan(plan, frame)
        outer = plan[plan["role"] == "outer_eval"]
        got = outer.groupby(PATIENT_ID)["fold"].first()
        assert (got.astype(int).to_numpy() == pd.Series(folds).loc[got.index].astype(int).to_numpy()).all()
    outer_a = plans[0][plans[0]["role"] == "outer_eval"].groupby(PATIENT_ID)["fold"].first()
    outer_b = plans[1][plans[1]["role"] == "outer_eval"].groupby(PATIENT_ID)["fold"].first()
    common = outer_a.index.intersection(outer_b.index)
    assert len(common) == 59 and (outer_a[common] == outer_b[common]).all()


def test_master_errors_and_default_unchanged():
    cohort = make_fake_cohort(30)
    cfg = make_cfg("train", split_scheme="master", profile="general", phase_order="explicit")
    with pytest.raises(SplitError, match="master_fold"):
        make_split_plan(cohort.frame, cfg)
    frame = cohort.frame.assign(**{MASTER_FOLD: 1})
    with pytest.raises(SplitError, match="fold 2 has no study"):
        make_split_plan(frame, cfg)
    # the default ignores a master_fold column entirely
    default = make_cfg("train")
    assert split_hash(make_split_plan(cohort.frame, default)) == split_hash(
        make_split_plan(cohort.frame.assign(**{MASTER_FOLD: 1}), default))
    assert STUDY_ID in make_split_plan(cohort.frame, default).columns
