"""Independent review of the pooled cohort (pooled design 5.6): canonical keys, TCGA untouched, no site predictor.

Synthetic inputs from ``tests/unit/test_data_pooled.py`` (Duke workbook + hand-written external cohort.csv files) and
the synthetic multi-collection frames of ``tests/unit/test_protocol_loco.py`` (leave-collection-out, task P4).
"""

from __future__ import annotations

import pandas as pd
import pytest

from mribreast import cli
from mribreast.contracts import COHORT_ROLE, COLLECTION, COLLECTION_GROUP, PATIENT_ID, STUDY_ID
from mribreast.data import targets as T
from mribreast.data.pooled import (BOOKKEEPING_COLUMNS, SPLITS_HONOURING_COHORT_ROLE, PooledCohortError,
                                   PooledCohortSource)
from mribreast.data.predictor_policy import PredictorPolicyError, check_cfg, policy_from_cfg
from mribreast.protocol import splits
from tests.unit.test_data_pooled import pooled_cfg, write_pooled_inputs
from tests.unit.test_protocol_loco import loco_cfg, make_pooled_frame

POOLED_TARGETS = [k for k, s in T.REGISTRY.items() if s.status == "active" and s.external and not s.is_default]
SITE_COLUMNS = ("collection", "collection_group", "cohort_role", "source", "manufacturer", "scanner_ge",
                "field_strength", "plane", "timepoint")


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    return write_pooled_inputs(tmp_path_factory.mktemp("pooled_review"), n_duke=48, seed=5)


def _cfg(inputs, target, **overrides):
    extra = {"threshold_strategy": "fixed_0.5"} if T.get_target(target).num_classes > 2 else {}
    return pooled_cfg(inputs, stage="validate", target=target, **extra, **overrides)


@pytest.mark.parametrize("target", ["tn_hr", "pcr_pooled", "hr_pos"])
def test_canonical_keys_one_collection_and_one_fold(inputs, target):
    """TC-P-01 through the composition root and the existing patient-grouped split: a key never spans collections,
    and every patient's studies land in one outer_eval fold."""
    cfg = _cfg(inputs, target, num_folds="2", threshold_calibration_folds="2")
    cohort = cli.build_cohort(cfg)
    frame = cohort.frame
    assert (frame.groupby(PATIENT_ID)[COLLECTION].nunique() == 1).all()
    plan = splits.make_split_plan(frame, cfg)
    evals = plan[plan["role"] == "outer_eval"]
    assert (evals.groupby(PATIENT_ID)["fold"].nunique() == 1).all()


@pytest.mark.parametrize("target", ["tn_hr", "her2_pos", "hr_pos"])
def test_tcga_never_in_any_split_role(inputs, target):
    """Split schemes that do not honour cohort_role (per_run, master) never see TCGA rows at all."""
    assert "per_run" not in SPLITS_HONOURING_COHORT_ROLE
    cfg = _cfg(inputs, target, num_folds="2", threshold_calibration_folds="2")
    full = PooledCohortSource(cfg).load(cfg)
    tcga = set(full.frame.loc[full.frame[COHORT_ROLE] == "external_test", STUDY_ID])
    assert tcga, "the synthetic TCGA rows are labelled for receptor targets"
    plan = splits.make_split_plan(cli.build_cohort(cfg).frame, cfg)
    assert not tcga & set(plan[STUDY_ID])


@pytest.mark.parametrize("target", POOLED_TARGETS)
def test_no_site_or_collection_column_in_any_predictor_matrix(inputs, target):
    spec = T.get_target(target)
    post = spec.profile == "post_biopsy"
    overrides = {"prediction_time": "post_biopsy", "feature_groups": "clinical,pathology"} if post else {}
    if spec.profile == "age_control":   # age is the label's source: no pooled predictor is left (image branch only)
        with pytest.raises(PooledCohortError, match="forbidden"):
            PooledCohortSource(_cfg(inputs, target)).load(_cfg(inputs, target))
        overrides = {"branches": "image"}
    cfg = _cfg(inputs, target, **overrides)
    cohort = PooledCohortSource(cfg).load(cfg)
    predictors = {*cohort.continuous_columns, *cohort.categorical_columns}
    assert not predictors & {*BOOKKEEPING_COLUMNS, *SITE_COLUMNS, "label", "target_value", "oncotype_score"}
    if spec.family != "nat":
        assert not {c for c in predictors if c.startswith("pathology_")}, "receptor targets: no receptor predictor"
    policy = policy_from_cfg(cfg)
    for column in SITE_COLUMNS:
        with pytest.raises(PredictorPolicyError):
            check_cfg(policy, [column], cfg)


# ------------------------------------------------------------------------------------------------- leave collection out
def _assert_loco_leak_free(plan, frame):
    """Independent of the plan's own collection columns: every fact is looked up in the cohort frame."""
    group_of = frame.drop_duplicates(STUDY_ID).set_index(STUDY_ID)[COLLECTION_GROUP].astype(str)
    role_of = frame.drop_duplicates(STUDY_ID).set_index(STUDY_ID)[COHORT_ROLE].astype(str)
    plan = plan.assign(_g=group_of.loc[plan[STUDY_ID]].to_numpy(), _r=role_of.loc[plan[STUDY_ID]].to_numpy())
    assert (plan["_r"] == "development").all(), "external_test (TCGA) rows must never be in any fold or role"
    assert (frame.groupby(PATIENT_ID)[COLLECTION].nunique() == 1).all(), "a patient spans two collections"
    evals = plan[plan["role"] == "outer_eval"]
    assert (evals.groupby(PATIENT_ID)["fold"].nunique() == 1).all(), "a patient is outer_eval in two folds"
    dev = frame[frame[COHORT_ROLE] == "development"]
    assert set(evals[STUDY_ID]) == set(dev[STUDY_ID])
    for fold, part in plan.groupby("fold"):
        held = set(part.loc[part["role"] == "outer_eval", "_g"])
        assert len(held) == 1, f"fold {fold}: outer_eval spans {held}"
        training = part[part["role"] != "outer_eval"]
        assert not held & set(training["_g"]), f"fold {fold}: held-out collection in {set(training['role'])}"
        patients = {r: set(g[PATIENT_ID]) for r, g in part.groupby("role")}
        roles = sorted(patients)
        for i, a in enumerate(roles):
            for b in roles[i + 1:]:
                assert not patients[a] & patients[b], f"fold {fold}: patient in {a} and {b} (inner not grouped)"


@pytest.mark.parametrize("mode", ["shared", "separate"])
def test_loco_synthetic_no_leakage(mode):
    frame = make_pooled_frame(seed=11)
    plan = splits.make_split_plan(frame, loco_cfg(selection_split=mode))
    _assert_loco_leak_free(plan, frame)


@pytest.mark.parametrize("target", ["hr_pos", "tn_hr"])
def test_loco_composition_root_no_leakage(inputs, target):
    cfg = _cfg(inputs, target, split_scheme="leave_collection_out", threshold_calibration_folds="2")
    frame = cli.build_cohort(cfg).frame
    assert (frame[COHORT_ROLE] == "external_test").any()
    plan = splits.make_split_plan(frame, cfg)
    _assert_loco_leak_free(plan, frame)


def test_tampered_loco_plan_is_rejected():
    """A held-out row moved into fit, or a TCGA row added, never passes validate_split_plan."""
    frame = make_pooled_frame(seed=3)
    plan = splits.make_split_plan(frame, loco_cfg())
    moved = plan.copy()
    idx = moved.index[(moved["fold"] == 1) & (moved["role"] == "outer_eval")][0]
    moved.loc[idx, "role"] = "fit"
    with pytest.raises(splits.SplitError):
        splits.validate_split_plan(moved, frame)
    tcga = frame[frame[COHORT_ROLE] == "external_test"].iloc[0]
    extra = plan[plan["fold"] == 1].iloc[[0]].assign(**{STUDY_ID: tcga[STUDY_ID], PATIENT_ID: tcga[PATIENT_ID],
                                                        COLLECTION: "TCGA", COLLECTION_GROUP: "TCGA"})
    with pytest.raises(splits.SplitError):
        splits.validate_split_plan(pd.concat([plan, extra], ignore_index=True), frame)
