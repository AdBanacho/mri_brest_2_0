"""Independent review of the pooled cohort (pooled design 5.6): canonical keys, TCGA untouched, no site predictor.

Synthetic inputs from ``tests/unit/test_data_pooled.py`` (Duke workbook + hand-written external cohort.csv files).
"""

from __future__ import annotations

import pytest

from mribreast import cli
from mribreast.contracts import COHORT_ROLE, COLLECTION, PATIENT_ID, STUDY_ID
from mribreast.data import targets as T
from mribreast.data.pooled import (BOOKKEEPING_COLUMNS, SPLITS_HONOURING_COHORT_ROLE, PooledCohortError,
                                   PooledCohortSource)
from mribreast.data.predictor_policy import PredictorPolicyError, check_cfg, policy_from_cfg
from mribreast.protocol import splits
from tests.unit.test_data_pooled import pooled_cfg, write_pooled_inputs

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
    """Until a split honours cohort_role (task P4), TCGA rows never reach a split plan at all."""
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
