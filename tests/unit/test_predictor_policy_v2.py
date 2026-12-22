"""Target-aware predictor policy v2: leakage per target and policy profile; v1 (Oncotype) unchanged."""

from __future__ import annotations

import json

import pytest

from mribreast.config import schema
from mribreast.data import targets as T
from mribreast.data.duke import CLINICAL_PREDICTOR_COLUMNS, SENSITIVE_CLINICAL_PREDICTOR_COLUMNS
from mribreast.data.predictor_policy import (
    PredictorPolicyError, check_cfg, load_policy, parse_policy, policy_from_cfg, target_forbidden,
)

PATHOLOGY = ("pathology_er", "pathology_pr", "pathology_her2", "pathology_grade")
GENERAL = {"profile": "general", "phase_order": "explicit"}


def _cfg(**overrides):
    return schema.resolve("train", {**GENERAL, **overrides})


def test_oncotype_keeps_policy_v1():
    for cfg in (schema.resolve("train", {}), _cfg()):
        policy = policy_from_cfg(cfg)
        assert policy.version.startswith("1.") and policy.source.endswith("allowed_predictors_v1.json")
        assert target_forbidden(policy, cfg) == ()
    v1 = load_policy()
    v1.check(list(CLINICAL_PREDICTOR_COLUMNS))
    with pytest.raises(PredictorPolicyError):
        v1.check(["pathology_er"])


def test_v2_mri_time_matches_v1():
    v1, v2 = load_policy(), policy_from_cfg(_cfg(target="grade3"))
    assert v2.version.startswith("2.")
    # same rules (notes may differ); v2 adds only the pooled radiomics group (prefix radiomics_, no v1 column has it)
    extra = set(v2.prediction_times["mri"]) - set(v1.prediction_times["mri"])
    assert extra == {"radiomics_pooled"}
    assert {k: v for k, v in v2.prediction_times["mri"].items() if k not in extra} == v1.prediction_times["mri"]
    assert set(v1.raw["forbidden"]["exact"]) <= set(v2.raw["forbidden"]["exact"])
    assert set(v1.raw["forbidden"]["tokens"]) <= set(v2.raw["forbidden"]["tokens"])


@pytest.mark.parametrize("key", [k for k, s in T.REGISTRY.items() if s.status == "active" and not s.is_default])
def test_no_target_source_is_an_allowed_predictor(key):
    """Every predictor derived from the target's own sources, and every column of its profile, is rejected."""
    spec = T.get_target(key)
    cfg = _cfg(target=key, **({"threshold_strategy": "fixed_0.5"} if spec.num_classes > 2 else {}))
    policy = policy_from_cfg(cfg)
    forbidden = set(target_forbidden(policy, cfg))
    assert set(spec.source_predictors()) <= forbidden
    assert set(policy.profile_forbidden(spec.profile)) <= forbidden
    for column in forbidden:
        with pytest.raises(PredictorPolicyError, match=column):
            check_cfg(policy, [column], cfg)
    allowed = [c for c in CLINICAL_PREDICTOR_COLUMNS if c not in forbidden]
    check_cfg(policy, allowed, cfg)


@pytest.mark.parametrize("key, column", [
    ("node_pos", "suspicious_lymph_nodes"), ("age_ge50", "age_at_diagnosis_years"), ("age_ge50", "menopause"),
    ("postmeno", "age_at_diagnosis_years"), ("rs_age", "age_at_diagnosis_years"),
    ("multifocal", "multicentric_multifocal"), ("t_stage_2plus", "multicentric_multifocal"),
])
def test_profile_leakage(key, column):
    cfg = _cfg(target=key)
    with pytest.raises(PredictorPolicyError, match="forbidden for this target"):
        check_cfg(policy_from_cfg(cfg), [column], cfg)


def test_oncotype_score_and_target_columns_are_never_predictors():
    for key in ("grade3", "rs25_erpos", "pcr_duke"):
        cfg = _cfg(target=key)
        for column in ("oncotype_score", "target_value", "master_fold", "label", "pcr_response", "manufacturer"):
            with pytest.raises(PredictorPolicyError):
                check_cfg(policy_from_cfg(cfg), [column], cfg)


def test_pathology_only_after_the_biopsy():
    mri = _cfg(target="pcr_duke")
    with pytest.raises(PredictorPolicyError, match="pathology_er"):
        check_cfg(policy_from_cfg(mri), ["pathology_er"], mri)
    post = _cfg(target="pcr_duke", prediction_time="post_biopsy", feature_groups="clinical,pathology")
    assert set(check_cfg(policy_from_cfg(post), list(PATHOLOGY), post).values()) == {"pathology"}
    rs = _cfg(target="rs25_erpos", prediction_time="post_biopsy", feature_groups="clinical,pathology")
    check_cfg(policy_from_cfg(rs), ["pathology_pr", "pathology_grade"], rs)
    for column in ("pathology_er", "pathology_her2"):      # its eligibility sources
        with pytest.raises(PredictorPolicyError, match="forbidden for this target"):
            check_cfg(policy_from_cfg(rs), [column], rs)


def test_sensitive_still_needs_opt_in():
    cfg = _cfg(target="grade3")
    with pytest.raises(PredictorPolicyError, match="include_sensitive"):
        check_cfg(policy_from_cfg(cfg), list(SENSITIVE_CLINICAL_PREDICTOR_COLUMNS), cfg)


def test_v1_file_cannot_declare_v2_features():
    payload = json.loads(json.dumps(load_policy().raw))
    payload["profiles"] = {"node": {"forbid": ["x"]}}
    with pytest.raises(PredictorPolicyError, match="version 2"):
        parse_policy(payload)
