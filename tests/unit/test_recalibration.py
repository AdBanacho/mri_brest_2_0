"""recalibration=platt (task P5c): the fit, its order relative to alpha and thresholds, artifacts, identity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from mribreast.artifacts import ArtifactMismatch, read_json
from mribreast.config import schema
from mribreast.contracts import LABEL, PATIENT_ID, STUDY_ID
from mribreast.protocol.ensemble import EnsembleTrainer
from mribreast.protocol.external import duke_thresholds
from mribreast.protocol.fusion import fuse_probabilities
from mribreast.protocol.recalibration import PlattModel, RecalibrationError, fit_platt
from mribreast.protocol.thresholds import tune_threshold
from mribreast.protocol.train import run_training
from mribreast.protocol.validate import RECALIBRATION_FILE, run_validation
from tests.fakes import FakeTrainer, make_cfg, make_fake_cohort, make_trainers


def _logit(p):
    return np.log(p / (1 - p))


# ------------------------------------------------------------------------------------------------- the fit
def test_fit_equals_logistic_regression_with_smoothed_targets_and_undoes_a_known_shift():
    rng = np.random.default_rng(0)
    truth = _logit(rng.uniform(0.02, 0.6, 4000))
    y = (rng.random(4000) < 1 / (1 + np.exp(-truth))).astype(int)
    raw = 1 / (1 + np.exp(-(2.0 * truth + 1.5)))          # over-confident and shifted, as after class balancing
    model = fit_platt(y, raw)
    assert model.method == "platt" and model.n == 4000 and model.n_positive == y.sum()
    assert model.slope == pytest.approx(0.5, abs=0.06) and model.intercept == pytest.approx(-0.75, abs=0.12)
    n1, n0 = y.sum(), (1 - y).sum()                       # weighted LR on duplicated rows = soft targets
    t = np.where(y == 1, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))
    x = np.concatenate([_logit(raw)] * 2)[:, None]
    lr = LogisticRegression(C=1e10, tol=1e-10, max_iter=5000).fit(x, np.repeat([1, 0], 4000),
                                                                  sample_weight=np.concatenate([t, 1 - t]))
    assert model.slope == pytest.approx(lr.coef_[0, 0], abs=1e-4)
    assert model.intercept == pytest.approx(lr.intercept_[0], abs=1e-4)
    out = model.apply(raw)
    assert out.mean() == pytest.approx(y.mean(), abs=1e-3)
    assert roc_auc_score(y, out) == roc_auc_score(y, raw)


def test_perfect_separation_stays_finite():
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    model = fit_platt(np.array([0, 0, 0, 1, 1, 1]), p)
    assert model.method == "platt" and np.isfinite([model.slope, model.intercept]).all()
    assert np.all((model.apply(p) > 0) & (model.apply(p) < 1))


@pytest.mark.parametrize("raw, reason", [
    (np.array([0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1]), "non_positive_slope"),
    (np.full(8, 0.6), "constant_scores"),
])
def test_non_positive_slope_never_reverses_the_ranking(raw, reason):
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    model = fit_platt(y, raw)
    assert (model.method, model.slope, model.reason) == ("intercept_only", 1.0, reason)
    out = model.apply(raw)
    assert roc_auc_score(y, out) == roc_auc_score(y, raw)
    assert (np.diff(out) <= 0).all() == (np.diff(raw) <= 0).all()
    assert out.mean() == pytest.approx(3 / 8, abs=0.06)
    assert reason == "constant_scores" or model.fitted_slope < 0
    if reason == "constant_scores":
        assert model.to_json()["fitted_slope"] is None


def test_degenerate_rows_and_bad_input_are_errors():
    with pytest.raises(RecalibrationError, match="both classes"):
        fit_platt(np.zeros(5, int), np.linspace(0.1, 0.9, 5))
    with pytest.raises(RecalibrationError, match="finite"):
        fit_platt(np.array([0, 1]), np.array([0.1, np.nan]))
    model = fit_platt(np.array([0, 1, 0, 1]), np.array([0.2, 0.6, 0.4, 0.5]))
    with pytest.raises(RecalibrationError, match="binary"):
        model.apply_matrix(np.full((2, 3), 1 / 3), 1)


def test_apply_keeps_ties_and_order_and_accepts_saturated_scores():
    model = PlattModel("platt", 0.3, 0.7, "", 0.7, 10, 5)
    p = np.random.default_rng(1).random(1001)
    p = np.concatenate([p, p[:300], [0.0, 1.0, 0.0]])
    out = model.apply(p)
    assert np.array_equal(out[1001:1301], out[:300]) and out[-1] == out[-3]
    assert (np.diff(out[np.argsort(p, kind="stable")]) >= 0).all() and np.isfinite(out).all()
    matrix = model.apply_matrix(np.column_stack([p, 1 - p]), 0)       # positive class in column 0
    np.testing.assert_array_equal(matrix[:, 0], out)
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0)


# ------------------------------------------------------------------------------------------------- validate
def _setup(tmp_path, trainers=None, cohort=None, **train):
    cohort = cohort if cohort is not None else make_fake_cohort(60, multi_study=True, seed=3)
    trainers = trainers or make_trainers(noise=0.5)
    run_training(make_cfg("train", **train), cohort, trainers, checkpoint_root=tmp_path / "c", input_fingerprints={})

    def validate(name="v", **overrides):
        return run_validation(make_cfg("validate", **train, **overrides), cohort, trainers,
                              checkpoint_root=tmp_path / "c", validation_root=tmp_path / name, input_fingerprints={})
    return cohort, trainers, validate


@pytest.mark.parametrize("mode", ["shared", "separate"])
@pytest.mark.parametrize("unit", ["study", "patient"])
def test_order_and_scales(tmp_path, mode, unit):
    """alpha and fusion as without recalibration; parameters, thresholds and decisions re-derived from the CSVs."""
    _, _, validate = _setup(tmp_path, selection_split=mode)
    common = {"fusion_alpha_selection": "inner", "report_unit": unit}
    plain, platt = validate(**common), validate(recalibration="platt", **common)
    assert plain.name != platt.name and plain.parent == platt.parent
    manifest, raw_manifest = read_json(platt / "evaluation_manifest.json"), read_json(plain / "evaluation_manifest.json")
    assert manifest["recalibration"] == "platt" and "recalibration" not in raw_manifest
    role = "calibration" if mode == "shared" else "threshold"
    assert manifest["recalibration_details"]["fit_roles"] == [role]
    assert manifest["fusion_alpha_selection"] == raw_manifest["fusion_alpha_selection"], "alpha is chosen on raw values"
    params = pd.read_csv(platt / RECALIBRATION_FILE, keep_default_na=False).set_index(["fold", "branch"])
    assert set(params["fit_roles"]) == {role} and len(params) == 9
    thresholds = read_json(platt / "decision_thresholds.json")["folds"]
    kw = dict(dtype={STUDY_ID: str}, float_precision="round_trip")
    keys = ["fold", "branch", STUDY_ID]
    cal = pd.read_csv(platt / "predictions_calibration.csv", **kw)
    for name in ("predictions_calibration.csv", "predictions_validation.csv"):
        new, old = (pd.read_csv(d / name, **kw).set_index(keys) for d in (platt, plain))
        assert "probability_raw" not in old.columns
        assert list(old.columns) == [c for c in new.columns if c not in ("probability_raw", "probability_recalibrated")]
        np.testing.assert_array_equal(new["probability_raw"], old.loc[new.index, "prob_1"])
        np.testing.assert_array_equal(new["probability_recalibrated"], new["prob_1"])
    val = pd.read_csv(platt / "predictions_validation.csv", **kw)
    metrics = pd.read_csv(platt / "validation_metrics.csv").set_index("fold")
    raw_metrics = pd.read_csv(plain / "validation_metrics.csv").set_index("fold")
    for (fold, branch), rows in cal.groupby(["fold", "branch"]):
        model = fit_platt(rows[LABEL].to_numpy(), rows["probability_raw"].to_numpy())     # inner rows alone suffice
        assert model.slope == pytest.approx(float(params.loc[(fold, branch), "slope"]), rel=1e-6)
        evals = val[(val["fold"] == fold) & (val["branch"] == branch)]
        np.testing.assert_allclose(model.apply(evals["probability_raw"].to_numpy()), evals["prob_1"], rtol=1e-6)
        t = tune_threshold("balanced_accuracy", rows[LABEL], rows["prob_1"])["threshold"]
        assert t == pytest.approx(thresholds[str(fold)][branch], abs=1e-12)
        np.testing.assert_array_equal(evals["decision"], (evals["prob_1"] >= thresholds[str(fold)][branch]).astype(int))
        assert metrics.loc[fold, f"{branch}_auc_roc"] == pytest.approx(raw_metrics.loc[fold, f"{branch}_auc_roc"])
    for fold in metrics.index:                       # fused = mix of RAW branches, then its own recalibration
        part = val[val["fold"] == fold].pivot(index=STUDY_ID, columns="branch", values="probability_raw")
        two = lambda p: np.column_stack([1 - p, p])  # noqa: E731
        np.testing.assert_allclose(part["fusion"], fuse_probabilities(two(part["image"]), two(part["tabular"]),
                                                                      metrics.loc[fold, "fusion_alpha_selected"])[:, 1])
    assert "## Probability recalibration" in (platt / "validation_report.md").read_text(encoding="utf-8")
    assert validate(recalibration="platt", **common) == platt        # complete: returned unchanged
    from mribreast.reporting.paper import load_runs
    runs, _ = load_runs(tmp_path / "v", False)
    assert len(runs) == 2 and runs[0].eval_group != runs[1].eval_group, "never pooled with uncalibrated runs"


def test_ensemble_mean_is_recalibrated_not_the_members(tmp_path):
    trainer = EnsembleTrainer(FakeTrainer("image", "signal_image", noise=1.0), 2)
    cohort, _, validate = _setup(tmp_path, {"image": trainer}, branches="image")
    out = validate(recalibration="platt")
    rows = pd.read_csv(out / "predictions_validation.csv", dtype={STUDY_ID: str}, float_precision="round_trip")
    rows = rows[rows["fold"] == 1]
    frame = cohort.frame.set_index(STUDY_ID).loc[rows[STUDY_ID]].reset_index()
    predictor = trainer.load(tmp_path / "c" / out.parent.name / "fold_1" / "image", 1)
    np.testing.assert_allclose(rows["probability_raw"], predictor.member_probabilities(frame).mean(axis=0)[:, 1])


def test_reversed_model_keeps_its_auc(tmp_path):
    """A branch that is wrong everywhere: Platt alone would turn AUC 0 into 1."""
    class Wrong(FakeTrainer):
        def fit(self, data):
            predictor = super().fit(data)
            predictor.params["coef"] = [[-c[0]] for c in predictor.params["coef"]]
            predictor.params["intercept"] = [-v for v in predictor.params["intercept"]]
            return predictor
    _, _, validate = _setup(tmp_path, {"image": Wrong("image", "signal_image")}, branches="image")
    raw, platt = (pd.read_csv(validate(**o) / "validation_metrics.csv") for o in ({}, {"recalibration": "platt"}))
    assert (platt["image_auc_roc"] < 0.5).all()
    np.testing.assert_allclose(platt["image_auc_roc"], raw["image_auc_roc"])
    params = pd.read_csv(next((tmp_path / "v").rglob(RECALIBRATION_FILE)))
    assert set(params["method"]) == {"intercept_only"} and set(params["reason"]) == {"non_positive_slope"}


# ------------------------------------------------------------------------------------------------- configuration
def test_identity_and_rules():
    default = make_cfg("validate")
    platt = make_cfg("validate", recalibration="platt")
    assert "recalibration" not in schema.eval_identity(default)
    assert schema.eval_identity(platt)["recalibration"] == "platt"
    assert schema.eval_id(default) != schema.eval_id(platt) and schema.train_id(default) == schema.train_id(platt)
    for overrides, message in (({"label_scheme": "oncotype_3class_18_31"}, "binary"),
                               ({"selection_split": "outer", "branches": "image"}, "inner rows"),
                               ({"external_cohort_file": "x/cohort.csv", "branches": "image"}, "external check")):
        with pytest.raises(schema.ConfigError, match=message):
            make_cfg("validate", recalibration="platt", **overrides)
    pooled = {"cohort_profile": "pooled", "clinical_features_file": "d", "mama_mia_cohort_file": "m", "profile": "general",
              "threshold_strategy": "fixed_0.5", "target": "subtype4_hr"}
    make_cfg("validate", **pooled)
    with pytest.raises(schema.ConfigError, match="4 classes"):
        make_cfg("validate", **pooled, recalibration="platt")


def test_external_check_never_takes_recalibrated_thresholds(tmp_path):
    _, _, validate = _setup(tmp_path)
    out = validate(recalibration="platt")
    cfg = make_cfg("validate")
    with pytest.raises(FileNotFoundError, match="recalibration=none"):
        duke_thresholds(tmp_path / "v", out.parent.name, cfg, [1, 2, 3])
    plain = validate()
    values, source = duke_thresholds(tmp_path / "v", out.parent.name, cfg, [1, 2, 3])
    assert plain.name in source and values[1] == read_json(plain / "decision_thresholds.json")["folds"]["1"]["image"]


def test_final_model_takes_one_recalibration_setting(tmp_path):
    from tests.unit.test_protocol_loco import _table, make_pooled_frame

    cohort = _table(make_pooled_frame(seed=2))
    trainers = {"image": FakeTrainer("image", "signal_image")}
    cfg = {**make_cfg("validate", branches="image", recalibration="platt"), "split_scheme": "final", "target": "hr_pos"}
    kw = dict(checkpoint_root=tmp_path / "c", input_fingerprints={})
    run_training(cfg, cohort, trainers, **kw)
    out = run_validation(cfg, cohort, trainers, validation_root=tmp_path / "v", **kw)
    external = set(cohort.frame.loc[cohort.frame["cohort_role"] == "external_test", PATIENT_ID])
    assert not external & set(pd.read_csv(out / "predictions_calibration.csv")[PATIENT_ID])
    with pytest.raises(ArtifactMismatch, match="once"):
        run_validation({**cfg, "recalibration": "none"}, cohort, trainers, validation_root=tmp_path / "v", **kw)
