"""Seed ensemble + resume, inner alpha selection, final split, auxiliary labels, configuration rules, identity pins."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from mribreast import cli
from mribreast.artifacts import ArtifactMismatch, read_json
from mribreast.config import schema
from mribreast.contracts import (AUX_ONLY, COHORT_ROLE, COLLECTION_GROUP, LABEL, PATIENT_ID, STUDY_ID, AuxiliaryTable,
                                 CohortTable, label_definition, target_column)
from mribreast.protocol import splits
from mribreast.protocol.auxiliary import AuxiliaryLeakageError, auxiliary_fit_rows, check_auxiliary_rows
from mribreast.protocol.ensemble import ENSEMBLE_FILE, SEED_STEP, EnsembleTrainer, member_seeds
from mribreast.protocol.fusion import choose_alpha, fuse_probabilities
from mribreast.protocol.train import run_training
from mribreast.protocol.validate import run_validation
from tests.fakes import FakeTrainer, make_cfg, make_fake_cohort
from tests.pooled_world import feature_overrides, world_cfg, write_world
from tests.unit.test_protocol_loco import loco_cfg, make_pooled_frame


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return write_world(tmp_path_factory.mktemp("pooled_protocol"), images=False)


# ------------------------------------------------------------------------------------------------- ensemble
class SeededTrainer(FakeTrainer):
    """Predictions depend on the seed; ``fail_seed`` simulates a crash in the middle of a fold."""

    fail_seed: int | None = None

    def fit(self, data):
        if data.seed == self.fail_seed:
            self.calls.append({"fold": data.fold, "seed": data.seed, "failed": True})
            raise RuntimeError("simulated crash")
        predictor = super().fit(data)
        self.calls[-1]["seed"] = data.seed
        predictor.params["intercept"][1] += data.seed / 1e5
        return predictor


def _train(tmp_path, trainer, cfg=None, name="ckpt", **kw):
    cfg = cfg or make_cfg("train", num_folds=2, branches="image")
    return run_training(cfg, make_fake_cohort(40), {"image": trainer}, checkpoint_root=tmp_path / name,
                        input_fingerprints={}, **kw)


def test_ensemble_is_the_mean_probability_of_the_members(tmp_path):
    inner = SeededTrainer("image", "signal_image")
    train_dir = _train(tmp_path, EnsembleTrainer(inner, 3))
    assert [c["seed"] for c in inner.calls] == member_seeds(42, 3) * 2 == [42, 42 + SEED_STEP, 42 + 2 * SEED_STEP] * 2
    frame = make_fake_cohort(40).frame
    ensemble = EnsembleTrainer(SeededTrainer("image", "signal_image"), 3).load(train_dir / "fold_1" / "image", 1)
    members = np.stack([m.predict_proba(frame) for m in ensemble.members])
    assert not np.allclose(members[0], members[2])
    np.testing.assert_array_equal(ensemble.predict_proba(frame), members.mean(axis=0))
    assert read_json(train_dir / "fold_1" / "image" / ENSEMBLE_FILE)["seeds"] == member_seeds(42, 3)
    assert not (train_dir / "_partial").exists()
    with pytest.raises(ValueError, match="expected"):
        EnsembleTrainer(inner, 5).load(train_dir / "fold_1" / "image", 1)


def test_ensemble_resumes_per_seed(tmp_path):
    crashing = SeededTrainer("image", "signal_image")
    crashing.fail_seed = 42 + 2 * SEED_STEP
    with pytest.raises(RuntimeError, match="simulated crash"):
        _train(tmp_path, EnsembleTrainer(crashing, 3))
    assert [c["seed"] for c in crashing.calls] == member_seeds(42, 3)
    resumed = SeededTrainer("image", "signal_image")
    train_dir = _train(tmp_path, EnsembleTrainer(resumed, 3))
    assert [(c["fold"], c["seed"]) for c in resumed.calls] == [(1, 42 + 2 * SEED_STEP)] + [
        (2, s) for s in member_seeds(42, 3)]
    fresh = _train(tmp_path, EnsembleTrainer(SeededTrainer("image", "signal_image"), 3), name="fresh")
    a, b = (read_json(d / "fold_1" / "fold_manifest.json")["branch_artifacts"] for d in (train_dir, fresh))
    assert a == b, "a resumed fold equals an uninterrupted one"


def test_thresholds_and_metrics_use_the_ensemble(tmp_path):
    trainer = EnsembleTrainer(SeededTrainer("image", "signal_image", noise=1.0), 2)
    _train(tmp_path, trainer)
    cfg = make_cfg("validate", num_folds=2, branches="image")
    out = run_validation(cfg, make_fake_cohort(40), {"image": trainer}, checkpoint_root=tmp_path / "ckpt",
                         validation_root=tmp_path / "val", input_fingerprints={})
    preds = pd.read_csv(out / "predictions_calibration.csv")
    fold = preds[(preds["fold"] == 1) & (preds["branch"] == "image")]
    frame = make_fake_cohort(40).frame.set_index(STUDY_ID).loc[fold[STUDY_ID]].reset_index()
    predictor = trainer.load(tmp_path / "ckpt" / out.parent.name / "fold_1" / "image", 1)
    np.testing.assert_allclose(fold["prob_1"], predictor.predict_proba(frame)[:, 1], atol=1e-12)
    # outer predictions of every member: their mean is the reported probability of the same patient
    members = pd.read_csv(out / "predictions_members.csv")
    outer = pd.read_csv(out / "predictions_validation.csv").set_index(["fold", STUDY_ID])["prob_1"]
    assert set(members["branch"]) == {"image"} and sorted(set(members["seed"])) == member_seeds(42, 2)
    mean = members.groupby(["fold", STUDY_ID])["probability_raw"].mean()
    np.testing.assert_allclose(mean.sort_index(), outer.sort_index(), atol=1e-12)


def test_fused_members_average_to_the_reported_fusion(tmp_path):
    frame = make_pooled_frame(seed=2)
    rng = np.random.default_rng(1)
    frame["signal"] = frame[LABEL] + rng.normal(0, 1, len(frame))
    frame["other"] = frame[LABEL] + rng.normal(0, 1, len(frame))
    cohort = CohortTable(frame=frame, continuous_columns=[], categorical_columns=[], audit=pd.DataFrame(),
                         label=label_definition("oncotype_binary_18", 1))
    trainers = {"image": EnsembleTrainer(SeededTrainer("image", "signal", noise=1.0), 3),
                "tabular": FakeTrainer("tabular", "other")}
    cfg = {**make_cfg("validate", fusion_alpha_selection="inner", recalibration="platt", report_unit="patient",
                      selection_split="separate"), "split_scheme": "leave_collection_out"}
    kw = dict(checkpoint_root=tmp_path / "c", input_fingerprints={})
    run_training(cfg, cohort, trainers, **kw)
    out = run_validation(cfg, cohort, trainers, validation_root=tmp_path / "v", **kw)
    key = ["branch", PATIENT_ID]
    mean = pd.read_csv(out / "predictions_members.csv").groupby(key)["probability_raw"].mean()
    outer = pd.read_csv(out / "predictions_validation.csv").set_index(key)["probability_raw"]
    assert set(mean.index.get_level_values(0)) == {"image", "fusion"}
    np.testing.assert_allclose(mean, outer.loc[mean.index], atol=1e-9)


# ------------------------------------------------------------------------------------------------- alpha
def test_choose_alpha_prefers_auc_then_the_smaller_weight():
    y = np.array([0, 0, 1, 1])
    good = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
    bad = good[::-1]
    assert choose_alpha(y, good, bad, (0.25, 0.5, 0.75))[0] == 0.75
    assert choose_alpha(y, bad, good, (0.25, 0.5, 0.75))[0] == 0.25
    alpha, scores = choose_alpha(y, good, good, (0.75, 0.25))
    assert alpha == 0.25 and scores == {0.25: 1.0, 0.75: 1.0}
    assert choose_alpha(np.zeros(4, int), good, bad, (0.5, 0.25))[0] == 0.25      # no AUC: smallest
    three = np.eye(3)[[0, 1, 2]] * 0.8 + 0.2 / 3
    assert choose_alpha(np.arange(3), three, np.full((3, 3), 1 / 3), (0.25, 0.5))[0] == 0.25


class FlippedOuter(FakeTrainer):
    """A branch that is right on the inner rows and wrong on the outer fold (or the reverse)."""

    def __init__(self, branch: str, inner_good: bool):
        super().__init__(branch, f"signal_{branch}")
        self.inner_good = inner_good

    def load(self, directory, fold):
        predictor, owner = super().load(directory, fold), self
        inner = set(predictor.params["selection_studies"])

        class P:
            checkpoint_path = None

            def predict_proba(self, frame):
                is_inner = frame[STUDY_ID].isin(inner).to_numpy()
                y = frame[LABEL].to_numpy(dtype=float)
                right = np.where(is_inner == owner.inner_good, y, 1 - y)
                p = 0.1 + 0.8 * right
                return np.column_stack([1 - p, p])
        return P()


@pytest.mark.parametrize("inner_good, expected", [(True, 0.75), (False, 0.25)])
def test_alpha_is_chosen_on_inner_rows_only(tmp_path, inner_good, expected):
    """The outer fold says the opposite of the inner rows; the inner rows decide."""
    cohort = make_fake_cohort(40)
    trainers = {"image": FlippedOuter("image", inner_good), "tabular": FlippedOuter("tabular", not inner_good)}
    run_training(make_cfg("train", num_folds=2), cohort, trainers, checkpoint_root=tmp_path / "c", input_fingerprints={})
    cfg = make_cfg("validate", num_folds=2, fusion_alpha_selection="inner")
    out = run_validation(cfg, cohort, trainers, checkpoint_root=tmp_path / "c", validation_root=tmp_path / "v",
                         input_fingerprints={})
    assert out.name.startswith("ev-ainner-")
    manifest = read_json(out / "evaluation_manifest.json")
    assert manifest["fusion_alpha"] is None and manifest["fusion_alpha_selection"]["roles"] == ["calibration"]
    chosen = {k: v["alpha"] for k, v in manifest["fusion_alpha_selection"]["folds"].items()}
    assert chosen == {"1": expected, "2": expected}
    metrics = pd.read_csv(out / "validation_metrics.csv")
    assert metrics["fusion_alpha_selected"].tolist() == [expected] * 2
    preds = pd.read_csv(out / "predictions_validation.csv").set_index(["fold", STUDY_ID])
    by = {b: preds[preds["branch"] == b][["prob_0", "prob_1"]] for b in ("image", "tabular", "fusion")}
    np.testing.assert_allclose(by["fusion"], fuse_probabilities(by["image"], by["tabular"].loc[by["image"].index],
                                                                expected), atol=1e-9)
    assert "alpha chosen per fold" in (out / "validation_report.md").read_text(encoding="utf-8")
    from mribreast.reporting.paper import load_runs
    runs, _ = load_runs(tmp_path / "v", False)
    assert np.isnan(runs[0].alpha) and "fusion_alpha_grid" not in runs[0].eval_group


def test_fixed_alpha_eval_ids_are_unchanged_and_inner_rules():
    cfg = make_cfg("validate")
    assert not {"fusion_alpha_selection", "fusion_alpha_grid"} & set(schema.eval_identity(cfg))
    inner = make_cfg("validate", fusion_alpha_selection="inner")
    assert "fusion_alpha" not in schema.eval_identity(inner)
    assert schema.eval_id(inner) == schema.eval_id(make_cfg("validate", fusion_alpha_selection="inner",
                                                            fusion_alpha_grid="0.75, 0.5,0.25"))
    for bad in ({"branches": "image"}, {"fusion_alpha": "0.3"}, {"selection_split": "outer"},
                {"fusion_alpha_grid": "0.5,2"}):
        with pytest.raises(schema.ConfigError):
            make_cfg("validate", fusion_alpha_selection="inner", **bad)
    with pytest.raises(schema.ConfigError, match="needs fusion_alpha_selection=inner"):
        make_cfg("validate", fusion_alpha_grid="0.5")


# ------------------------------------------------------------------------------------------------- final split
def final_cfg(**overrides):
    return {**loco_cfg(), "split_scheme": "final", **overrides}


@pytest.mark.parametrize("mode", ["shared", "separate"])
def test_final_split_uses_every_development_patient_and_tests_on_external(tmp_path, mode):
    frame = make_pooled_frame(seed=2)
    plan = splits.make_split_plan(frame, final_cfg(selection_split=mode))
    assert splits.fold_numbers(plan) == [1] == splits.expected_fold_numbers(final_cfg(), frame)
    role = frame.set_index(STUDY_ID)[COHORT_ROLE]
    assert set(plan[STUDY_ID]) == set(frame[STUDY_ID])
    external = role.loc[plan[STUDY_ID]].to_numpy() == "external_test"
    assert set(plan.loc[external, "role"]) == {"outer_eval"} and "outer_eval" not in set(plan.loc[~external, "role"])
    path = tmp_path / "split.csv"
    digest = splits.save_split_plan(plan, path)
    loaded = splits.load_split_plan(path)
    splits.validate_split_plan(loaded, frame)
    splits.check_plan_classes(loaded, frame)
    assert splits.split_hash(loaded) == digest and splits.is_final_plan(loaded)


def test_tampered_final_plan_is_rejected():
    frame = make_pooled_frame(seed=2)
    plan = splits.make_split_plan(frame, final_cfg())
    row = plan.index[plan[COHORT_ROLE] == "external_test"][0]
    for column, value in (("role", "fit"), ("role", "calibration")):
        moved = plan.copy()
        moved.loc[row, column] = value
        with pytest.raises(splits.SplitError):
            splits.validate_split_plan(moved, frame)
    relabelled = plan.copy()          # both the role and the marker column edited: caught against the cohort
    relabelled.loc[row, ["role", COHORT_ROLE]] = ["fit", "development"]
    with pytest.raises(splits.SplitError):
        splits.validate_split_plan(relabelled, frame)
    with pytest.raises(splits.SplitError, match="outer"):
        splits.make_split_plan(frame, final_cfg(selection_split="outer"))
    with pytest.raises(splits.SplitError, match="external_test"):
        splits.make_split_plan(frame[frame[COHORT_ROLE] == "development"], final_cfg())


def test_final_model_is_evaluated_once(tmp_path):
    frame = make_pooled_frame(seed=2)
    frame["signal"] = frame[LABEL] + np.random.default_rng(0).normal(0, 1, len(frame))
    label = label_definition("oncotype_binary_18", 1)
    cohort = CohortTable(frame=frame, continuous_columns=[], categorical_columns=[], audit=pd.DataFrame(), label=label)
    trainers = {"image": FakeTrainer("image", "signal")}
    base = make_cfg("validate", branches="image")
    cfg = {**base, "split_scheme": "final"}
    kw = dict(checkpoint_root=tmp_path / "c", input_fingerprints={})
    run_training(cfg, cohort, trainers, **kw)
    external = set(frame.loc[frame[COHORT_ROLE] == "external_test", STUDY_ID])
    call = trainers["image"].calls[0]
    assert len(trainers["image"].calls) == 1 and not external & {*call["fit"], *call["selection"]}
    out = run_validation(cfg, cohort, trainers, validation_root=tmp_path / "v", **kw)
    assert set(pd.read_csv(out / "predictions_validation.csv")[STUDY_ID]) == external
    assert json.loads((out / "validation_config.json").read_text())["num_folds"] == 1
    assert run_validation(cfg, cohort, trainers, validation_root=tmp_path / "v", **kw) == out     # same setting: resume
    with pytest.raises(ArtifactMismatch, match="once"):
        run_validation({**cfg, "threshold_strategy": "fixed_0.5"}, cohort, trainers, validation_root=tmp_path / "v", **kw)
    from mribreast.reporting.summarize import summarize
    summarize(tmp_path / "v", tmp_path / "s", expected_folds=5, top_n=5, include_incomplete=False)
    summary = next(pd.read_csv(p) for p in sorted((tmp_path / "s").rglob("*.csv")) if "is_complete" in
                   pd.read_csv(p, nrows=1).columns)
    assert summary["is_complete"].all()


# ------------------------------------------------------------------------------------------------- auxiliary labels
def _aux_table(frame, extra=()):
    aux = frame.copy()
    if len(extra):
        aux = pd.concat([aux, pd.DataFrame(list(extra))], ignore_index=True)
    aux = aux[aux[COHORT_ROLE] == "development"].drop(columns=[LABEL])
    aux[target_column("her2_pos")] = 1.0
    return AuxiliaryTable(aux.reset_index(drop=True), ("her2_pos",), {"her2_pos": 2})


def _aux_only(frame, group, n=2):
    template = frame[frame[COLLECTION_GROUP] == group].iloc[0].to_dict()
    return [{**template, PATIENT_ID: f"aux-{group}-{i}", STUDY_ID: f"aux-st-{group}-{i}"} for i in range(n)]


def test_auxiliary_rows_are_fit_patients_or_unlabelled_outside_the_held_out_group():
    frame = make_pooled_frame(seed=4)
    groups = splits.collection_groups(frame)
    table = _aux_table(frame, [r for g in groups for r in _aux_only(frame, g)])
    plan = splits.make_split_plan(frame, loco_cfg())
    for fold, held in splits.held_out_groups(plan).items():
        rows = auxiliary_fit_rows(table, plan, frame, fold)
        fit = set(splits.role_rows(plan, fold, ("fit",))[STUDY_ID])
        assert set(rows.loc[~rows[AUX_ONLY], STUDY_ID]) == fit
        assert held not in set(rows[COLLECTION_GROUP])
        only = rows.loc[rows[AUX_ONLY], PATIENT_ID].tolist()
        assert sorted(only) == sorted(f"aux-{g}-{i}" for g in groups if g != held for i in range(2))
        part = plan[plan["fold"] == fold]
        calibration = table.frame[table.frame[STUDY_ID].isin(part.loc[part["role"] == "calibration", STUDY_ID])]
        with pytest.raises(AuxiliaryLeakageError):
            check_auxiliary_rows(pd.concat([rows, calibration.head(1).assign(**{AUX_ONLY: True})]), part, frame)


def test_changed_auxiliary_labels_block_a_resume(tmp_path):
    frame = make_pooled_frame(seed=4)
    frame["signal"] = frame[LABEL].astype(float)
    cohort = CohortTable(frame=frame, continuous_columns=[], categorical_columns=[], audit=pd.DataFrame(),
                         label=label_definition("oncotype_binary_18", 1))
    cfg = {**make_cfg("train", branches="image"), "split_scheme": "leave_collection_out"}
    table = _aux_table(frame)
    kw = dict(checkpoint_root=tmp_path, input_fingerprints={})
    with pytest.raises(RuntimeError):
        run_training(cfg, cohort, {"image": FakeTrainer("image", "signal", fail_on_fold=2)}, auxiliary=table, **kw)
    changed = AuxiliaryTable(table.frame.assign(**{target_column("her2_pos"): 0.0}), table.targets, table.num_classes)
    with pytest.raises(ArtifactMismatch, match="auxiliary"):
        run_training(cfg, cohort, {"image": FakeTrainer("image", "signal")}, auxiliary=changed, **kw)
    done = run_training(cfg, cohort, {"image": FakeTrainer("image", "signal")}, auxiliary=table, **kw)
    assert read_json(done / "fold_1" / "fold_manifest.json")["auxiliary_rows"]["aux_only_rows"] == 0


def test_auxiliary_table_of_the_pooled_cohort(world):
    cfg = world_cfg(world, target="pcr_pooled", multitask_targets="hr_pos,her2_pos")
    table = cli.build_auxiliary(cfg)
    frame = table.frame.set_index(STUDY_ID)
    assert table.targets == ("her2_pos", "hr_pos") and set(frame[COHORT_ROLE]) == {"development"}
    np.testing.assert_array_equal(frame[target_column("hr_pos")].dropna().astype(int),
                                  world["hr"].loc[frame[target_column("hr_pos")].dropna().index])
    main = set(cli.build_cohort(cfg).frame[PATIENT_ID])
    assert set(frame[PATIENT_ID]) - main, "patients without pCR (not NAC, or unknown) still train the receptor heads"
    assert "ispy1" in " ".join(frame["collection"]).lower() and LABEL not in frame.columns
    only = world_cfg(world, target="pcr_pooled", multitask_targets="hr_pos", split_scheme="per_run",
                     collection_filter="ISPY2")
    assert set(cli.build_auxiliary(only).frame[COLLECTION_GROUP]) == {"ISPY2"}


# ------------------------------------------------------------------------------------------------- configuration
@pytest.mark.parametrize("overrides, message", [
    ({"phase_records_file": None}, "phase_records_file"),
    ({"mask_mode": "none"}, "mask_mode=roi_crop"),
    ({"mask_missing_policy": "full_image"}, "full-image fallback"),
    ({"batch_sampling": "legacy"}, "batch_sampling"),
    ({"loss": "ce_soft_sensitivity"}, "loss=ce"),
    ({"multitask_targets": "hr_pos"}, "already the main head"),
    ({"multitask_targets": "scanner_ge"}, "control"),
    ({"image_arch": "mricore_adapter"}, "image_dim=2d"),
    ({"pretrained_weights_file": "w.pth"}, "MedicalNet"),
    ({"image_feature_groups": "mricore", "pooled_mricore_file": "m.csv"}, "image_arch=feature_mlp"),
    ({"pooled_mricore_file": "m.csv"}, "not used"),
    ({"split_scheme": "final", "tcga_cohort_file": None}, "tcga_cohort_file"),
    ({"split_scheme": "final", "target": "pcr_pooled"}, "no pCR"),
    ({"split_scheme": "final", "collection_filter": "DUKE"}, "collection_filter"),
    ({"image_dim": "2d", "slice_selection": "center"}, "slice_selection"),
    ({"cohort_profile": "duke", "mama_mia_cohort_file": None, "tcga_cohort_file": None,
      "split_scheme": "per_run"}, "cohort_profile=pooled"),
])
def test_combination_rules(world, overrides, message):
    with pytest.raises(schema.ConfigError, match=message):
        world_cfg(world, **overrides)


def test_identity_of_the_new_fields(world):
    cfg = world_cfg(world, ensemble_seeds="0")
    ident = schema.train_identity(cfg)
    assert schema.ensemble_size(cfg) == 5 and ident["ensemble_seeds"] == "5"
    assert schema.train_id(cfg) == schema.train_id(world_cfg(world, ensemble_seeds="5"))
    assert "ensemble_seeds" not in schema.train_identity(world_cfg(world, ensemble_seeds="1"))
    assert "logreg_cs" not in ident and "pretrained_weights_file" not in ident
    a = world_cfg(world, multitask_targets="her2_pos,pcr_pooled")
    assert schema.train_id(a) == schema.train_id(world_cfg(world, multitask_targets="pcr_pooled,her2_pos"))
    assert "mri_foundation_repo" not in ident
    changed = [{"crop_spacing": "1.5"}, {"batch_sampling": "shuffle"}, {"mask_qc_filter": "unflagged"},
               {"phase_selection": "index"}, {"seg_loss_weight": "0.1"}, {"augmentation": "light"}]
    ids = {schema.train_id(world_cfg(world, **c)) for c in changed} | {schema.train_id(world_cfg(world))}
    assert len(ids) == len(changed) + 1


def test_default_runs_carry_none_of_the_new_fields_or_inputs(world):
    new = {*schema.POOLED_OPTIONAL_PATH_FIELDS, *schema.WEIGHT_PATH_FIELDS, *schema.LOGREG_FIELDS, "phase_selection",
           "channel_set", "crop_spacing", "mask_origin_filter", "mask_qc_filter", "image_arch", "image_feature_groups",
           "multitask_targets", "seg_loss_weight", "batch_sampling", "augmentation", "ensemble_seeds"}
    pooled = schema.resolve("train", {**world["base"], "target": "hr_pos", "image_root": "/x"})
    for cfg in (schema.resolve("train", {}), pooled):
        assert not new & set(schema.train_identity(cfg))
        assert not new & set(cli._input_fingerprints({**cfg, "clinical_features_file": "", "metadata_file": "",
                                                      "mama_mia_cohort_file": "", "tcga_cohort_file": "", "image_root": ""}))


def test_tabular_baselines_and_feature_groups(world):
    """T0 (HR, HER2, age), AGE (age only), RAD and R1 as tabular models; pooled phases image input is refused."""
    t0 = world_cfg(world, **{**feature_overrides(world, "feature_lr"), "image_arch": None, "image_feature_groups": None,
                             "pooled_mricore_file": None, "branches": "tabular", "target": "pcr_pooled",
                             "prediction_time": "post_biopsy", "feature_groups": "clinical,pathology",
                             "feature_model": "logreg"})
    cohort = cli.build_cohort(t0)
    assert cohort.continuous_columns == ["age_at_diagnosis_years"]
    assert cohort.categorical_columns == ["pathology_hr", "pathology_her2"]
    assert schema.train_identity(t0)["logreg_cs"] == "13"
    common = {**feature_overrides(world, "feature_lr"), "image_arch": None, "image_feature_groups": None,
              "pooled_mricore_file": None, "branches": "tabular", "feature_model": "logreg"}
    age = cli.build_cohort(world_cfg(world, **common))
    assert age.continuous_columns == ["age_at_diagnosis_years"] and age.categorical_columns == []
    both = cli.build_cohort(world_cfg(world, **{**common, "feature_groups": "clinical,mricore,radiomics_pooled",
                                                "pooled_mricore_file": world["pooled_mricore_file"],
                                                "pooled_radiomics_file": world["pooled_radiomics_file"]}))
    assert {c.split("_")[0] for c in both.continuous_columns} == {"age", "mricore", "radiomics"}
    phases = schema.resolve("train", {**world["base"], "target": "hr_pos", "branches": "image"})
    with pytest.raises(schema.ConfigError, match="phase_records_file"):
        cli.build_trainers(phases, age)


def test_feature_file_of_another_patient_is_rejected(world, tmp_path):
    table = pd.read_csv(world["pooled_mricore_file"], dtype=str)
    table.loc[table[PATIENT_ID] == "ISPY1_1001", PATIENT_ID] = "ISPY1_7777"
    table.to_csv(tmp_path / "m.csv", index=False)
    cfg = world_cfg(world, **{**feature_overrides(world, "feature_lr"), "pooled_mricore_file": str(tmp_path / "m.csv")})
    with pytest.raises(schema.ConfigError, match="another patient"):
        cli.build_cohort(cfg)
