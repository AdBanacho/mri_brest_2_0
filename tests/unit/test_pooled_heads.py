"""Evaluating every head of one multi-task training (``eval_head``, task P7b): who is evaluated, what is fitted on what,
ids, and the once-per-head rule on TCGA. Real cohort sources, splits and networks (frozen-feature MLP) on CPU."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mribreast import cli
from mribreast.artifacts import ArtifactMismatch, read_json
from mribreast.config import schema
from mribreast.contracts import COLLECTION, LABEL, PATIENT_ID, STUDY_ID, target_column
from mribreast.protocol import splits
from mribreast.protocol.auxiliary import AuxiliaryLeakageError, auxiliary_fit_rows
from mribreast.protocol.heads import HeadFold, check_head_fold
from mribreast.protocol.train import run_training
from mribreast.protocol.validate import run_validation
from tests.pooled_world import feature_overrides, world_cfg, write_world

HEADS = "er_pos,her2_pos,hr_pos,pcr_pooled,subtype4_hr"
VALIDATE = {"report_unit": "patient", "recalibration": "platt", "fusion_alpha_selection": "inner"}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """HER2 is unknown in every fifth external patient (HR label, no TN label); I-SPY2 has no ER/PR."""
    world = write_world(tmp_path_factory.mktemp("heads"), n_duke=60, n_external=40, images=False)
    path = world["mama_mia_cohort_file"]
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows.loc[rows.index % 5 == 2, "her2"] = ""
    rows.loc[rows["collection"] == "ISPY2", ["er", "pr"]] = ""
    rows.to_csv(path, index=False)
    path = world["tcga_cohort_file"]
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows["her2"] = [["0", "0", "1", "1", ""][i % 5] for i in range(len(rows))]
    rows.to_csv(path, index=False)
    return world


def config(world, stage="train", **overrides):
    evaluation = VALIDATE if stage == "validate" else {}
    return world_cfg(world, stage, **{**feature_overrides(world, "feature_mlp"), "target": "tn_hr",
                                      "multitask_targets": HEADS, "branches": "image,tabular", "feature_model": "logreg",
                                      "logreg_cs": "3", "logreg_cv_folds": "2", "mlp_hidden_layers": "4", "epoch": "1",
                                      "ensemble_seeds": "2", "selection_split": "separate", "num_folds": "2",
                                      **evaluation, **overrides})


SCHEMES = {"loco": {}, "final": {"split_scheme": "final"},
           "internal": {"split_scheme": "per_run", "collection_filter": "DUKE,UCSF_SAGITTAL"}}


@pytest.fixture(scope="module")
def trained(world):
    done = {}

    def get(name):
        if name not in done:
            cfg = config(world, **SCHEMES[name])
            cohort = cli.build_cohort(cfg)
            done[name] = run_training(cfg, cohort, cli.build_trainers(cfg, cohort),
                                      checkpoint_root=world["root"] / "ckpt", input_fingerprints={},
                                      auxiliary=cli.build_auxiliary(cfg))
        return done[name]
    return get


def evaluate(world, scheme, head, root="val", **overrides):
    cfg = config(world, "validate", eval_head=head, **SCHEMES[scheme], **overrides)
    cohort = cli.build_cohort(cfg)
    return run_validation(cfg, cohort, cli.build_trainers(cfg, cohort), checkpoint_root=world["root"] / "ckpt",
                          validation_root=world["root"] / root, input_fingerprints={}, head=cli.build_head(cfg))


def labels(world, target, **overrides):
    cfg = config(world, target=target, multitask_targets="", **{"image_arch": "feature_lr", "ensemble_seeds": None,
                 "batch_sampling": None, "loss": None, "branches": "image", "feature_model": None,
                 "logreg_cs": None, "logreg_cv_folds": None, "mlp_hidden_layers": None}, **overrides)
    return cli.build_cohort(cfg).frame.set_index(STUDY_ID)


@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_head_evaluates_exactly_the_patients_that_trained_nothing(world, trained, scheme):
    train_dir = trained(scheme)
    out = evaluate(world, scheme, "hr_pos")
    assert out.parent.name == train_dir.name
    hr = labels(world, "hr_pos", **SCHEMES[scheme])
    main = pd.read_csv(train_dir / "cohort.csv", dtype=str)
    plan = splits.load_split_plan(train_dir / "split_manifest.csv")
    aux = cli.build_auxiliary(config(world, **SCHEMES[scheme]))
    predictions = pd.read_csv(out / "predictions_validation.csv", dtype={PATIENT_ID: str})
    inner = pd.read_csv(out / "predictions_calibration.csv", dtype={PATIENT_ID: str})
    unlabelled = set(hr[PATIENT_ID]) - set(main[PATIENT_ID])
    assert unlabelled, "the world has HR patients without a TN label"
    audit = pd.read_csv(out / "excluded_studies.csv")
    no_input = set(hr.loc[audit.loc[audit["reason"].str.startswith("no prediction"), STUDY_ID], PATIENT_ID])
    assert len(no_input) <= 1, "the world has one study without frozen features"
    audit = audit[~audit["reason"].str.startswith("no prediction")]
    for fold, rows in predictions.groupby("fold"):
        used = auxiliary_fit_rows(aux, plan, main, fold)
        fit = plan[(plan["fold"] == fold) & (plan["role"] == "fit")]
        trained_on = set(used[PATIENT_ID]) | set(fit[PATIENT_ID])
        held = set(rows[PATIENT_ID])
        assert not held & trained_on
        tuned = set(inner.loc[inner["fold"] == fold, PATIENT_ID])
        assert tuned and not tuned & (held | trained_on)
        assert tuned <= set(plan.loc[(plan["fold"] == fold) & (plan["role"] == "threshold"), PATIENT_ID])
        if scheme == "loco":
            group = splits.held_out_groups(plan)[fold]
            assert held == set(hr.loc[(hr["collection_group"] == group), PATIENT_ID]) - no_input
    evaluated = set(predictions[PATIENT_ID]) | no_input
    truth = hr.reset_index().drop_duplicates(PATIENT_ID).set_index(PATIENT_ID)[LABEL]
    assert (predictions[LABEL].to_numpy() == truth.loc[predictions[PATIENT_ID]].to_numpy()).all()
    info = read_json(out / "evaluation_manifest.json")["evaluated_head"]
    if scheme == "internal":
        assert not evaluated & unlabelled and evaluated == set(hr[PATIENT_ID]) - unlabelled
        assert set(audit[STUDY_ID]) == set(hr.index[hr[PATIENT_ID].isin(unlabelled)])
        assert info["never_evaluated_studies"] == len(audit)
    elif scheme == "loco":
        assert evaluated >= unlabelled - set(hr.loc[hr[COLLECTION] == "TCGA", PATIENT_ID])
    else:
        assert evaluated == set(hr.loc[hr[COLLECTION] == "TCGA", PATIENT_ID]) and evaluated & unlabelled


def test_head_probabilities_thresholds_and_manifest(world, trained):
    train_dir = trained("loco")
    out, main = evaluate(world, "loco", "her2_pos"), evaluate(world, "loco", "main")
    assert out != main and out.parent == main.parent
    manifest = read_json(out / "evaluation_manifest.json")
    info = manifest["evaluated_head"]
    assert (info["head"], info["trained_with_main_target"], info["was_checkpoint_selection_target"]) == (
        "her2_pos", "tn_hr", False)
    assert "evaluated_head" not in read_json(main / "evaluation_manifest.json")
    assert manifest["label_definition"]["scheme"] == "her2_pos"
    config_ = read_json(out / "validation_config.json")
    assert (config_["target"], config_["trained_target"], config_["eval_head"]) == ("her2_pos", "tn_hr", "her2_pos")
    # the image probability is the mean over the seeds of this head's output
    cfg = config(world, "validate", eval_head="her2_pos")
    cohort = cli.build_cohort(cfg)
    predictor = cli.build_trainers(cfg, cohort)["image"].load(train_dir / "fold_1" / "image", 1)
    head = cli.build_head(cfg).cohort.frame
    rows = pd.read_csv(out / "predictions_validation.csv")
    rows = rows[(rows["fold"] == 1) & (rows["branch"] == "image") & ~rows[STUDY_ID].str.contains("|", regex=False)]
    rows = rows.set_index(STUDY_ID)       # patients with one study: no averaging over studies
    frame = head.set_index(STUDY_ID).loc[rows.index].reset_index()
    expected = np.mean([m.predict_all_heads(frame)["her2_pos"][:, 1] for m in predictor.members], axis=0)
    np.testing.assert_allclose(rows["probability_raw"], expected, atol=1e-12)
    # the partner model was fitted on the head's labels, on the patients whose label trained the head
    plan = splits.load_split_plan(train_dir / "split_manifest.csv")
    used = auxiliary_fit_rows(cli.build_auxiliary(config(world)), plan, pd.read_csv(train_dir / "cohort.csv"), 1)
    n = int(used[target_column("her2_pos")].notna().sum())
    assert info["folds"]["1"]["fit_studies"] == n
    assert (out / "head_models" / "fold_1" / "tabular" / "tabular_branch.json").is_file()


def test_collections_without_the_label_are_left_out_and_multiclass_heads_use_argmax(world, trained):
    trained("loco")
    er = read_json(evaluate(world, "loco", "er_pos") / "evaluation_manifest.json")
    assert er["evaluated_head"]["folds_without_labels"] == [2] and er["num_folds"] == 2      # fold 2 = ISPY2
    out = evaluate(world, "loco", "subtype4_hr")
    manifest = read_json(out / "evaluation_manifest.json")
    assert manifest["num_classes"] == 4 and manifest["threshold_strategy"] == "argmax" and "recalibration" not in manifest
    assert read_json(out / "validation_config.json")["recalibration"] == "none"


def test_final_test_set_is_evaluated_once_per_head(world, trained):
    trained("final")
    evaluate(world, "final", "main", root="once")
    first = evaluate(world, "final", "hr_pos", root="once")
    assert evaluate(world, "final", "hr_pos", root="once") == first
    with pytest.raises(ArtifactMismatch, match="evaluates the external test set once"):
        evaluate(world, "final", "hr_pos", root="once", recalibration="none")


def test_changed_auxiliary_labels_are_refused(world, trained):
    trained("loco")
    cfg = config(world, "validate", eval_head="hr_pos")
    cohort, inputs = cli.build_cohort(cfg), cli.build_head(cfg)
    inputs.auxiliary.frame.loc[0, target_column("hr_pos")] = 1 - inputs.auxiliary.frame[target_column("hr_pos")].fillna(0)[0]
    with pytest.raises(ArtifactMismatch, match="extra heads changed"):
        run_validation(cfg, cohort, cli.build_trainers(cfg, cohort), checkpoint_root=world["root"] / "ckpt",
                       validation_root=world["root"] / "val2", input_fingerprints={}, head=inputs)
    with pytest.raises(ValueError, match="does not match the head inputs"):
        run_validation(cfg, cohort, {}, checkpoint_root=world["root"] / "ckpt",
                       validation_root=world["root"] / "val2", input_fingerprints={})


def test_check_head_fold_catches_every_crossing():
    def frame(*patients):
        return pd.DataFrame({PATIENT_ID: list(patients)})
    part = pd.DataFrame({PATIENT_ID: ["f", "s", "t", "o"], "role": ["fit", "selection", "threshold", "outer_eval"]})
    good = dict(fit=frame("f", "a"), selection=frame("s"), threshold=frame("t"), outer=frame("o", "new"),
                trained={"f", "a"})
    check_head_fold(HeadFold(**good), part)
    for change in ({"outer": frame("a")}, {"outer": frame("f")}, {"outer": frame("s")}, {"outer": frame("t")},
                   {"threshold": frame("a")}, {"fit": frame("o")}):
        with pytest.raises(AuxiliaryLeakageError):
            check_head_fold(HeadFold(**{**good, **change}), part)


def test_ids_and_rules(world):
    main, head = config(world, "validate"), config(world, "validate", eval_head="hr_pos")
    assert "eval_head" not in schema.eval_identity(main) and schema.eval_identity(head)["eval_head"] == "hr_pos"
    assert schema.train_id(main) == schema.train_id(head)
    ids = {schema.eval_id(config(world, "validate", eval_head=h)) for h in ("main", *HEADS.split(","))}
    assert len(ids) == 6
    for bad, message in (({"eval_head": "pr_pos"}, "not an extra head"), ({"eval_head": "tn_hr"}, "not an extra head"),
                         ({"eval_head": "hr_pos", "target": "pcr_pooled", "multitask_targets": "hr_pos",
                           "prediction_time": "post_biopsy", "feature_groups": "clinical,pathology"}, "uses receptors")):
        with pytest.raises(schema.ConfigError, match=message):
            config(world, "validate", **bad)
