"""Leakage review on fitted artifacts (task P8): wrong labels, for every head, of all held-out patients change nothing
that is fitted for them. Real trainers of every pooled model family, trained and validated twice; the files of the fold,
the fusion weight, the recalibration and the threshold must be bit-identical. Bookkeeping columns change nothing either."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from mribreast import cli
from mribreast.artifacts import read_json
from mribreast.contracts import COHORT_ROLE, COLLECTION, COLLECTION_GROUP, LABEL, PATIENT_ID, STUDY_ID, target_column
from mribreast.protocol.train import run_training
from mribreast.protocol.validate import run_validation
from tests.pooled_world import feature_overrides, world_cfg, write_world
from tests.unit.test_pooled_duke_box import write_boxes
from tests.unit.test_pooled_models import REPO, tiny_adapter

T0 = {"branches": "image,tabular", "feature_model": "logreg", "feature_groups": "clinical,pathology",
      "prediction_time": "post_biopsy"}
CNN = {"target": "pcr_pooled", "multitask_targets": "hr_pos,her2_pos", "epoch": "1", "ensemble_seeds": "2"}
RULES = {"selection_split": "separate"}
EVALUATE = {"recalibration": "platt", "threshold_strategy": "balanced_accuracy", "report_unit": "patient"}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    world = write_world(tmp_path_factory.mktemp("artifacts"), n_duke=36)
    world["boxes"] = write_boxes(world)[0]
    return world


def _corrupt(table, held):
    """Every label (main target and extra heads) of the ``held`` patients replaced by another class."""
    frame = table.frame.copy()
    rows = frame[PATIENT_ID].isin(held)
    for column in [c for c in frame if c == LABEL or c.startswith(target_column(""))]:
        known = rows & frame[column].notna()
        frame.loc[known, column] = 1 - frame.loc[known, column].clip(upper=1)
    return type(table)(**{**vars(table), "frame": frame})


def _fit(world, root, overrides, held=None, trainers=None, change=None):
    """Train + validate through the protocol; ``held``: patients whose labels are corrupted everywhere."""
    overrides = {**RULES, **overrides}
    if "tabular" in overrides.get("branches", ""):
        evaluate = {**EVALUATE, "fusion_alpha_selection": "inner"}
    else:
        evaluate = EVALUATE
    cfg, val = world_cfg(world, **overrides), world_cfg(world, "validate", **overrides, **evaluate)
    cohort, auxiliary = cli.build_cohort(cfg), cli.build_auxiliary(cfg)
    if held is not None:
        assert held & set(cohort.frame[PATIENT_ID])
        cohort = _corrupt(cohort, held)
        auxiliary = _corrupt(auxiliary, held) if auxiliary else None      # holds no external test patient at all
    if change is not None:
        cohort = type(cohort)(**{**vars(cohort), "frame": change(cohort.frame.copy())})
    kw = dict(checkpoint_root=root / "ckpt", input_fingerprints={})
    train = run_training(cfg, cohort, trainers or cli.build_trainers(cfg, cohort), auxiliary=auxiliary, **kw)
    out = run_validation(val, cohort, trainers or cli.build_trainers(val, cohort), validation_root=root / "val", **kw)
    return cohort.frame, train, out


def _fitted(train, out, fold):
    """Everything fitted for one fold: file hashes, thresholds, alpha, recalibration, inner and held-out predictions."""
    def rows(name, **kw):
        frame = pd.read_csv(out / name, **kw)
        return frame[frame["fold"] == fold].reset_index(drop=True)
    metrics = rows("validation_metrics.csv")
    predictions = rows("predictions_validation.csv", dtype={STUDY_ID: str})
    probabilities = [c for c in predictions if c.startswith("prob")]
    return {"files": read_json(train / f"fold_{fold}" / "fold_manifest.json")["branch_artifacts"],
            "thresholds": read_json(out / "decision_thresholds.json")["folds"][str(fold)],
            "alpha": metrics.filter(like="alpha").to_dict("list"),
            "recalibration": rows("recalibration_parameters.csv").to_dict("list"),
            "inner": rows("predictions_calibration.csv").to_dict("list"),
            "held-out": predictions[["branch", STUDY_ID, *probabilities, "decision"]].to_dict("list")}


def _assert_same(a, b):
    assert a["files"] and any(a["files"].values())
    for key in a:
        np.testing.assert_equal(a[key], b[key], err_msg=key)


def _fold_of(train, frame, group):
    plan = pd.read_csv(train / "split_manifest.csv", dtype={STUDY_ID: str})
    held = set(frame.loc[frame[COLLECTION_GROUP] == group, STUDY_ID])
    folds = plan.loc[(plan["role"] == "outer_eval") & plan[STUDY_ID].isin(held), "fold"].unique()
    assert len(folds) == 1
    return int(folds[0])


def _patients(world, group):
    s = world["studies"]
    return set(s.loc[s[COLLECTION_GROUP] == group, PATIENT_ID])


FAMILIES = {
    "RAD+T0": lambda w: {**feature_overrides(w, "feature_lr", "radiomics_pooled"), **T0, "target": "pcr_pooled"},
    "R1-mt": lambda w: {**feature_overrides(w, "feature_mlp"), **CNN, "epoch": "3", "mlp_hidden_layers": "8"},
    "R2-seg+T0": lambda w: {**CNN, **T0, "seg_loss_weight": "0.5", "augmentation": "light"},
    "R2-duke-box": lambda w: {**CNN, "duke_lesion_source": "annotation_box", "annotation_boxes_file": w["boxes"],
                              "box_missing_policy": "drop"},
}


@pytest.mark.slow
@pytest.mark.parametrize("family", FAMILIES)
def test_held_out_labels_change_no_fitted_artifact(world, tmp_path, family):
    overrides = FAMILIES[family](world)
    frame, *clean = _fit(world, tmp_path / "clean", overrides)
    changed, *dirty = _fit(world, tmp_path / "dirty", overrides, held=_patients(world, "ISPY2"))
    assert (frame.loc[frame[COLLECTION_GROUP] == "ISPY2", LABEL].to_numpy()
            != changed.loc[changed[COLLECTION_GROUP] == "ISPY2", LABEL].to_numpy()).all()
    fold = _fold_of(clean[0], frame, "ISPY2")
    _assert_same(_fitted(*clean, fold), _fitted(*dirty, fold))
    # the check is not vacuous: the same labels do change the models that are trained on ISPY2
    other = _fold_of(clean[0], frame, "UCSF_SAGITTAL")
    assert _fitted(*clean, other)["files"] != _fitted(*dirty, other)["files"]


@pytest.mark.slow
@pytest.mark.skipif(not (REPO / "models" / "sam" / "__init__.py").is_file(), reason="no mri_foundation checkout")
def test_held_out_labels_change_no_adapter(world, tmp_path):
    overrides, build = tiny_adapter(world, tmp_path)
    frame, *clean = _fit(world, tmp_path / "clean", overrides, trainers={"image": build()})
    _, *dirty = _fit(world, tmp_path / "dirty", overrides, held=_patients(world, "ISPY2"), trainers={"image": build()})
    fold = _fold_of(clean[0], frame, "ISPY2")
    _assert_same(_fitted(*clean, fold), _fitted(*dirty, fold))


def test_single_collection_model_ignores_every_other_label(world, tmp_path):
    """R1 trained on ISPY2 only: no label of another collection matters, in any fold."""
    overrides = {**feature_overrides(world, "feature_lr"), "target": "hr_pos", "loco_train_groups": "ISPY2"}
    _, *clean = _fit(world, tmp_path / "clean", overrides)
    others = _patients(world, "DUKE") | _patients(world, "UCSF_SAGITTAL")
    _, *dirty = _fit(world, tmp_path / "dirty", overrides, held=others)
    folds = pd.read_csv(clean[1] / "validation_metrics.csv")["fold"].tolist()
    assert len(folds) == 2
    for fold in folds:
        _assert_same(_fitted(*clean, fold), _fitted(*dirty, fold))


@pytest.mark.slow
@pytest.mark.parametrize("family", ["R1", "R2"])
def test_final_model_ignores_the_external_test_labels(world, tmp_path, family):
    overrides = feature_overrides(world, "feature_lr") if family == "R1" else {**CNN, "multitask_targets": "her2_pos"}
    overrides = {**overrides, "target": "hr_pos", "split_scheme": "final"}
    frame, *clean = _fit(world, tmp_path / "clean", overrides)
    tcga = set(frame.loc[frame[COHORT_ROLE] == "external_test", PATIENT_ID])
    _, *dirty = _fit(world, tmp_path / "dirty", overrides, held=tcga)
    _assert_same(_fitted(*clean, 1), _fitted(*dirty, 1))


@pytest.mark.parametrize("group", ["mricore", "radiomics_pooled"])
def test_bookkeeping_columns_reach_no_frozen_feature_model(world, tmp_path, group):
    """Source, image root, mask manifest, number of phases and acquisition facts carried in the cohort frame change no
    fitted file and no prediction, and every fitted column is a feature of the group."""
    overrides = {**feature_overrides(world, "feature_lr", group), "target": "hr_pos"}
    _, *clean = _fit(world, tmp_path / "clean", overrides)

    def poison(frame):
        site = frame[COLLECTION].astype("category").cat.codes
        frame["phases_available"], frame["image_root"] = site.astype(int) * 1000 + 7, "/site/" + site.astype(str)
        frame["source"], frame["mask_manifest"] = frame[COLLECTION] + "-x", frame[COLLECTION] + "-m"
        return frame.assign(plane=site, field_strength=1.5 + site, spacing=site / 10, time_early_s=100.0 * site, scanner=site)

    _, *dirty = _fit(world, tmp_path / "dirty", overrides, change=poison)
    pattern = {"mricore": r"mricore_(pre|early|late|enh)_\d{3}",
               "radiomics_pooled": r"radiomics_(shape|(pre|early|late|enh)_[a-z]+)_\w+"}[group]
    for fold in (1, 2, 3):
        _assert_same(_fitted(*clean, fold), _fitted(*dirty, fold))
        fitted = read_json(clean[0] / f"fold_{fold}" / "image" / "tabular_branch.json")
        assert fitted["continuous_columns"] and not fitted["categorical_columns"]
        assert not [c for c in fitted["continuous_columns"] if not re.fullmatch(pattern, c)]
