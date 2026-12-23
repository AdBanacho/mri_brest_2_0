"""loco_train_groups (task P5c): train on one collection group, evaluate on each of the others."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from mribreast.artifacts import ArtifactMismatch, read_json
from mribreast.config import schema
from mribreast.contracts import AUX_ONLY, COHORT_ROLE, COLLECTION_GROUP, PATIENT_ID, STUDY_ID
from mribreast.protocol import splits
from mribreast.protocol.auxiliary import AuxiliaryLeakageError, auxiliary_fit_rows, check_auxiliary_rows
from mribreast.protocol.train import run_training
from mribreast.protocol.validate import run_validation
from tests.fakes import make_trainers
from tests.unit.test_pooled_protocol import _aux_only, _aux_table
from tests.unit.test_protocol_loco import _table, loco_cfg, make_pooled_frame

GROUPS = ["DUKE", "ISPY2", "UCSF_SAGITTAL"]


@pytest.mark.parametrize("mode", ["shared", "separate"])
@pytest.mark.parametrize("group", GROUPS)
def test_single_collection_plan(tmp_path, group, mode):
    frame = make_pooled_frame()
    pooled = splits.make_split_plan(frame, loco_cfg(selection_split=mode))
    cfg = loco_cfg(selection_split=mode, loco_train_groups=group)
    plan = splits.make_split_plan(frame, cfg)
    others = [g for g in GROUPS if g != group]
    assert splits.held_out_groups(plan) == dict(enumerate(others, 1)), "the training group itself gives no fold"
    assert splits.expected_fold_numbers(cfg, frame) == [1, 2]
    assert list(plan.columns) == splits.plan_columns(True, restricted=True)
    held = lambda p, g: set(p[(p["role"] == "outer_eval") & (p["held_out_group"] == g)][STUDY_ID])  # noqa: E731
    for fold, name in splits.held_out_groups(plan).items():
        assert held(plan, name) == held(pooled, name), "same evaluation patients as the pooled run"
        inner = plan[(plan["fold"] == fold) & (plan["role"] != "outer_eval")]
        assert set(inner[COLLECTION_GROUP]) == {group}
    # the model does not depend on which group is evaluated
    inner = [plan[(plan["fold"] == f) & (plan["role"] != "outer_eval")] for f in (1, 2)]
    assert set(inner[0][STUDY_ID]) == set(inner[1][STUDY_ID])
    digest = splits.save_split_plan(plan, tmp_path / "s.csv")
    loaded = splits.load_split_plan(tmp_path / "s.csv")
    splits.validate_split_plan(loaded, frame)
    assert splits.split_hash(loaded) == digest != splits.split_hash(pooled)


def test_two_training_groups_keep_every_fold():
    frame = make_pooled_frame()
    plan = splits.make_split_plan(frame, loco_cfg(loco_train_groups="ISPY2,DUKE"))
    assert splits.train_groups_of(plan) == ("DUKE", "ISPY2")
    assert splits.held_out_groups(plan) == {1: "DUKE", 2: "ISPY2", 3: "UCSF_SAGITTAL"}
    inner = plan[plan["role"] != "outer_eval"].groupby("fold")[COLLECTION_GROUP].unique().map(set).to_dict()
    assert inner == {1: {"ISPY2"}, 2: {"DUKE"}, 3: {"DUKE", "ISPY2"}}


def test_tampered_plans_are_rejected():
    frame = make_pooled_frame()
    plan = splits.make_split_plan(frame, loco_cfg(loco_train_groups="DUKE"))
    pooled = splits.make_split_plan(frame, loco_cfg())
    # a foreign development collection smuggled into the fit role of fold 1 (held out: ISPY2)
    foreign = pooled[(pooled[COLLECTION_GROUP] == "UCSF_SAGITTAL") & (pooled["fold"] == 2) & (pooled["role"] == "fit")]
    extra = foreign.assign(fold=1, held_out_group="ISPY2", loco_train_groups="DUKE")
    with pytest.raises(splits.SplitError):
        splits.validate_split_plan(pd.concat([plan, extra], ignore_index=True), frame)
    with pytest.raises(splits.SplitError):      # a held-out patient silently missing
        splits.validate_split_plan(plan.drop(plan.index[plan["role"] == "outer_eval"][0]), frame)
    with pytest.raises(splits.SplitError):      # a whole fold missing
        splits.validate_split_plan(plan[plan["fold"] == 1], frame)
    moved = plan.copy()
    moved.loc[moved.index[(moved["role"] == "outer_eval")][0], "role"] = "fit"
    with pytest.raises(splits.SplitError):
        splits.validate_split_plan(moved, frame)
    mixed = plan.copy()
    mixed.loc[mixed.index[0], "loco_train_groups"] = "ISPY2"
    with pytest.raises(splits.SplitError, match="several"):
        splits.validate_split_plan(mixed, frame)


def test_absent_training_group_is_an_error():
    frame = make_pooled_frame({"ISPY2": 20, "ISPY1": 20})
    with pytest.raises(splits.SplitError, match="DUKE"):
        splits.make_split_plan(frame, loco_cfg(loco_train_groups="DUKE"))


def test_auxiliary_labels_come_from_the_training_group_only():
    frame = make_pooled_frame(seed=4)
    table = _aux_table(frame, [r for g in GROUPS for r in _aux_only(frame, g)])
    plan = splits.make_split_plan(frame, loco_cfg(loco_train_groups="DUKE"))
    for fold in splits.fold_numbers(plan):
        rows = auxiliary_fit_rows(table, plan, frame, fold)
        assert set(rows[COLLECTION_GROUP]) == {"DUKE"}
        assert rows.loc[rows[AUX_ONLY], PATIENT_ID].tolist() == ["aux-DUKE-0", "aux-DUKE-1"]
        third = next(g for g in GROUPS if g not in ("DUKE", splits.held_out_groups(plan)[fold]))
        intruder = pd.DataFrame(_aux_only(frame, third, 1)).assign(**{AUX_ONLY: True})
        with pytest.raises(AuxiliaryLeakageError):
            check_auxiliary_rows(pd.concat([rows, intruder]), plan[plan["fold"] == fold], frame)


def _run(tmp_path, frame, trainers, name="a", **overrides):
    kw = dict(checkpoint_root=tmp_path / name / "c", input_fingerprints={})
    train = run_training(loco_cfg(**overrides), _table(frame), trainers, **kw)
    out = run_validation(loco_cfg("validate", **overrides), _table(frame), trainers,
                         validation_root=tmp_path / name / "v", **kw)
    return train, out


def test_train_validate_and_pairing_with_the_pooled_run(tmp_path):
    frame = make_pooled_frame(seed=1)
    trainers = make_trainers()
    train, out = _run(tmp_path, frame, trainers, loco_train_groups="DUKE")
    _, pooled = _run(tmp_path, frame, make_trainers(), "pooled")
    group = frame.set_index(STUDY_ID)[COLLECTION_GROUP]
    for call in trainers["image"].calls:
        assert set(group.loc[[*call["fit"], *call["selection"]]]) == {"DUKE"}
    assert read_json(train / "train_manifest.json")["loco_train_groups"] == ["DUKE"]
    manifest = read_json(out / "evaluation_manifest.json")
    assert manifest["loco_train_groups"] == ["DUKE"] and manifest["held_out_groups"] == {"1": "ISPY2", "2": "UCSF_SAGITTAL"}
    metrics = pd.read_csv(out / "validation_metrics.csv")
    assert metrics["loco_train_groups"].tolist() == ["DUKE"] * 2
    assert "loco_train_groups" not in pd.read_csv(pooled / "validation_metrics.csv").columns
    a, b = (pd.read_csv(d / "predictions_validation.csv") for d in (out, pooled))
    a, b = (p[p["branch"] == "image"].set_index(STUDY_ID) for p in (a, b))
    assert set(a.index) == {s for s in b.index if group[s] != "DUKE"}
    np.testing.assert_array_equal(a["label"], b.loc[a.index, "label"])


def test_other_collections_cannot_influence_the_model(tmp_path):
    """Corrupt every label and signal outside DUKE: checkpoints, thresholds and recalibration stay the same."""
    frame = make_pooled_frame(seed=1)
    corrupted = frame.copy()
    foreign = corrupted[COLLECTION_GROUP] != "DUKE"
    corrupted.loc[foreign, ["signal_image", "signal_tabular"]] += 7.0
    runs = [_run(tmp_path, f, make_trainers(), name, loco_train_groups="DUKE")
            for f, name in ((frame, "clean"), (corrupted, "corrupt"))]
    (t0, v0), (t1, v1) = runs
    for fold in ("fold_1", "fold_2"):
        a, b = (read_json(t / fold / "fold_manifest.json")["branch_artifacts"] for t in (t0, t1))
        assert a == b
    assert read_json(v0 / "decision_thresholds.json")["folds"] == read_json(v1 / "decision_thresholds.json")["folds"]


def test_resume_and_foreign_plan(tmp_path):
    frame = make_pooled_frame(seed=1)
    kw = dict(checkpoint_root=tmp_path, input_fingerprints={})
    cfg = loco_cfg(loco_train_groups="ISPY2")
    with pytest.raises(RuntimeError):
        run_training(cfg, _table(frame), make_trainers(fail_on_fold=2), **kw)
    trainers = make_trainers()
    train = run_training(cfg, _table(frame), trainers, **kw)
    assert [c["fold"] for c in trainers["image"].calls] == [2]
    # a plan written for all groups below the id of the restricted run is refused
    other = splits.make_split_plan(frame, loco_cfg())
    with pytest.raises(ArtifactMismatch):
        splits.save_split_plan(other, train / "split_manifest.csv")
        run_training(cfg, _table(frame), make_trainers(), **kw)


def test_rules_and_identity():
    assert "loco_train_groups" not in schema.train_identity(loco_cfg())
    a, b = loco_cfg(loco_train_groups="ISPY2,DUKE"), loco_cfg(loco_train_groups="DUKE,ISPY2")
    assert schema.train_id(a) == schema.train_id(b) != schema.train_id(loco_cfg())
    assert schema.train_id(loco_cfg(loco_train_groups="DUKE")) != schema.train_id(loco_cfg(loco_train_groups="ISPY2"))
    for bad, message in (({"split_scheme": "per_run"}, "leave_collection_out"),
                         ({"collection_filter": "ISPY2,UCSF_SAGITTAL"}, "not in the cohort"),
                         ({"loco_train_groups": ",".join(GROUPS)}, "every collection group")):
        with pytest.raises(schema.ConfigError, match=message):
            loco_cfg(**{"loco_train_groups": "DUKE", **bad})
    with pytest.raises(schema.ConfigError):
        loco_cfg(loco_train_groups="TCGA")


# ------------------------------------------------------------------------------------------------- pins
FPS = {f.key: f"fp:{f.key}" for f in schema.FIELDS.values() if f.section == "path" and f.identity}
BASE = {"cohort_profile": "pooled", "target": "hr_pos", "profile": "general", "phase_order": "explicit",
        "split_scheme": "leave_collection_out", "clinical_features_file": "duke.xlsx", "metadata_file": "m.csv",
        "mama_mia_cohort_file": "mama.csv"}
DCE = {"channel_set": "dce4", "phase_records_file": "p.csv", "mask_manifest_file": "k.csv",
       "mask_provider": "local_files", "mask_kind": "mixed", "mask_mode": "roi_crop", "mask_empty_policy": "error",
       "loss": "ce", "phase_count": "3", "batch_sampling": "balanced_collection", "branches": "image"}
R1 = {"branches": "image", "image_arch": "feature_lr", "image_feature_groups": "mricore", "pooled_mricore_file": "x.csv"}
PINS = [
    ({**BASE, "branches": "tabular"}, "tr-d83e7e882449", "ev-a0.5-aa2a1cd5"),
    ({**BASE, **DCE}, "tr-405a1bfed95a", "ev-a0.5-aa2a1cd5"),
    ({**BASE, **DCE, "multitask_targets": "her2_pos,pcr_pooled"}, "tr-f71c8d87d2a4", "ev-a0.5-aa2a1cd5"),
    ({**BASE, **DCE, "split_scheme": "final", "tcga_cohort_file": "t.csv"}, "tr-fa2014156da6", "ev-a0.5-aa2a1cd5"),
    ({**BASE, **DCE, "split_scheme": "per_run", "collection_filter": "DUKE,UCSF_SAGITTAL"}, "tr-efb3150dd9f0",
     "ev-a0.5-aa2a1cd5"),
    ({**BASE, **R1}, "tr-a683d8ab852d", "ev-a0.5-aa2a1cd5"),
    ({**BASE, **R1, "branches": "image,tabular", "fusion_alpha_selection": "inner"}, "tr-1090c0e16227",
     "ev-ainner-63d9a84c"),
    ({**BASE, "branches": "tabular", "target": "subtype4_hr", "threshold_strategy": "fixed_0.5"}, "tr-11c090b75820",
     "ev-a0.5-a285eb9d"),
    ({"box_mode": "roi_crop", "annotation_boxes_file": "b"}, "tr-1ff2d65d4d01", "ev-a0.5-aa2a1cd5"),
    ({}, "tr-5fa2228f76b9", "ev-a0.5-aa2a1cd5"),
]


@pytest.mark.parametrize("values, train, evaluation", PINS)
def test_ids_from_before_p5c_are_unchanged(values, train, evaluation):
    """Generated before the fields recalibration, loco_train_groups and duke_lesion_source existed. Never re-pin."""
    cfg = schema.resolve("validate", values)
    assert (schema.train_id(cfg, FPS), schema.eval_id(cfg)) == (train, evaluation)
    explicit = schema.resolve("validate", {**values, "recalibration": "none", "duke_lesion_source": "mask"})
    assert (schema.train_id(explicit, FPS), schema.eval_id(explicit)) == (train, evaluation)
    json.dumps(schema.train_identity(cfg))
