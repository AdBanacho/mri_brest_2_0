"""End-to-end smoke run of the P5c options through the CLI: R1-single transfer, Duke boxes, recalibration (CPU)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from mribreast import cli
from mribreast.contracts import COLLECTION, STUDY_ID
from tests.e2e.test_e2e_pooled_models import _run
from tests.pooled_world import feature_overrides, world_cfg, write_world
from tests.unit.test_pooled_duke_box import single_study, write_boxes

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return write_world(tmp_path_factory.mktemp("p5c_e2e"))


def test_r1_single_transfer_with_recalibration(world, tmp_path):
    out = _run(world, tmp_path, **{**feature_overrides(world, "feature_mlp", "mricore"), "loco_train_groups": "DUKE",
                                   "multitask_targets": "her2_pos", "mlp_hidden_layers": "8", "epoch": "3",
                                   "ensemble_seeds": "2", "recalibration": "platt"})
    metrics = pd.read_csv(out / "validation_metrics.csv")
    assert metrics["held_out_group"].tolist() == ["ISPY2", "UCSF_SAGITTAL"]
    assert metrics["loco_train_groups"].tolist() == ["DUKE", "DUKE"]
    collection = world["studies"].set_index(STUDY_ID)[COLLECTION]
    inner = pd.read_csv(out / "predictions_calibration.csv", dtype={STUDY_ID: str})
    outer = pd.read_csv(out / "predictions_validation.csv", dtype={STUDY_ID: str})
    assert set(collection.loc[inner[STUDY_ID]]) == {"DUKE"} and "DUKE" not in set(collection.loc[outer[STUDY_ID]])
    assert (outer["probability_recalibrated"] == outer["prob_1"]).all()
    assert (out / "recalibration_parameters.csv").is_file()
    assert json.loads((out / "evaluation_manifest.json").read_text())["recalibration"] == "platt"
    assert cli.main(["summarize", "--validation_root", str(tmp_path / "val"), "--summary_root", str(tmp_path / "s")]) == 0


@pytest.mark.parametrize("train_groups", ["", "DUKE"])
def test_duke_box_crops_in_a_pooled_cnn_run(world, tmp_path, train_groups):
    boxes, _ = write_boxes(world)
    out = _run(world, tmp_path, duke_lesion_source="annotation_box", annotation_boxes_file=boxes,
               box_missing_policy="drop", epoch="1", **({"loco_train_groups": train_groups} if train_groups else {}))
    train = tmp_path / "ckpt" / out.parent.name
    branch = json.loads(next(train.glob("fold_1/image/**/image_branch.json")).read_text())
    assert "annotation_box" in json.dumps(branch) and "requires_box_at_inference" in json.dumps(branch)
    held = pd.read_csv(out / "validation_metrics.csv")["held_out_group"].tolist()
    assert held == (["ISPY2", "UCSF_SAGITTAL"] if train_groups else ["DUKE", "ISPY2", "UCSF_SAGITTAL"])
    predictions = pd.read_csv(out / "predictions_validation.csv", dtype={STUDY_ID: str})
    if not train_groups:         # patients without an unambiguous box are left out, nobody else
        frame = cli.build_cohort(world_cfg(world)).frame
        expected = set(single_study(frame)[STUDY_ID]) - set(frame.loc[frame["cohort_role"] == "external_test", STUDY_ID])
        assert set(predictions[STUDY_ID]) == expected
