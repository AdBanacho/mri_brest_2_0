"""End-to-end smoke runs of the pooled models through the CLI (task P5): synthetic collections, tiny volumes, CPU."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from mribreast import cli
from mribreast.config import schema
from mribreast.contracts import COLLECTION, STUDY_ID
from tests.pooled_world import feature_overrides, world_cfg, write_world

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return write_world(tmp_path_factory.mktemp("pooled_e2e"))


def _argv(cfg, stage):
    out = []
    for f in schema.fields_for_stage(stage):
        value = schema.format_value(f, cfg[f.key]) if f.key in cfg else ""
        if value != "":
            out += [f"--{f.key}", value]
    return out


def _run(world, tmp_path, **overrides) -> Path:
    roots = {"checkpoint_root": str(tmp_path / "ckpt"), "logs_root": str(tmp_path / "logs")}
    evaluation = {k: overrides.pop(k) for k in list(overrides) if schema.FIELDS[k].section == "validate"}
    cfg = world_cfg(world, **roots, **overrides)
    assert cli.main(["prepare", *_argv(cfg, "prepare")]) == 0
    assert cli.main(["train", *_argv(cfg, "train")]) == 0
    val = world_cfg(world, "validate", validation_root=str(tmp_path / "val"), **roots, **overrides, **evaluation)
    assert cli.main(["validate", *_argv(val, "validate")]) == 0
    return next((tmp_path / "val").glob("tr-*/ev-*"))


def test_r2_multitask_ensemble_loco_with_inner_alpha(world, tmp_path):
    out = _run(world, tmp_path, target="pcr_pooled", branches="image,tabular", multitask_targets="hr_pos,subtype4_hr",
               ensemble_seeds="2", epoch="1", feature_model="logreg", prediction_time="post_biopsy",
               feature_groups="clinical,pathology", fusion_alpha_selection="inner")
    assert out.name.startswith("ev-ainner-")
    metrics = pd.read_csv(out / "validation_metrics.csv")
    assert metrics["held_out_group"].tolist() == ["DUKE", "ISPY2", "UCSF_SAGITTAL"]
    assert metrics["fusion_auc_roc"].notna().all() and set(metrics["fusion_alpha_selected"]) <= {0.25, 0.5, 0.75}
    train = tmp_path / "ckpt" / out.parent.name
    branch = json.loads((train / "fold_1" / "image" / "seed_42" / "image_branch.json").read_text())
    assert branch["label_masking"]["auxiliary_only_studies"] > 0
    assert set(branch["sampling"]["groups"]) == {"ISPY1", "ISPY2", "NACT"}
    manifest = json.loads((train / "train_manifest.json").read_text())
    assert "study_images" in manifest["input_fingerprints"]
    assert cli.main(["summarize", "--validation_root", str(tmp_path / "val"), "--summary_root", str(tmp_path / "s")]) == 0


def test_r1_final_model_on_tcga(world, tmp_path):
    out = _run(world, tmp_path, **{**feature_overrides(world, "feature_mlp", "mricore,radiomics_pooled"),
                                   "split_scheme": "final", "multitask_targets": "her2_pos,pcr_pooled",
                                   "mlp_hidden_layers": "8", "epoch": "3", "ensemble_seeds": "2"})
    predictions = pd.read_csv(out / "predictions_validation.csv")
    collection = world["studies"].set_index(STUDY_ID)[COLLECTION]
    assert set(collection.loc[predictions[STUDY_ID]]) == {"TCGA"}


def test_radiomics_logistic_fused_with_t0(world, tmp_path):
    out = _run(world, tmp_path, **{**feature_overrides(world, "feature_lr", "radiomics_pooled"),
                                   "target": "pcr_pooled", "branches": "image,tabular", "feature_model": "logreg",
                                   "prediction_time": "post_biopsy", "feature_groups": "clinical,pathology"})
    manifest = json.loads((out / "evaluation_manifest.json").read_text())
    assert manifest["branches_evaluated"] == ["image", "tabular", "fusion"] and manifest["fusion_alpha"] == 0.5
