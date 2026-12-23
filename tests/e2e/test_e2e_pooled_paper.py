"""``paper --study`` on evaluations that train and validate really wrote, with Grad-CAM cases and the R2 site probe."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mribreast import cli
from mribreast.artifacts import read_json
from mribreast.reporting.paper import study_main
from tests.e2e.test_e2e_pooled_models import _argv, _run
from tests.pooled_world import world_cfg, write_world

pytestmark = pytest.mark.slow


def test_pcr_paper_with_rendered_cases(tmp_path):
    world = write_world(tmp_path / "world", n_external=16)
    evaluation = _run(world, tmp_path, target="pcr_pooled", branches="image,tabular", multitask_targets="hr_pos", ensemble_seeds="2",
                      epoch="1", feature_model="logreg", prediction_time="post_biopsy", feature_groups="clinical,pathology",
                      fusion_alpha_selection="inner", recalibration="platt", report_unit="patient",
                      experiment_id="P01_R2__main")
    out = tmp_path / "paper"
    assert study_main(["--study", "pcr", "--validation_root", str(tmp_path / "val"), "--out", str(out), "--n_boot", "100",
                       "--tif_dpi", "100", "--render_images"]) == 0
    slots = pd.read_csv(out / "slots.csv", keep_default_na=False).set_index("slot")
    assert slots.loc[["fig1", "fig3", "table2", "S3"], "status"].tolist() == ["done"] * 4, slots["reasons"].to_dict()
    assert slots.loc["fig6", "status"] == "done", slots.loc["fig6", "reasons"]
    assert (out / "figures" / "fig6_cases.tif").is_file()
    probe = pd.read_csv(out / "tables" / "S5_collection_probe.csv")
    assert probe["Representation"].str.startswith("Image model held out on").any()
    assert evaluation.parent.name in slots.loc["table2", "sources"]
    # the flow and Table 2 count the evaluated patients
    evaluated = pd.read_csv(evaluation / "predictions_validation.csv").query("branch == 'fusion'")
    flow = pd.read_csv(out / "source_data" / "fig1_flow.csv")
    assert flow.loc[flow["stage"] == "analysed", "patients"].sum() == len(evaluated)
    assert np.isfinite(probe["raw_auc"]).all()


def test_one_training_gives_main_target_and_heads_in_the_receptor_paper(tmp_path):
    """train once (TN), validate the main target and one head through the CLI; the paper fills both rows from it."""
    world = write_world(tmp_path / "world", n_external=16)
    setup = dict(target="tn_hr", branches="image,tabular", multitask_targets="hr_pos,her2_pos", ensemble_seeds="2", epoch="2",
                 checkpoint_tie_break="val_loss", feature_model="logreg", feature_groups="clinical", experiment_id="P02_R2__tn")
    evaluation = dict(fusion_alpha_selection="inner", recalibration="platt", report_unit="patient")
    main = _run(world, tmp_path, **setup, **evaluation)
    checkpoints = sorted(p.stat().st_mtime_ns for p in (tmp_path / "ckpt").rglob("*.ckpt"))
    cfg = world_cfg(world, "validate", validation_root=str(tmp_path / "val"), checkpoint_root=str(tmp_path / "ckpt"),
                    logs_root=str(tmp_path / "logs"), eval_head="hr_pos", **setup, **evaluation)
    assert cli.main(["validate", *_argv(cfg, "validate")]) == 0
    assert checkpoints and sorted(p.stat().st_mtime_ns for p in (tmp_path / "ckpt").rglob("*.ckpt")) == checkpoints
    head = next(d for d in main.parent.glob("ev-*") if d != main)
    assert read_json(head / "evaluation_manifest.json")["evaluated_head"]["trained_with_main_target"] == "tn_hr"
    out = tmp_path / "paper"
    assert study_main(["--study", "receptor", "--validation_root", str(tmp_path / "val"), "--out", str(out), "--n_boot", "100",
                       "--tif_dpi", "100"]) == 0
    slots = pd.read_csv(out / "slots.csv", keep_default_na=False).set_index("slot")
    assert all(d.name in slots.loc["table2", "sources"] for d in (main, head)), slots.loc["table2"].to_dict()
    assert "hr_pos" in str(read_json(out / "numbers.json")["evaluated_heads"])
