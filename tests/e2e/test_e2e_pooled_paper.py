"""``paper --study`` on evaluations that train and validate really wrote, with Grad-CAM cases and the R2 site probe."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mribreast.reporting.paper import study_main
from tests.e2e.test_e2e_pooled_models import _run
from tests.pooled_world import write_world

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
