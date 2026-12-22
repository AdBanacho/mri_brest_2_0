"""External validation of a non-Oncotype target: AUC with CI, calibration and operating point on the harmonised column."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mribreast.data import targets as T
from mribreast.data.external import ExternalCohortSource
from mribreast.protocol.external import run_external_evaluation
from mribreast.protocol.train import run_training
from mribreast.protocol.validate import run_validation
from mribreast.reporting.external import METRIC_COLUMNS, SURROGATE_NOTE, target_validation
from mribreast.synthetic.external import write_external_cohort
from tests.fakes import make_cfg, make_fake_cohort, make_trainers

FPS = {"clinical_features_file": "sha256:clinical", "metadata_file": "sha256:meta"}
GENERAL = {"profile": "general", "phase_order": "explicit", "target": "er_pos"}


@pytest.fixture(scope="module")
def er_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("exttarget")
    cohort = make_fake_cohort(40)
    cohort = dataclasses.replace(cohort, label=T.get_target("er_pos").label_definition())
    trainers = make_trainers(("image",))
    run_training(make_cfg("train", branches="image", **GENERAL), cohort, trainers, checkpoint_root=tmp / "ck",
                 input_fingerprints=FPS)
    run_validation(make_cfg("validate", branches="image", **GENERAL), cohort, trainers, checkpoint_root=tmp / "ck",
                   validation_root=tmp / "val", input_fingerprints=FPS)
    info = write_external_cohort(tmp / "external", dataset="tcga_breast", n_patients=30, phases=4, shape=(6, 6, 3))
    external = ExternalCohortSource(info["cohort_file"]).load(make_cfg("validate", phase_count=3, **GENERAL))
    assert external.label.scheme == "er_pos"
    er = pd.to_numeric(external.frame["er"], errors="coerce").fillna(0.5).to_numpy()
    external.frame["signal_image"] = 2.0 * (er - 0.5) + np.random.default_rng(0).normal(size=len(er))
    cfg = make_cfg("validate", branches="image", external_cohort_file=str(info["cohort_file"]), **GENERAL)
    out = run_external_evaluation(cfg, cohort, external, trainers["image"], checkpoint_root=tmp / "ck",
                                  validation_root=tmp / "val", input_fingerprints=FPS,
                                  external_fingerprints={"cohort_file": "sha256:a", "images": "sha256:b"},
                                  dataset="tcga_breast")
    return out


def test_target_rows_are_written(er_run):
    out_dir = Path(er_run)
    metrics = pd.read_csv(Path(out_dir) / "external_metrics.csv")
    ens = metrics[metrics["model"] == "ensemble"]
    target = ens[ens["analysis"].str.startswith("target_")].set_index("analysis")
    assert {"target_auc", "target_brier", "target_calibration_intercept", "target_calibration_slope",
            "target_sensitivity", "target_specificity"} <= set(target.index)
    auc = target.loc["target_auc"]
    assert auc["surrogate"] == "er_pos" and 0.5 < auc["estimate"] <= 1 and auc["ci_low"] <= auc["estimate"]
    assert (ens["analysis"] == "auc").any()                     # the surrogate rows are still there
    report = (Path(out_dir) / "external_report.md").read_text(encoding="utf-8")
    assert "External validation of the target `er_pos`" in report and SURROGATE_NOTE not in report


def test_target_validation_unit():
    units = pd.DataFrame({"grade": [3, 3, 3, 1, 2, 2, np.nan, 3, 1, 2]})
    probs = np.column_stack([np.linspace(0.9, 0.1, 10), np.linspace(0.1, 0.9, 10)])
    probs[[0, 1, 2, 7], 1] = [0.8, 0.9, 0.7, 0.95]
    probs[:, 0] = 1 - probs[:, 1]
    rows = target_validation(units, probs, T.get_target("grade3"), threshold=0.5, positive=1).set_index("analysis")
    assert set(rows.reset_index().columns) == set(METRIC_COLUMNS[1:])
    assert rows.loc["target_auc", "n"] == 9 and rows.loc["target_auc", "n_positive"] == 4
    assert rows.loc["target_sensitivity", "estimate"] == pytest.approx(1.0)
    assert target_validation(units, probs, T.get_target("node_pos"), threshold=0.5, positive=1).empty
    sub = pd.DataFrame({"subtype": ["luminal_a", "luminal_b", "her2_enriched", "triple_negative"] * 3})
    p4 = np.tile(np.eye(4), (3, 1)) * 0.7 + 0.075
    multi = target_validation(sub, p4, T.get_target("subtype4"), threshold=None, positive=1)
    assert (multi["analysis"] == "target_ovr_auc").sum() == 4
    assert multi.set_index("analysis").loc["target_macro_auc", "estimate"] == pytest.approx(1.0)
