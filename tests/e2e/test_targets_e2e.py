"""Fast end-to-end run of non-Oncotype targets through the real CLI (train -> validate -> summarize -> paper).

Tabular only on the synthetic Duke tables (no images), so it runs in seconds and is not marked ``slow``.
Checks that the label comes from the target, the target's sources never reach the tabular branch, the master
split is shared by two targets, and summarize/paper keep every target apart from Oncotype.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from mribreast.cli import main
from mribreast.synthetic.duke import write_duke_tables

FAST = ["--num_folds", "3", "--threshold_calibration_folds", "2", "--branches", "tabular", "--profile", "general",
        "--phase_order", "explicit", "--feature_groups", "clinical,kinetic", "--feature_model", "xgboost", "--xgb_n_estimators", "20",
        "--feature_selector", "none", "--xgb_n_jobs", "1", "--lasso_n_jobs", "1", "--split_scheme", "master"]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("targets")
    tables = write_duke_tables(root / "data", n_patients=72, seed=5)
    paths = ["--clinical_features_file", str(tables["clinical_features_file"]),
             "--metadata_file", str(tables["metadata_file"]),
             "--imaging_features_file", str(tables["imaging_features_file"])]
    for key in ("prepared_root", "subtraction_root", "logs_root", "checkpoint_root", "validation_root"):
        paths += [f"--{key}", str(root / key)]
    for target in ("er_pos", "grade3"):
        argv = [*paths, *FAST, "--target", target]
        assert main(["train", *argv]) == 0
        assert main(["validate", *argv, "--validate_num_workers", "0"]) == 0
    oncotype = [*paths, *FAST[:-2]]   # Oncotype, per-run split: the existing default path
    assert main(["train", *oncotype]) == 0
    assert main(["validate", *oncotype, "--validate_num_workers", "0"]) == 0
    assert main(["summarize", "--validation_root", str(root / "validation_root"), "--summary_root",
                 str(root / "summary"), "--expected_folds", "3"]) == 0
    return root


def _evals(root: Path) -> dict[str, Path]:
    out = {}
    for flag in (root / "validation_root").glob("tr-*/ev-*/COMPLETE"):
        config = json.loads((flag.parent / "validation_config.json").read_text(encoding="utf-8"))
        out[config.get("target", "oncotype")] = flag.parent
    return out


def test_label_and_predictors_follow_the_target(runs):
    evals = _evals(runs)
    assert set(evals) == {"er_pos", "grade3", "oncotype"}
    for target in ("er_pos", "grade3"):
        manifest = json.loads((evals[target] / "evaluation_manifest.json").read_text(encoding="utf-8"))
        assert manifest["label_definition"]["scheme"] == target
        train_dir = runs / "checkpoint_root" / evals[target].parent.name
        cohort = pd.read_csv(train_dir / "cohort.csv")
        assert "master_fold" in cohort.columns
        audit = pd.read_csv(train_dir / "cohort_audit.csv")
        assert "target_value" in audit.columns and "oncotype_score" not in audit.columns
        assert audit.loc[audit["included"] == False, "reason"].str.startswith(  # noqa: E712
            ("target_", "no_clinical", "phase", "missing")).all()
        # the tabular branch never sees the target's own source
        source = {"er_pos": "pathology_er", "grade3": "pathology_grade"}[target]
        assert source not in cohort.columns
    onc = json.loads((evals["oncotype"] / "evaluation_manifest.json").read_text(encoding="utf-8"))
    assert onc["label_definition"]["scheme"] == "oncotype_binary_18"


def test_master_split_is_shared_between_targets(runs):
    evals = _evals(runs)
    folds = {}
    for target in ("er_pos", "grade3"):
        cohort = pd.read_csv(runs / "checkpoint_root" / evals[target].parent.name / "cohort.csv",
                             dtype={"patient_id": str})
        folds[target] = cohort.groupby("patient_id")["master_fold"].first()
    common = folds["er_pos"].index.intersection(folds["grade3"].index)
    assert len(common) > 20
    assert (folds["er_pos"][common] == folds["grade3"][common]).all()


def test_summarize_keeps_targets_apart(runs):
    summary = runs / "summary"
    ranked = pd.read_csv(summary / "ranked_configurations.csv")
    assert len(ranked) == 1 and "target" not in ranked.columns          # Oncotype only, unchanged layout
    for target in ("er_pos", "grade3"):
        per = pd.read_csv(summary / "targets" / target / "ranked_configurations.csv")
        assert len(per) == 1 and per["run_id"].iloc[0] not in set(ranked["run_id"])
    table = pd.read_csv(summary / "targets" / "target_summary.csv")
    assert set(table["target"]) == {"er_pos", "grade3"}
    assert table["auc"].between(0, 1).all() and (table["auc_lo"] <= table["auc"]).all()
    er_flags = table.loc[table["target"] == "er_pos", "flag"].fillna("").astype(str)
    assert er_flags.str.startswith(("control+", "positive control not reached")).all()   # ER is the positive control


def test_paper_writes_table_s6_and_keeps_oncotype_tables(runs, tmp_path):
    out = tmp_path / "paper"
    assert main(["paper", "--validation_root", str(runs / "validation_root"), "--out", str(out),
                 "--n_boot", "100", "--formats", "png"]) == 0
    s6 = pd.read_csv(out / "tables" / "tableS6_multi_target.csv")
    assert set(s6["target"]) == {"er_pos", "grade3"}
    numbers = json.loads((out / "numbers.json").read_text(encoding="utf-8"))
    assert len(numbers["main_runs"]) == 1          # only the Oncotype evaluation feeds Tables 2-4
