"""Contracts between the pooled tasks: the files that the real preparation commands write (P2 phases, P3 masks, P5b
features) are the only inputs of training, validation and ``paper --study``. Only the segmenter, the encoder and
PyRadiomics are stand-ins (``mribreast.synthetic.pooled``); no intermediate file is written by hand."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mribreast import cli
from mribreast.contracts import COLLECTION, PATIENT_ID, STUDY_ID
from mribreast.reporting.paper import study_main
from mribreast.synthetic.pooled import SIGNALS, BoxSegmenter, prepare_release, write_release
from tests.e2e.test_e2e_pooled_models import _run
from tests.pooled_world import feature_overrides, world_cfg

pytestmark = pytest.mark.slow

T0 = {"feature_model": "logreg", "feature_groups": "clinical,pathology", "prediction_time": "post_biopsy",
      "branches": "image,tabular", "fusion_alpha_selection": "inner"}
AGE = {"feature_model": "logreg", "feature_groups": "clinical", "branches": "image,tabular", "fusion_alpha_selection": "inner"}
#: what configs/pooled/base.conf fixes for every run
FIXED = {"selection_split": "separate", "recalibration": "platt", "report_unit": "patient", "mask_provenance": "frozen_external",
         "mask_missing_policy": "drop", "mask_empty_policy": "drop", "mask_invalid_policy": "error",
         "threshold_calibration_folds": "3", "threshold_strategy": "balanced_accuracy"}


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    return write_release(tmp_path_factory.mktemp("release"), n_duke=36, n_external=16, signals=SIGNALS["all"])


@pytest.fixture(scope="module")
def world(release):
    """The written paths in the form ``tests.pooled_world.world_cfg`` takes."""
    paths = prepare_release(release)
    base = {"profile": "general", "phase_order": "explicit", "phase_count": "3", "cohort_profile": "pooled",
            **{k: paths[k] for k in ("clinical_features_file", "metadata_file", "image_root", "mama_mia_cohort_file")}}
    return {"root": release["root"], "base": base, **paths}


@pytest.fixture(scope="module")
def campaign(world, tmp_path_factory):
    """One small run per kind of configuration of ``configs/pooled``; {name: evaluation directory}."""
    root = tmp_path_factory.mktemp("campaign")
    cnn = {**FIXED, "batch_sampling": "balanced_group", "epoch": "1"}
    rad, r1 = ({k: v for k, v in {**FIXED, **feature_overrides(world, "feature_lr", g)}.items() if not k.startswith("mask_")
                or v is None} for g in ("radiomics_pooled", "mricore"))
    r1mt = {k: v for k, v in {**FIXED, **feature_overrides(world, "feature_mlp", "mricore")}.items()
            if not k.startswith("mask_") or v is None}
    for overrides in (rad, r1, r1mt):       # frozen features need no mask settings
        overrides.update(dict.fromkeys(("mask_provenance", "mask_missing_policy", "mask_invalid_policy")))
        overrides["phase_records_file"] = world["phase_records_file"]
    for overrides in (rad, r1):             # 3072 columns: a short penalty search is enough here
        overrides.update(logreg_cs="3", logreg_cv_folds="2")
    r1mt.update(epoch="3", mlp_hidden_layers="8", batch_sampling="balanced_group")
    runs = {
        "P01_R2__pcr": {**cnn, **T0, "target": "pcr_pooled", "multitask_targets": "hr_pos,tn_hr", "ensemble_seeds": "2"},
        "P02_R2__tn": {**cnn, **AGE, "target": "tn_hr", "multitask_targets": "hr_pos,pcr_pooled"},
        "P03_R1__pcr": {**r1, "target": "pcr_pooled"},
        "P03_R1__tn": {**r1, "target": "tn_hr"},
        "P04_R1__single": {**r1, "target": "tn_hr", "loco_train_groups": "ISPY2"},
        "P05_RAD__pcr": {**rad, **T0, "target": "pcr_pooled"},
        "P06_RAD__tn": {**rad, "target": "tn_hr"},
        "P07_R1-mt__pcr": {**r1mt, "target": "pcr_pooled", "multitask_targets": "hr_pos,tn_hr"},
        "F01_R2__tcga_tn": {**cnn, "target": "tn_hr", "split_scheme": "final", "tcga_cohort_file": world["tcga_cohort_file"]},
        "O08_R2__index_pcr": {**cnn, "target": "pcr_pooled", "phase_selection": "index"},
        "O10_R2__box_pcr": {**cnn, "target": "pcr_pooled", "duke_lesion_source": "annotation_box",
                            "annotation_boxes_file": world["annotation_boxes_file"], "box_missing_policy": "drop"},
    }
    out = {}
    for name, overrides in runs.items():
        before = set((root / "val").glob("tr-*/ev-*"))
        _run(world, root, experiment_id=name, **overrides)
        (out[name],) = set((root / "val").glob("tr-*/ev-*")) - before
    return root, out


def _table(world, key):
    return pd.read_csv(world[key], dtype=str, keep_default_na=False)


def test_ids_of_every_file_agree(world):
    """Phase records, masks and both feature tables name the same studies and patients, and the cohort finds them."""
    records, masks = _table(world, "phase_records_file"), _table(world, "mask_manifest_file")
    owner = records.set_index(STUDY_ID)[PATIENT_ID]
    assert set(masks[STUDY_ID]) <= set(owner.index)
    assert (masks[PATIENT_ID] == owner.loc[masks[STUDY_ID]].to_numpy()).all()
    assert (masks["series_id"] == records.set_index(STUDY_ID)["pre_series"].loc[masks[STUDY_ID]].to_numpy()).all()
    assert set(masks["mask_origin"]) == {"expert_mama_mia", "expert_duke_mapped", "predicted_mri_core", "tcga_lesion"}
    cfg = world_cfg(world, target="hr_pos", tcga_cohort_file=world["tcga_cohort_file"])
    cohort = cli.build_cohort(cfg).frame
    assert set(cohort[COLLECTION]) == {"DUKE", "ISPY1", "ISPY2", "NACT", "TCGA"}
    assert set(cohort.loc[cohort[COLLECTION] != "DUKE", STUDY_ID]) == set(records.loc[records["collection"] != "DUKE", STUDY_ID])
    for key in ("pooled_mricore_file", "pooled_radiomics_file"):
        features = _table(world, key)
        assert set(features[STUDY_ID]) == set(masks[STUDY_ID])                 # every mask was usable
        assert set(features[COLLECTION]) == set(cohort[COLLECTION])            # canonical names (TCGA, not TCGA-BRCA)
        both = cohort.merge(features[[STUDY_ID, PATIENT_ID]], on=STUDY_ID)
        assert len(both) and (both[f"{PATIENT_ID}_x"] == both[f"{PATIENT_ID}_y"]).all()


def test_every_patient_of_the_release_is_accounted_for(world):
    """Nothing is missing, and the lists to review hold exactly the Duke studies the release breaks on purpose."""
    pooled = Path(world["phase_records_file"]).parent
    masks = pooled / "segmentation" / "completeness"
    for folder, part, reasons in ((pooled / "completeness", "images", {"phase_unparseable", "missing_post_contrast"}),
                                  (masks, "masks", {"ambiguous_patient_studies: no eligible annotation box"}),
                                  (masks, "masks_tcga", set())):
        found = json.loads((folder / f"{part}.json").read_text(encoding="utf-8"))
        review = pd.read_csv(folder / f"{part}_review.csv", dtype=str)
        assert found["n_missing"] == 0 and found["status"] == ("review" if reasons else "complete"), (part, found)
        assert set(review["reason"]) == reasons and set(review["collection"]) <= {"DUKE"}


def test_planes_phases_and_masks_survive_the_chain(world):
    """The conversions keep the acquisition plane, and the mask still covers the lesion that enhances."""
    from mribreast.prepare.pooled_studies import load_studies, load_volumes

    records = _table(world, "phase_records_file")
    assert dict(records.groupby("collection")["plane"].agg(lambda s: "|".join(sorted(set(s))))) == {
        "DUKE": "axial", "ISPY1": "sagittal", "ISPY2": "axial", "NACT": "sagittal", "TCGA-BRCA": "axial"}
    rule = records.set_index("patient_id")
    assert rule.loc["ISPY1_1003", ["primary_rule", "time_status"]].tolist() == ["index", "missing"]
    assert set(rule.loc[rule["collection"] == "ISPY2", "time_phases"]) == {"0|2|5"}
    assert set(rule.loc[rule["collection"] == "NACT", "late_rule"]) == {"same_as_early"}
    studies, _ = load_studies(world["phase_records_file"], world["mask_manifest_file"])
    for study in studies:
        volumes = load_volumes(study)
        gain = volumes.images["early"] / volumes.images["pre"]
        assert gain[volumes.mask].min() > 1.2 and np.median(gain[~volumes.mask]) == pytest.approx(1.0, abs=0.02), study
        assert gain[~volumes.mask].max() == pytest.approx(1.0, abs=0.02), study.study_id


def test_every_run_trains_and_validates_on_the_written_files(world, campaign):
    _, runs = campaign
    collection = _table(world, "phase_records_file").set_index(STUDY_ID)["collection"].replace("TCGA-BRCA", "TCGA")
    for name, out in runs.items():
        predictions = pd.read_csv(out / "predictions_validation.csv", dtype={STUDY_ID: str})
        evaluated = set(collection.loc[predictions[STUDY_ID]])
        if name.startswith("F"):
            assert evaluated == {"TCGA"}
        elif "single" in name:
            assert "ISPY2" not in evaluated and "TCGA" not in evaluated
        else:
            assert evaluated == {"DUKE", "ISPY1", "ISPY2", "NACT"}, name
        assert np.isfinite(predictions["probability_recalibrated"]).all()
        assert json.loads((out / "evaluation_manifest.json").read_text())["report_unit"] == "patient"


def test_segmentation_training_sets_reach_every_run(campaign):
    """Pooled design 5.6: which cohorts trained the segmenter behind the masks is recorded with every trained model,
    from the masks themselves (networks) or from the provenance of the frozen features (R1, R1-mt, RAD)."""
    root, runs = campaign
    for name, out in runs.items():
        train = root / "ckpt" / out.parent.name
        text = (train / "train_manifest.json").read_text(encoding="utf-8")
        if "_R2__" in name:
            text = "".join(p.read_text(encoding="utf-8") for p in train.glob("fold_1/image/**/image_branch.json"))
        assert BoxSegmenter.training["known_overlap"] in text, name
        assert "MAMA-MIA expert-corrected" in text, name


def test_predictor_matrices_hold_only_features(campaign):
    """The columns every frozen-feature and tabular model was fitted on, as saved with the model: features of the two
    groups, age and receptors; never a collection, scanner, plane, field strength, spacing or phase time."""
    root, runs = campaign
    feature = re.compile(r"mricore_(pre|early|late|enh)_\d{3}|radiomics_(shape|(pre|early|late|enh)_[a-z]+)_\w+"
                         r"|age_at_diagnosis_years|pathology_hr|pathology_her2")
    checked = 0
    for name, out in runs.items():
        for path in (root / "ckpt" / out.parent.name).glob("fold_*/**/*_branch.json"):
            fitted = json.loads(path.read_text(encoding="utf-8"))
            columns = [c for k in ("continuous_columns", "categorical_columns", "columns") for c in fitted.get(k) or []]
            assert not [c for c in columns if not feature.fullmatch(c)], (name, path.name)
            checked += bool(columns)
    assert checked >= 3 * 7 - 1          # P01 (T0), P02 (AGE), R1 twice, single (2 folds), RAD twice (+ T0)


#: reasons a slot may be open here: runs and inputs this small campaign leaves out, or collections too small to combine
OPEN = re.compile("no finished evaluation of|recorded in no input file|segmentation evaluation not given|"
                  "no random-effects summary|seed spread on|hardware is not recorded|campaign v2 has no results|never filled from v1|"
                  "I-SPY2 treatment arm|random_effects needs|the interval|fewer than two|not estimable")


@pytest.mark.parametrize("study, slots", [
    ("pcr", ["fig1", "fig2", "fig3", "fig5", "table2", "table4", "S3", "S5", "S7"]),
    ("receptor", ["fig1", "fig2", "S3", "S5", "S7"])])
def test_paper_reads_the_real_outputs(world, campaign, tmp_path, study, slots):
    root, runs = campaign
    out = tmp_path / study
    assert study_main(["--study", study, "--validation_root", str(root / "val"), "--out", str(out), "--n_boot", "100",
                       "--tif_dpi", "72", "--render_images"]) == 0
    table = pd.read_csv(out / "slots.csv", keep_default_na=False).set_index("slot")
    assert set(table.loc[slots, "status"]) == {"done"}, table["reasons"].to_dict()
    for slot, reasons in table.loc[table["status"] != "manual", "reasons"].items():
        assert all(OPEN.search(r) for r in reasons.split("; ") if r), (slot, reasons)
    # the flow accounts for every patient of the cohort files, and ends with the evaluated ones
    flow = pd.read_csv(out / "source_data" / "fig1_flow.csv")
    count = flow.groupby("stage")["patients"].sum()
    assert count["available"] == count.get("excluded", 0) + count["analysed"]
    main = {"pcr": ["P01_R2__pcr"], "receptor": ["P02_R2__tn", "F01_R2__tcga_tn"]}[study]
    evaluated = [pd.read_csv(runs[m] / "predictions_validation.csv").query("branch == 'image'")[PATIENT_ID] for m in main]
    assert count["analysed"] == sum(p.nunique() for p in evaluated)
    details = pd.read_csv(out / "tables" / "S8_model_details.csv", keep_default_na=False).set_index("Setting")
    if study == "receptor":      # the TCGA cohort file is named by the final run only; its patients still have receptors
        assert "disagrees" not in table.loc["table1", "reasons"]
        table1 = pd.read_csv(out / "tables" / "table1_characteristics.csv").set_index("Characteristic")
        assert table1.filter(regex="TCGA").loc["  Positive"].iloc[0, 0] == "8/16 (50)"
    if study == "pcr":      # settings of image networks are not reported for the MLP on frozen features
        assert details.loc["mri_model", "R2"] == "fcn" and details.loc["mri_model", "R1-mt"] == ""
        assert details.loc["epoch", "R1-mt"] == "3"


def test_make_synthetic_option(tmp_path, capsys):
    assert cli.main(["make-synthetic", "--pooled", "none", "--out", str(tmp_path / "s"), "--n_patients", "12"]) == 0
    text = capsys.readouterr().out
    paths = json.loads(text[text.rindex("\n{") + 1:])
    assert {"phase_records_file", "mask_manifest_file", "pooled_mricore_file"} <= set(paths)
    assert all(Path(p).exists() for p in paths.values())
