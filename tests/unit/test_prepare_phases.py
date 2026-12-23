"""P2 pooled image preparation: time-based DCE phase selection (prepare/phases.py), the per-study phase records the
``pooled-phases`` command writes, MAMA-MIA collection filtering (DUKE images never used), the Duke full-cohort
selection and the converter's series acquisition time. No network, no real data."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from mribreast.prepare import cli as prepare_cli
from mribreast.prepare import external as ext
from mribreast.prepare import mama_mia, phases

ROOT = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------- selection rule
@pytest.mark.parametrize("times, expected, early_rule, late_rule", [
    ([0, 132, 223, 315, 406, 498], (0, 1, 5), "window", "window"),           # ISPY2 axial: early 132 s, late 498 s
    ([0, 584, 714, 846, 977], (0, 1, 4), "first_post", "last_post"),         # Duke axial: 584 s is early, not late
    ([0, 165, 288, 411], (0, 1, 3), "window", "last_post"),                  # Duke axial, short protocol
    ([0, 378, 707], (0, 1, 2), "first_post", "last_post"),                   # ISPY1 sagittal
    ([0, 421, 782], (0, 1, 2), "first_post", "last_post"),                   # NACT sagittal
    ([0, 90, 120, 180, 240, 460, 520, 590], (0, 2, 6), "window", "window"),  # ties -> earlier; nearest to 525 s
    ([0, 400], (0, 1, 1), "first_post", "same_as_early"),                    # one post phase only
])
def test_time_based_selection(times, expected, early_rule, late_rule):
    sel = phases.select_phases(times, len(times))
    assert sel.time_status == "ok" and sel.primary_rule == "time"
    assert sel.time_phases == expected and sel.selected == expected
    assert (sel.early_rule, sel.late_rule) == (early_rule, late_rule)
    assert sel.index_phases == ((0, 1, 2) if len(times) > 2 else (0, 1, 1))


def test_absolute_clock_times_are_made_relative_across_midnight():
    sel = phases.select_phases([86390.0, 10.0, 140.0, 600.0], 4)       # 23:59:50 -> 00:00:10 ...
    assert sel.times_s == (0.0, 20.0, 150.0, 610.0)
    assert sel.time_phases == (0, 2, 3) and sel.early_rule == "window" and sel.late_rule == "last_post"


@pytest.mark.parametrize("times, n, status, primary, selected", [
    (None, 4, "missing", "index", (0, 1, 2)),
    ([0, 120], 3, "length_mismatch", "index", (0, 1, 2)),
    ([0, 300, 300], 3, "not_increasing", "index", (0, 1, 2)),
    (None, 2, "missing", "index", (0, 1, 1)),
    ([0], 1, "insufficient_phases", "none", ()),
])
def test_index_fallback_when_times_are_unusable(times, n, status, primary, selected):
    sel = phases.select_phases(times, n)
    assert sel.time_status == status and sel.primary_rule == primary and sel.selected == selected
    assert sel.time_phases == () and sel.usable == bool(selected)


def test_parse_times_and_dicom_times():
    assert phases.parse_times("[0, 132, 223]") == [0.0, 132.0, 223.0]
    assert phases.parse_times("0|132.5") == [0.0, 132.5]
    assert phases.parse_times([0, 1]) == [0.0, 1.0]
    for missing in (None, float("nan"), "", "nan", "[]", "[0, None]", "0|", "[0, 'x']"):
        assert phases.parse_times(missing) is None, missing
    assert phases.dicom_time_seconds("101530.5") == pytest.approx(36930.5)
    assert phases.dicom_time_seconds("10:15:30") == 36930.0
    assert phases.dicom_time_seconds("1015") == 36900.0
    assert phases.dicom_time_seconds("") is None and phases.dicom_time_seconds("256000") is None
    headers = [("a", SimpleNamespace(AcquisitionTime="101540", ContentTime="090000")),
               ("b", SimpleNamespace(AcquisitionTime="101530.25"))]
    assert phases.series_start_time(headers) == (pytest.approx(36930.25), "AcquisitionTime")
    assert phases.series_start_time([SimpleNamespace(ContentTime="000010")]) == (10.0, "ContentTime")
    assert phases.series_start_time([SimpleNamespace()]) == (None, "")


def test_phase_record_lists_both_selections():
    series = [f"s{k}" for k in range(6)]
    row = phases.phase_record(patient_id="ISPY2_1", study_id="st", collection="ISPY2", source="mama_mia",
                              series=series, times=[0, 132, 223, 315, 406, 498], time_source="mama_mia_table",
                              plane="axial", image_root="/img")
    assert list(row) == list(phases.RECORD_COLUMNS)
    assert (row["pre_series"], row["early_series"], row["late_series"]) == ("s0", "s1", "s5")
    assert row["time_series"] == "s0|s1|s5" and row["index_series"] == "s0|s1|s2"
    assert row["time_phases"] == "0|1|5" and row["index_phases"] == "0|1|2" and row["rules_agree"] == "0"
    assert row["time_early_s"] == "132" and row["time_late_s"] == "498" and row["phase_times_s"].startswith("0|132|")
    fallback = phases.phase_record(patient_id="p", study_id="t", collection="ISPY1", source="mama_mia",
                                   series=["a", "b", "c"], times=None, time_source="mama_mia_table")
    assert fallback["primary_rule"] == "index" and fallback["time_source"] == "" and fallback["time_series"] == ""
    assert (fallback["pre_series"], fallback["late_series"], fallback["rules_agree"]) == ("a", "c", "")


# ----------------------------------------------------------------------------- source adapters
def _mama_info() -> pd.DataFrame:
    return pd.DataFrame({
        "patient_id": ["DUKE_002", "ISPY1_1001", "ISPY1_1002", "ISPY2_100001", "NACT_01"],
        "dataset": ["DUKE", "ISPY1", "ISPY1", "ISPY2", "NACT"],
        "view": ["axial", "sagittal", "sagittal", "axial", "sagittal"],
        "acquisition_times": ["[0, 165, 288, 411]", "[0, 378, 707]", float("nan"), "[0, 132, 223, 315, 406, 498]",
                              "[0, 421, 782]"]})


def _mama_study_table() -> pd.DataFrame:
    rows = []
    for case, n in (("ISPY1_1001", 3), ("ISPY1_1002", 3), ("ISPY2_100001", 6), ("NACT_01", 3), ("DUKE_002", 4)):
        pid = mama_mia.patient_id_for_case(case)
        rows.append({"patient_id": pid, "study_id": f"mamamia-{case}", "case_id": case,
                     "collection": mama_mia.collection_of(case),
                     "series_uids": "|".join(mama_mia.series_id_for(case, k) for k in range(n))})
    return pd.DataFrame(rows)


def test_mama_mia_records_exclude_duke_and_record_plane():
    records, audit = phases.mama_mia_records(_mama_study_table(), _mama_info(), "/m/nifti")
    by_case = {r["patient_id"]: r for r in records}
    assert set(by_case) == {"ISPY1_1001", "ISPY1_1002", "ISPY2_100001", "NACT_01"}
    assert by_case["ISPY2_100001"]["late_series"] == "mamamia-ISPY2_100001-0005"
    assert by_case["ISPY1_1001"]["plane"] == "sagittal" and by_case["ISPY2_100001"]["plane"] == "axial"
    assert by_case["ISPY1_1002"]["primary_rule"] == "index" and by_case["ISPY1_1002"]["time_status"] == "missing"
    duke = [a for a in audit if a["collection"] == "DUKE"]
    assert len(duke) == 1 and duke[0]["status"] == "excluded" and "duke_images_from_mama_mia" in duke[0]["reason"]


def test_tcga_records_take_times_from_the_study_table():
    cohort = pd.DataFrame({"patient_id": ["TCGA-AO-1", "TCGA-BH-2"], "study_id": ["S1", "S2"],
                           "collection": ["TCGA-BRCA"] * 2, "series_uids": ["a|b|c", "d|e|f"]})
    study = pd.DataFrame({"study_id": ["S1", "S2"], "series_uids": ["a|b|c", "d|e|x"],
                          "phase_times_s": ["0|90|500", "0|60|120"], "plane": ["sagittal", "axial"]})
    records, _ = phases.tcga_records(cohort, study, "/t/nifti")
    first, second = records
    assert first["time_phases"] == "0|1|2" and first["early_rule"] == "first_post" and first["late_rule"] == "window"
    assert first["plane"] == "sagittal" and first["time_source"] == "dicom_headers"
    assert second["time_status"] == "missing"          # the study table's phases are not the cohort's: no times


def _duke_digest() -> pd.DataFrame:
    rows = []
    for patient, study, descriptions in (
            ("Breast_MRI_001", "S1", ["ax dyn pre", "ax dyn 1st pass", "ax dyn 2nd pass", "ax dyn 3rd pass", "ax t1"]),
            ("Breast_MRI_002", "S2", ["ax 3d dyn", "Ph1/ax 3d dyn", "Ph2/ax 3d dyn", "Ph3/ax 3d dyn"]),
            ("Breast_MRI_003", "S3", ["ax dyn pre", "ax dyn 1st pass"]),
            ("Breast_MRI_004", "S4", ["ax dyn 1st pass", "ax dyn 2nd pass"])):
        for k, description in enumerate(descriptions):
            rows.append({"patient_id": patient, "study_id": study, "series_uid": f"{study}-{k}",
                         "series_description": description})
    frame = pd.DataFrame(rows)
    frame.insert(0, "row_index", range(len(frame)))
    return frame


def _duke_tree(tmp_path: Path) -> Path:
    from mribreast.prepare.dicom_to_nifti import SIDE_CAR_DIR

    root = tmp_path / "duke_nifti"
    (root / SIDE_CAR_DIR).mkdir(parents=True)
    clock = {"S1-0": 36000, "S1-1": 36000 + 150, "S1-2": 36000 + 280, "S1-3": 36000 + 520}
    for uid in ("S1-0", "S1-1", "S1-2", "S1-3", "S2-0", "S2-1", "S2-2", "S2-3", "S3-0"):
        (root / f"{uid}.nii.gz").write_bytes(b"")
        side = {"files": ["1-1.dcm"]}
        if uid in clock:
            side["acquisition_time_s"] = clock[uid]
        (root / SIDE_CAR_DIR / f"{uid}.json").write_text(json.dumps(side))
    return root


def test_duke_full_cohort_records_from_sidecars_then_mama_times(tmp_path):
    root = _duke_tree(tmp_path)
    records, audit = phases.duke_records(_duke_digest(), root, _mama_info())
    by_patient = {r["patient_id"]: r for r in records}
    assert set(by_patient) == {"Breast_MRI_001", "Breast_MRI_002"}
    one = by_patient["Breast_MRI_001"]
    assert one["series_uids"] == "S1-0|S1-1|S1-2|S1-3"                     # 'ax t1' is not a DCE phase
    assert one["time_source"] == "dicom_acquisition_time" and one["time_phases"] == "0|1|3"
    assert one["plane"] == "axial" and one["collection"] == "DUKE"
    two = by_patient["Breast_MRI_002"]                                       # no sidecar times: MAMA-MIA table
    assert two["time_source"] == "mama_mia_table" and two["time_phases"] == "0|1|3"
    reasons = {a["patient_id"]: a["reason"] for a in audit if a["status"] == "excluded"}
    assert reasons["Breast_MRI_003"].startswith("not_converted")
    assert reasons["Breast_MRI_004"] == "missing_pre_contrast"


def test_combine_refuses_a_patient_in_two_image_sources():
    row = phases.phase_record(patient_id="Breast_MRI_001", study_id="a", collection="DUKE", source="duke",
                              series=["x", "y"], times=None, time_source="")
    other = {**row, "study_id": "b", "source": "mama_mia"}
    with pytest.raises(phases.PhaseError, match="several image sources"):
        phases.combine([([row], []), ([other], [])])


# ----------------------------------------------------------------------------- the command and its manifest
def test_pooled_phases_command_writes_records_audit_and_summary(tmp_path):
    mama = tmp_path / "mama"
    mama.mkdir()
    _mama_study_table().to_csv(mama / "study_table.csv", index=False)
    _mama_info().to_csv(mama / "info.csv", index=False)
    tcga = tmp_path / "tcga"
    (tcga / "tables").mkdir(parents=True)
    pd.DataFrame({"patient_id": ["TCGA-AO-1"], "study_id": ["T1"], "collection": ["TCGA-BRCA"],
                  "series_uids": ["a|b|c"]}).to_csv(tcga / "cohort.csv", index=False)
    pd.DataFrame({"study_id": ["T1"], "series_uids": ["a|b|c"], "phase_times_s": ["0|140|520"],
                  "plane": ["axial"]}).to_csv(tcga / "tables" / "tcga_study_table.csv", index=False)
    duke_root = _duke_tree(tmp_path)
    _duke_digest().drop(columns="row_index").rename(columns={
        "patient_id": "Patient ID", "study_id": "Study Instance UID", "series_uid": "Series Instance UID",
        "series_description": "Series Description"}).to_csv(tmp_path / "digest.csv", index=False)
    out = tmp_path / "pooled"
    argv = ["pooled-phases", "--out_dir", str(out), "--mama_study_table", str(mama / "study_table.csv"),
            "--mama_table", str(mama / "info.csv"), "--mama_image_root", str(mama / "nifti"),
            "--tcga_cohort", str(tcga / "cohort.csv"), "--tcga_study_table", str(tcga / "tables" / "tcga_study_table.csv"),
            "--tcga_image_root", str(tcga / "nifti"), "--duke_metadata_file", str(tmp_path / "digest.csv"),
            "--duke_image_root", str(duke_root), "--mama_cohort", str(mama / "cohort.csv")]
    assert prepare_cli.main(argv) == 3 and not (out / "phase_records.csv").exists()   # studies nobody accounted for
    argv.append("--allow_incomplete")
    assert prepare_cli.main(argv) == 0                                     # registered in python -m mribreast.prepare
    records = pd.read_csv(out / "phase_records.csv", dtype=str, keep_default_na=False)
    assert list(records.columns) == list(phases.RECORD_COLUMNS)
    assert records.groupby("source").size().to_dict() == {"duke": 2, "mama_mia": 4, "tcga_breast": 1}
    assert not records["patient_id"].str.startswith("DUKE_").any()
    assert set(records["image_root"]) == {str(mama / "nifti"), str(tcga / "nifti"), str(duke_root)}
    # the pooled MAMA-MIA cohort holds I-SPY2 as well, never Duke, with the study ids of the phase records
    from mribreast.data.external import ExternalCohortSource
    cohort = pd.read_csv(mama / "cohort.csv", dtype=str, keep_default_na=False)
    assert set(cohort["collection"]) == {"ISPY1", "ISPY2", "NACT"}
    assert set(cohort["study_id"]) == set(records.loc[records["source"] == "mama_mia", "study_id"])
    assert len(ExternalCohortSource(mama / "cohort.csv").load({"phase_count": 2}).frame) == len(cohort)
    tcga_row = records.set_index("source").loc["tcga_breast"]
    assert tcga_row["time_series"] == "a|b|c" and tcga_row["early_rule"] == "window"
    audit = pd.read_csv(out / "phase_audit.csv", dtype=str, keep_default_na=False)
    assert list(audit.columns) == list(phases.AUDIT_COLUMNS)
    assert (audit["status"] == "included").sum() == len(records) and (audit["status"] == "excluded").sum() == 3
    summary = json.loads((out / "phase_summary.json").read_text())
    assert summary["rule_version"] == phases.RULE_VERSION and summary["studies"] == 7
    assert summary["early_window_s"] == [120.0, 180.0] and summary["late_window_s"] == [450.0, 600.0]
    assert summary["collections"]["ISPY1"]["primary_rule"] == {"index": 1, "time": 1}
    assert summary["collections"]["ISPY1"]["plane"] == {"sagittal": 2}
    assert summary["excluded"]["mama_mia:duke_images_from_mama_mia"] == 1
    text = json.dumps(summary)
    assert "ISPY2_100001" not in text and "Breast_MRI_001" not in text   # aggregates only
    # standalone entry point of the Slurm job; a missing required input fails loudly
    assert phases.main(argv[:3] + ["--allow_incomplete", "--sources", "tcga_breast", *argv[9:15]]) == 0
    with pytest.raises(phases.PhaseError, match="--tcga_cohort"):
        phases.main(["pooled-phases", "--out_dir", str(out), "--sources", "tcga_breast"])


# ----------------------------------------------------------------------------- MAMA-MIA collection filtering
class _Tree:
    def __init__(self):
        layout = mama_mia.SYNAPSE_LAYOUT
        cases = ["DUKE_001", "ISPY1_1001", "ISPY2_100001", "NACT_01"]
        self.children = {layout["segmentations_expert"][0]: [{"id": f"m{c}", "name": f"{c}.nii.gz", "type": "file"}
                                                            for c in cases],
                         layout["images"][0]: [{"id": f"f{c}", "name": c, "type": "Folder"} for c in cases]}
        self.children.update({f"f{c}": [{"id": f"i{c}", "name": f"{c}_0000.nii.gz", "type": "file"}] for c in cases})

    def getChildren(self, parent, includeTypes=("file", "folder")):  # noqa: N802,N803
        return iter(self.children.get(parent, []))


def test_pooled_image_collections_exclude_duke():
    assert mama_mia.pooled_image_collections() == ("ISPY1", "ISPY2", "NACT")
    assert mama_mia.pooled_image_collections(["nact", "ISPY1"]) == ("NACT", "ISPY1")
    with pytest.raises(ValueError, match="DUKE images are not used"):
        mama_mia.pooled_image_collections(["DUKE", "ISPY2"])
    assert mama_mia.pooled_image_collections(["DUKE"], allow_duke_images=True) == ("DUKE",)
    with pytest.raises(ValueError, match="unknown"):
        mama_mia.pooled_image_collections(["ISPY3"])


def test_synapse_plan_keeps_duke_masks_but_not_duke_images():
    plan = mama_mia.synapse_plan(_Tree(), ["masks", "images"], image_collections=mama_mia.POOLED_IMAGE_COLLECTIONS)
    images = plan.loc[plan["part"] == "images", "case_id"].tolist()
    masks = plan.loc[plan["part"] == "masks", "case_id"].tolist()
    assert images == ["ISPY1_1001", "ISPY2_100001", "NACT_01"] and "DUKE_001" in masks
    assert len(mama_mia.synapse_plan(_Tree(), ["images"])) == 4          # function default unchanged: all


def test_fetch_and_convert_commands_never_take_duke_images(tmp_path, monkeypatch):
    monkeypatch.setattr(mama_mia, "AnonymousSynapseREST", _Tree)
    dest = tmp_path / "raw"
    assert mama_mia.main(["mama-mia-fetch", "--source", "synapse", "--dest", str(dest), "--parts", "masks", "images",
                          "--collections", "DUKE", "ISPY1", "ISPY2", "NACT", "--dry_run"]) == 0
    plan = pd.read_csv(dest / "synapse_plan.csv", dtype=str)
    assert not plan["path"].str.startswith("images/DUKE").any()
    assert plan["path"].str.startswith("images/ISPY2").any() and plan["path"].str.contains("expert/DUKE_001").any()
    assert mama_mia.main(["mama-mia-fetch", "--source", "synapse", "--dest", str(dest), "--parts", "images",
                          "--collections", "DUKE", "--dry_run"]) == 0
    assert pd.read_csv(dest / "synapse_plan.csv").empty                    # DUKE only: no image at all
    with pytest.raises(ValueError, match="DUKE images are not used"):
        mama_mia.main(["mama-mia-fetch", "--source", "synapse", "--dest", str(dest), "--parts", "images",
                       "--image_collections", "DUKE", "--dry_run"])
    _mama_info().to_csv(tmp_path / "info.csv", index=False)
    with pytest.raises(ValueError, match="DUKE images are not used"):
        mama_mia.main(["mama-mia-convert", "--table", str(tmp_path / "info.csv"), "--images_root", str(tmp_path),
                       "--masks_root", str(tmp_path), "--out_root", str(tmp_path / "o"), "--collections", "DUKE"])


# ----------------------------------------------------------------------------- Duke full cohort (W0.2)
def test_duke_full_selection_adds_every_dce_phase_of_every_patient(tmp_path, monkeypatch):
    root = tmp_path / "ext"
    meta = root / "duke" / "meta"
    meta.mkdir(parents=True)
    pd.DataFrame({"Patient ID": ["P1"] * 3 + ["P2"] * 2, "Study Instance UID": ["S1"] * 3 + ["S2"] * 2,
                  "Series Instance UID": ["pre", "p1", "p4", "q0", "q1"],
                  "Series Description": ["ax dyn pre", "ax dyn 1st pass", "ax dyn 4th pass", "ax dyn pre",
                                         "ax dyn 1st pass"], "Image Count": [10] * 5,
                  "File Size": [1e8] * 5}).to_csv(meta / "digest.csv", index=False)
    selection = ROOT / "configs" / "datasets" / "duke_full.selection.csv"
    assert ext.read_selection("duke", selection)["cohort"] == "all"
    assert b"\r\n" not in selection.read_bytes()
    kwargs = dict(profile_series=lambda *a: {"pre", "p1"},                  # what the Oncotype profiles use
                  all_series=lambda m: {"pre", "p1", "p4", "q0", "q1"})
    monkeypatch.setattr(ext, "DUKE_DIGEST", "digest.csv")
    outcome, _, _ = ext.derive_download_list("duke", root, **kwargs)
    listing, _, info = ext.derive_download_list("duke", root, selection=selection, **kwargs)
    assert sorted(outcome["series_uid"]) == ["p1", "pre"]                  # default selection unchanged
    assert sorted(listing["series_uid"]) == ["p1", "p4", "pre", "q0", "q1"]
    assert info["series_per_profile"]["all_dce_phases"] == 5
    with pytest.raises(ext.ExternalError, match="cohort=outcome"):
        ext._derive_duke(meta, {"cohort": "nac", "profiles": ""}, "full", 0)


def test_duke_dce_series_reads_every_phase_from_the_digest(tmp_path, monkeypatch):
    pd.DataFrame({"Patient ID": ["P1"] * 4, "Study Instance UID": ["S1"] * 4,
                  "Series Instance UID": ["pre", "p1", "p4", "t1"],
                  "Series Description": ["ax dyn pre", "ax dyn 1st pass", "ax dyn 4th pass", "ax t1"]}
                 ).to_csv(tmp_path / "digest.csv", index=False)
    monkeypatch.setattr(ext, "DUKE_DIGEST", "digest.csv")
    assert ext.duke_dce_series(tmp_path) == {"pre", "p1", "p4"}


# ----------------------------------------------------------------------------- converter sidecar time
def test_converter_sidecar_records_the_series_time_and_backfills_old_sidecars(tmp_path):
    pydicom = pytest.importorskip("pydicom")
    pytest.importorskip("nibabel")
    from pydicom.uid import generate_uid

    from mribreast.prepare import dicom_to_nifti as d2n
    from tests.unit.test_prepare_dicom_to_nifti import _write_series

    series, study = generate_uid(), generate_uid()
    src = _write_series(tmp_path / "dl" / series, series, study)
    for k, path in enumerate(sorted(src.glob("*.dcm"))):
        ds = pydicom.dcmread(path)
        ds.AcquisitionTime = f"1015{30 + k:02d}"
        ds.save_as(path, enforce_file_format=True)
    d2n.convert_series(src, series, tmp_path / "nifti")
    sidecar = tmp_path / "nifti" / d2n.SIDE_CAR_DIR / f"{series}.json"
    info = json.loads(sidecar.read_text())
    assert info["acquisition_time_s"] == pytest.approx(36930.0) and info["time_source"] == "AcquisitionTime"
    assert phases.sidecar_time(tmp_path / "nifti", series) == pytest.approx(36930.0)
    older = {k: v for k, v in info.items() if k not in ("acquisition_time_s", "time_source")}
    sidecar.write_text(json.dumps(older))                                  # sidecar of an earlier converter
    assert d2n.convert_series(src, series, tmp_path / "nifti")["status"] == "skipped_existing"
    again = json.loads(sidecar.read_text())
    assert again["acquisition_time_s"] == pytest.approx(36930.0) and again["files"] == info["files"]
