"""prepare/completeness.py: every selected study is included, listed with a reason, or missing."""

from __future__ import annotations

import json

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from mribreast.prepare import completeness as c
from mribreast.prepare import phases


def _csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _by(rows, key="study_id"):
    return {r[key]: (r["outcome"], r["reason"]) for r in rows}


def test_mama_mia_cases_are_included_reduced_failed_or_missing(tmp_path):
    cases = [f"ISPY1_100{k}" for k in range(1, 6)]
    info = pd.DataFrame({"patient_id": [*cases, "DUKE_001"], "dataset": ["ISPY1"] * 5 + ["DUKE"],
                         "acquisition_times": ["[0, 150, 500]"] * 6})
    table = _csv(tmp_path / "study_table.csv", [
        {"patient_id": case, "study_id": f"mamamia-{case}", "case_id": case, "collection": "ISPY1",
         "series_uids": "|".join(f"{case}-{k}" for k in range(n))} for case, n in ((cases[0], 3), (cases[1], 2))])
    _csv(tmp_path / "convert_audit.csv", [
        {"case_id": cases[0], "status": "ok", "detail": ""}, {"case_id": cases[1], "status": "ok", "detail": ""},
        {"case_id": cases[2], "status": "error", "detail": "bad header"},
        {"case_id": cases[3], "status": "missing_images", "detail": ""}])
    records, audit = phases.mama_mia_records(pd.read_csv(table, dtype=str), info)
    got = _by(c.mama_mia_outcomes(info, records, audit, table), "patient_id")
    assert got == {cases[0]: ("included", ""), cases[1]: ("reduced", "2 of 3 published phases"),
                   cases[2]: ("failed", "error: bad header"), cases[3]: ("missing", "not downloaded"),
                   cases[4]: ("missing", "not converted")}


def test_tcga_studies_are_checked_series_by_series(tmp_path):
    manifest = [{"patient_id": f"T{k}", "study_id": f"S{k}", "series_uid": f"{k}{s}"} for k in range(1, 6) for s in "ab"]
    cohort = _csv(tmp_path / "cohort.csv", [{"patient_id": f"T{k}", "study_id": f"S{k}", "series_uids": "x|y"} for k in (1, 2, 3)])
    _csv(tmp_path / "tcga_dce_manifest.csv", manifest)
    _csv(tmp_path / "cohort_audit.csv", [{"study_id": "S4", "status": "excluded", "reason": "no_time"},
                                         {"study_id": "S5", "status": "excluded", "reason": "not_converted"}])
    state = {"1a": "converted", "1b": "skipped_existing", "2a": "converted", "2b": "failed", "3a": "converted",
             "3b": "not_downloaded", "4a": "converted", "4b": "converted"}      # 5a and 5b: no row at all
    _csv(tmp_path / "nifti" / "_phases" / "tcga_phases.csv", [{"series_uid": k, "status": v} for k, v in state.items()])
    records, audit = phases.tcga_records(pd.read_csv(cohort, dtype=str), None)
    got = _by(c.tcga_outcomes(records, audit, cohort, tmp_path / "nifti"))
    assert got["S1"] == ("included", "") and got["S2"] == ("reduced", "phases left out: failed")
    assert got["S3"][0] == "missing" and got["S4"] == ("failed", "no_time") and got["S5"][0] == "missing"
    assert c.tcga_outcomes([], [], tmp_path / "elsewhere" / "cohort.csv", tmp_path)[0]["outcome"] == "missing"


def test_duke_phase_without_any_report_is_missing_not_failed(tmp_path):
    root = tmp_path / "duke" / "nifti"
    root.mkdir(parents=True)
    names = ["ax dyn pre", "ax dyn 1st pass"]
    meta = pd.DataFrame([{"patient_id": f"Breast_MRI_00{k}", "study_id": f"S{k}", "series_uid": f"{k}.{n}",
                          "series_description": d} for k in range(1, 6) for n, d in enumerate(names if k < 5 else names[:1])])
    meta.insert(0, "row_index", range(len(meta)))
    for uid in ("1.0", "1.1", "2.0", "3.0", "4.0"):
        (root / f"{uid}.nii.gz").write_bytes(b"")
    _csv(root / "_conversion" / "conversion_report.csv", [{"series_uid": "2.1", "status": "verify_failed"}])
    _csv(root.parent / "download_manifests" / "download_shard0001.csv", [{"series_uid": "3.1", "status": "failed"}])
    records, audit = phases.duke_records(meta, root)
    got = _by(c.duke_outcomes(meta, records, audit, root))
    assert got["S1"] == ("included", "") and got["S5"] == ("failed", "missing_post_contrast")
    assert got["S2"][0] == "failed" and "verify_failed" in got["S2"][1]
    assert got["S3"][0] == "failed" and "download failed" in got["S3"][1]
    assert got["S4"][0] == "missing"


def test_studies_without_a_usable_mask_are_counted(tmp_path):
    def mask(name, value):
        data = np.zeros((4, 4, 4), np.uint8)
        data[1, 1, 1] = value
        nib.save(nib.Nifti1Image(data, np.eye(4)), tmp_path / name)
        return str(tmp_path / name)

    source = {"DUKE": "duke", "NACT": "mama_mia", "TCGA-BRCA": "tcga_breast"}
    keys = [("DUKE", "D1", "d1"), ("DUKE", "D2", "d2"), ("DUKE", "D3", "d3"), ("DUKE", "D4", "d4"),
            ("NACT", "NACT_01", "mamamia-NACT_01"), ("TCGA-BRCA", "T1", "t1"), ("TCGA-BRCA", "T2", "t2")]
    records = pd.DataFrame([{"collection": a, "patient_id": b, "study_id": s, "source": source[a]} for a, b, s in keys])
    manifest = pd.DataFrame([{"patient_id": "D1", "study_id": "d1", "path": mask("a.nii.gz", 1)},
                             {"patient_id": "D2", "study_id": "d2", "path": mask("b.nii.gz", 0)}])
    qc = _csv(tmp_path / "predict" / "segmentation_qc.csv", [{"study_id": "d3", "status": "missing_box", "detail": "no box"}])
    audit = _csv(tmp_path / "mama" / "convert_audit.csv", [{"case_id": "NACT_01", "status": "missing_mask", "detail": ""}])
    tcga = _csv(tmp_path / "les" / "conversion_audit.csv", [{"patient_id": "T1", "status": "outside", "detail": ""}])
    got = _by(c.mask_outcomes(records, manifest, mama_manifest=audit.parent / "m.csv", tcga_manifest=tcga.parent / "m.csv",
                              predicted_manifest=qc.parent / "m.csv"))
    assert got["d1"] == ("included", "") and got["d2"] == ("failed", "empty mask")
    assert got["d3"] == ("failed", "missing_box: no box") and got["d4"][0] == "missing"
    assert got["mamamia-NACT_01"] == ("failed", "missing_mask") and got["t1"] == ("failed", "outside")
    assert got["t2"][0] == "missing"


def test_status_lists_and_stable_checksum(tmp_path):
    ok, bad = c.outcome("DUKE", "P1", "S1", "included"), c.outcome("DUKE", "P2", "S2", "failed", "x")
    gone = c.outcome("DUKE", "P3", "S3", "missing", "y")
    pinned = _csv(tmp_path / "records.csv", [{"a": 1}])
    first = c.write_part(tmp_path, "images", [ok, bad], files={"records": pinned}, sources={"duke": ["DUKE"]})
    assert first["status"] == "review" and first["records_sha256"] == c.sha256(pinned)
    assert first["review_sha256"] == c.sha256(tmp_path / "images_review.csv") and first["source_duke"] == "processed"
    assert c.write_part(tmp_path, "images", [bad, ok])["review_sha256"] == first["review_sha256"]   # order-free
    assert c.write_part(tmp_path, "images", [ok])["status"] == "complete"
    assert c.write_part(tmp_path, "images", [ok], absent=["tcga_breast"])["status"] == "incomplete"
    # a selection shorter than the published cohort is never silent
    short = c.write_part(tmp_path, "images", [ok], expected={"DUKE": 922, "NACT": 64})
    assert short["status"] == "review" and short["n_review"] == 2
    last = c.write_part(tmp_path, "images", [ok, bad, gone], sources={"duke": ["DUKE"]})
    assert last["status"] == "incomplete" and last["source_duke"] == "incomplete"
    assert "P2" not in json.dumps(last) and "P3" in (tmp_path / "images_missing.csv").read_text()
    with pytest.raises(ValueError):
        c.parse_expected(["DUKE"])
