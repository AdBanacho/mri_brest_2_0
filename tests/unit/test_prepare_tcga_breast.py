"""mribreast.prepare.tcga_breast offline: series selection, phase splitting, conversion, tables (no internet)."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mribreast.prepare import nbia
from mribreast.prepare import tcga_breast as tc


# --------------------------------------------------------------------------- helpers
def _zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, payload in files.items():
            archive.writestr(name, payload)
    return buffer.getvalue()


def _series(rows):
    """rows: (patient, study, series, description, date) -> canonical series frame."""
    return tc.series_frame([{"PatientID": p, "StudyInstanceUID": st, "SeriesInstanceUID": se, "SeriesDescription": d,
                             "StudyDate": date, "SeriesNumber": i, "ImageCount": 4, "FileSize": 1000,
                             "Manufacturer": "GE MEDICAL SYSTEMS", "ManufacturerModelName": "SIGNA EXCITE",
                             "Modality": "MR"} for i, (p, st, se, d, date) in enumerate(rows)])


def _hdr(z, *, tp=None, trig=None, acq=None, inst=0, x=0.0, iop=(1, 0, 0, 0, 1, 0)):
    """Fake pydicom header: axial slice at height z (or sagittal at x when iop is sagittal)."""
    normal = np.cross(iop[:3], iop[3:])
    pos = np.array([x, 0.0, 0.0]) + normal * z
    ns = SimpleNamespace(ImagePositionPatient=[float(v) for v in pos], ImageOrientationPatient=list(iop),
                         InstanceNumber=inst)
    if tp is not None:
        ns.TemporalPositionIdentifier = tp
    if trig is not None:
        ns.TriggerTime = trig
    if acq is not None:
        ns.AcquisitionTime = acq
    return ns


# --------------------------------------------------------------------------- import hygiene
def test_import_needs_no_optional_dependency_and_no_cluster_path():
    code = ("import sys, mribreast.prepare.tcga_breast; "
            "print(sorted(m for m in ('pydicom','SimpleITK','torch','requests','xlrd') if m in sys.modules))")
    src = str(Path(tc.__file__).resolve().parents[2])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    assert out.stdout.strip() == "[]"
    assert "/net/" not in open(tc.__file__, encoding="utf-8").read()


# --------------------------------------------------------------------------- classification / selection
@pytest.mark.parametrize("description, role", [
    ("Ax Vibrant MULTIPHASE", "multiphase"), ("VIBRANT", "multiphase"), ("Bind(5647/6/53..104)", "multiphase"),
    ("brava  (1 Min.)", "multiphase"), ("SAG 3D (PRE-CONTRAST)", "pre"), ("SAG 3D (POST-CONTRAST)", "post"),
    ("sag 3d/pre", "pre"), ("sag 3d/post", "post"), ("Sag Vibrant Pre", "pre"), ("Sag Vibrant +C", "post"),
    ("T1 Sagittal pre fat sat", "pre"), ("T1 Sagittal post fat sat", "post"), ("Ax Vibrant +C", "post"),
    (None, "unnamed"), ("", "unnamed"), ("(16139/8/216)-(16139/8/100)", "subtraction"),
    ("CAD~ sub 1", "other"), ("CAD~ REG CAD~ Sub 2", "other"), ("CAD~ MIP", "other"), ("3 plane loc", "other"),
    ("Calibration Scan", "other"), ("ASSET CALIBRATION", "other"), ("AX STIR-WaterSat", "other"),
    ("SAG T2 (FAT-SAT) LEFT", "other"), ("T1 Sagittal not fat sat", "other"), ("SAG T1 (PRE)", "other"),
    ("LT SAG FSE T1", "other"), ("ax t1", "other"), ("Localization", "other"), ("PJN", "other"),
    ("DERIVED MOCO Ax Vibrant MULTIPHASE SUB", "other"), ("b=800", "other"), ("WATER:Ax IDEAL", "other"),
])
def test_classify_series(description, role):
    assert tc.classify_series(description) == role


def test_select_dce_series_prefers_annotated_study_then_earliest():
    frame = _series([
        ("TCGA-BH-A001", "S1", "1.1", "Ax Vibrant MULTIPHASE", "2003-01-01"),
        ("TCGA-BH-A001", "S1", "1.2", "CAD~ sub 1", "2003-01-01"),
        ("TCGA-BH-A001", "S2", "1.3", "Ax Vibrant MULTIPHASE", "2001-01-01"),   # earlier but not annotated
        ("TCGA-E2-A002", "S3", "2.1", "SAG 3D (PRE-CONTRAST)", "2005-01-01"),
        ("TCGA-E2-A002", "S3", "2.2", "SAG 3D (POST-CONTRAST)", "2005-01-01"),
        ("TCGA-E2-A002", "S4", "2.3", "SAG 3D (POST-CONTRAST)", "2004-01-01"),  # earliest DCE study
        ("TCGA-AO-A003", "S5", "3.1", None, "2006-01-01"),
        ("TCGA-AO-A003", "S5", "3.2", "(425/104/45)-(425/102/45)", "2006-01-01"),
        ("TCGA-AR-A004", "S6", "4.1", "3 plane loc", "2006-01-01"),                # no DCE at all
        ("TCGA-XX-A005", "S7", "5.1", "VIBRANT", "2006-01-01"),
    ])
    manifest = tc.select_dce_series(frame, patients=["TCGA-BH-A001", "TCGA-E2-A002", "TCGA-AO-A003", "TCGA-AR-A004"],
                                    annotated_series=["1.1"])
    assert list(manifest.columns) == list(tc.MANIFEST_COLUMNS)
    assert manifest["series_uid"].tolist() == ["3.1", "1.1", "2.3"]
    assert dict(zip(manifest["patient_id"], manifest["study_reason"])) == {
        "TCGA-AO-A003": "earliest_with_dce", "TCGA-BH-A001": "annotated", "TCGA-E2-A002": "earliest_with_dce"}
    assert manifest.set_index("series_uid").at["3.1", "dce_role"] == "unnamed"
    assert manifest["site"].tolist() == ["AO", "BH", "E2"]


def test_series_frame_accepts_digest_columns_and_drops_non_mr():
    digest = pd.DataFrame({"Patient ID": ["P", "P"], "Study Instance UID": ["S", "S"],
                           "Series Instance UID": ["a", "b"], "Modality": ["MR", "MG"],
                           "Series Description": ["VIBRANT", "mammo"], "Image Count": [10, 1],
                           "Study Date": ["2001-11-21 00:00:00.0", "2001-11-21 00:00:00.0"]})
    frame = tc.series_frame(digest)
    assert frame["series_uid"].tolist() == ["a"] and frame["image_count"].tolist() == [10]
    assert str(frame["study_date"].iloc[0].date()) == "2001-11-21"


def test_listing_client_uses_injected_http_get():
    seen = []

    def fake_get(url, params, timeout):
        seen.append((url, dict(params), timeout))
        return json.dumps([{"SeriesInstanceUID": "1"}]).encode()

    client = tc.TcgaNbiaClient(base_url="https://example.invalid/v1/", http_get=fake_get, timeout=5)
    assert client.list_series(patient_id="TCGA-AO-A03M") == [{"SeriesInstanceUID": "1"}]
    assert seen == [("https://example.invalid/v1/getSeries",
                     {"Collection": "TCGA-BRCA", "format": "json", "PatientID": "TCGA-AO-A03M"}, 5)]


class FakeClient:
    def __init__(self, zips):
        self.zips, self.calls = zips, []

    def get_series_zip(self, series_uid):
        self.calls.append(series_uid)
        if series_uid not in self.zips:
            raise ConnectionError("boom")
        return self.zips[series_uid]


def test_download_manifest_series_is_resumable_and_records_failures(tmp_path):
    manifest = pd.DataFrame({"patient_id": ["P1", "P1", "P2"], "study_id": ["S1", "S1", "S2"],
                             "series_uid": ["1.1", "1.2", "2.1"], "series_description": ["a", "b", "c"],
                             "image_count": [2, 1, 1]})
    client = FakeClient({"1.1": _zip({"x1.dcm": b"a", "x2.dcm": b"b"}), "1.2": _zip({"y.dcm": b"c"})})
    report = tc.download_manifest_series(client, manifest, tmp_path / "dl")
    assert dict(zip(report["series_uid"], report["status"])) == {"1.1": "downloaded", "1.2": "downloaded",
                                                                 "2.1": "failed"}
    assert list(report.columns) == list(nbia.MANIFEST_COLUMNS)
    again = tc.download_manifest_series(client, manifest, tmp_path / "dl", max_series=2)
    assert again["status"].tolist() == ["skipped_existing", "skipped_existing"]
    assert client.calls == ["1.1", "1.2", "2.1"]


def test_shard_rows_partitions_the_manifest():
    frame = pd.DataFrame({"i": range(7)})
    parts = [tc.shard_rows(frame, f"{k}/3")["i"].tolist() for k in range(3)]
    assert parts == [[0, 3, 6], [1, 4], [2, 5]]
    assert tc.shard_rows(frame, None)["i"].tolist() == list(range(7))
    with pytest.raises(ValueError):
        tc.shard_rows(frame, "3/3")


# --------------------------------------------------------------------------- phase grouping (fake headers)
def _multiphase(n_phases=3, n_slices=4, **kw):
    items = []
    for t in range(n_phases):
        for z in range(n_slices):
            items.append((f"f{t}_{z}", _hdr(2.0 * z, inst=t * n_slices + z + 1, **{k: v(t) for k, v in kw.items()})))
    return items


def test_group_phases_by_temporal_position_then_times():
    groups = tc.group_phases(_multiphase(tp=lambda t: t + 1, acq=lambda t: f"1200{10 * t:02d}"))
    assert [g.time_source for g in groups] == ["TemporalPositionIdentifier"] * 3
    assert [len(g.files) for g in groups] == [4, 4, 4]
    assert [g.time_s for g in groups] == [43200.0, 43210.0, 43220.0]
    groups = tc.group_phases(_multiphase(trig=lambda t: 90000.0 * t))
    assert [g.time_source for g in groups] == ["TriggerTime"] * 3 and [g.time_s for g in groups] == [0.0, 90.0, 180.0]
    groups = tc.group_phases(list(reversed(_multiphase(acq=lambda t: f"1300{t:02d}.5"))))
    assert [g.time_s for g in groups] == [46800.5, 46801.5, 46802.5]
    assert all(f.startswith(f"f{k}_") for k, g in enumerate(groups) for f in g.files)


def test_group_phases_instance_fallback_single_and_error():
    groups = tc.group_phases(_multiphase())
    assert [g.time_source for g in groups] == ["InstanceNumber"] * 3
    assert groups[1].files == [f"f1_{z}" for z in range(4)]
    single = tc.group_phases([(f"s{z}", _hdr(2.0 * z)) for z in range(5)])
    assert len(single) == 1 and single[0].time_source == "single" and single[0].laterality == ""
    broken = _multiphase()[:-1]                      # 11 files, 4 positions: cannot be cut into phases
    with pytest.raises(ValueError, match="cannot separate phases"):
        tc.group_phases(broken)


def test_bilateral_sagittal_series_split_into_slabs_with_laterality():
    sag = (0, 1, 0, 0, 0, -1)                        # normal = -x ... slices stacked along x
    items = [(f"r{k}", _hdr(0, x=-80.0 - 3 * k, iop=sag)) for k in range(5)] + \
            [(f"l{k}", _hdr(0, x=60.0 + 3 * k, iop=sag)) for k in range(5)]
    groups = tc.group_phases(items)
    assert len(groups) == 2
    sides = {g.laterality: sorted(g.files) for g in groups}
    assert sides == {"R": [f"r{k}" for k in range(5)], "L": [f"l{k}" for k in range(5)]}
    one = tc.group_phases(items[5:])
    assert len(one) == 1 and one[0].laterality == "L"


def test_phase_key_naming():
    assert tc.phase_key("1.2", 0, 1, 0, 1) == "1.2"
    assert tc.phase_key("1.2", 2, 4, 0, 1) == "1.2.p2"
    assert tc.phase_key("1.2", 0, 1, 1, 2) == "1.2.s1"
    assert tc.phase_key("1.2", 1, 3, 0, 2) == "1.2.p1.s0"


# --------------------------------------------------------------------------- study ordering (phase table)
def _phase_rows():
    base = {"patient_id": "TCGA-BH-A001", "study_id": "S1", "status": "converted", "laterality": "",
            "orientation": "LPS", "shape": "4 3 5"}
    return pd.DataFrame([
        base | {"series_uid": "post", "phase_key": "post.p1", "dce_role": "post", "series_phase": 1, "time_s": 300.0},
        base | {"series_uid": "post", "phase_key": "post.p0", "dce_role": "post", "series_phase": 0, "time_s": 200.0},
        base | {"series_uid": "pre", "phase_key": "pre", "dce_role": "pre", "series_phase": 0, "time_s": 100.0},
        base | {"series_uid": "sag", "phase_key": "sag", "dce_role": "post", "series_phase": 0, "time_s": 400.0,
                "orientation": "PIL", "shape": "9 9 9"},
        base | {"series_uid": "bad", "phase_key": "bad", "dce_role": "post", "status": "GeometryError"},
        base | {"patient_id": "TCGA-E2-A002", "study_id": "S2", "series_uid": "x", "phase_key": "x",
                "dce_role": "post", "series_phase": 0, "time_s": 1.0},
        base | {"patient_id": "TCGA-AO-A003", "study_id": "S3", "series_uid": "l1", "phase_key": "l1",
                "dce_role": "unnamed", "series_phase": 0, "time_s": 10.0, "laterality": "L", "orientation": "PIL"},
        base | {"patient_id": "TCGA-AO-A003", "study_id": "S3", "series_uid": "l2", "phase_key": "l2",
                "dce_role": "unnamed", "series_phase": 0, "time_s": 20.0, "laterality": "L", "orientation": "PIL"},
        base | {"patient_id": "TCGA-AO-A003", "study_id": "S3", "series_uid": "r1", "phase_key": "r1",
                "dce_role": "unnamed", "series_phase": 0, "time_s": 11.0, "laterality": "R", "orientation": "PIL"},
        base | {"patient_id": "TCGA-AO-A003", "study_id": "S3", "series_uid": "r2", "phase_key": "r2",
                "dce_role": "unnamed", "series_phase": 0, "time_s": 21.0, "laterality": "R", "orientation": "PIL"},
        base | {"patient_id": "TCGA-AO-A003", "study_id": "S3", "series_uid": "r3", "phase_key": "r3",
                "dce_role": "unnamed", "series_phase": 0, "time_s": 31.0, "laterality": "R", "orientation": "PIL"},
    ])


def test_order_study_phases_pre_first_one_geometry_and_tumour_side():
    ordered = tc.order_study_phases(_phase_rows(), laterality={"TCGA-AO-A003": "L"})
    bh = ordered[ordered["patient_id"] == "TCGA-BH-A001"]
    assert bh["phase_key"].tolist() == ["pre", "post.p0", "post.p1"]
    assert bh["phase_index"].tolist() == [0, 1, 2] and set(bh["study_status"]) == {"ok"}
    assert bh["dropped_phases"].iloc[0] == 1                       # the sagittal delayed series
    ao = ordered[ordered["patient_id"] == "TCGA-AO-A003"]
    assert ao["phase_key"].tolist() == ["l1", "l2"]                # tumour side wins over the longer right side
    without_side = tc.order_study_phases(_phase_rows())
    assert without_side.loc[without_side["patient_id"] == "TCGA-AO-A003", "phase_key"].tolist() == ["r1", "r2", "r3"]
    e2 = ordered[ordered["patient_id"] == "TCGA-E2-A002"]
    assert e2["study_status"].tolist() == ["missing_pre_contrast"]


def test_study_table_and_general_profile_metadata():
    ordered = tc.order_study_phases(_phase_rows(), laterality={"TCGA-AO-A003": "L"})
    table = tc.build_study_table(ordered).set_index("patient_id")
    assert table.at["TCGA-BH-A001", "series_uids"] == "pre|post.p0|post.p1"
    assert table.at["TCGA-BH-A001", "phase_times_s"] == "0|100|200"
    assert table.at["TCGA-BH-A001", "n_phases"] == 3 and table.at["TCGA-BH-A001", "site"] == "BH"
    assert table.at["TCGA-AO-A003", "laterality"] == "L"
    meta = tc.metadata_for_general_profile(ordered)
    assert list(meta.columns) == ["Patient ID", "Study Instance UID", "Series Instance UID", "Series Description",
                                  "Phase Index"]
    assert "TCGA-E2-A002" not in set(meta["Patient ID"])          # excluded: no pre-contrast phase
    bh = meta[meta["Patient ID"] == "TCGA-BH-A001"]
    assert bh["Series Instance UID"].tolist() == ["pre", "post.p0", "post.p1"] and bh["Phase Index"].tolist() == [0, 1, 2]


# --------------------------------------------------------------------------- real conversion on synthetic DICOM
def _write_dicom(directory, series_uid, study_uid, phases, *, rows=4, cols=3, slices=5, description="x"):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    directory.mkdir(parents=True, exist_ok=True)
    instance = 0
    for t, acq in phases:
        for z in range(slices):
            instance += 1
            meta = FileMetaDataset()
            meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
            meta.MediaStorageSOPInstanceUID = generate_uid()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            ds = Dataset()
            ds.file_meta = meta
            ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
            ds.Modality, ds.PatientID = "MR", "TCGA-BH-A001"
            ds.StudyInstanceUID, ds.SeriesInstanceUID = study_uid, series_uid
            ds.SeriesDescription = description
            ds.InstanceNumber = instance
            if len(phases) > 1:
                ds.TemporalPositionIdentifier = t + 1
            ds.AcquisitionTime = acq
            ds.Rows, ds.Columns = rows, cols
            ds.PixelSpacing = [0.7, 0.8]
            ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            ds.ImagePositionPatient = [-10.0, 20.0, 5.0 + 2.5 * z]
            ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
            ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
            ds.PixelData = np.full((rows, cols), 1000 * (t + 1) + z, dtype=np.int16).tobytes()
            ds.save_as(directory / f"{instance:04d}.dcm", enforce_file_format=True)
    (directory / nbia.COMPLETE_MARKER).write_text("{}", encoding="utf-8")
    return directory


def test_convert_manifest_splits_multiphase_series_and_orders_study(tmp_path):
    pytest.importorskip("pydicom")
    nib = pytest.importorskip("nibabel")
    from pydicom.uid import generate_uid

    study, pre, post = generate_uid(), generate_uid(), generate_uid()
    _write_dicom(tmp_path / "dl" / pre, pre, study, [(0, "100000")], description="Sag Vibrant Pre")
    _write_dicom(tmp_path / "dl" / post, post, study, [(2, "100300"), (0, "100100"), (1, "100200")],
                 description="Ax Vibrant +C")
    manifest = pd.DataFrame({"patient_id": ["TCGA-BH-A001"] * 3, "study_id": [study] * 3,
                             "series_uid": [pre, post, "missing"], "series_description": ["pre", "post", "m"],
                             "dce_role": ["pre", "post", "post"]})
    phases = tc.convert_manifest(tmp_path / "dl", manifest, tmp_path / "nifti")
    assert list(phases.columns) == list(tc.PHASE_COLUMNS)
    status = dict(zip(phases["phase_key"], phases["status"]))
    assert status == {pre: "converted", f"{post}.p0": "converted", f"{post}.p1": "converted",
                      f"{post}.p2": "converted", "missing": "not_downloaded"}
    for k in range(3):
        image = nib.load(str(tmp_path / "nifti" / f"{post}.p{k}.nii.gz"))
        data = np.asarray(image.dataobj)
        assert data.shape == (3, 4, 5)
        assert int(data[0, 0, 2]) == 1000 * (k + 1) + 2          # phase k (time order), slice 2
        side = json.loads((tmp_path / "nifti" / "_conversion" / f"{post}.p{k}.json").read_text())
        assert side["phase_key"] == f"{post}.p{k}" and side["series_uid"] == post
    assert not (tmp_path / "nifti" / "_staging").exists()
    assert set(phases.loc[phases["status"] == "converted", "plane"]) == {"axial"}
    again = tc.convert_manifest(tmp_path / "dl", manifest.head(2), tmp_path / "nifti")
    assert set(again["status"]) == {"skipped_existing"}
    ordered = tc.order_study_phases(phases)
    assert ordered["phase_key"].tolist() == [pre, f"{post}.p0", f"{post}.p1", f"{post}.p2"]
    assert tc.build_study_table(ordered)["phase_times_s"].item() == "0|60|120|180"  # HHMMSS times 10:00:00 .. 10:03:00


# --------------------------------------------------------------------------- labels / features / boxes / reads
def test_label_table_rules_and_source_precedence():
    assays = pd.DataFrame({"CLID": ["TCGA-A1-0001", "TCGA-A1-0002", "TCGA-A1-0003", "TCGA-A1-0004"],
                           "Pam50.Call": ["LumA", "Basal", "LumB", "Her2"],
                           "GHI_RS_3Group": ["Low", "High", "High", "High"], "GHI_RS Score": [5, 100, 60, 90],
                           "Mammaprint Predict.type": ["NKI70_Good", "NKI70_Bad", "NKI70_Bad", "x"],
                           "ROR-P Group (Subtype + Proliferation)": ["low", "high", "med", "high"]})
    wiki = pd.DataFrame({"bcr_patient_barcode": ["TCGA-A1-0001", "TCGA-A1-0002", "TCGA-A1-0003", "TCGA-A1-0004"],
                         "breast_carcinoma_estrogen_receptor_status": ["Negative", "Negative", "Positive", "Negative"],
                         "breast_carcinoma_progesterone_receptor_status": ["Positive", "Negative", "Positive",
                                                                           "[Not Available]"],
                         "her2_immunohistochemistry_level_result": ["1+", "0", "2+", "3+"],
                         "ajcc_neoplasm_disease_lymph_node_stage": ["N0 (i+)", "N1mi", "NX", "N2a"],
                         "ajcc_tumor_stage_code": ["T1c", "T2", "T4b", "TX"],
                         "age_at_initial_pathologic_diagnosis": [49, 50, 70, "[Not Available]"],
                         "menopause_status": ["Pre (<6 months...)", "Post (prior...)", "Peri (6-12...)", "[Not Available]"],
                         "breast_cancer_optical_measurement_histologic_type": ["Infiltrating Lobular",
                                                                               "Infiltrating Ductal", "Mixed Histology",
                                                                               ""]})
    gdc = pd.DataFrame({"bcr_patient_barcode": ["TCGA-A1-0001", "TCGA-A1-0003"],
                        "er_status_by_ihc": ["Positive", "[Not Evaluated]"], "her2_fish_status": ["", "Positive"]})
    labels = tc.build_label_table(assays, wiki, gdc, patients=["TCGA-A1-0005"]).set_index("patient_id")
    assert len(labels) == 5 and np.isnan(labels.at["TCGA-A1-0005", "er_pos"])
    assert labels.at["TCGA-A1-0001", "er_pos"] == 1                 # GDC wins over the wiki file
    assert labels.at["TCGA-A1-0003", "er_pos"] == 1                 # GDC not evaluated -> wiki fallback
    assert labels.at["TCGA-A1-0003", "her2_pos"] == 1               # IHC 2+ resolved by FISH
    assert labels.at["TCGA-A1-0001", "her2_pos"] == 0 and labels.at["TCGA-A1-0004", "her2_pos"] == 1
    assert labels["tn"].to_dict() == pytest.approx({"TCGA-A1-0001": 0, "TCGA-A1-0002": 1, "TCGA-A1-0003": 0,
                                                    "TCGA-A1-0004": 0, "TCGA-A1-0005": np.nan}, nan_ok=True)
    assert labels.at["TCGA-A1-0001", "luminal_a"] == 1 and labels.at["TCGA-A1-0004", "luminal_a"] == 0  # HER2+
    assert np.isnan(labels.at["TCGA-A1-0004", "hr_pos"])           # ER- with PR unknown: HR unknown
    assert labels["node_pos"].iloc[:4].tolist()[:2] == [0.0, 1.0] and np.isnan(labels.at["TCGA-A1-0003", "node_pos"])
    assert labels["t_stage_2plus"].iloc[:3].tolist() == [0.0, 1.0, 1.0] and np.isnan(labels.at["TCGA-A1-0004",
                                                                                                 "t_stage_2plus"])
    assert labels["age_ge50"].iloc[:3].tolist() == [0.0, 1.0, 1.0]
    assert labels["postmeno"].iloc[:3].tolist() == [0.0, 1.0, 0.0]
    assert labels.at["TCGA-A1-0001", "lobular"] == 1 and labels.at["TCGA-A1-0003", "lobular"] == 0
    assert labels.at["TCGA-A1-0002", "mammaprint_high"] == 1 and np.isnan(labels.at["TCGA-A1-0004", "mammaprint_high"])
    assert labels.at["TCGA-A1-0001", "pam50_luma"] == 1 and labels.at["TCGA-A1-0002", "pam50_basal"] == 1
    # research RS tercile only inside ER+/HER2- (A1-0001), never thresholded at clinical cut-offs
    eligible = labels["research_rs_top_tercile_erpos"].dropna()
    assert eligible.index.tolist() == ["TCGA-A1-0001"]
    assert "oncotype_score" not in labels.columns and "rs18" not in labels.columns


@pytest.mark.parametrize("value, expected", [("N0", 0.0), ("N0 (i-)", 0.0), ("N0 (i+)", 0.0), ("N1mi", 1.0),
                                             ("N1a", 1.0), ("N3c", 1.0), ("NX", None), ("[Not Available]", None)])
def test_node_coding(value, expected):
    result = tc._node_positive(value)
    assert (np.isnan(result) if expected is None else result == expected)


def test_her2_rules():
    assert tc.her2_status(ihc_score="3+") == 1 and tc.her2_status(ihc_score="0") == 0
    assert np.isnan(tc.her2_status(ihc_score="2+"))
    assert tc.her2_status(ihc_score="2+", fish_status="Negative") == 0
    assert tc.her2_status(ihc_score="3+", fish_status="Negative") == 0     # FISH decides
    assert tc.her2_status(ihc_status="Positive") == 1
    assert np.isnan(tc.her2_status(ihc_status="Equivocal"))


def _les(box, mask):
    return np.asarray(box, "<u2").tobytes() + np.asarray(mask, np.int8).ravel(order="F").tobytes()


def test_read_les_and_lesion_boxes(tmp_path):
    mask = np.zeros((2, 3, 4), np.int8)
    mask[1, 2, 3] = 1
    mask[0, 1, 0] = 1
    box, decoded = tc.read_les(_les((10, 20, 5, 11, 22, 8), mask))
    assert box == (10, 20, 5, 11, 22, 8) and np.array_equal(decoded, mask)
    with pytest.raises(ValueError, match="voxels"):
        tc.read_les(_les((10, 20, 5, 11, 22, 9), mask))
    archive = tmp_path / "les.zip"
    archive.write_bytes(_zip({"TCGA_Segmented_Lesions_UofC/TCGA-AO-A0J9-S2-1.les": _les((1, 1, 1, 2, 3, 4), mask),
                              "TCGA_Segmented_Lesions_UofC/TCGA-BH-A0B1-2.les": _les((0, 0, 0, 1, 2, 3), mask)}))
    boxes = tc.read_lesion_boxes(archive).set_index("patient_id")
    assert boxes.at["TCGA-AO-A0J9", "dce_sequence"] == 2 and boxes.at["TCGA-BH-A0B1", "lesion"] == 2
    assert boxes.at["TCGA-AO-A0J9", "mask_voxels"] == 2 and boxes.at["TCGA-AO-A0J9", "z1"] == 4


def test_uchicago_features_and_reads_consensus(tmp_path):
    path = tmp_path / "features.xlsx"
    pd.DataFrame({"Lesion Name": ["TCGA-AO-A03M-1.les", "TCGA-AO-A0J9-S2-1.les"],
                  "Maximum enhancement (K1)": [1.6, 1.3], "Signal Enhancement Ratio (SER) (K7)": [1.1, 1.2],
                  "Surface Area to Volume ratio (G3)": [0.9, 0.8]}).to_excel(path, index=False)
    features = tc.read_uchicago_features(path)
    assert features.columns.tolist() == ["patient_id", "dce_sequence", "lesion", "lesion_file", "uc_K1", "uc_K7",
                                         "uc_G3"]
    assert features["dce_sequence"].tolist() == [1, 2]
    reads = pd.DataFrame({"PATIENT_ID": ["P"] * 3 + ["Q"] * 3, "SERIES_UID": ["s"] * 3 + ["t", "t", None],
                          "SHAPE": ["Irregular", "Irregular", "Round-Oval", "A", "B", "C"],
                          "BREAST_SIDE": ["Left"] * 3 + ["Right"] * 3, "MEASUREMENTS": [10, 20, 30, 1, 2, 3]})
    consensus = tc.reads_consensus(reads).set_index("patient_id")
    assert consensus.at["P", "read_shape"] == "Irregular" and consensus.at["Q", "read_shape"] == "no_majority"
    assert consensus.at["P", "read_longest_diameter_mm"] == 20 and consensus.at["Q", "annotated_series_uid"] == "t"


def test_cli_manifest_from_digest(tmp_path, capsys):
    digest = tmp_path / "digest.xlsx"
    pd.DataFrame({"Patient ID": ["TCGA-BH-A001", "TCGA-BH-A001", "TCGA-E2-A002"],
                  "Study Instance UID": ["S1", "S1", "S2"], "Series Instance UID": ["1.1", "1.2", "2.1"],
                  "Series Description": ["Ax Vibrant MULTIPHASE", "3 plane loc", "SAG 3D (PRE-CONTRAST)"],
                  "Modality": ["MR"] * 3, "Image Count": [400, 29, 128], "File Size": [2e8, 1e6, 3e7],
                  "Study Date": ["2001-01-01"] * 3}).to_excel(digest, sheet_name="Metadata", index=False)
    out = tmp_path / "manifest.csv"
    assert tc.main(["tcga-breast-manifest", "--digest", str(digest), "--output", str(out), "--limit", "1"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["patients"] == 1 and summary["series"] == 1 and summary["roles"] == {"multiphase": 1}
    assert pd.read_csv(out)["series_uid"].astype(str).tolist() == ["1.1"]
