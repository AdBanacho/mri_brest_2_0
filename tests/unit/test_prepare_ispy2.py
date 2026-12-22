"""mribreast.prepare.ispy2 offline: selection, phase split, conversion, SEG masks, tables (synthetic DICOM)."""

from __future__ import annotations

import io
import json
import random
import zipfile

import numpy as np
import pandas as pd
import pytest

from mribreast.prepare import ispy2, nbia

pydicom = pytest.importorskip("pydicom", reason="pydicom not installed (pip install .[prepare])")
nib = pytest.importorskip("nibabel")

from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.sequence import Sequence as DicomSequence  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, generate_uid  # noqa: E402

ROWS, COLS, SLICES, PHASES = 4, 3, 5, 3
SPACING = (0.7, 0.8)            # (row spacing, column spacing)
STEP = 2.5
ORIGIN = np.array([-10.0, 20.0, 5.0])


# ----------------------------------------------------------------------------- synthetic DICOM
def _base(series_uid, study_uid, sop_class="1.2.840.10008.5.1.4.1.1.4"):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.PatientID = "MR", "ISPY2-100001"
    ds.StudyInstanceUID, ds.SeriesInstanceUID = study_uid, series_uid
    ds.Manufacturer, ds.MagneticFieldStrength = "GE MEDICAL SYSTEMS", 1.5
    ds.ClinicalTrialSiteID = "SITE AAA"
    return ds


def _ucsf(ds, total=PHASES, delays=(-100.0, 50.0, 150.0), ser=(0, 1, 2)):
    block = ds.private_block(0x0117, ispy2.UCSF_CREATOR, create=True)
    block.add_new(0x30, "IS", str(total))
    block.add_new(0x34, "DS", [str(v) for v in delays])
    block.add_new(0x35, "IS", [str(v) for v in ser])
    block.add_new(0x36, "IS", "1")


def _value(p, k, r, c):
    return 1000 * p + 100 * k + 10 * r + c


def write_dce(directory, series_uid, study_uid, *, tags=("temporal",), seed=0, slice_order="ascending"):
    """PHASES x SLICES classic MR files, random names/order; pixel = 1000*phase + 100*slice + 10*row + col."""
    directory.mkdir(parents=True, exist_ok=True)
    items = [(p, k) for p in range(PHASES) for k in range(SLICES)]
    random.Random(seed).shuffle(items)
    for p, k in items:
        ds = _base(series_uid, study_uid)
        pos_k = k if slice_order == "ascending" else SLICES - 1 - k
        ds.InstanceNumber = p * SLICES + pos_k + 1
        if "temporal" in tags:
            ds.TemporalPositionIdentifier = p + 1
        if "trigger" in tags:
            ds.TriggerTime = 90000.0 * p
        if "acq_per_slice" in tags:
            ds.AcquisitionTime = f"1200{k:02d}.000000"          # differs per slice: not a phase key
        if "ucsf" in tags:
            _ucsf(ds)
        ds.Rows, ds.Columns = ROWS, COLS
        ds.PixelSpacing, ds.SliceThickness = list(SPACING), STEP
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [float(v) for v in ORIGIN + np.array([0, 0, STEP * k])]
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        r, c = np.meshgrid(np.arange(ROWS), np.arange(COLS), indexing="ij")
        ds.PixelData = _value(p, k, r, c).astype(np.int16).tobytes()
        ds.save_as(directory / f"{generate_uid()[-10:]}.dcm", enforce_file_format=True)
    (directory / "LICENSE").write_text("CC BY 4.0")          # NBIA adds this to every zip
    return directory


def write_enhanced(directory, series_uid, study_uid):
    directory.mkdir(parents=True, exist_ok=True)
    ds = _base(series_uid, study_uid, sop_class=ispy2.ENHANCED_MR)
    ds.Rows, ds.Columns, ds.NumberOfFrames = ROWS, COLS, PHASES * SLICES
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
    shared = Dataset()
    orient, measures = Dataset(), Dataset()
    orient.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    measures.PixelSpacing, measures.SliceThickness = list(SPACING), STEP
    shared.PlaneOrientationSequence, shared.PixelMeasuresSequence = DicomSequence([orient]), DicomSequence([measures])
    ds.SharedFunctionalGroupsSequence = DicomSequence([shared])
    frames, per_frame = [], []
    for p in reversed(range(PHASES)):                   # frames stored out of temporal order
        for k in range(SLICES):
            item, pos, content = Dataset(), Dataset(), Dataset()
            pos.ImagePositionPatient = [float(v) for v in ORIGIN + np.array([0, 0, STEP * k])]
            content.TemporalPositionIndex = p + 1
            item.PlanePositionSequence, item.FrameContentSequence = DicomSequence([pos]), DicomSequence([content])
            per_frame.append(item)
            r, c = np.meshgrid(np.arange(ROWS), np.arange(COLS), indexing="ij")
            frames.append(_value(p, k, r, c).astype(np.int16))
    ds.PerFrameFunctionalGroupsSequence = DicomSequence(per_frame)
    ds.PixelData = np.stack(frames).tobytes()
    ds.save_as(directory / "enhanced.dcm", enforce_file_format=True)
    return directory


def write_seg(directory, codes, *, origin=ORIGIN, iop=(1, 0, 0, 0, 1, 0), segments=1, slices=None, duplicate=False):
    """FRACTIONAL SEG like the I-SPY2 Analysis Mask; ``codes`` is (SLICES, ROWS, COLS) uint8 bit codes."""
    directory.mkdir(parents=True, exist_ok=True)
    ds = _base(generate_uid(), generate_uid(), sop_class=ispy2.SEG_SOP)
    ds.Modality = "SEG"
    ds.SegmentationType, ds.MaximumFractionalValue = "FRACTIONAL", 255
    ds.ContentLabel = "ANALYSIS_MASK"
    segs = []
    for n in range(1, segments + 1):
        s = Dataset()
        s.SegmentNumber, s.SegmentLabel = n, f"VOLSER Analysis Mask {n}"
        segs.append(s)
    ds.SegmentSequence = DicomSequence(segs)
    shared, orient, measures = Dataset(), Dataset(), Dataset()
    orient.ImageOrientationPatient = list(iop)
    measures.PixelSpacing, measures.SliceThickness = list(SPACING), STEP
    shared.PlaneOrientationSequence, shared.PixelMeasuresSequence = DicomSequence([orient]), DicomSequence([measures])
    ds.SharedFunctionalGroupsSequence = DicomSequence([shared])
    slices = list(range(codes.shape[0])) if slices is None else slices
    order = list(reversed(slices)) + ([slices[0]] if duplicate else [])   # descending, like the real objects
    per_frame, frames = [], []
    for k in order:
        item, pos, ident = Dataset(), Dataset(), Dataset()
        pos.ImagePositionPatient = [float(v) for v in np.asarray(origin) + np.array([0, 0, STEP * k])]
        ident.ReferencedSegmentNumber = 1
        item.PlanePositionSequence, item.SegmentIdentificationSequence = DicomSequence([pos]), DicomSequence([ident])
        per_frame.append(item)
        frames.append(codes[k])
    ds.PerFrameFunctionalGroupsSequence = DicomSequence(per_frame)
    ds.Rows, ds.Columns, ds.NumberOfFrames = codes.shape[1], codes.shape[2], len(frames)
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
    ds.PixelData = np.stack(frames).astype(np.uint8).tobytes()
    path = directory / "00000001.dcm"
    ds.save_as(path, enforce_file_format=True)
    (directory / "LICENSE").write_text("CC BY 4.0")
    return path


def _mark_complete(directory):
    (directory / nbia.COMPLETE_MARKER).write_text("{}")


# ----------------------------------------------------------------------------- metadata / selection
def _records():
    def rec(pid, coll, tp, desc, uid, study, size=1_000_000_000, mod="MR", count=500):
        return {"PatientID": pid, "Collection": coll, "StudyDesc": f"{'ACRIN-6698_' if coll != 'ISPY2' else ''}ISPY2_MRI_{tp}",
                "SeriesDescription": desc, "SeriesInstanceUID": uid, "StudyInstanceUID": study, "Modality": mod,
                "FileSize": size, "ImageCount": count, "SeriesNumber": 1800, "Manufacturer": "SIEMENS",
                "ManufacturerModelName": "Skyra"}
    rows = []
    for i, pid in enumerate(["100001", "100002", "100003", "100004"]):
        coll, prefix = ("ISPY2", "ISPY2-") if i < 3 else ("ACRIN-6698", "ACRIN-6698-")
        for tp in ("T0", "T2"):
            study = f"st.{pid}.{tp}"
            rows.append(rec(prefix + pid, coll, tp, "ISPY2: VOLSER: uni-lateral cropped: original DCE", f"dce.{pid}.{tp}", study))
            rows.append(rec(prefix + pid, coll, tp, "ISPY2: VOLSER: uni-lateral cropped: Analysis Mask", f"seg.{pid}.{tp}",
                            study, size=5_000_000, mod="SEG", count=1))
            rows.append(rec(prefix + pid, coll, tp, "ISPY2: VOLSER: uni-lateral cropped: PE2", f"pe2.{pid}.{tp}", study))
            rows.append(rec(prefix + pid, coll, tp, "ISPY2: Ax Vibrant PRE/POST", f"raw.{pid}.{tp}", study))
    rows.append(rec("ACRIN-6698-999999", "ACRIN-6698", "T0", "ISPY2: VOLSER: bi-lateral: original DCE", "dce.999999",
                    "st.999999"))                                   # not in the clinical table
    rows.append(rec("ISPY2-100005", "ISPY2", "T0", "ISPY2: T2W SPAIR", "raw.100005", "st.100005"))   # no VOLSER DCE
    return rows


def _clinical(tmp_path):
    frame = pd.DataFrame({"Patient_ID": ["100001", "100002", "100003", "100004", "100005", "100006"],
                          "Arm": ["Paclitaxel"] * 6, "HR": [1, 0, 0, 1, 1, 0], "HER2": [0, 1, 0, 1, 0, 0],
                          "MP": [0, 1, 1, 0, 1, None], "pCR": [0, 1, 1, 0, None, 1],
                          "Age_at_Screening": [40, 50, 60, 45, 55, 33],
                          "Race": ["White", "Asian;White", "Black or African American", None, "White", "Asian"],
                          "menopausal_status": ["Premenopausal(<6 months since LMP ...)",
                                                "Postmenopausal (prior bilateral ovariectomy ...)",
                                                "Above categories not applicable AND Age > 50", None,
                                                "Perimenopausal (6-12 months ...)", None],
                          "ethnicity": ["Not Hispanic or Latino"] * 6})
    path = tmp_path / "clinical.csv"
    frame.to_csv(path, index=False)
    return path


def test_identifiers_and_classification():
    assert ispy2.patient_number("ISPY2-627981") == "627981"
    assert ispy2.patient_number("ACRIN-6698-373346") == "373346"
    assert ispy2.timepoint_of("ACRIN-6698_ISPY2_MRI_T0") == "T0" and ispy2.timepoint_of("other") == ""
    assert ispy2.classify_series("ISPY2: VOLSER: uni-lateral cropped: original DCE") == ("dce", "unilateral")
    assert ispy2.classify_series("ISPY2: VOLSER: bi-lateral: Analysis Mask") == ("seg", "bilateral")
    assert ispy2.classify_series("ISPY2: VOLSER: uni-lateral cropped: PE6")[0] == "pe"
    assert ispy2.classify_series("ISPY2: VOLSER: bi-lateral: SER")[0] == "ser"
    assert ispy2.classify_series("ISPY2: Ax Vibrant PRE/POST") == ("", "")
    assert ispy2.phase_uid("1.2.3", 2) == "1.2.3_ph2"


def test_read_clinical_derives_subtype_and_cleans(tmp_path):
    labels = ispy2.read_clinical(_clinical(tmp_path)).set_index("patient_id")
    assert labels.loc["100001", "subtype4"] == "hr_pos_her2_neg" and labels.loc["100003", "subtype4"] == "tn"
    assert labels.loc["100004", "subtype4"] == "hr_pos_her2_pos" and labels.loc["100002", "subtype4"] == "hr_neg_her2_pos"
    assert labels["tn"].tolist() == [0, 0, 1, 0, 0, 1]
    assert pd.isna(labels.loc["100005", "pcr"]) and labels.loc["100002", "race_group"] == "multiple"
    assert labels["menopause"].tolist()[:3] == ["pre", "post", "na_age_gt50"]
    bad = pd.read_csv(_clinical(tmp_path))
    bad.loc[0, "pCR"] = 2
    bad.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ispy2.Ispy2Error):
        ispy2.read_clinical(tmp_path / "bad.csv")


def test_select_t0_dce_seg_with_labels(tmp_path):
    clinical = ispy2.read_clinical(_clinical(tmp_path))
    selected, audit = ispy2.select_series(ispy2.series_frame(_records()), clinical)
    assert set(selected["timepoint"]) == {"T0"}                       # T1-T3 never selected by default
    assert set(selected["series_type"]) == {"dce", "seg"}
    assert sorted(selected["patient_id"].unique()) == ["100001", "100002", "100003", "100004"]
    assert selected.loc[selected.patient_id == "100004", "collection"].iloc[0] == "ACRIN-6698"
    assert audit["patients_without_clinical_or_labels"] == 2           # 999999 (no clinical) + 100005 (no pCR)
    assert audit["series"] == 8 and audit["gb_by_type"] == {"dce": 4.0, "seg": 0.02}
    assert list(selected.columns) == list(ispy2.SELECTED_COLUMNS)
    with_maps, _ = ispy2.select_series(ispy2.series_frame(_records()), clinical, series_types=["dce", "pe"],
                                       timepoints=["T0", "T2"])
    assert set(with_maps["series_type"]) == {"dce", "pe"} and set(with_maps["timepoint"]) == {"T0", "T2"}
    with pytest.raises(ispy2.Ispy2Error):
        ispy2.select_series(ispy2.series_frame(_records()), clinical, series_types=["seg"])
    duplicate = _records() + [dict(_records()[0], SeriesInstanceUID="dce.extra")]
    with pytest.raises(ispy2.Ispy2Error, match="several VOLSER"):
        ispy2.select_series(ispy2.series_frame(duplicate), clinical)


def test_pilot_is_balanced_and_shards_partition():
    rows = []
    for i in range(80):
        rows.append({"patient_id": f"{i:06d}", "pcr": i % 2, "subtype4": ispy2.SUBTYPES[(i // 2) % 4]})
    selected = pd.DataFrame(rows)
    pilot = ispy2.stratified_pilot(selected, 16, seed=1)
    assert len(pilot) == 16 and pilot == ispy2.stratified_pilot(selected, 16, seed=1)
    cells = selected[selected.patient_id.isin(pilot)].groupby(["pcr", "subtype4"]).size()
    assert len(cells) == 8 and set(cells) == {2}
    items = [str(i) for i in range(10)]
    parts = [ispy2.shard(items, i, 3) for i in range(3)]
    assert sorted(sum(parts, [])) == sorted(items) and parts[0] == ["0", "3", "6", "9"]
    with pytest.raises(ispy2.Ispy2Error):
        ispy2.shard(items, 3, 3)


def _zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, payload in files.items():
            archive.writestr(name, payload)
    return buffer.getvalue()


class _FakeClient:
    def __init__(self, zips):
        self.zips, self.calls = zips, []

    def get_series_zip(self, uid):
        self.calls.append(uid)
        if uid not in self.zips:
            raise ConnectionError("boom")
        return self.zips[uid]


def test_download_selected_counts_without_license_and_resumes(tmp_path):
    selected = pd.DataFrame({"series_uid": ["a", "b"], "study_uid": ["s", "s"], "patient_dicom_id": ["ISPY2-1"] * 2,
                             "patient_id": ["1", "1"], "modality": ["MR", "SEG"], "series_description": ["x", "y"],
                             "image_count": [2, 1], "series_type": ["dce", "seg"]})
    client = _FakeClient({"a": _zip({"LICENSE": b"cc", "1.dcm": b"a", "2.dcm": b"b"})})
    report = ispy2.download_selected(client, selected, tmp_path / "dl")
    assert report["status"].tolist() == ["downloaded", "failed"]
    assert (tmp_path / "dl" / "a" / "LICENSE").is_file()               # kept, not counted as an image
    again = ispy2.download_selected(client, selected.iloc[:1], tmp_path / "dl")
    assert again["status"].tolist() == ["skipped_existing"] and again["files"].tolist() == [2]
    assert client.calls == ["a", "b"]


# ----------------------------------------------------------------------------- phase splitting / conversion
@pytest.mark.parametrize("tags,method", [(("temporal",), "temporal_position"), (("trigger", "acq_per_slice"), "trigger_time"),
                                         (("ucsf", "acq_per_slice"), "instance_blocks"), (("acq_per_slice",), "position_rank")])
def test_split_phases_strategies(tmp_path, tags, method):
    uid, study = generate_uid(), generate_uid()
    src = write_dce(tmp_path / uid, uid, study, tags=tags)
    split = ispy2.split_phases(ispy2._read_headers(src))
    assert split.method == method and len(split.groups) == PHASES
    for p, files in enumerate(split.groups):
        values = {int(pydicom.dcmread(f).pixel_array[0, 0]) // 1000 for f in files}
        assert values == {p}, f"phase {p} mixes {values}"
    if "ucsf" in tags:
        assert split.timing["total_phases"] == PHASES and split.timing["ser_indices"] == [0, 1, 2]


def test_split_rejects_inconsistent_phases(tmp_path):
    uid, study = generate_uid(), generate_uid()
    src = write_dce(tmp_path / uid, uid, study, tags=("temporal",))
    victim = sorted(src.glob("*.dcm"))[0]
    ds = pydicom.dcmread(victim)
    ds.TemporalPositionIdentifier = 99                               # one slice in its own "phase"
    ds.save_as(victim)
    with pytest.raises(ispy2.Ispy2Error, match="no consistent phase split"):
        ispy2.split_phases(ispy2._read_headers(src), n_phases=PHASES, methods=("temporal_position",))


def test_converter_checks_are_not_weakened(tmp_path):
    """The multi-phase series as a whole is still rejected by dicom_to_nifti (duplicate positions)."""
    from mribreast.prepare import dicom_to_nifti as d2n

    uid, study = generate_uid(), generate_uid()
    src = write_dce(tmp_path / uid, uid, study)
    with pytest.raises(d2n.GeometryError, match="duplicate slice positions"):
        d2n.convert_series(src, uid, tmp_path / "plain")


@pytest.mark.parametrize("order", ["ascending", "descending"])
def test_convert_dce_writes_verified_phases(tmp_path, order):
    uid, study = generate_uid(), generate_uid()
    src = write_dce(tmp_path / "dl" / uid, uid, study, tags=("temporal", "ucsf"), slice_order=order)
    row = ispy2.convert_dce(src, uid, tmp_path / "nifti", study_uid=study)
    assert row["status"] == "converted" and row["n_phases"] == PHASES and row["split_method"] == "temporal_position"
    assert row["effective_delay_s"] == "-100.0|50.0|150.0" and row["site"] == "SITE AAA" and row["field_strength"] == 1.5
    for p in range(PHASES):
        image = nib.load(str(tmp_path / "nifti" / f"{uid}_ph{p}.nii.gz"))
        data = np.asarray(image.dataobj)
        assert data.shape == (COLS, ROWS, SLICES)
        assert data[2, 3, 4] == _value(p, 4, 3, 2)                   # (col, row, slice) as in dicom_to_nifti
        assert np.allclose(image.affine[:3, 3], [10.0, -20.0, 5.0])
        side = json.loads((tmp_path / "nifti" / "_conversion" / f"{uid}_ph{p}.json").read_text())
        assert side["phase_index"] == p and side["series_uid"] == uid
    assert not [p for p in (tmp_path / "nifti").iterdir() if p.name.startswith(".stage")]
    assert ispy2.convert_dce(src, uid, tmp_path / "nifti")["status"] == "skipped_existing"


def test_convert_dce_uid_mismatch_publishes_nothing(tmp_path):
    uid, study = generate_uid(), generate_uid()
    src = write_dce(tmp_path / uid, uid, study)
    from mribreast.prepare import dicom_to_nifti as d2n

    with pytest.raises(d2n.SeriesUidMismatch):
        ispy2.convert_dce(src, generate_uid(), tmp_path / "nifti")
    assert not list((tmp_path / "nifti").glob("*.nii.gz"))
    assert not list((tmp_path / "nifti").glob(".stage*"))


def test_enhanced_multiframe_is_exploded_and_split(tmp_path):
    uid, study = generate_uid(), generate_uid()
    src = write_enhanced(tmp_path / uid, uid, study)
    row = ispy2.convert_dce(src, uid, tmp_path / "nifti", study_uid=study)
    assert row["n_phases"] == PHASES and row["split_method"] == "temporal_position"
    for p in range(PHASES):
        data = np.asarray(nib.load(str(tmp_path / "nifti" / f"{uid}_ph{p}.nii.gz")).dataobj)
        assert data[1, 2, 3] == _value(p, 3, 2, 1)


# ----------------------------------------------------------------------------- SEG -> mask
def _reference(tmp_path, uid="ref"):
    src = write_dce(tmp_path / "dl" / uid, uid, "st")
    ispy2.convert_dce(src, uid, tmp_path / "nifti")
    return tmp_path / "nifti" / f"{uid}_ph0.nii.gz"


def _codes():
    codes = np.full((SLICES, ROWS, COLS), 32, dtype=np.uint8)       # outside manual VOI
    codes[1:4, 1:3, 0:2] = 1                                           # inside VOI, below PE threshold
    codes[2, 1, 1] = codes[2, 2, 0] = codes[3, 1, 0] = 0              # FTV voxels
    return codes


def test_seg_ftv_zero_on_image_grid(tmp_path):
    reference = _reference(tmp_path)
    seg = write_seg(tmp_path / "seg", _codes())
    result = ispy2.convert_seg(seg, reference, tmp_path / "m" / "ftv.nii.gz", output_codes=tmp_path / "m" / "codes.nii.gz")
    mask = nib.load(str(tmp_path / "m" / "ftv.nii.gz"))
    ref = nib.load(str(reference))
    assert mask.shape == ref.shape and np.allclose(mask.affine, ref.affine)
    data = np.asarray(mask.dataobj)
    assert data.sum() == 3 and data[1, 1, 2] == 1 and data[0, 2, 2] == 1 and data[0, 1, 3] == 1   # (col, row, slice)
    assert result["status"] == "converted" and result["lesion_voxels"] == 3
    assert json.loads(result["code_counts"])["0"] == 3
    nonzero = ispy2.convert_seg(seg, reference, tmp_path / "m" / "nz.nii.gz", rule="nonzero")
    assert nonzero["lesion_voxels"] == SLICES * ROWS * COLS - 3


def test_seg_partial_frames_and_geometry_errors(tmp_path):
    reference = _reference(tmp_path)
    partial = ispy2.convert_seg(write_seg(tmp_path / "p", _codes(), slices=[2, 3]), reference, tmp_path / "p.nii.gz")
    assert partial["slices_covered"] == 2 and partial["lesion_voxels"] == 3
    with pytest.raises(ispy2.Ispy2Error, match="not on a voxel"):
        ispy2.convert_seg(write_seg(tmp_path / "a", _codes(), origin=ORIGIN + [0, 0, 0.5]), reference, tmp_path / "x.nii.gz")
    with pytest.raises(ispy2.Ispy2Error, match="orientation"):
        ispy2.convert_seg(write_seg(tmp_path / "b", _codes(), iop=(0, 1, 0, 1, 0, 0)), reference, tmp_path / "x.nii.gz")
    with pytest.raises(ispy2.Ispy2Error, match="two frames"):
        ispy2.convert_seg(write_seg(tmp_path / "c", _codes(), duplicate=True), reference, tmp_path / "x.nii.gz")
    with pytest.raises(ispy2.Ispy2Error, match="exactly one segment"):
        ispy2.convert_seg(write_seg(tmp_path / "d", _codes(), segments=2), reference, tmp_path / "x.nii.gz")
    with pytest.raises(ispy2.Ispy2Error, match="outside"):
        ispy2.convert_seg(write_seg(tmp_path / "e", _codes(), origin=ORIGIN + [0, 0, STEP * 3]), reference,
                          tmp_path / "x.nii.gz")
    assert not (tmp_path / "x.nii.gz").exists()


# ----------------------------------------------------------------------------- end to end (CLI, tables, manifest)
def test_cli_end_to_end_offline(tmp_path, capsys):
    clinical = _clinical(tmp_path)
    dl, nifti, masks, out = tmp_path / "dl", tmp_path / "nifti", tmp_path / "masks", tmp_path / "tables"
    selected = pd.DataFrame([
        {"collection": "ISPY2", "patient_id": "100001", "patient_dicom_id": "ISPY2-100001", "study_uid": "S1",
         "timepoint": "T0", "series_uid": "D1", "series_type": "dce", "file_size_bytes": 10, "image_count": 15},
        {"collection": "ISPY2", "patient_id": "100001", "patient_dicom_id": "ISPY2-100001", "study_uid": "S1",
         "timepoint": "T0", "series_uid": "G1", "series_type": "seg", "file_size_bytes": 1, "image_count": 1},
        {"collection": "ACRIN-6698", "patient_id": "100004", "patient_dicom_id": "ACRIN-6698-100004", "study_uid": "S4",
         "timepoint": "T0", "series_uid": "D4", "series_type": "dce", "file_size_bytes": 10, "image_count": 15}])
    selected_path = tmp_path / "selected_series.csv"
    selected.to_csv(selected_path, index=False)
    write_dce(dl / "D1", "D1", "S1", tags=("trigger", "ucsf"))
    write_seg(dl / "G1", _codes())
    for d in ("D1", "G1"):
        _mark_complete(dl / d)                                          # D4 not downloaded
    assert ispy2.main(["ispy2-convert", "--selected", str(selected_path), "--download_root", str(dl),
                       "--image_root", str(nifti), "--mask_root", str(masks), "--shard", "0", "--num_shards", "1"]) == 0
    reports = nifti / "_conversion" / "ispy2"
    dce = pd.read_csv(reports / "dce_shard0000.csv")
    assert dict(zip(dce.series_uid, dce.status)) == {"D1": "converted", "D4": "not_downloaded"}
    assert ispy2.main(["ispy2-tables", "--clinical_file", str(clinical), "--selected", str(selected_path),
                       "--report_dir", str(reports), "--output_dir", str(out)]) == 0
    studies = pd.read_csv(out / "ispy2_studies_all.csv", dtype=str)
    assert studies["series_uids"].tolist() == ["D1_ph0|D1_ph1|D1_ph2"]
    assert pd.read_csv(out / "ispy2_studies_ser.csv", dtype=str)["series_uids"].tolist() == ["D1_ph0|D1_ph1|D1_ph2"]
    labels = pd.read_csv(out / "ispy2_labels.csv", dtype={"patient_id": str})
    assert sorted(labels.patient_id) == ["100001", "100004"] and "oncotype_score" not in labels.columns
    summary = json.loads((out / "ispy2_summary.json").read_text())
    assert summary["labels"]["overall"]["n"] == 2 and summary["mask_status"] == {"converted": 1}

    from mribreast.contracts import ImageKey
    from mribreast.imaging.masks.local import LocalFileMaskProvider, read_mask_manifest

    manifest = read_mask_manifest(out / "mask_manifest.csv")
    assert manifest["series_id"].tolist() == ["D1_ph0"] and manifest["source"].tolist() == ["manual"]
    provider = LocalFileMaskProvider(out / "mask_manifest.csv")
    record = provider.get(ImageKey("100001", "S1", "D1_ph0", ""))
    assert record is not None and int(np.asarray(record.array).sum()) == 3


def test_select_cli_offline_with_pilot(tmp_path):
    listing = tmp_path / "series.json"
    listing.write_text(json.dumps(_records()))
    out = tmp_path / "sel" / "selected_series.csv"
    assert ispy2.main(["ispy2-select", "--clinical_file", str(_clinical(tmp_path)), "--series_json", str(listing),
                       "--pilot", "2", "--output", str(out)]) == 0
    assert len(pd.read_csv(out)) == 8
    assert len(pd.read_csv(out.with_name("selected_series_pilot.csv"))) == 2
    summary = json.loads(out.with_name("selected_series_summary.json").read_text())
    assert summary["patients"] == 4 and summary["pilot"]["patients"] == 2
    assert ispy2.main(["ispy2-download", "--selected", str(out), "--dest", str(tmp_path / "dl"), "--dry_run",
                       "--max_gb", "100"]) == 0
    assert ispy2.main(["ispy2-download", "--selected", str(out), "--dest", str(tmp_path / "dl"), "--max_gb", "1"]) == 2
    assert not (tmp_path / "dl").exists()


def test_module_imports_no_optional_dependency():
    import subprocess
    import sys

    code = ("import sys, mribreast.prepare.ispy2; "
            "print(sorted(m for m in ('pydicom','nibabel','SimpleITK','requests','torch') if m in sys.modules))")
    import os
    from pathlib import Path

    src = str(Path(ispy2.__file__).resolve().parents[2])
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    assert out.stdout.strip() == "[]"
