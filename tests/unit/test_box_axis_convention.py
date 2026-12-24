"""Duke annotation-box axis convention, end to end: DICOM series -> our converter -> NIfTI -> box -> crop.

What the data owner documents (TCIA Duke-Breast-Cancer-MRI wiki, read 2026-12-22,
https://wiki.cancerimagingarchive.net/x/IQNdC):

* columns of ``Annotation_Boxes.xlsx``: start/end **row**, start/end **column**, start/end **slice**;
* the slice number is the number after the hyphen in the DICOM file name read in ascending order
  ("the filename '1-050.dcm' corresponds to slice 50"), i.e. **1-based file numbers**;
* a series may start at the slice with the *highest* position; a reader that returns the volume with the
  lowest slice first must then flip: Start = M - B + 1, End = M - A + 1.

Measured on the 291 MAMA-MIA expert Duke masks (docs/imaging.md section 4): rows and columns are 1-based too,
and the slice flip is needed per series (32 of 40 sampled). Since 2026-12-22 the pipeline reads boxes this way (``box_convention=tcia``,
the default); ``legacy`` keeps the reference pipeline's 0-based, never-flipped reading to reproduce v1 runs.
Each synthetic series carries a bright marker cube at known Duke coordinates:

* TC-X01 rows/columns -> array axes (1, 0), 1-based; a swap is detected (X01b).
* TC-X02 ascending file names: 1-based slice numbers give the exact lesion.
* TC-X03 legacy reading: one-slice shift, absorbed by the default ``box_margin`` 0.1 (why v1 runs mostly worked).
* TC-X04 descending file names: flipped from the converter sidecar; the legacy reading misses the lesion (X04b).
* TC-X05 the converter sidecar records the file order; X06 a missing sidecar / a 0 coordinate are not eligible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pydicom = pytest.importorskip("pydicom", reason="pydicom not installed (pip install .[prepare])")
pytest.importorskip("nibabel")

from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, generate_uid  # noqa: E402

from mribreast.contracts import PATIENT_ID, SERIES_UIDS, STUDY_ID  # noqa: E402
from mribreast.imaging.annotations import (COLUMNS, annotation_coverage, boxes_from_frame,  # noqa: E402
                                           series_slice_order, to_array_box)
from mribreast.imaging.boxes import BoxInput  # noqa: E402
from mribreast.imaging.boxes.roi_crop import build_roi_crop  # noqa: E402
from mribreast.imaging.geometry import load_series, series_path  # noqa: E402
from mribreast.prepare import dicom_to_nifti as d2n  # noqa: E402

ROWS, COLS, M = 11, 7, 9          # non-square in-plane matrix: a row/column swap cannot go unnoticed
MARK, BACKGROUND = 1000, 1
PATIENT = "Breast_MRI_901"


class S:
    def __init__(self, target_size, box_margin):
        self.target_size, self.box_margin = tuple(target_size), float(box_margin)


def _write_duke_series(directory, series_uid, study_uid, *, rows, cols, file_numbers, descending,
                       directions=(1, 0, 0, 0, 1, 0)):
    """Write M axial slices named like a TCIA download (``1-01.dcm`` ...).

    ``descending=False``: file 1 is the lowest slice (position rises with the file number).
    ``descending=True``: file 1 is the highest slice, as the TCIA page warns can happen.
    The marker is set on DICOM pixel rows ``rows``, columns ``cols`` and file numbers ``file_numbers``.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for number in range(1, M + 1):
        height = (M - number) if descending else (number - 1)          # position rank along the normal
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset()
        ds.file_meta = meta
        ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
        ds.Modality, ds.PatientID = "MR", PATIENT
        ds.StudyInstanceUID, ds.SeriesInstanceUID = study_uid, series_uid
        ds.InstanceNumber = number
        ds.Rows, ds.Columns = ROWS, COLS
        ds.PixelSpacing = [0.7, 0.7]
        ds.SliceThickness = 1.1
        ds.ImageOrientationPatient = list(directions)
        ds.ImagePositionPatient = [-100.0, -80.0, 10.0 + 1.1 * height]
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        pixels = np.full((ROWS, COLS), BACKGROUND, dtype=np.int16)          # pydicom: [row, column]
        if number in file_numbers:
            pixels[rows[0]:rows[1] + 1, cols[0]:cols[1] + 1] = MARK
        ds.PixelData = pixels.tobytes()
        ds.save_as(directory / f"1-{number:02d}.dcm", enforce_file_format=True)


def _crop_marker(tmp_path, *, rows, cols, files, descending, box_slices, margin=0.0, box_rows=None, box_cols=None,
                 convention="tcia", directions=(1, 0, 0, 0, 1, 0), orientation=None):
    """Run the real chain and return (crop of the raw volume, marker voxels in the whole volume).

    ``rows``/``cols`` are 0-based DICOM pixel indices of the marker; the workbook gets them in ``convention``
    (1-based for tcia) unless ``box_rows``/``box_cols`` give workbook values directly."""
    series, study = generate_uid(), generate_uid()
    _write_duke_series(tmp_path / "dl" / series, series, study, rows=rows, cols=cols,
                       file_numbers=set(range(files[0], files[1] + 1)), descending=descending, directions=directions)
    nifti = tmp_path / "nifti"
    assert d2n.convert_series(tmp_path / "dl" / series, series, nifti, orientation=orientation)["status"] == "converted"
    base = 1 if convention == "tcia" else 0
    box_rows = box_rows or (rows[0] + base, rows[1] + base)
    box_cols = box_cols or (cols[0] + base, cols[1] + base)
    workbook = pd.DataFrame([[PATIENT, box_rows[0], box_rows[1], box_cols[0], box_cols[1], box_slices[0], box_slices[1]]],
                            columns=list(COLUMNS))
    studies = pd.DataFrame({PATIENT_ID: [PATIENT], STUDY_ID: [study], SERIES_UIDS: [(series,)]})
    matched, report = annotation_coverage(studies, boxes_from_frame(workbook, convention), nifti)
    assert report.loc[0, "status"] == "eligible", report.to_dict("records")
    box, shape = matched[study]
    raw, _ = load_series(series_path(nifti, series))
    assert raw.shape == (COLS, ROWS, M) == tuple(shape)
    log: list = []
    extent = [b - a for a, b in zip(*box)]
    if margin:
        extent = [e + 2 * int(np.ceil(margin * e)) for e in extent]     # identity resize when not clipped
    out = build_roi_crop(BoxInput(target=raw[None], native=lambda: raw[None], box=box, source_shape=shape),
                         S(extent, margin), log)
    starts, ends = next(e for e in log if e["op"] == "box_roi_crop")["crop"]
    crop = raw[tuple(slice(a, b) for a, b in zip(starts, ends))]
    np.testing.assert_allclose(out[0], crop, rtol=1e-5)                  # the network input is that crop
    return crop, int((raw == MARK).sum())


def _assert_crop_is_lesion(crop, marker_total):
    assert int((crop == MARK).sum()) == marker_total, "part of the lesion is outside the crop"
    assert (crop == MARK).all(), "the crop contains non-lesion voxels (box mapped to the wrong place)"


def test_x01_rows_and_columns_map_to_dicom_rows_and_columns(tmp_path):
    """Marker on every slice, so only the in-plane mapping is tested: Start/End Row -> DICOM pixel rows,
    Start/End Column -> DICOM pixel columns (1-based, inclusive)."""
    crop, total = _crop_marker(tmp_path, rows=(2, 6), cols=(4, 5), files=(1, M), descending=False,
                               box_slices=(1, M))
    _assert_crop_is_lesion(crop, total)


def test_x01b_swapped_rows_and_columns_miss_the_lesion(tmp_path):
    """Sanity check of the test itself: the same lesion with row and column ranges exchanged in the workbook
    is not recovered, so X01 would catch a row/column swap in the pipeline."""
    crop, total = _crop_marker(tmp_path, rows=(2, 6), cols=(4, 5), files=(1, M), descending=False,
                               box_slices=(1, M), box_rows=(5, 6), box_cols=(3, 7))
    assert int((crop == MARK).sum()) < total or not (crop == MARK).all()


def test_x02_slice_numbers_are_one_based_file_numbers(tmp_path):
    crop, total = _crop_marker(tmp_path, rows=(2, 6), cols=(1, 5), files=(4, 6), descending=False,
                               box_slices=(4, 6))
    _assert_crop_is_lesion(crop, total)


def test_x02b_legacy_reading_is_one_slice_off(tmp_path):
    """The v1 reading of the same workbook numbers (0-based) loses lesion voxels without a margin."""
    crop, total = _crop_marker(tmp_path, rows=(2, 6), cols=(1, 5), files=(4, 6), descending=False,
                               box_slices=(4, 6), box_rows=(2, 6), box_cols=(1, 5), convention="legacy")
    assert int((crop == MARK).sum()) < total


def test_x03_default_margin_absorbs_the_legacy_one_slice_shift(tmp_path):
    """Same lesion as X02 read the legacy way with the default ``box_margin`` 0.1: no lesion voxel is lost."""
    crop, total = _crop_marker(tmp_path, rows=(2, 6), cols=(1, 5), files=(4, 6), descending=False,
                               box_slices=(4, 6), margin=0.1, convention="legacy")
    assert int((crop == MARK).sum()) == total


def test_x04_descending_file_order_is_flipped(tmp_path):
    crop, total = _crop_marker(tmp_path, rows=(2, 6), cols=(1, 5), files=(1, 2), descending=True,
                               box_slices=(1, 2))
    _assert_crop_is_lesion(crop, total)


def test_x04b_legacy_reading_misses_descending_series(tmp_path):
    """v1 behaviour for Duke series numbered from the top (32 of 40 sampled): the crop holds no lesion voxel."""
    crop, total = _crop_marker(tmp_path, rows=(2, 6), cols=(1, 5), files=(1, 2), descending=True,
                               box_slices=(1, 2), margin=0.1, convention="legacy")
    assert total > 0 and int((crop == MARK).sum()) == 0


def test_x05_converter_records_file_order_needed_for_the_fix(tmp_path):
    """The sidecar lists file names in position order, so the flip (and the 1-based offset) can be
    derived per series from data the converter already writes."""
    import json

    series, study = generate_uid(), generate_uid()
    _write_duke_series(tmp_path / "dl" / series, series, study, rows=(0, 0), cols=(0, 0), file_numbers=set(),
                       descending=True)
    d2n.convert_series(tmp_path / "dl" / series, series, tmp_path / "nifti")
    info = json.loads((tmp_path / "nifti" / d2n.SIDE_CAR_DIR / f"{series}.json").read_text(encoding="utf-8"))
    numbers = [int(name.split("-")[1].split(".")[0]) for name in info["files"]]
    assert numbers == list(range(M, 0, -1))                              # lowest position = highest file number
    assert series_slice_order(tmp_path / "nifti", series) == "descending"


def _one_series(tmp_path, descending=False):
    series, study = generate_uid(), generate_uid()
    _write_duke_series(tmp_path / "dl" / series, series, study, rows=(0, 0), cols=(0, 0), file_numbers=set(),
                       descending=descending)
    d2n.convert_series(tmp_path / "dl" / series, series, tmp_path / "nifti")
    return series, study


def _status(tmp_path, series, study, values, convention="tcia"):
    workbook = pd.DataFrame([[PATIENT, *values]], columns=list(COLUMNS))
    studies = pd.DataFrame({PATIENT_ID: [PATIENT], STUDY_ID: [study], SERIES_UIDS: [(series,)]})
    _, report = annotation_coverage(studies, boxes_from_frame(workbook, convention), tmp_path / "nifti")
    return report.loc[0, "status"]


def test_x06_missing_sidecar_and_zero_coordinates_are_not_eligible(tmp_path):
    series, study = _one_series(tmp_path)
    assert _status(tmp_path, series, study, (1, 2, 1, 2, 1, 2)) == "eligible"
    assert _status(tmp_path, series, study, (0, 2, 1, 2, 1, 2)) == "out_of_volume_box"     # 1-based: 0 is outside
    assert _status(tmp_path, series, study, (1, 2, 1, 2, 1, M + 1)) == "out_of_volume_box"
    assert _status(tmp_path, series, study, (0, 2, 1, 2, 0, 2), "legacy") == "eligible"
    (tmp_path / "nifti" / d2n.SIDE_CAR_DIR / f"{series}.json").unlink()
    assert _status(tmp_path, series, study, (1, 2, 1, 2, 1, 2)) == "missing_slice_order"
    assert _status(tmp_path, series, study, (1, 2, 1, 2, 1, 2), "legacy") == "eligible"   # legacy needs no sidecar


def test_x07_series_of_one_study_must_agree_on_file_order(tmp_path):
    up, study = _one_series(tmp_path)
    down, _ = _one_series(tmp_path, descending=True)
    workbook = pd.DataFrame([[PATIENT, 1, 2, 1, 2, 1, 2]], columns=list(COLUMNS))
    studies = pd.DataFrame({PATIENT_ID: [PATIENT], STUDY_ID: [study], SERIES_UIDS: [(up, down)]})
    _, report = annotation_coverage(studies, boxes_from_frame(workbook), tmp_path / "nifti")
    assert report.loc[0, "status"] in {"inconsistent_slice_order", "incompatible_series_geometry"}


def test_to_array_box_rules():
    box = ((3, 2, 4), (6, 8, 7))                      # workbook c 3..5, r 2..7, s 4..6 (as stored: ends + 1)
    assert to_array_box(box, "legacy", 10) == box
    assert to_array_box(box, "tcia", 10) == ((2, 1, 3), (5, 7, 6))
    assert to_array_box(box, "tcia", 10, descending=True) == ((2, 1, 4), (5, 7, 7))   # files 4..6 -> idx 4..6 of 10
    with pytest.raises(ValueError):
        to_array_box(box, "zero", 10)


def test_x08_rerunning_the_conversion_restores_a_missing_sidecar(tmp_path):
    """NIfTI converted earlier without a sidecar: re-running the conversion skips the pixels but writes the
    sidecar from the DICOM headers, so the corrected box reading works on existing Helios conversions."""
    series, study = _one_series(tmp_path, descending=True)
    sidecar = tmp_path / "nifti" / d2n.SIDE_CAR_DIR / f"{series}.json"
    sidecar.unlink()
    assert series_slice_order(tmp_path / "nifti", series) == "missing"
    row = d2n.convert_series(tmp_path / "dl" / series, series, tmp_path / "nifti")
    assert row["status"] == "skipped_existing" and sidecar.is_file()
    assert series_slice_order(tmp_path / "nifti", series) == "descending"


@pytest.mark.parametrize("descending", [False, True])
def test_x09_tcia_file_names_without_slice_numbers(tmp_path, descending):
    """TCIA serves ``00000001.dcm`` ... in an order unrelated to the slices: InstanceNumber gives the order."""
    series, study = generate_uid(), generate_uid()
    source = tmp_path / "dl" / series
    _write_duke_series(source, series, study, rows=(0, 0), cols=(0, 0), file_numbers=set(), descending=descending)
    shuffled = np.random.default_rng(3).permutation(M)
    for new, old in enumerate(sorted(source.glob("*.dcm"))):
        old.rename(source / f"{shuffled[new] + 1:08d}.dcm")
    d2n.convert_series(source, series, tmp_path / "nifti")
    assert series_slice_order(tmp_path / "nifti", series) == ("descending" if descending else "ascending")
    assert _status(tmp_path, series, study, (1, 2, 1, 2, 1, 2)) == "eligible"


@pytest.mark.parametrize("files, instances, expected", [
    (["00000002.dcm", "00000001.dcm"], [1, 2], "ascending"),
    (["1-002.dcm", "1-001.dcm"], None, "descending"),              # sidecar of an older converter
    (["1-002.dcm", "1-001.dcm"], [1, 2], "unordered"),             # names and headers disagree
    (["a.dcm", "b.dcm", "c.dcm"], [1, 3, 2], "unordered"),
    (["a.dcm", "b.dcm"], [1, 1], "unordered"),
    (["1-001.dcm", "1-002.dcm"], [None, None], "unordered"),
    (["a.dcm", "b.dcm", "c.dcm"], [1, 2], "unordered"),
    (["a.dcm", "b.dcm"], None, "unordered"),
    ([], [], "unordered"),
])
def test_x10_unclear_slice_numbers_are_refused(tmp_path, files, instances, expected):
    import json

    side = tmp_path / d2n.SIDE_CAR_DIR / "u.json"
    side.parent.mkdir()
    side.write_text(json.dumps({"files": files, **({} if instances is None else {"instance_numbers": instances})}))
    assert series_slice_order(tmp_path, "u") == expected


def test_x11_sidecar_without_instance_numbers_is_rebuilt(tmp_path):
    import json

    series, _ = _one_series(tmp_path, descending=True)
    side = tmp_path / "nifti" / d2n.SIDE_CAR_DIR / f"{series}.json"
    info = json.loads(side.read_text())
    info.pop("instance_numbers")
    side.write_text(json.dumps(info))
    assert d2n.convert_series(tmp_path / "dl" / series, series, tmp_path / "nifti")["status"] == "skipped_existing"
    assert json.loads(side.read_text())["instance_numbers"] == list(range(M, 0, -1))

# 87 of 120 sampled real Duke series are stored RAS (row direction -x, column direction -y), the others LPS
RAS_DICOM = (-1, 0, 0, 0, -1, 0)


@pytest.mark.parametrize("convention", ["tcia", "legacy"])
@pytest.mark.parametrize("directions", [(1, 0, 0, 0, 1, 0), RAS_DICOM, (-1, 0, 0, 0, 1, 0), (1, 0, 0, 0, -1, 0)])
@pytest.mark.parametrize("descending", [False, True])
def test_x10_boxes_follow_the_reorientation_to_lps(tmp_path, directions, descending, convention):
    """Off-centre lesion, every in-plane direction: the converted image is LPS and the box still holds the lesion."""
    import nibabel as nib

    if convention == "legacy" and (descending or directions[0] * directions[4] < 0):
        pytest.skip("the legacy reading ignores the file order")
    files = (1, 2)
    crop, total = _crop_marker(tmp_path, rows=(1, 3), cols=(1, 2), files=files, descending=descending,
                               box_slices=files if convention == "tcia" else (0, 1), directions=directions,
                               orientation="LPS", convention=convention)
    _assert_crop_is_lesion(crop, total)
    image = nib.load(str(next((tmp_path / "nifti").glob("*.nii.gz"))))
    assert "".join(nib.aff2axcodes(image.affine)) == "LPS"
