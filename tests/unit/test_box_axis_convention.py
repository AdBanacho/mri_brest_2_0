"""Duke annotation-box axis convention, end to end: DICOM series -> our converter -> NIfTI -> box -> crop.

What the data owner documents (TCIA Duke-Breast-Cancer-MRI wiki, read 2026-12-22,
https://wiki.cancerimagingarchive.net/x/IQNdC):

* columns of ``Annotation_Boxes.xlsx``: start/end **row**, start/end **column**, start/end **slice**;
* the slice number is the number after the hyphen in the DICOM file name read in ascending order
  ("the filename '1-050.dcm' corresponds to slice 50"), i.e. **1-based file numbers**;
* a series may start at the slice with the *highest* position; a reader that returns the volume with the
  lowest slice first must then flip: Start = M - B + 1, End = M - A + 1.

What the pipeline does today (``imaging/annotations.py``): rows -> array axis 1, columns -> axis 0
(DICOM rows/columns of a SimpleITK-style NIfTI, verified below), slices -> axis 2 as **0-based indices
of the position-sorted volume** with no flip. Each synthetic series below carries a bright marker cube at
known Duke coordinates, so the tests show exactly which part of that holds:

* TC-X01 rows/columns -> axes (1, 0): holds (passes).
* TC-X02 ascending file names, 1-based slice numbers: off by one slice (strict xfail). With the default
  ``box_margin=0.1`` the one-slice shift is absorbed for lesions of >= 1 slice (TC-X03 passes).
* TC-X04 descending file names: the crop lands on the wrong end of the volume (strict xfail). This is the
  open risk recorded in docs/imaging.md §4; the cluster audit there counts how many real series are affected.

Measured on the 291 MAMA-MIA expert Duke masks (docs/imaging.md §4): the boxes are 1-based on rows and columns
too, and 28/291 series need the flip. X01 keeps the legacy 0-based in-plane reading because it tests the axis
MAPPING only; the in-plane base belongs to the same fix as X02.

``strict=True``: once the convention is fixed the xfails turn into failures, so the markers must be removed.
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
from mribreast.imaging.annotations import COLUMNS, annotation_coverage, boxes_from_frame  # noqa: E402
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


def _write_duke_series(directory, series_uid, study_uid, *, rows, cols, file_numbers, descending):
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
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [-100.0, -80.0, 10.0 + 1.1 * height]
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        pixels = np.full((ROWS, COLS), BACKGROUND, dtype=np.int16)          # pydicom: [row, column]
        if number in file_numbers:
            pixels[rows[0]:rows[1] + 1, cols[0]:cols[1] + 1] = MARK
        ds.PixelData = pixels.tobytes()
        ds.save_as(directory / f"1-{number:02d}.dcm", enforce_file_format=True)


def _crop_marker(tmp_path, *, rows, cols, files, descending, box_slices, margin=0.0, box_rows=None, box_cols=None):
    """Run the real chain and return (crop of the raw volume, marker voxels in the whole volume)."""
    series, study = generate_uid(), generate_uid()
    _write_duke_series(tmp_path / "dl" / series, series, study, rows=rows, cols=cols,
                       file_numbers=set(range(files[0], files[1] + 1)), descending=descending)
    nifti = tmp_path / "nifti"
    assert d2n.convert_series(tmp_path / "dl" / series, series, nifti)["status"] == "converted"
    box_rows, box_cols = box_rows or rows, box_cols or cols
    workbook = pd.DataFrame([[PATIENT, box_rows[0], box_rows[1], box_cols[0], box_cols[1], box_slices[0], box_slices[1]]],
                            columns=list(COLUMNS))
    studies = pd.DataFrame({PATIENT_ID: [PATIENT], STUDY_ID: [study], SERIES_UIDS: [(series,)]})
    matched, report = annotation_coverage(studies, boxes_from_frame(workbook), nifti)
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
    Start/End Column -> DICOM pixel columns (0-based, inclusive, the legacy reading)."""
    crop, total = _crop_marker(tmp_path, rows=(2, 6), cols=(4, 5), files=(1, M), descending=False,
                               box_slices=(0, M - 1))
    _assert_crop_is_lesion(crop, total)


def test_x01b_swapped_rows_and_columns_miss_the_lesion(tmp_path):
    """Sanity check of the test itself: the same lesion with row and column ranges exchanged in the workbook
    is not recovered, so X01 would catch a row/column swap in the pipeline."""
    crop, total = _crop_marker(tmp_path, rows=(2, 6), cols=(4, 5), files=(1, M), descending=False,
                               box_slices=(0, M - 1), box_rows=(4, 5), box_cols=(2, 6))
    assert int((crop == MARK).sum()) < total or not (crop == MARK).all()


@pytest.mark.xfail(strict=True, reason="TCIA numbers slices by 1-based file number; the pipeline reads Start/End "
                                       "Slice as 0-based array indices (one-slice shift). docs/imaging.md §4")
def test_x02_slice_numbers_are_one_based_file_numbers(tmp_path):
    crop, total = _crop_marker(tmp_path, rows=(2, 6), cols=(1, 5), files=(4, 6), descending=False,
                               box_slices=(4, 6))
    _assert_crop_is_lesion(crop, total)


def test_x03_default_margin_absorbs_the_one_slice_shift(tmp_path):
    """Same lesion as X02, cropped with the default ``box_margin`` 0.1: the shift costs no lesion voxel."""
    crop, total = _crop_marker(tmp_path, rows=(2, 6), cols=(1, 5), files=(4, 6), descending=False,
                               box_slices=(4, 6), margin=0.1)
    assert int((crop == MARK).sum()) == total


@pytest.mark.xfail(strict=True, reason="series whose file 1 is the highest slice need Start = M - B + 1, "
                                       "End = M - A + 1 (TCIA); the pipeline does not flip. docs/imaging.md §4")
def test_x04_descending_file_order_is_flipped(tmp_path):
    crop, total = _crop_marker(tmp_path, rows=(2, 6), cols=(1, 5), files=(1, 2), descending=True,
                               box_slices=(1, 2), margin=0.1)
    assert int((crop == MARK).sum()) == total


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
