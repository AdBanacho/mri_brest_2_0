"""Duke annotation boxes: loading, matching audit, resize mapping and training-only erasing.

Workbook values are kept as read: ``boxes_from_frame`` stores ``Start/End Row|Column|Slice`` as the
half-open interval ``starts=(c0, r0, s0)``, ``ends=(c1+1, r1+1, s1+1)`` on the loaded-array axes
``(column, row, slice)``. :func:`annotation_coverage` turns them into array indices according to the
boxes' ``convention`` (``box_convention``, docs/imaging.md section 4):

* ``tcia`` (default since 2026-12-22): the data owner's convention. Rows, columns and slices are
  **1-based** inclusive (slice = DICOM ``InstanceNumber``), so every axis moves by -1; a series
  whose slice 1 is its *highest* slice (our converter puts the lowest position first) is flipped:
  ``Start = M - B + 1, End = M - A + 1`` (TCIA wiki). The slice order comes from the converter
  sidecar ``<image_root>/_conversion/<uid>.json`` (:func:`sidecar_slice_order`). Measured on 291
  MAMA-MIA expert masks: median 3D IoU 0.86 with this rule. The flip is per series: 32 of 40 sampled series need it.
  Rows and columns are those of the DICOM image; axes the converter reversed (sidecar ``flipped_axes``, Duke
  converted to LPS) are mirrored after that.
* ``legacy``: the reference pipeline's reading (0-based, never flipped), kept to reproduce v1 runs.

Resize maps starts with ``floor(a * dst / src)`` and exclusive ends with ``ceil(b * dst / src)``.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast.contracts import PATIENT_ID, SERIES_UIDS, STUDY_ID
from mribreast.imaging.geometry import SeriesNotFoundError, parse_series_uids, read_header_geometry, series_path

COLUMNS = ("Patient ID", "Start Row", "End Row", "Start Column", "End Column", "Start Slice", "End Slice")
COVERAGE_COLUMNS = (PATIENT_ID, STUDY_ID, "status", "detail")
Box = tuple[tuple[int, int, int], tuple[int, int, int]]
BOX_CONVENTIONS = ("tcia", "legacy")
SIDECAR_DIR = "_conversion"          # dicom_to_nifti.SIDE_CAR_DIR (not imported: prepare/ is a separate stage)
_FILE_NUMBER = re.compile(r"(\d+)-(\d+)\.dcm$", re.IGNORECASE)


class AnnotationBoxes(dict):
    """``patient -> workbook box`` that also records how the workbook numbers are to be read."""

    def __init__(self, data=(), convention: str = "tcia"):
        super().__init__(data)
        if convention not in BOX_CONVENTIONS:
            raise ValueError(f"box convention must be one of {BOX_CONVENTIONS}, got {convention!r}")
        self.convention = convention


def _direction(numbers: Sequence[int]) -> str:
    steps = np.diff(numbers)
    if len(steps) and (steps > 0).all():
        return "ascending"
    if len(steps) and (steps < 0).all():
        return "descending"
    return "unordered"


def sidecar_slice_order(path: str | os.PathLike) -> str:
    """Slice order from one converter sidecar, whose lists are in ascending slice position.

    ``ascending`` (slice 1 = lowest position), ``descending`` (slice 1 = highest), ``missing`` (no sidecar /
    unreadable) or ``unordered``. The DICOM ``instance_numbers`` decide: TCIA now serves files as ``00000001.dcm``
    in an order unrelated to the slices. ``<n>-<k>.dcm`` names (older downloads) are used when the sidecar has no
    instance numbers, and must agree with them when both exist."""
    try:
        info = json.loads(Path(path).read_text(encoding="utf-8"))
        files, instances = info.get("files") or [], info.get("instance_numbers")
    except (OSError, ValueError, AttributeError):
        return "missing"
    matches = [_FILE_NUMBER.search(Path(str(name)).name) for name in files]
    named = _direction([int(m.group(2)) for m in matches]) if matches and all(matches) else None
    if instances is None:
        return named or "unordered"
    if len(instances) != len(files) or any(type(v) is not int for v in instances):
        return "unordered"
    order = _direction(instances)
    return order if named in (None, order) else "unordered"


def series_slice_order(image_root: str | os.PathLike, uid: str) -> str:
    """:func:`sidecar_slice_order` of ``<image_root>/_conversion/<uid>.json``."""
    return sidecar_slice_order(Path(image_root) / SIDECAR_DIR / f"{uid}.json")


def series_flipped_axes(image_root: str | os.PathLike, uid: str) -> tuple[int, ...]:
    """Array axes the converter reversed against the DICOM image (sidecar ``flipped_axes``; none when absent)."""
    try:
        info = json.loads((Path(image_root) / SIDECAR_DIR / f"{uid}.json").read_text(encoding="utf-8"))
        return tuple(int(a) for a in info.get("flipped_axes") or ())
    except (OSError, ValueError, AttributeError):
        return ()


def mirror_box(box: Box, shape: Sequence[int], axes: Sequence[int]) -> Box:
    """Half-open array box after the ``axes`` of an image of ``shape`` were reversed."""
    starts = tuple(shape[a] - box[1][a] if a in axes else box[0][a] for a in range(3))
    ends = tuple(shape[a] - box[0][a] if a in axes else box[1][a] for a in range(3))
    return starts, ends  # type: ignore[return-value]


def to_array_box(box: Box, convention: str, slice_count: int, descending: bool = False) -> Box:
    """Workbook box (as stored by :func:`boxes_from_frame`) -> half-open array indices on the DICOM rows and columns
    (:func:`mirror_box` for a converted series with ``flipped_axes``)."""
    if convention == "legacy":
        return box
    if convention != "tcia":
        raise ValueError(f"box convention must be one of {BOX_CONVENTIONS}, got {convention!r}")
    (c0, r0, s0), (c1, r1, s1) = box
    starts, ends = (c0 - 1, r0 - 1, s0 - 1), (c1 - 1, r1 - 1, s1 - 1)
    if descending:   # file n sits at array index M - n: files A..B -> indices M-B .. M-A (inclusive)
        starts, ends = (starts[0], starts[1], slice_count - ends[2]), (ends[0], ends[1], slice_count - starts[2])
    return starts, ends  # type: ignore[return-value]


def boxes_from_frame(data: pd.DataFrame, convention: str = "tcia") -> AnnotationBoxes:
    """Validate a Duke-format sheet and return ``patient -> ((c0, r0, s0), (c1+1, r1+1, s1+1))`` (workbook
    numbers, read according to ``convention`` by :func:`annotation_coverage`)."""
    if tuple(data.columns) != COLUMNS:
        raise ValueError(f"unexpected annotation columns: {list(data.columns)}; expected {list(COLUMNS)}")
    boxes = AnnotationBoxes(convention=convention)
    for row_number, row in enumerate(data.itertuples(index=False, name=None), start=2):
        patient = row[0]
        if not isinstance(patient, str) or not patient.strip():
            raise ValueError(f"annotation row {row_number}: missing Patient ID")
        patient = patient.strip()
        if patient in boxes:
            raise ValueError(f"duplicate annotation for {patient} (row {row_number})")
        values = row[1:]
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.number))
               or not np.isfinite(v) or v < 0 or int(v) != v for v in values):
            raise ValueError(f"annotation row {row_number}: nonnegative integer coordinates required")
        r0, r1, c0, c1, s0, s1 = (int(v) for v in values)
        if r0 > r1 or c0 > c1 or s0 > s1:
            raise ValueError(f"annotation row {row_number}: reversed box bounds")
        boxes[patient] = ((c0, r0, s0), (c1 + 1, r1 + 1, s1 + 1))
    return boxes


def load_annotation_boxes(path: str | os.PathLike, convention: str = "tcia") -> AnnotationBoxes:
    """Read ``Annotation_Boxes.xlsx`` (sheet ``Sheet1``) or a CSV export with the same columns."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        data = pd.read_csv(path)
    else:
        data = pd.read_excel(path, sheet_name="Sheet1")
    return boxes_from_frame(data, convention)


def annotation_coverage(studies: pd.DataFrame, boxes: Mapping[str, Box], image_root: str | os.PathLike,
                        convention: str | None = None
                        ) -> tuple[dict[str, tuple[Box, tuple[int, ...]]], pd.DataFrame]:
    """Audit all studies; return ``study_id -> (array box, source_shape)`` for eligible studies + report.

    The workbook boxes are read with ``convention`` or else ``boxes.convention`` (:class:`AnnotationBoxes`);
    a plain mapping without either is refused, so a copy that lost the convention cannot silently fall back.

    Statuses (legacy): ``eligible``, ``missing_box``, ``ambiguous_patient_studies``
    (patient has != 1 study in ``studies``), ``missing_series``,
    ``incompatible_series_geometry`` (non-3D, shape or affine disagreement between
    series), ``out_of_volume_box`` (any series), ``unmatched_annotation``.
    New: ``missing_series_file`` (legacy raised while loading); with the ``tcia`` convention also
    ``missing_slice_order`` (no converter sidecar), ``unknown_slice_order`` (slice numbers not monotonic)
    and ``inconsistent_slice_order`` (the study's series disagree). Flipped series say so in ``detail``.
    """
    convention = convention or getattr(boxes, "convention", None)
    if convention not in BOX_CONVENTIONS:
        raise TypeError(f"annotation boxes need a convention {BOX_CONVENTIONS} (AnnotationBoxes or convention=); "
                        f"got {type(boxes).__name__} with {convention!r}")
    missing = {PATIENT_ID, STUDY_ID, SERIES_UIDS}.difference(studies.columns)
    if missing:
        raise ValueError(f"annotation matching requires columns {sorted(missing)}")
    if studies[STUDY_ID].duplicated().any():
        raise ValueError("duplicate study_id rows make annotation matching ambiguous")
    patients = studies[PATIENT_ID].astype(str).str.strip()
    counts = Counter(patients)
    matched: dict[str, tuple[Box, tuple[int, ...]]] = {}
    report = []
    for patient, row in zip(patients, studies.itertuples(index=False)):
        study = str(getattr(row, STUDY_ID))
        status, detail = "eligible", ""
        box = boxes.get(patient)
        uids = parse_series_uids(getattr(row, SERIES_UIDS))
        reference = None
        if box is None:
            status = "missing_box"
        elif counts[patient] != 1:
            status = "ambiguous_patient_studies"
        elif not uids:
            status = "missing_series"
        else:
            for uid in uids:
                try:
                    geometry = read_header_geometry(series_path(image_root, uid))
                except (SeriesNotFoundError, ValueError) as error:
                    status, detail = "missing_series_file", str(error)
                    break
                shape = tuple(geometry.shape)
                if len(shape) != 3:
                    status = "incompatible_series_geometry"
                    break
                if convention == "legacy" and any(end > size for end, size in zip(box[1], shape)):
                    status = "out_of_volume_box"
                    detail = f"Annotation for {patient} exceeds {uid} image shape {shape}: {box}"
                    break
                affine = np.asarray(geometry.affine)
                if reference is not None and (shape != reference[0] or not np.allclose(
                        affine, reference[1], rtol=1e-4, atol=1e-3)):
                    status = "incompatible_series_geometry"
                    break
                reference = (shape, affine)
            array_box = box
            flips = {series_flipped_axes(image_root, uid) for uid in uids} if status == "eligible" else set()
            if len(flips) > 1:
                status, detail = "inconsistent_slice_order", f"axes reversed by the converter differ: {sorted(flips)}"
            elif convention == "legacy" and status == "eligible" and reference is not None:
                array_box = mirror_box(box, reference[0], next(iter(flips)))
            if status == "eligible" and reference is not None and convention != "legacy":
                orders = {series_slice_order(image_root, uid) for uid in uids}
                if "missing" in orders:
                    status = "missing_slice_order"
                    detail = f"no converter sidecar {SIDECAR_DIR}/<uid>.json under {image_root} for {patient}"
                elif "unordered" in orders:
                    status = "unknown_slice_order"
                elif len(orders) > 1:
                    status = "inconsistent_slice_order"
                    detail = ", ".join(sorted(orders))
                else:
                    descending = orders == {"descending"}
                    # the slice direction is already in ``descending``: instance numbers follow the array axis
                    array_box = mirror_box(to_array_box(box, convention, reference[0][2], descending), reference[0],
                                           [a for a in next(iter(flips)) if a != 2])
                    if any(a < 0 for a in array_box[0]) or any(e > n for e, n in zip(array_box[1], reference[0])):
                        status = "out_of_volume_box"
                        detail = (f"Annotation for {patient} ({convention}: {array_box}) exceeds image shape "
                                  f"{reference[0]}: {box}")
                    elif descending:
                        detail = "slice order descending: flipped"
            if status == "eligible" and reference is not None:
                matched[study] = (array_box, reference[0])
        report.append({PATIENT_ID: patient, STUDY_ID: study, "status": status, "detail": detail})
    unused = sorted(set(boxes).difference(patients))
    report.extend({PATIENT_ID: p, STUDY_ID: "", "status": "unmatched_annotation", "detail": ""} for p in unused)
    return matched, pd.DataFrame(report, columns=list(COVERAGE_COLUMNS))


def write_annotation_coverage(report: pd.DataFrame, path: str | os.PathLike) -> pd.DataFrame:
    """Write ``annotation_coverage.csv`` and return the frame written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = report.loc[:, list(COVERAGE_COLUMNS)].copy()
    frame.to_csv(path, index=False)
    return frame


def resize_box(box: Box, source_shape: Sequence[int], target_shape: Sequence[int]) -> Box:
    """Map half-open voxel edges through an axis-aligned resize (floor start, ceil exclusive end)."""
    starts, ends = box
    new_starts = tuple(int(np.floor(a * dst / src)) for a, src, dst in zip(starts, source_shape, target_shape))
    new_ends = tuple(int(np.ceil(b * dst / src)) for b, src, dst in zip(ends, source_shape, target_shape))
    return new_starts, new_ends  # type: ignore[return-value]


def erase_background_box(volume: np.ndarray, lesion: Box, rng: np.random.Generator,
                         attempts: int = 8) -> tuple[np.ndarray, tuple[int, ...] | None]:
    """Zero one background cuboid (sides ``max(1, dim // 4)``) shared across channels.

    Up to ``attempts`` uniform draws; a draw intersecting the lesion box on all
    three axes is rejected. If none fits the volume is returned unchanged.
    Returns ``(volume, origin or None)``; the input is never modified in place.
    """
    spatial = volume.shape[-3:]
    patch = tuple(max(1, size // 4) for size in spatial)
    starts, ends = lesion
    for _ in range(int(attempts)):
        origin = tuple(int(rng.integers(0, size - width + 1)) for size, width in zip(spatial, patch))
        if all(origin[a] + patch[a] > starts[a] and origin[a] < ends[a] for a in range(3)):
            continue
        out = np.array(volume, copy=True)
        d, h, w = origin
        pd_, ph, pw = patch
        out[..., d:d + pd_, h:h + ph, w:w + pw] = 0
        return out, origin
    return volume, None
