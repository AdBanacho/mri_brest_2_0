"""Segmentation data of the pooled study (docs/research/pooled-design.md section 3, steps S0-S3).

No torch here: this module builds what the fine-tuning (:mod:`.train`), the evaluation (:mod:`.evaluate`) and the
prediction (:mod:`.predict`) steps share.

* **Items** (``pooled-seg-items``): one row per study with an expert lesion mask on the grid of the study's
  pre-contrast series. Images and phases come from the pooled phase records (``phase_records.csv``, P2; the
  primary, time-based ``pre_series``/``early_series``); masks from

  - MAMA-MIA ISPY1/ISPY2/NACT: ``<MAMA_ROOT>/converted/mask_manifest.csv`` (already on the phase-0 grid), and
  - MAMA-MIA DUKE (291 NAC patients): the expert masks of the MAMA-MIA release mapped onto **our** Duke NIfTI grid
    through world coordinates (:func:`map_mask_to_grid`, lossless: only an axis permutation/flip is accepted; the
    MAMA-MIA Duke images are never used). The release can be mirrored along the slices, which its affine does not
    show, so the patient's annotation box decides the slice direction (:func:`orient_by_box`).

  TCGA lesion segmentations are never items: TCGA is the untouched external test set (design section 2.1).
* **Segmentation input** = early post-contrast minus pre-contrast (``post_minus_pre`` with series ``pre|early``),
  clipped to the study's [0.5, 99.5] percentiles: exactly what ``segment-mri-core`` feeds the model at inference.
* **Folds** (:func:`loco_folds`): leave-collection-out, train on three collections and test on the fourth, plus a
  ``final`` model on all of them.
* **Slice cache** (:func:`cache_item`): per item, the lesion slices cropped around the lesion (side
  ``CROP_FACTOR`` x the longest in-plane lesion extent), scaled to [0, 1] after the percentile clip, float16, so
  training never reads NIfTI.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import zipfile
import zlib
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

ITEMS_VERSION = "pooled-seg-items-v1"
CACHE_VERSION = "pooled-seg-cache-v2"      # v2: the key follows the content of the images
SEG_COLLECTIONS = ("DUKE", "ISPY1", "ISPY2", "NACT")
PLANE_AXIS = {"axial": 2, "sagittal": 0, "coronal": 1}    # through-plane axis after reorientation to LPS
INPUT_SPEC = "post_minus_pre:1"                            # applied to series (pre, early)
CLIP_PERCENTILES = (0.5, 99.5)
CROP_FACTOR = 5.0          # cached crop side / longest in-plane lesion extent (training windows reach <= 4.6x)
MIN_CROP = 96              # cached crop side lower bound (pixels); training windows are >= 64
# Longest lesion extent (mm, bounding box of the expert mask): T-stage-like cut points.
SIZE_BINS = ((0.0, 10.0, "<=10mm"), (10.0, 20.0, "10-20mm"), (20.0, 50.0, "20-50mm"), (50.0, math.inf, ">50mm"))
SIZE_BIN_LABELS = tuple(b[2] for b in SIZE_BINS)
ITEM_COLUMNS = ("patient_id", "study_id", "collection", "source", "plane", "slice_axis", "image_root", "pre_series",
                "early_series", "series_uids", "mask_path", "mask_series_id", "mask_origin", "lesion_voxels",
                "lesion_ml", "longest_mm", "size_bin", "bbox_lo", "bbox_hi", "spacing", "shape")
DUKE_MASK_MODEL_ID = "mama-mia-expert"
DUKE_MASK_KNOWN_OVERLAP = ("MAMA-MIA expert-corrected masks (Duke NAC cases), mapped onto our Duke NIfTI grid "
                           "through world coordinates (axis permutation/flip only)")
# Duke masks against the annotation box (docs/imaging.md section 4): 268 of 291 real cases are clear with these values
ORIENT_MIN_IOU = 0.2       # 3D IoU of the mask's bounding box with the annotation box, better slice direction
ORIENT_MIN_GAP = 0.1       # ... and its lead over the other direction
MASK_AUDIT_COLUMNS = ("case_id", "patient_id", "status", "residual", "detail", "slices", "iou_as_placed", "iou_mirrored")
CLASS_CODES_JSON = json.dumps({"0": "background", "1": "lesion"})


class SegDataError(ValueError):
    """Invalid segmentation input (missing phase record, grid that is not a permutation of the reference, ...)."""


# =========================================================================== small pure helpers
def size_bin(longest_mm: float) -> str:
    """Lesion size bin of the longest bounding-box extent in mm (:data:`SIZE_BINS`, lower bound exclusive)."""
    value = float(longest_mm)
    if not np.isfinite(value):
        return ""
    for low, high, label in SIZE_BINS:
        if low < value <= high or (low == 0.0 and value <= high):
            return label
    return SIZE_BINS[-1][2]


def through_plane_axis(plane: str, zooms: Sequence[float]) -> int:
    """Slice axis for 2D segmentation: the acquisition plane's normal (LPS-reoriented arrays), else the axis with
    the largest voxel spacing."""
    axis = PLANE_AXIS.get(str(plane or "").strip().lower())
    if axis is not None:
        return axis
    return int(np.argmax(np.asarray(zooms[:3], dtype=float)))


def dice(pred: np.ndarray, ref: np.ndarray) -> float:
    """Dice of two binary arrays (1.0 when both are empty)."""
    pred, ref = np.asarray(pred) > 0, np.asarray(ref) > 0
    total = int(pred.sum()) + int(ref.sum())
    return 1.0 if total == 0 else 2.0 * int((pred & ref).sum()) / total


def jitter_box(box2d: tuple[int, int, int, int], shape: Sequence[int], rng: np.random.Generator, *,
               jitter: float = 0.10, margin: tuple[float, float] = (0.0, 0.20)) -> tuple[int, int, int, int]:
    """Training prompt from a lesion box: every edge moves by ``U(-jitter, jitter)`` x the extent along its axis,
    then the box grows by ``U(*margin)`` x the extent on every side (one draw per axis). Half-open, inside the
    slice, never empty."""
    if jitter < 0 or margin[0] < 0 or margin[1] < margin[0]:
        raise ValueError("jitter >= 0 and 0 <= margin[0] <= margin[1] required")
    h0, h1, w0, w1 = (float(v) for v in box2d)
    H, W = int(shape[0]), int(shape[1])
    eh, ew = max(h1 - h0, 1.0), max(w1 - w0, 1.0)
    dh0, dh1, dw0, dw1 = rng.uniform(-jitter, jitter, 4)
    mh, mw = rng.uniform(margin[0], margin[1], 2)
    a0, a1 = h0 + dh0 * eh - mh * eh, h1 + dh1 * eh + mh * eh
    b0, b1 = w0 + dw0 * ew - mw * ew, w1 + dw1 * ew + mw * ew
    a0, b0 = max(0, int(math.floor(a0))), max(0, int(math.floor(b0)))
    a1, b1 = min(H, int(math.ceil(a1))), min(W, int(math.ceil(b1)))
    if a1 <= a0:
        a0, a1 = (min(a0, H - 1), min(a0, H - 1) + 1)
    if b1 <= b0:
        b0, b1 = (min(b0, W - 1), min(b0, W - 1) + 1)
    return a0, a1, b0, b1


def loco_folds(collections: Sequence[str] = SEG_COLLECTIONS, groups: Mapping[str, Sequence[str]] | None = None
               ) -> "OrderedDict[str, dict[str, list[str]]]":
    """``loco-<group>``: train on every other group, test on this one; ``final``: train on all, test on none.

    ``groups`` merges collections into one held-out unit (default: every collection is its own group)."""
    groups = OrderedDict(groups or {c: [c] for c in collections})
    members = [c for cs in groups.values() for c in cs]
    if len(set(members)) != len(members) or set(members) != set(collections):
        raise ValueError(f"fold groups {dict(groups)} must partition the collections {list(collections)}")
    folds: OrderedDict[str, dict[str, list[str]]] = OrderedDict()
    for name, test in groups.items():
        folds[f"loco-{name}"] = {"train": [c for c in collections if c not in test], "test": list(test)}
    folds["final"] = {"train": list(collections), "test": []}
    return folds


def split_items(items: pd.DataFrame, fold: Mapping[str, Sequence[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and held-out items of one fold; a patient may never be on both sides."""
    train = items[items["collection"].isin(fold["train"])].reset_index(drop=True)
    test = items[items["collection"].isin(fold["test"])].reset_index(drop=True)
    shared = sorted(set(train["patient_id"]) & set(test["patient_id"]))
    if shared:
        raise SegDataError(f"{len(shared)} patient(s) on both sides of a fold, e.g. {shared[:3]}")
    return train, test


def parse_triplet(text: Any) -> tuple[int, ...]:
    return tuple(int(v) for v in str(text).split())


def item_box3d(item: Mapping[str, Any]) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Half-open bounding box of the expert mask (array indices of the item's grid)."""
    lo, hi = parse_triplet(item["bbox_lo"]), parse_triplet(item["bbox_hi"])
    return (lo[0], lo[1], lo[2]), (hi[0] + 1, hi[1] + 1, hi[2] + 1)


def mask_bbox_boxes(items: pd.DataFrame):
    """Expert-mask bounding boxes as annotation boxes on the array grid (``legacy`` = array indices as given):
    the prompts for held-out collections that have no Duke annotation box."""
    from mribreast.imaging.annotations import AnnotationBoxes

    boxes = AnnotationBoxes(convention="legacy")
    for item in items.to_dict("records"):
        if item["patient_id"] in boxes:
            raise SegDataError(f"patient {item['patient_id']} has several segmentation items")
        boxes[item["patient_id"]] = item_box3d(item)
    return boxes


# =========================================================================== mask mapping
def map_mask_to_grid(array: np.ndarray, affine: np.ndarray, ref_affine: np.ndarray, ref_shape: Sequence[int], *,
                     tol: float = 0.45) -> tuple[np.ndarray, float]:
    """Binary mask (``> 0``) on another grid of the same physical volume -> uint8 mask on the reference grid.

    Lossless: the voxel-to-voxel transform must be a signed axis permutation with an integer offset (largest
    deviation over the volume <= ``tol`` voxels, so the nearest voxel is unique; the release rounds the spacing, which
    adds up to 0.42 voxels at the far edge of real Duke volumes), otherwise :class:`SegDataError`. Voxels mapped outside the
    reference volume are an error too. Returns the mask and the worst residual (voxels)."""
    array = np.asarray(array)
    while array.ndim > 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 3:
        raise SegDataError(f"mask must be 3D, got shape {array.shape}")
    transform = np.linalg.inv(np.asarray(ref_affine, dtype=np.float64)) @ np.asarray(affine, dtype=np.float64)
    rotation, offset = transform[:3, :3], transform[:3, 3]
    rounded = np.round(rotation)
    is_perm = (np.abs(rounded).sum(axis=0) == 1).all() and (np.abs(rounded).sum(axis=1) == 1).all()
    spread = float(np.abs(rotation - rounded).max() * max(array.shape)) if is_perm else math.inf
    residual = max(spread, float(np.abs(offset - np.round(offset)).max()))
    if not is_perm or residual > tol:
        raise SegDataError(f"mask grid is not an axis permutation/flip of the reference grid "
                           f"(deviation {residual:.3g} voxels)")
    out = np.zeros(tuple(int(v) for v in ref_shape[:3]), dtype=np.uint8)
    hits = np.argwhere(array > 0)
    if hits.size:
        mapped = (hits @ rounded.T + np.round(offset)).astype(np.int64)
        inside = ((mapped >= 0) & (mapped < np.asarray(out.shape))).all(axis=1)
        if not inside.all():
            raise SegDataError(f"{int((~inside).sum())} mask voxels map outside the reference volume {out.shape}")
        out[tuple(mapped.T)] = 1
    return out, residual


def orient_by_box(mask: np.ndarray, box: tuple[Sequence[int], Sequence[int]]
                  ) -> tuple[np.ndarray | None, str, float, float]:
    """Slice direction (axis 2) in which a mask matches the patient's annotation box (half-open array indices).

    Returns ``(mask, direction, IoU as placed, IoU mirrored)`` with direction ``as_placed`` or ``mirrored``; the mask is
    ``None`` and the direction ``unclear`` when neither fits (:data:`ORIENT_MIN_IOU`) or both fit about equally
    (:data:`ORIENT_MIN_GAP`), e.g. a lesion in the middle of the volume."""
    from mribreast.prepare.mama_mia import box_metrics

    hits = np.argwhere(mask)
    lo, hi, last = hits.min(axis=0), hits.max(axis=0), mask.shape[2] - 1
    box_lo, box_hi = np.asarray(box[0]), np.asarray(box[1]) - 1
    placed = box_metrics(lo, hi, box_lo, box_hi)["iou3d"]
    mirrored = box_metrics((lo[0], lo[1], last - hi[2]), (hi[0], hi[1], last - lo[2]), box_lo, box_hi)["iou3d"]
    if max(placed, mirrored) < ORIENT_MIN_IOU or abs(placed - mirrored) < ORIENT_MIN_GAP:
        return None, "unclear", placed, mirrored
    if placed > mirrored:
        return mask, "as_placed", placed, mirrored
    return mask[:, :, ::-1], "mirrored", placed, mirrored


def _save_mask_atomic(mask: np.ndarray, affine: np.ndarray, path: Path) -> None:
    from mribreast.prepare.segmentation.pipeline import _save_nifti_atomic

    _save_nifti_atomic(mask, affine, path)


def duke_case_series(table: str | os.PathLike) -> dict[str, str]:
    """``DUKE_<nnn>`` -> ``tcia_series_uid`` from the MAMA-MIA table (``clinical_and_imaging_info.xlsx`` or CSV)."""
    from mribreast.prepare import mama_mia

    frame = mama_mia.read_mama_mia_table(table)
    if "patient_id" not in frame.columns:
        raise SegDataError(f"{table}: no patient_id column (MAMA-MIA case ids)")
    cases = frame["patient_id"].astype(str).str.strip()
    return {c: u for c, u in zip(cases, frame["series_uid"]) if c.upper().startswith("DUKE")}


def map_duke_masks(records: pd.DataFrame, masks_root: str | os.PathLike, out_dir: str | os.PathLike, *,
                   boxes: Mapping[str, Any], model_id: str = DUKE_MASK_MODEL_ID, known_overlap: str = DUKE_MASK_KNOWN_OVERLAP,
                   limit: int = 0, log: Callable[[str], None] = print,
                   case_series: Mapping[str, str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MAMA-MIA DUKE masks (``<masks_root>/DUKE_<nnn>.nii.gz``) -> ``<out_dir>/masks/Breast_MRI_<nnn>.nii.gz`` on
    the grid of the patient's pre-contrast series in the phase records (our Duke NIfTI) + mask manifest rows.

    ``case_series`` (:func:`duke_case_series`: case -> ``tcia_series_uid``) names the series each mask was drawn on.
    The mask goes to the study that holds this series; a case without a known series, or whose series is in no phase
    record, is left out with an audit row. Without the table a patient with one study is accepted (audit detail
    ``series uid not checked``) and a patient with several studies is left out.

    ``boxes`` (``load_annotation_boxes``) decide the slice direction of every mask (:func:`orient_by_box`). A mask is left
    out when the patient has no usable box (``no_box``) or the direction is not clear (``orientation_unclear``).

    Every mask is mapped again on a rerun; a file that already holds the result is not rewritten. Returns ``(manifest rows, audit)``."""
    import nibabel as nib

    from mribreast.contracts import PATIENT_ID, SERIES_UIDS, STUDY_ID
    from mribreast.imaging.annotations import annotation_coverage
    from mribreast.imaging.geometry import read_header_geometry, series_path
    from mribreast.prepare import mama_mia

    duke = records[records["source"].astype(str) == "duke"]
    by_patient: dict[str, list[dict[str, Any]]] = {}
    for r in duke.astype(str).to_dict("records"):
        by_patient.setdefault(r["patient_id"], []).append(r)
    files = sorted(Path(masks_root).glob("DUKE_*.nii.gz")) if Path(masks_root).is_dir() else []
    if limit:
        files = files[:limit]
    out_dir = Path(out_dir)
    rows, audit = [], []
    for path in files:
        case = path.name[: -len(".nii.gz")]
        try:
            patient = mama_mia.duke_patient_id(case)
        except ValueError:
            audit.append({"case_id": case, "patient_id": "", "status": "bad_case_id", "residual": "", "detail": ""})
            continue
        studies = by_patient.get(patient)
        if studies is None:
            audit.append({"case_id": case, "patient_id": patient, "status": "no_duke_phase_record", "residual": "",
                          "detail": "patient not in phase_records.csv (source duke)"})
            continue
        checked = ""
        if case_series is not None:
            uid = case_series.get(case, "")
            hits = [r for r in studies if uid and uid in r["series_uids"].split("|")]
            problem = ("no_series_uid", "MAMA-MIA table has no tcia_series_uid for this case") if not uid else (
                "series_not_in_phase_records", f"mask drawn on {uid}, which is in none of the {len(studies)} studies")
        else:
            hits, checked = studies, "series uid not checked"
            problem = ("several_studies", f"{len(studies)} studies and no MAMA-MIA table to tell which one the mask belongs to")
        if len(hits) != 1:
            audit.append({"case_id": case, "patient_id": patient, "status": problem[0], "residual": "", "detail": problem[1]})
            continue
        record = hits[0]
        target = out_dir / "masks" / f"{patient}.nii.gz"
        residual: Any = ""
        seen: dict[str, Any] = {}
        study = pd.DataFrame({PATIENT_ID: [patient], STUDY_ID: [record["study_id"]], SERIES_UIDS: [record["pre_series"]]})
        own = {patient: boxes[patient]} if patient in boxes else {}
        matched, coverage = annotation_coverage(study, own, record["image_root"], getattr(boxes, "convention", None))
        if record["study_id"] not in matched:
            audit.append({"case_id": case, "patient_id": patient, "status": "no_box", "residual": "",
                          "detail": f"{coverage.loc[0, 'status']} {coverage.loc[0, 'detail']}".strip()})
            continue
        try:
            reference = read_header_geometry(series_path(record["image_root"], record["pre_series"]))
            image = nib.load(str(path))
            mapped, residual = map_mask_to_grid(np.asanyarray(image.dataobj), image.affine, reference.affine,
                                                reference.shape)
            if not mapped.any():
                audit.append({"case_id": case, "patient_id": patient, "status": "empty_mask",
                              "residual": residual, "detail": ""})
                continue
            oriented, direction, placed, mirrored = orient_by_box(mapped, matched[record["study_id"]][0])
            seen = {"slices": direction, "iou_as_placed": round(placed, 3), "iou_mirrored": round(mirrored, 3)}
            if oriented is None:
                audit.append({"case_id": case, "patient_id": patient, "status": "orientation_unclear",
                              "residual": residual, "detail": "review against the annotation box", **seen})
                continue
            if not (target.is_file() and np.array_equal(np.asanyarray(nib.load(str(target)).dataobj), oriented)):
                _save_mask_atomic(oriented, np.asarray(reference.affine), target)
        except (OSError, ValueError) as error:
            audit.append({"case_id": case, "patient_id": patient, "status": "grid_error", "residual": residual,
                          "detail": f"{type(error).__name__}: {error}"})
            log(f"[error] {case}: {error}")
            continue
        audit.append({"case_id": case, "patient_id": patient, "status": "ok", "residual": residual, "detail": checked,
                      **seen})
        rows.append({"patient_id": patient, "study_id": record["study_id"], "series_id": record["pre_series"],
                     "slice_id": "", "path": str(target.resolve()), "class_codes": CLASS_CODES_JSON,
                     "source": "manual", "model_id": model_id, "model_version": mama_mia.PROJECT_ID,
                     "grid_source": record["pre_series"], "training_provenance": "frozen_external",
                     "known_overlap": known_overlap, "fold": ""})
    return pd.DataFrame(rows), pd.DataFrame(audit, columns=list(MASK_AUDIT_COLUMNS))


# =========================================================================== items
def read_mask_rows(path: str | os.PathLike) -> pd.DataFrame:
    """A mask manifest with absolute ``path`` values (relative paths resolved against the manifest)."""
    from mribreast.imaging.masks.local import read_mask_manifest

    return read_mask_manifest(path)


def build_items(records: pd.DataFrame, manifests: Iterable[tuple[pd.DataFrame, str]], *,
                collections: Sequence[str] = SEG_COLLECTIONS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Segmentation items from phase records and expert mask manifests (``(frame, origin)`` pairs).

    Each mask must sit on the grid of the study's pre-contrast series (manifest ``series_id`` = ``pre_series``).
    Returns ``(items, audit)``; items are sorted by collection, patient and study."""
    import nibabel as nib

    recs = {(r["patient_id"], r["study_id"]): r for r in records.astype(str).to_dict("records")}
    rows, audit = [], []
    seen: set[str] = set()
    for frame, origin in manifests:
        for m in frame.astype(str).to_dict("records"):
            key = (m["patient_id"], m["study_id"])
            base = {"patient_id": key[0], "study_id": key[1], "origin": origin}
            record = recs.get(key)
            if record is None:
                audit.append({**base, "status": "no_phase_record", "detail": ""})
                continue
            collection = str(record["collection"]).upper()
            if collection not in collections:
                audit.append({**base, "status": "collection_not_used", "detail": collection})
                continue
            if m["series_id"] != record["pre_series"]:
                audit.append({**base, "status": "series_mismatch",
                              "detail": f"mask on {m['series_id']}, pre-contrast series {record['pre_series']}"})
                continue
            if not record["early_series"] or record["early_series"] == record["pre_series"]:
                audit.append({**base, "status": "no_post_contrast_phase", "detail": ""})
                continue
            if m["patient_id"] in seen:
                audit.append({**base, "status": "duplicate_patient", "detail": ""})
                continue
            try:
                image = nib.load(m["path"])
                data = np.asanyarray(image.dataobj)
                while data.ndim > 3 and data.shape[-1] == 1:
                    data = data[..., 0]
                hits = np.argwhere(data > 0)
            except (OSError, ValueError) as error:
                audit.append({**base, "status": "unreadable_mask", "detail": f"{type(error).__name__}: {error}"})
                continue
            if not hits.size:
                audit.append({**base, "status": "empty_mask", "detail": ""})
                continue
            zooms = [float(z) for z in image.header.get_zooms()[:3]]
            lo, hi = hits.min(0), hits.max(0)
            longest = float(max((hi[a] - lo[a] + 1) * zooms[a] for a in range(3)))
            seen.add(m["patient_id"])
            rows.append({
                "patient_id": key[0], "study_id": key[1], "collection": collection, "source": record["source"],
                "plane": record.get("plane", ""), "slice_axis": through_plane_axis(record.get("plane", ""), zooms),
                "image_root": record["image_root"], "pre_series": record["pre_series"],
                "early_series": record["early_series"],
                "series_uids": f"{record['pre_series']}|{record['early_series']}", "mask_path": m["path"],
                "mask_series_id": m["series_id"], "mask_origin": origin, "lesion_voxels": int(len(hits)),
                "lesion_ml": round(len(hits) * float(np.prod(zooms)) / 1000.0, 4), "longest_mm": round(longest, 3),
                "size_bin": size_bin(longest), "bbox_lo": " ".join(map(str, lo)), "bbox_hi": " ".join(map(str, hi)),
                "spacing": " ".join(f"{z:.6g}" for z in zooms), "shape": " ".join(map(str, data.shape[:3]))})
            audit.append({**base, "status": "item", "detail": collection})
    items = pd.DataFrame(rows, columns=list(ITEM_COLUMNS))
    items = items.sort_values(["collection", "patient_id", "study_id"], kind="stable").reset_index(drop=True)
    return items, pd.DataFrame(audit, columns=["patient_id", "study_id", "origin", "status", "detail"])


def expert_manifest(items: pd.DataFrame) -> pd.DataFrame:
    """Mask manifest (``LocalFileMaskProvider``) of the items' expert masks: the Dice reference."""
    from mribreast.imaging.masks.local import mask_manifest_frame

    rows = [{"patient_id": i["patient_id"], "study_id": i["study_id"], "series_id": i["mask_series_id"],
             "slice_id": "", "path": i["mask_path"], "class_codes": CLASS_CODES_JSON, "source": "manual",
             "model_id": i["mask_origin"], "grid_source": i["mask_series_id"], "training_provenance": "frozen_external",
             "known_overlap": "expert reference mask", "fold": ""} for i in items.to_dict("records")]
    if not rows:
        return mask_manifest_frame([{"patient_id": "", "study_id": "", "series_id": "", "slice_id": "",
                                     "path": ""}]).iloc[0:0]
    return mask_manifest_frame(rows)


def items_fingerprint(items: pd.DataFrame) -> str:
    payload = items.loc[:, list(ITEM_COLUMNS)].astype(str).to_csv(index=False, lineterminator="\n")
    return hashlib.sha256((ITEMS_VERSION + "\n" + payload).encode()).hexdigest()


# =========================================================================== slice cache
def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(text))


CACHED_ARRAYS = ("planes", "masks", "slices", "crop", "box2d", "plane_shape")


def cache_path(cache_dir: str | os.PathLike, item: Mapping[str, Any]) -> Path:
    return Path(cache_dir) / f"{safe_name(item['collection'])}__{safe_name(item['study_id'])}.npz"


#: what reading a damaged ``.npz`` can raise
DAMAGED = (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error)


def _cache_key(item: Mapping[str, Any]) -> str:
    from mribreast.imaging.cache import source_fingerprint
    from mribreast.prepare.segmentation.pipeline import parse_input, series_path

    uids = str(item["series_uids"]).split("|")
    images = [source_fingerprint(series_path(item["image_root"], uids[k])) for k in sorted({0, parse_input(INPUT_SPEC)[1]})]
    fields = {k: str(item[k]) for k in ("patient_id", "study_id", "image_root", "pre_series", "early_series",
                                        "mask_path", "bbox_lo", "bbox_hi", "slice_axis", "lesion_voxels")}
    stat = Path(str(item["mask_path"])).stat()
    payload = {"version": CACHE_VERSION, "item": fields, "mask": [stat.st_size, int(stat.st_mtime)], "images": images,
               "crop": [CROP_FACTOR, MIN_CROP], "clip": list(CLIP_PERCENTILES), "input": INPUT_SPEC}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def crop_square(box2d: tuple[int, int, int, int], shape: Sequence[int]) -> tuple[int, int, int, int]:
    """Cached region ``(h0, h1, w0, w1)``: a square of side ``max(CROP_FACTOR x longest extent, MIN_CROP)`` centred
    on the box, clipped to the slice."""
    h0, h1, w0, w1 = box2d
    side = max(int(math.ceil(CROP_FACTOR * max(h1 - h0, w1 - w0))), MIN_CROP)
    ch, cw = (h0 + h1) // 2, (w0 + w1) // 2
    a0, b0 = ch - side // 2, cw - side // 2
    return max(0, a0), min(int(shape[0]), a0 + side), max(0, b0), min(int(shape[1]), b0 + side)


def cache_item(item: Mapping[str, Any], cache_dir: str | os.PathLike) -> dict[str, Any]:
    """Write (or reuse) the item's slice cache; returns a status row."""
    from mribreast.imaging.slices import extract_slice
    from mribreast.prepare.segmentation import geometry as g
    from mribreast.prepare.segmentation.pipeline import clip_range, load_input_volume

    target = cache_path(cache_dir, item)
    key = _cache_key(item)
    if target.is_file():
        try:
            with np.load(target) as data:
                if str(data["key"]) == key:
                    arrays = {k: data[k] for k in CACHED_ARRAYS}      # reads (and checks) every byte before the GPU job does
                    return {"study_id": item["study_id"], "status": "reused", "n_slices": int(len(arrays["slices"]))}
        except DAMAGED:
            pass          # written again below
    import nibabel as nib

    uids = str(item["series_uids"]).split("|")
    volume, shape, _ = load_input_volume(uids, item["image_root"], INPUT_SPEC)
    mask = np.asanyarray(nib.load(str(item["mask_path"])).dataobj)
    while mask.ndim > 3 and mask.shape[-1] == 1:
        mask = mask[..., 0]
    if tuple(mask.shape[:3]) != tuple(shape):
        raise SegDataError(f"{item['study_id']}: mask {mask.shape} not on the image grid {shape}")
    mask = (mask > 0).astype(np.uint8)
    lo, hi = clip_range(volume, CLIP_PERCENTILES)
    scale = (hi - lo) if hi > lo else 1.0
    axis = int(item["slice_axis"])
    box3d = item_box3d(item)
    box2d = g.box_in_plane(box3d, axis)
    plane_shape = [s for a, s in enumerate(shape) if a != axis]
    a0, a1, b0, b1 = crop_square(box2d, plane_shape)
    slices = [s for s in range(box3d[0][axis], box3d[1][axis])
              if extract_slice(mask, axis, s, channel_first=False).any()]
    planes = np.stack([((np.clip(extract_slice(volume, axis, s, channel_first=False), lo, hi) - lo) / scale)
                       [a0:a1, b0:b1] for s in slices]).astype(np.float16)
    masks = np.stack([extract_slice(mask, axis, s, channel_first=False)[a0:a1, b0:b1] for s in slices]).astype(np.uint8)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.stem}.tmp-{os.getpid()}.npz")
    np.savez_compressed(tmp, key=np.array(key), planes=planes, masks=masks, slices=np.asarray(slices, dtype=np.int32),
                        crop=np.asarray([a0, a1, b0, b1], dtype=np.int32), box2d=np.asarray(box2d, dtype=np.int32),
                        plane_shape=np.asarray(plane_shape, dtype=np.int32))
    os.replace(tmp, target)
    return {"study_id": item["study_id"], "status": "cached", "n_slices": len(slices)}


def _cache_one(args: tuple[dict[str, Any], str]) -> dict[str, Any]:
    item, cache_dir = args
    try:
        return cache_item(item, cache_dir)
    except (OSError, ValueError) as error:
        return {"study_id": item["study_id"], "status": "error", "n_slices": 0, "detail": f"{type(error).__name__}: {error}"}


def build_cache(items: pd.DataFrame, cache_dir: str | os.PathLike, *, workers: int = 1,
                log: Callable[[str], None] = print) -> pd.DataFrame:
    """Slice cache of every item (``workers`` processes); one status row per item."""
    jobs = [(item, str(cache_dir)) for item in items.to_dict("records")]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_cache_one, jobs, chunksize=4))
    else:
        rows = [_cache_one(job) for job in jobs]
    frame = pd.DataFrame(rows)
    if "detail" not in frame:
        frame["detail"] = ""
    for row in frame[frame["status"] == "error"].to_dict("records"):
        log(f"[error] cache {row['study_id']}: {row['detail']}")
    return frame


def load_cached(cache_dir: str | os.PathLike, item: Mapping[str, Any]) -> dict[str, np.ndarray]:
    with np.load(cache_path(cache_dir, item)) as data:
        return {k: data[k] for k in CACHED_ARRAYS}


# =========================================================================== command: pooled-seg-items
def _read_csv(path: str | os.PathLike) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def build(args) -> dict[str, Any]:
    """``pooled-seg-items``: Duke mask mapping + items + expert manifest + slice cache under ``--out_dir``."""
    from mribreast.artifacts.core import mark_complete, read_json, write_json_atomic, write_text_atomic

    out = Path(args.out_dir)
    records = _read_csv(args.phase_records)
    manifests: list[tuple[pd.DataFrame, str]] = []
    inputs: dict[str, Any] = {"phase_records": str(args.phase_records)}
    if args.mama_mask_manifest:
        manifests.append((read_mask_rows(args.mama_mask_manifest), "mama_mia_expert"))
        inputs["mama_mask_manifest"] = str(args.mama_mask_manifest)
    duke_audit = pd.DataFrame()
    if args.duke_masks_root:
        from mribreast.imaging.annotations import load_annotation_boxes

        if not args.annotation_boxes_file:
            raise SegDataError("--duke_masks_root needs --annotation_boxes_file: the boxes decide the slice direction")
        boxes = load_annotation_boxes(args.annotation_boxes_file, args.box_convention)
        rows, duke_audit = map_duke_masks(records, args.duke_masks_root, out / "duke_expert", boxes=boxes, limit=args.limit,
                                          case_series=duke_case_series(args.mama_table) if args.mama_table else None)
        from mribreast.imaging.masks.local import mask_manifest_frame

        frame = mask_manifest_frame(rows.to_dict("records")) if len(rows) else expert_manifest(pd.DataFrame(
            columns=list(ITEM_COLUMNS)))
        write_text_atomic(out / "duke_expert" / "mask_manifest.csv", frame.to_csv(index=False, lineterminator="\n"))
        write_text_atomic(out / "duke_expert" / "mapping_audit.csv", duke_audit.to_csv(index=False, lineterminator="\n"))
        manifests.append((frame, "duke_expert_mapped"))
        inputs["duke_masks_root"] = str(args.duke_masks_root)
        inputs["mama_table"] = str(args.mama_table or "")
        inputs["annotation_boxes_file"] = str(args.annotation_boxes_file)
    if not manifests:
        raise SegDataError("pooled-seg-items needs --mama_mask_manifest and/or --duke_masks_root")
    items, audit = build_items(records, manifests, collections=tuple(args.collections))
    if args.limit:
        items = items.groupby("collection", sort=False).head(args.limit).reset_index(drop=True)
    fingerprint = items_fingerprint(items)
    previous = out / "items_manifest.json"
    if previous.is_file() and read_json(previous).get("items_fingerprint") != fingerprint:
        (out / "COMPLETE").unlink(missing_ok=True)
    cache = build_cache(items, out / "cache", workers=args.workers)
    failed = set(cache.loc[cache["status"] == "error", "study_id"])
    usable = items[~items["study_id"].isin(failed)].reset_index(drop=True)
    write_text_atomic(out / "items_audit.csv", audit.to_csv(index=False, lineterminator="\n"))
    write_text_atomic(out / "cache_status.csv", cache.to_csv(index=False, lineterminator="\n"))
    write_text_atomic(out / "expert_mask_manifest.csv", expert_manifest(usable).to_csv(index=False, lineterminator="\n"))
    summary = {
        "schema_version": 1, "version": ITEMS_VERSION, "items_fingerprint": items_fingerprint(usable),
        "n_items": int(len(usable)), "cache_errors": int(len(failed)),
        "per_collection": {c: int(n) for c, n in usable["collection"].value_counts().sort_index().items()},
        "size_bins": {c: {b: int(n) for b, n in g["size_bin"].value_counts().sort_index().items()}
                      for c, g in usable.groupby("collection")},
        "duke_mapping": {s: int(n) for s, n in duke_audit["status"].value_counts().items()} if len(duke_audit) else {},
        "duke_slices": ({s: int(n) for s, n in duke_audit["slices"].dropna().value_counts().items()}
                        if len(duke_audit) else {}),
        "audit": {s: int(n) for s, n in audit["status"].value_counts().items()},
        "input": INPUT_SPEC + " on series (pre, early) of the phase records", "clip_percentiles": list(CLIP_PERCENTILES),
        "inputs": inputs}
    write_json_atomic(out / "items_manifest.json", summary)
    # published last: the training jobs read items.csv only when COMPLETE exists
    write_text_atomic(out / "items.csv", usable.to_csv(index=False, lineterminator="\n"))
    if failed:
        return summary
    mark_complete(out, {"items_fingerprint": summary["items_fingerprint"], "n_items": summary["n_items"]})
    return summary


def read_items(items_dir: str | os.PathLike) -> pd.DataFrame:
    """``items.csv`` of a complete ``pooled-seg-items`` output (typed columns)."""
    from mribreast.artifacts.core import is_complete

    items_dir = Path(items_dir)
    if not is_complete(items_dir):
        raise SegDataError(f"{items_dir}: segmentation items are not complete (run pooled-seg-items)")
    items = _read_csv(items_dir / "items.csv")
    for column in ("slice_axis", "lesion_voxels"):
        items[column] = items[column].astype(int)
    for column in ("lesion_ml", "longest_mm"):
        items[column] = items[column].astype(float)
    return items


def _cmd_items(args) -> int:
    summary = build(args)
    print(json.dumps({k: summary[k] for k in ("n_items", "per_collection", "cache_errors", "duke_mapping", "duke_slices")},
                     sort_keys=True))
    return 0 if summary["n_items"] and not summary["cache_errors"] else 1


def add_parser(sub) -> None:
    """Subcommand ``pooled-seg-items`` (registered in ``mribreast.prepare.cli``)."""
    p = sub.add_parser("pooled-seg-items", help="segmentation items of the pooled study (expert masks + slice cache)",
                       description=__doc__, formatter_class=__import__("argparse").RawDescriptionHelpFormatter)
    p.add_argument("--phase_records", required=True, help="pooled-phases phase_records.csv (P2)")
    p.add_argument("--mama_mask_manifest", default=None, help="mama-mia-convert mask_manifest.csv (ISPY1/ISPY2/NACT)")
    p.add_argument("--duke_masks_root", default=None,
                   help="MAMA-MIA expert masks <DUKE_nnn>.nii.gz (segmentations/expert); mapped onto our Duke grid")
    p.add_argument("--mama_table", default=None,
                   help="clinical_and_imaging_info.xlsx (or CSV): its tcia_series_uid says which study a Duke mask belongs to")
    p.add_argument("--annotation_boxes_file", default=None,
                   help="Duke Annotation_Boxes.xlsx, required with --duke_masks_root: decides each mask's slice direction")
    p.add_argument("--box_convention", choices=("tcia", "legacy"), default="tcia")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--collections", nargs="+", type=str.upper, default=list(SEG_COLLECTIONS))
    p.add_argument("--workers", type=int, default=1, help="processes for the slice cache")
    p.add_argument("--limit", type=int, default=0, help="first N items per collection (smoke runs)")
    p.set_defaults(func=_cmd_items)


__all__ = ["CLIP_PERCENTILES", "INPUT_SPEC", "ITEM_COLUMNS", "SEG_COLLECTIONS", "SIZE_BINS", "SIZE_BIN_LABELS",
           "SegDataError", "build", "build_cache", "build_items", "cache_item", "dice", "expert_manifest",
           "item_box3d", "jitter_box", "load_cached", "loco_folds", "map_duke_masks", "map_mask_to_grid", "orient_by_box",
           "mask_bbox_boxes", "read_items", "size_bin", "split_items", "through_plane_axis", "add_parser"]
