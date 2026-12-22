"""I-SPY2 (TCIA ``ISPY2`` + ``ACRIN-6698``) baseline DCE: selection, download, phase split, masks, tables.

Subcommands (``add_parser(sub)``; also runnable as ``python -m mribreast.prepare.ispy2 <cmd>``):

* ``ispy2-select``   - NBIA series listings (+ clinical table) -> ``selected_series.csv`` (+ pilot list,
  size summary). Default subset: I-SPY2 Imaging Cohort 1 patients with pCR/HR/HER2, timepoint **T0** only,
  series types ``dce`` (``VOLSER ... original DCE``: all phases in one series, cropped to the tumour breast)
  and ``seg`` (``VOLSER ... Analysis Mask``: DICOM SEG, bit-encoded FTV mask on the same grid).
* ``ispy2-download`` - those series via :mod:`mribreast.prepare.nbia` (resumable, sharded for Slurm arrays).
* ``ispy2-convert``  - splits the multi-phase DCE series into phases (temporal position / trigger time /
  acquisition time / instance blocks / position rank, first that gives a consistent split) and converts
  each phase with :func:`mribreast.prepare.dicom_to_nifti.convert_series` (its UID and geometry checks are
  unchanged: every phase is converted as its own verified stack) to ``<SeriesUID>_ph<k>.nii.gz``; converts
  the SEG to NIfTI masks on the phase-0 grid (no resampling: the frames must lie on that grid).
* ``ispy2-tables``   - Duke-like study table (``patient_id, study_id, series_uids`` pre -> post, ``|``-joined),
  clean label table (pcr, hr_pos, her2_pos, tn, subtype4, arm, ...), mask manifest for
  ``mask_provider=local_files`` and aggregate summaries.

No network or DICOM access at import time; pydicom/nibabel are imported lazily. Only T0 is selected by
default: T1-T3 are on-treatment scans and would leak treatment response into any pCR model.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

COLLECTIONS = ("ISPY2", "ACRIN-6698")
PATIENT_PREFIXES = {"ISPY2": "ISPY2-", "ACRIN-6698": "ACRIN-6698-"}
TIMEPOINTS = ("T0", "T1", "T2", "T3")
SERIES_TYPES = ("dce", "seg", "ser", "pe")       # pe = any PE<n> map
DEFAULT_SERIES_TYPES = ("dce", "seg")
LABEL_COLUMNS = ("pcr", "hr", "her2")
SUBTYPES = ("hr_pos_her2_neg", "hr_pos_her2_pos", "hr_neg_her2_pos", "tn")
PHASE_SUFFIX = "_ph"
SPLIT_METHODS = ("temporal_position", "trigger_time", "acquisition_time", "instance_blocks", "position_rank")
SEG_RULES = ("ftv_zero", "nonzero")
UCSF_CREATOR = "UCSF BIRP PRIVATE CREATOR 011710xx"
ENHANCED_MR = "1.2.840.10008.5.1.4.1.1.4.1"
SEG_SOP = "1.2.840.10008.5.1.4.1.1.66.4"
SELECTED_COLUMNS = ("collection", "patient_id", "patient_dicom_id", "study_uid", "timepoint", "series_uid",
                    "series_type", "crop", "series_description", "series_number", "modality", "manufacturer",
                    "model", "image_count", "file_size_bytes", "pcr", "hr", "her2", "subtype4")
MASK_CLASS_CODES = '{"0": "background", "1": "lesion"}'
_VOLSER = re.compile(r"VOLSER:\s*(uni-lateral cropped|bi-lateral)\s*:\s*(.+)$", re.IGNORECASE)
_TIMEPOINT = re.compile(r"_MRI_(T\d)\s*$")


class Ispy2Error(ValueError):
    """Inconsistent I-SPY2 input (selection, phases or SEG geometry)."""


# ============================================================================ metadata + selection
def phase_uid(series_uid: str, k: int) -> str:
    """Pseudo series id of phase ``k`` (``<uid>_ph<k>``); not a DICOM UID on purpose."""
    return f"{series_uid}{PHASE_SUFFIX}{int(k)}"


def patient_number(patient_dicom_id: str) -> str:
    """``ISPY2-123456`` / ``ACRIN-6698-123456`` -> ``123456`` (the clinical-table ``Patient_ID``)."""
    text = str(patient_dicom_id).strip()
    for prefix in PATIENT_PREFIXES.values():
        if text.startswith(prefix):
            return text[len(prefix):]
    return text


def timepoint_of(study_description: str) -> str:
    match = _TIMEPOINT.search(str(study_description))
    return match.group(1) if match else ""


def classify_series(description: str) -> tuple[str, str]:
    """``(series_type, crop)`` of a VOLSER-derived series; ``("", "")`` for anything else (raw acquisitions)."""
    match = _VOLSER.search(str(description or ""))
    if not match:
        return "", ""
    crop = "unilateral" if match.group(1).lower().startswith("uni") else "bilateral"
    kind = match.group(2).strip().lower()
    if kind == "original dce":
        return "dce", crop
    if kind == "analysis mask":
        return "seg", crop
    if kind == "ser":
        return "ser", crop
    if re.fullmatch(r"pe\d+", kind):
        return "pe", crop
    return "", crop


def fetch_collection_series(collection: str, *, base_url: str | None = None,
                            http_get: Callable[..., bytes] | None = None, timeout: float = 600.0) -> list[dict]:
    """NBIA ``getSeries?Collection=`` (public, no token). Network only when called."""
    from mribreast.prepare import nbia

    getter = http_get or nbia.urllib_get
    url = f"{(base_url or nbia.DEFAULT_BASE_URL).rstrip('/')}/getSeries"
    payload = getter(url, {"Collection": collection, "format": "json"}, timeout)
    data = json.loads(payload.decode("utf-8")) if payload.strip() else []
    if not isinstance(data, list):
        raise Ispy2Error(f"unexpected getSeries payload for {collection}: {type(data).__name__}")
    return data


def series_frame(records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """NBIA getSeries records -> typed frame with patient_id / timepoint / series_type / crop."""
    frame = pd.DataFrame(list(records))
    for column in ("SeriesInstanceUID", "StudyInstanceUID", "PatientID", "Collection", "SeriesDescription",
                   "StudyDesc", "Modality", "Manufacturer", "ManufacturerModelName"):
        if column not in frame.columns:
            frame[column] = ""
        frame[column] = frame[column].fillna("").astype(str)
    for column in ("ImageCount", "FileSize", "SeriesNumber"):
        frame[column] = pd.to_numeric(frame.get(column, np.nan), errors="coerce")
    frame["patient_id"] = frame["PatientID"].map(patient_number)
    frame["timepoint"] = frame["StudyDesc"].map(timepoint_of)
    kinds = frame["SeriesDescription"].map(classify_series)
    frame["series_type"] = [k for k, _ in kinds]
    frame["crop"] = [c for _, c in kinds]
    return frame


def read_clinical(path: str | os.PathLike) -> pd.DataFrame:
    """``ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx`` (or CSV) -> clean label table, one row per patient.

    Columns: patient_id, arm, hr, her2, mp, pcr (0/1 Int64), age, race, race_group, menopause, ethnicity,
    hr_pos, her2_pos, tn, subtype4. ``mp`` is MammaPrint (0 low / 1 high), a baseline genomic assay.
    """
    path = Path(path)
    raw = pd.read_csv(path, dtype={"Patient_ID": str}) if path.suffix.lower() == ".csv" else \
        pd.read_excel(path, dtype={"Patient_ID": str})
    needed = ["Patient_ID", "Arm", "HR", "HER2", "pCR"]
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise Ispy2Error(f"{path}: clinical table lacks {missing}")
    out = pd.DataFrame({"patient_id": raw["Patient_ID"].astype(str).str.strip()})
    if out["patient_id"].duplicated().any():
        raise Ispy2Error(f"{path}: duplicate Patient_ID")
    out["arm"] = raw["Arm"].astype("string").str.strip()
    for source, target in (("HR", "hr"), ("HER2", "her2"), ("MP", "mp"), ("pCR", "pcr")):
        values = pd.to_numeric(raw[source], errors="coerce") if source in raw.columns else pd.Series(np.nan, index=raw.index)
        bad = values.notna() & ~values.isin([0, 1])
        if bad.any():
            raise Ispy2Error(f"{path}: column {source} has values other than 0/1")
        out[target] = values.astype("Int64")
    out["age"] = pd.to_numeric(raw.get("Age_at_Screening"), errors="coerce")
    out["race"] = raw.get("Race", pd.Series(pd.NA, index=raw.index)).astype("string").str.strip()
    out["race_group"] = out["race"].map(_race_group)
    out["menopause"] = raw.get("menopausal_status", pd.Series(pd.NA, index=raw.index)).map(_menopause)
    out["ethnicity"] = raw.get("ethnicity", pd.Series(pd.NA, index=raw.index)).astype("string").str.strip()
    out["hr_pos"], out["her2_pos"] = out["hr"], out["her2"]
    known = out["hr"].notna() & out["her2"].notna()
    out["tn"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[known, "tn"] = ((out.loc[known, "hr"] == 0) & (out.loc[known, "her2"] == 0)).astype(int)
    out["subtype4"] = pd.Series(pd.NA, index=out.index, dtype="string")
    for name, hr, her2 in (("hr_pos_her2_neg", 1, 0), ("hr_pos_her2_pos", 1, 1), ("hr_neg_her2_pos", 0, 1), ("tn", 0, 0)):
        out.loc[known & (out["hr"] == hr) & (out["her2"] == her2), "subtype4"] = name
    return out


def _race_group(value: Any) -> Any:
    if value is None or pd.isna(value) or not str(value).strip():
        return pd.NA
    text = str(value)
    if ";" in text or "," in text:
        return "multiple"
    for key, group in (("White", "white"), ("Black", "black"), ("Asian", "asian")):
        if text.startswith(key):
            return group
    return "other"


def _menopause(value: Any) -> Any:
    if value is None or pd.isna(value):
        return pd.NA
    text = str(value).lower()
    for key in ("premenopausal", "perimenopausal", "postmenopausal"):
        if text.startswith(key):
            return key[:-len("menopausal")]
    if "age > 50" in text:
        return "na_age_gt50"
    if "age < 50" in text:
        return "na_age_lt50"
    return "other"


def select_series(series: pd.DataFrame, clinical: pd.DataFrame | None = None, *,
                  timepoints: Sequence[str] = ("T0",), series_types: Sequence[str] = DEFAULT_SERIES_TYPES,
                  require_labels: Sequence[str] = LABEL_COLUMNS, patients: Iterable[str] | None = None,
                  collections: Sequence[str] = COLLECTIONS) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Selected series (one row per SeriesInstanceUID, ``SELECTED_COLUMNS``) + an aggregate audit.

    Patients must appear in ``clinical`` with every ``require_labels`` column known (patients outside the
    clinical table, e.g. ACRIN-6698 subjects not in I-SPY2 Imaging Cohort 1, are dropped and counted).
    Every selected study must have exactly one ``dce`` series; studies without one are dropped and counted.
    """
    bad = [t for t in series_types if t not in SERIES_TYPES]
    if bad:
        raise Ispy2Error(f"unknown series types {bad}; choose from {SERIES_TYPES}")
    if "dce" not in series_types:
        raise Ispy2Error("series_types must include 'dce' (the image every study is built on)")
    frame = series[series["Collection"].isin(collections) & series["timepoint"].isin(timepoints)].copy()
    audit: dict[str, Any] = {"timepoints": list(timepoints), "series_types": list(series_types),
                             "collections": list(collections), "patients_listed": int(frame["patient_id"].nunique())}
    if clinical is not None:
        labelled = clinical.dropna(subset=list(require_labels)) if require_labels else clinical
        keep = set(labelled["patient_id"])
        audit["patients_without_clinical_or_labels"] = int(frame.loc[~frame["patient_id"].isin(keep), "patient_id"].nunique())
        frame = frame[frame["patient_id"].isin(keep)]
    if patients is not None:
        frame = frame[frame["patient_id"].isin(set(map(str, patients)))]
    dup = frame.groupby(["patient_id", "timepoint"])["StudyInstanceUID"].nunique()
    if (dup > 1).any():
        raise Ispy2Error(f"{int((dup > 1).sum())} patient/timepoint pairs have several studies; resolve before selecting")
    frame = frame[frame["series_type"].isin(series_types)]
    n_dce = frame[frame["series_type"] == "dce"].groupby("StudyInstanceUID").size()
    studies = frame["StudyInstanceUID"].unique()
    no_dce = [s for s in studies if n_dce.get(s, 0) == 0]
    multi = [s for s in studies if n_dce.get(s, 0) > 1]
    if multi:
        raise Ispy2Error(f"{len(multi)} studies have several VOLSER original DCE series")
    audit["studies_without_dce"] = len(no_dce)
    frame = frame[~frame["StudyInstanceUID"].isin(no_dce)]
    out = pd.DataFrame({
        "collection": frame["Collection"], "patient_id": frame["patient_id"], "patient_dicom_id": frame["PatientID"],
        "study_uid": frame["StudyInstanceUID"], "timepoint": frame["timepoint"], "series_uid": frame["SeriesInstanceUID"],
        "series_type": frame["series_type"], "crop": frame["crop"], "series_description": frame["SeriesDescription"],
        "series_number": frame["SeriesNumber"], "modality": frame["Modality"], "manufacturer": frame["Manufacturer"],
        "model": frame["ManufacturerModelName"], "image_count": frame["ImageCount"].astype("Int64"),
        "file_size_bytes": frame["FileSize"].astype("Int64")})
    if clinical is not None:
        out = out.merge(clinical[["patient_id", "pcr", "hr", "her2", "subtype4"]], on="patient_id", how="left")
    for column in SELECTED_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    order = {t: i for i, t in enumerate(SERIES_TYPES)}
    out = out.assign(_o=out["series_type"].map(order)).sort_values(["collection", "patient_id", "timepoint", "_o",
                                                                      "series_number"]).drop(columns="_o")
    out = out[list(SELECTED_COLUMNS)].reset_index(drop=True)
    audit.update(size_summary(out))
    audit["studies_with_seg"] = int(out.loc[out["series_type"] == "seg", "study_uid"].nunique())
    return out, audit


def size_summary(selected: pd.DataFrame) -> dict[str, Any]:
    gb = lambda s: round(float(pd.to_numeric(s, errors="coerce").fillna(0).sum()) / 1e9, 2)  # noqa: E731
    return {"patients": int(selected["patient_id"].nunique()), "studies": int(selected["study_uid"].nunique()),
            "series": int(len(selected)), "gb_total": gb(selected["file_size_bytes"]),
            "gb_by_type": {k: gb(v["file_size_bytes"]) for k, v in selected.groupby("series_type")},
            "gb_by_collection": {k: gb(v["file_size_bytes"]) for k, v in selected.groupby("collection")},
            "images": int(pd.to_numeric(selected["image_count"], errors="coerce").fillna(0).sum())}


def stratified_pilot(selected: pd.DataFrame, n: int, *, seed: int = 0) -> list[str]:
    """``n`` patients balanced over pCR x subtype4 (round-robin over the 8 cells, deterministic)."""
    patients = selected.drop_duplicates("patient_id")[["patient_id", "pcr", "subtype4"]].copy()
    patients["cell"] = patients["pcr"].astype(str) + "|" + patients["subtype4"].astype(str)
    rng = np.random.default_rng(seed)
    cells = {c: list(rng.permutation(sorted(g["patient_id"]))) for c, g in patients.groupby("cell")}
    chosen: list[str] = []
    while len(chosen) < min(n, len(patients)):
        progressed = False
        for cell in sorted(cells):
            if cells[cell] and len(chosen) < n:
                chosen.append(str(cells[cell].pop(0)))
                progressed = True
        if not progressed:
            break
    return sorted(chosen)


def shard(items: Sequence[str], index: int, count: int) -> list[str]:
    """Items ``i`` with ``i % count == index`` (stable order) - one Slurm array task's patients."""
    if count < 1 or not 0 <= index < count:
        raise Ispy2Error(f"shard index {index} outside 0..{count - 1}")
    return [item for i, item in enumerate(items) if i % count == index]


def _patients_in(selected: pd.DataFrame, patients_file: str | None, limit: int, shard_index: int,
                 num_shards: int) -> list[str]:
    patients = list(dict.fromkeys(selected["patient_id"].astype(str)))
    if patients_file:
        wanted = set(pd.read_csv(patients_file, dtype=str)["patient_id"].str.strip())
        patients = [p for p in patients if p in wanted]
    if limit:
        patients = patients[:limit]
    return shard(patients, shard_index, num_shards)


# ============================================================================ download
def download_selected(client, selected: pd.DataFrame, dest: str | os.PathLike, *, overwrite: bool = False,
                      progress: Callable[[str], None] | None = None) -> pd.DataFrame:
    """Download every selected series into ``<dest>/<SeriesInstanceUID>/`` (resumable; failures recorded)."""
    from mribreast.prepare import nbia

    rows = []
    for i, item in enumerate(selected.itertuples(index=False), start=1):
        series = {"SeriesInstanceUID": item.series_uid, "StudyInstanceUID": item.study_uid,
                  "PatientID": item.patient_dicom_id, "Modality": item.modality,
                  "SeriesDescription": item.series_description,
                  "ImageCount": "" if pd.isna(item.image_count) else int(item.image_count)}
        try:
            rows.append(nbia.download_series(client, series, dest, overwrite=overwrite))
        except Exception as error:  # noqa: BLE001 - recorded, the next run retries
            rows.append({"study_uid": item.study_uid, "series_uid": item.series_uid, "patient_id": item.patient_id,
                         "modality": item.modality, "status": "failed", "error": repr(error)})
        if progress:
            progress(f"[{i}/{len(selected)}] {item.series_type} {item.series_uid} -> {rows[-1]['status']}")
    frame = pd.DataFrame(rows)
    for column in nbia.MANIFEST_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    return frame[list(nbia.MANIFEST_COLUMNS)]


# ============================================================================ phase splitting
@dataclass
class PhaseSplit:
    method: str
    groups: list[list[str]]                 # file paths per phase, temporal order
    keys: list[float | None]                # sort key per phase (s or index), None when positional
    timing: dict[str, Any] = field(default_factory=dict)
    acquisition: dict[str, Any] = field(default_factory=dict)


def _pydicom():
    try:
        import pydicom
    except ImportError as error:  # pragma: no cover - environment
        raise ImportError("I-SPY2 conversion needs pydicom: pip install 'mribreast[prepare]'") from error
    return pydicom


def _dicom_files(series_dir: Path) -> list[Path]:
    return sorted(p for p in series_dir.rglob("*") if p.is_file() and not p.name.startswith(".") and p.name != "LICENSE")


def _read_headers(series_dir: Path) -> list[tuple[Path, Any]]:
    pydicom = _pydicom()
    from pydicom.errors import InvalidDicomError

    out = []
    for path in _dicom_files(series_dir):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except InvalidDicomError:
            continue
        if getattr(ds, "Rows", None) is None:
            continue
        out.append((path, ds))
    return out


def _seconds(value: Any) -> float | None:
    """DICOM TM ``HHMMSS.ffffff`` -> seconds; floats pass through."""
    if value is None or str(value).strip() == "":
        return None
    text = str(value).strip()
    if re.fullmatch(r"\d{6}(\.\d+)?", text):
        return int(text[:2]) * 3600 + int(text[2:4]) * 60 + float(text[4:])
    try:
        return float(text)
    except ValueError:
        return None


def _number(value: Any) -> float | None:
    try:
        return None if value is None or str(value).strip() == "" else float(value)
    except (TypeError, ValueError):
        return None


def _private(ds: Any, offset: int) -> Any:
    try:
        return ds.private_block(0x0117, UCSF_CREATOR)[offset].value
    except (KeyError, ValueError, AttributeError):
        return None


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        return [value]
    return list(value)


def ucsf_timing(ds: Any) -> dict[str, Any]:
    """UCSF private DCE timing (0117,1030/1031/1034/1035/1036); empty fields when absent."""
    total = _private(ds, 0x30)
    delays = [float(v) for v in _as_list(_private(ds, 0x34))]
    ser = [int(v) for v in _as_list(_private(ds, 0x35))]
    first_post = _private(ds, 0x36)
    duration = _private(ds, 0x31)
    return {"total_phases": int(total) if total not in (None, "") else None,
            "phase_duration_s": float(duration) if duration not in (None, "") else None,
            "effective_delay_s": delays, "ser_indices": ser,
            "first_post_index": int(first_post) if first_post not in (None, "") else None}


def acquisition_info(ds: Any) -> dict[str, Any]:
    def get(name):
        value = getattr(ds, name, None)
        return None if value in (None, "") else (float(value) if isinstance(value, (int, float)) or
                                                  re.fullmatch(r"-?\d+(\.\d+)?", str(value)) else str(value))
    info = {name: get(name) for name in ("Manufacturer", "ManufacturerModelName", "MagneticFieldStrength",
                                         "RepetitionTime", "EchoTime", "FlipAngle", "SliceThickness")}
    info["ClinicalTrialSiteID"] = str(getattr(ds, "ClinicalTrialSiteID", "") or "")
    info["ClinicalTrialTimePointID"] = str(getattr(ds, "ClinicalTrialTimePointID", "") or "")
    spacing = getattr(ds, "PixelSpacing", None)
    info["PixelSpacing"] = [float(v) for v in spacing] if spacing is not None else None
    info["Rows"], info["Columns"] = int(ds.Rows), int(ds.Columns)
    return info


def _slice_distance(headers: Sequence[tuple[Path, Any]]) -> dict[str, float]:
    iop = np.asarray([float(v) for v in headers[0][1].ImageOrientationPatient], dtype=float)
    normal = np.cross(iop[:3], iop[3:])
    return {str(p): float(np.asarray([float(v) for v in ds.ImagePositionPatient]) @ normal) for p, ds in headers}


def _consistent(groups: list[list[str]], distance: Mapping[str, float], atol: float = 1e-2) -> bool:
    if not groups or any(not g for g in groups):
        return False
    sizes = {len(g) for g in groups}
    if len(sizes) != 1:
        return False
    reference = None
    for group in groups:
        d = np.sort([distance[f] for f in group])
        if len(d) > 1 and np.any(np.diff(d) <= atol):
            return False
        if reference is not None and not np.allclose(d, reference, atol=atol):
            return False
        reference = d
    return True


def split_phases(headers: Sequence[tuple[Path, Any]], *, n_phases: int | None = None,
                 methods: Sequence[str] = SPLIT_METHODS) -> PhaseSplit:
    """Group the files of one multi-phase series into phases (temporal order).

    Tries ``methods`` in order and keeps the first whose groups all have the same size and the same set of
    unique slice positions (and ``n_phases`` groups, when known from the UCSF timing tag or
    NumberOfTemporalPositions). Raises :class:`Ispy2Error` if none is consistent.
    """
    if not headers:
        raise Ispy2Error("no DICOM image headers")
    first = headers[0][1]
    timing = ucsf_timing(first)
    if n_phases is None:
        n_phases = timing["total_phases"] or (int(first.NumberOfTemporalPositions)
                                              if getattr(first, "NumberOfTemporalPositions", None) else None)
    distance = _slice_distance(headers)
    tried = []
    for method in methods:
        groups, keys = _candidate(method, headers, n_phases, distance)
        tried.append(f"{method}:{len(groups)}")
        if groups and (n_phases is None or len(groups) == n_phases) and _consistent(groups, distance):
            return PhaseSplit(method, groups, keys, timing, acquisition_info(first))
    raise Ispy2Error(f"no consistent phase split (n_phases={n_phases}; tried {', '.join(tried)})")


def _candidate(method: str, headers, n_phases, distance) -> tuple[list[list[str]], list]:
    attribute = {"temporal_position": "TemporalPositionIdentifier", "trigger_time": "TriggerTime",
                 "acquisition_time": "AcquisitionTime"}.get(method)
    if attribute:
        parse = _seconds if attribute == "AcquisitionTime" else _number    # TM vs DS/IS (TriggerTime is ms)
        values = [parse(getattr(ds, attribute, None)) for _, ds in headers]
        if any(v is None for v in values):
            return [], []
        buckets: dict[float, list[str]] = {}
        for (path, _), value in zip(headers, values):
            buckets.setdefault(round(float(value), 3), []).append(str(path))
        keys = sorted(buckets)
        return [buckets[k] for k in keys], keys
    ordered = sorted(headers, key=lambda h: (int(getattr(h[1], "InstanceNumber", 0) or 0), str(h[0])))
    if method == "instance_blocks":
        if not n_phases or len(ordered) % n_phases:
            return [], []
        size = len(ordered) // n_phases
        return [[str(p) for p, _ in ordered[i * size:(i + 1) * size]] for i in range(n_phases)], [None] * n_phases
    if method == "position_rank":
        ranks: dict[float, int] = {}
        groups: dict[int, list[str]] = {}
        for path, _ in ordered:
            key = round(distance[str(path)], 2)
            rank = ranks.get(key, 0)
            ranks[key] = rank + 1
            groups.setdefault(rank, []).append(str(path))
        return [groups[r] for r in sorted(groups)], [None] * len(groups)
    raise Ispy2Error(f"unknown split method {method!r}")


def explode_enhanced(path: Path, out_dir: Path) -> list[Path]:
    """Enhanced (multi-frame) MR -> one classic single-frame file per frame (geometry and temporal index kept).

    Lets :func:`split_phases` and the verified converter handle enhanced DCE objects without weakening checks.
    """
    pydicom = _pydicom()
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    ds = pydicom.dcmread(path)
    frames = ds.pixel_array
    if frames.ndim == 2:
        frames = frames[None]
    shared = ds.SharedFunctionalGroupsSequence[0] if "SharedFunctionalGroupsSequence" in ds else Dataset()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for i, item in enumerate(ds.PerFrameFunctionalGroupsSequence):
        def group(name):
            if name in item:
                return item[name][0]
            if name in shared:
                return shared[name][0]
            raise Ispy2Error(f"{path.name}: frame {i + 1} lacks {name}")
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        out = Dataset()
        out.file_meta = meta
        out.SOPClassUID, out.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
        for name in ("PatientID", "StudyInstanceUID", "SeriesInstanceUID", "Modality", "Manufacturer",
                     "ManufacturerModelName", "MagneticFieldStrength"):
            if name in ds:
                setattr(out, name, ds[name].value)
        out.InstanceNumber = i + 1
        out.Rows, out.Columns = ds.Rows, ds.Columns
        out.ImagePositionPatient = list(group("PlanePositionSequence").ImagePositionPatient)
        out.ImageOrientationPatient = list(group("PlaneOrientationSequence").ImageOrientationPatient)
        measures = group("PixelMeasuresSequence")
        out.PixelSpacing = list(measures.PixelSpacing)
        if "SliceThickness" in measures:
            out.SliceThickness = measures.SliceThickness
        content = item["FrameContentSequence"][0] if "FrameContentSequence" in item else Dataset()
        if "TemporalPositionIndex" in content:
            out.TemporalPositionIdentifier = int(content.TemporalPositionIndex)
        for holder in (item, shared):
            if "PixelValueTransformationSequence" in holder:
                transform = holder["PixelValueTransformationSequence"][0]
                out.RescaleSlope, out.RescaleIntercept = transform.RescaleSlope, transform.RescaleIntercept
                break
        out.SamplesPerPixel, out.PhotometricInterpretation = 1, "MONOCHROME2"
        out.BitsAllocated, out.BitsStored, out.HighBit = ds.BitsAllocated, ds.BitsStored, ds.HighBit
        out.PixelRepresentation = ds.PixelRepresentation
        out.PixelData = np.ascontiguousarray(frames[i]).tobytes()
        target = out_dir / f"frame{i + 1:05d}.dcm"
        out.save_as(target, enforce_file_format=True)
        written.append(target)
    return written


# ============================================================================ conversion
def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def convert_dce(series_dir: str | os.PathLike, series_uid: str, output_root: str | os.PathLike, *,
                study_uid: str | None = None, backend: str = "nibabel", overwrite: bool = False) -> dict[str, Any]:
    """Split one multi-phase DCE series and convert every phase to ``<uid>_ph<k>.nii.gz`` (verified).

    Writes ``_conversion/<uid>.phases.json`` (split method, timing, acquisition metadata, phase files) last;
    its presence marks the series complete. Phases are checked to share shape and affine.
    """
    from mribreast.prepare import dicom_to_nifti as d2n

    series_dir, output_root = Path(series_dir), Path(output_root)
    info_path = output_root / d2n.SIDE_CAR_DIR / f"{series_uid}.phases.json"
    if info_path.is_file() and not overwrite:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if all((output_root / f"{p}.nii.gz").is_file() for p in info["phase_series"]):
            return {**_dce_row(info), "status": "skipped_existing"}
    output_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".stage-{series_uid[-16:]}.", dir=output_root))
    try:
        headers = _read_headers(series_dir)
        if headers and any(str(getattr(ds, "SOPClassUID", "")) == ENHANCED_MR for _, ds in headers):
            exploded = stage / "exploded"
            for path, ds in headers:
                if str(getattr(ds, "SOPClassUID", "")) != ENHANCED_MR:
                    raise Ispy2Error(f"{series_dir}: mixes enhanced and classic MR objects")
                explode_enhanced(path, exploded / path.stem)
            headers = _read_headers(exploded)
        split = split_phases(headers)
        import nibabel as nib

        phase_series, reference = [], None
        for k, files in enumerate(split.groups):
            phase_dir = stage / f"ph{k}" / series_uid
            phase_dir.mkdir(parents=True)
            for f in files:
                _link_or_copy(Path(f), phase_dir / Path(f).name)
            out_dir = stage / f"out{k}"
            row = d2n.convert_series(phase_dir, series_uid, out_dir, expected_study_uid=study_uid, backend=backend,
                                     overwrite=True)
            image = nib.load(row["output"])
            if reference is None:
                reference = (image.shape, image.affine)
            elif image.shape != reference[0] or not np.allclose(image.affine, reference[1], atol=1e-3):
                raise Ispy2Error(f"{series_uid}: phase {k} grid differs from phase 0")
            name = phase_uid(series_uid, k)
            os.replace(row["output"], output_root / f"{name}.nii.gz")
            sidecar = json.loads((out_dir / d2n.SIDE_CAR_DIR / f"{series_uid}.json").read_text(encoding="utf-8"))
            sidecar.update(phase_index=k, phase_series=name, split_method=split.method, phase_key=split.keys[k])
            (output_root / d2n.SIDE_CAR_DIR).mkdir(parents=True, exist_ok=True)
            (output_root / d2n.SIDE_CAR_DIR / f"{name}.json").write_text(json.dumps(sidecar, indent=2, sort_keys=True)
                                                                        + "\n", encoding="utf-8")
            phase_series.append(name)
        info = {"series_uid": series_uid, "study_uid": study_uid or "", "split_method": split.method,
                "n_phases": len(phase_series), "slices": len(split.groups[0]), "phase_series": phase_series,
                "phase_keys": split.keys, "timing": split.timing, "acquisition": split.acquisition,
                "shape": list(reference[0]) if reference else []}
        tmp = info_path.with_name(f".{info_path.name}.tmp")
        tmp.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, info_path)
        return {**_dce_row(info), "status": "converted"}
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _dce_row(info: Mapping[str, Any]) -> dict[str, Any]:
    timing, acq = info.get("timing", {}), info.get("acquisition", {})
    return {"series_uid": info["series_uid"], "study_uid": info.get("study_uid", ""), "n_phases": info["n_phases"],
            "split_method": info["split_method"], "slices": info.get("slices"),
            "phase_series": "|".join(info["phase_series"]),
            "effective_delay_s": "|".join(f"{v:.1f}" for v in timing.get("effective_delay_s") or []),
            "ser_indices": "|".join(map(str, timing.get("ser_indices") or [])),
            "first_post_index": timing.get("first_post_index"),
            "manufacturer": acq.get("Manufacturer"), "model": acq.get("ManufacturerModelName"),
            "field_strength": acq.get("MagneticFieldStrength"), "site": acq.get("ClinicalTrialSiteID"),
            "rows": acq.get("Rows"), "columns": acq.get("Columns"), "error": ""}


def _lps_affine(ras_affine: np.ndarray) -> np.ndarray:
    return np.diag([-1.0, -1.0, 1.0, 1.0]) @ np.asarray(ras_affine, dtype=float)


def convert_seg(seg_path: str | os.PathLike, reference_nifti: str | os.PathLike, output_mask: str | os.PathLike, *,
                rule: str = "ftv_zero", output_codes: str | os.PathLike | None = None,
                atol: float = 1e-2) -> dict[str, Any]:
    """DICOM SEG -> binary lesion mask (uint8 NIfTI) on the reference image grid, no resampling.

    Every frame must lie on a slice of the reference grid with the same in-plane axes and spacing (an
    integer in-plane offset is allowed); otherwise :class:`Ispy2Error`. Rules:

    * ``ftv_zero`` - I-SPY2 ``VOLSER Analysis Mask``: a FRACTIONAL SEG whose pixel values are bit codes of
      the FTV filtering steps (1 PE threshold, 2 other SER filter, 8/16 background, 32 outside manual VOI,
      64 OMIT); **0 = voxel counted in the FTV** (inverse mask). Voxels not covered by any frame are background.
    * ``nonzero`` - ordinary SEG: lesion = union of all segments' non-zero voxels.
    """
    if rule not in SEG_RULES:
        raise Ispy2Error(f"rule must be one of {SEG_RULES}")
    pydicom = _pydicom()
    import nibabel as nib

    ds = pydicom.dcmread(seg_path)
    if str(getattr(ds, "SOPClassUID", "")) != SEG_SOP:
        raise Ispy2Error(f"{seg_path}: not a DICOM SEG object")
    reference = nib.load(str(reference_nifti))
    shape = tuple(int(v) for v in reference.shape[:3])
    lps = _lps_affine(reference.affine)
    inverse = np.linalg.inv(lps)
    frames = ds.pixel_array
    if frames.ndim == 2:
        frames = frames[None]
    shared = ds.SharedFunctionalGroupsSequence[0] if "SharedFunctionalGroupsSequence" in ds else None
    segments = {int(s.SegmentNumber): str(getattr(s, "SegmentLabel", "")) for s in ds.SegmentSequence}
    if rule == "ftv_zero" and len(segments) != 1:
        raise Ispy2Error(f"{seg_path}: ftv_zero needs exactly one segment, found {len(segments)}")
    fill = 255 if rule == "ftv_zero" else 0
    codes = np.full(shape, fill, dtype=np.uint16)
    covered = np.zeros(shape, dtype=bool)
    lesion = np.zeros(shape, dtype=np.uint8)
    seen: set[tuple[int, int]] = set()
    rows, cols = int(ds.Rows), int(ds.Columns)
    for i, item in enumerate(ds.PerFrameFunctionalGroupsSequence):
        def group(name):
            if name in item:
                return item[name][0]
            if shared is not None and name in shared:
                return shared[name][0]
            raise Ispy2Error(f"{seg_path}: frame {i + 1} lacks {name}")
        iop = np.asarray([float(v) for v in group("PlaneOrientationSequence").ImageOrientationPatient])
        spacing = [float(v) for v in group("PixelMeasuresSequence").PixelSpacing]   # (row spacing, column spacing)
        position = np.asarray([float(v) for v in group("PlanePositionSequence").ImagePositionPatient])
        if not (np.allclose(iop[:3] * spacing[1], lps[:3, 0], atol=atol) and
                np.allclose(iop[3:] * spacing[0], lps[:3, 1], atol=atol)):
            raise Ispy2Error(f"{seg_path}: frame {i + 1} orientation/spacing differs from the reference grid")
        voxel = inverse @ np.append(position, 1.0)
        index = np.rint(voxel[:3])
        if np.max(np.abs(voxel[:3] - index)) > 0.05:
            raise Ispy2Error(f"{seg_path}: frame {i + 1} is not on a voxel of the reference grid ({voxel[:3]})")
        c0, r0, k = (int(v) for v in index)
        if not (0 <= k < shape[2] and 0 <= c0 and 0 <= r0 and c0 + cols <= shape[0] and r0 + rows <= shape[1]):
            raise Ispy2Error(f"{seg_path}: frame {i + 1} falls outside the reference volume")
        segment = int(item["SegmentIdentificationSequence"][0].ReferencedSegmentNumber) \
            if "SegmentIdentificationSequence" in item else 1
        if (k, segment) in seen:
            raise Ispy2Error(f"{seg_path}: two frames for slice {k}, segment {segment}")
        seen.add((k, segment))
        plane = np.asarray(frames[i]).T                    # (rows, cols) -> (cols, rows) = NIfTI axes 0, 1
        window = (slice(c0, c0 + cols), slice(r0, r0 + rows), k)
        covered[window] = True
        if rule == "ftv_zero":
            codes[window] = plane
            lesion[window] = (plane == 0).astype(np.uint8)
        else:
            codes[window] = np.where(plane > 0, segment, codes[window])
            lesion[window] |= (plane > 0).astype(np.uint8)
    output_mask = Path(output_mask)
    output_mask.parent.mkdir(parents=True, exist_ok=True)
    _save_nifti(lesion, reference.affine, output_mask)
    if output_codes is not None:
        _save_nifti(codes, reference.affine, Path(output_codes))
    spacing_mm = np.abs(np.linalg.det(reference.affine[:3, :3]))
    values, counts = np.unique(codes[covered], return_counts=True)
    return {"mask": str(output_mask), "rule": rule, "segments": json.dumps(segments, sort_keys=True),
            "frames": int(len(ds.PerFrameFunctionalGroupsSequence)), "slices_covered": int(covered.any(axis=(0, 1)).sum()),
            "lesion_voxels": int(lesion.sum()), "lesion_ml": round(float(lesion.sum() * spacing_mm / 1000.0), 3),
            "code_counts": json.dumps({int(v): int(c) for v, c in zip(values, counts)}, sort_keys=True),
            "content_label": str(getattr(ds, "ContentLabel", "")), "status": "converted" if lesion.any() else "empty"}


def _save_nifti(array: np.ndarray, affine: np.ndarray, path: Path) -> None:
    import nibabel as nib

    image = nib.Nifti1Image(array, affine)
    image.header.set_xyzt_units("mm")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".nii.gz", dir=path.parent)
    os.close(fd)
    try:
        nib.save(image, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _single_file(series_dir: Path) -> Path:
    files = _dicom_files(series_dir)
    if len(files) != 1:
        raise Ispy2Error(f"{series_dir}: expected one SEG file, found {len(files)}")
    return files[0]


def convert_selected(selected: pd.DataFrame, download_root: str | os.PathLike, image_root: str | os.PathLike,
                     mask_root: str | os.PathLike, *, rule: str = "ftv_zero", backend: str = "nibabel",
                     overwrite: bool = False, write_codes: bool = True,
                     progress: Callable[[str], None] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert the DCE (+ SEG) of every selected study. Returns (dce report, mask report); never raises per study."""
    from mribreast.prepare import nbia

    download_root, image_root, mask_root = Path(download_root), Path(image_root), Path(mask_root)
    dce_rows, mask_rows = [], []
    studies = selected.groupby("study_uid", sort=False)
    for n, (study_uid, rows) in enumerate(studies, start=1):
        patient = str(rows["patient_id"].iloc[0])
        base = {"patient_id": patient, "study_uid": study_uid, "collection": rows["collection"].iloc[0],
                "timepoint": rows["timepoint"].iloc[0]}
        dce = rows[rows["series_type"] == "dce"]
        uid = str(dce["series_uid"].iloc[0])
        directory = download_root / uid
        if not nbia.is_complete(directory):
            dce_rows.append({**base, "series_uid": uid, "status": "not_downloaded", "error": ""})
            continue
        try:
            dce_rows.append({**base, **convert_dce(directory, uid, image_root, study_uid=study_uid, backend=backend,
                                                   overwrite=overwrite)})
        except Exception as error:  # noqa: BLE001 - reported per study
            dce_rows.append({**base, "series_uid": uid, "status": "failed", "error": f"{type(error).__name__}: {error}"})
            continue
        for seg in rows[rows["series_type"] == "seg"].itertuples(index=False):
            seg_dir = download_root / seg.series_uid
            record = {**base, "dce_series_uid": uid, "seg_series_uid": seg.series_uid, "series_id": phase_uid(uid, 0)}
            if not nbia.is_complete(seg_dir):
                mask_rows.append({**record, "status": "not_downloaded"})
                continue
            target = mask_root / f"{uid}_ftv.nii.gz"
            try:
                if target.is_file() and not overwrite:
                    mask_rows.append({**record, "mask": str(target), "status": "skipped_existing"})
                    continue
                result = convert_seg(_single_file(seg_dir), image_root / f"{phase_uid(uid, 0)}.nii.gz", target,
                                     rule=rule, output_codes=mask_root / f"{uid}_codes.nii.gz" if write_codes else None)
                mask_rows.append({**record, **result})
            except Exception as error:  # noqa: BLE001
                mask_rows.append({**record, "status": "failed", "error": f"{type(error).__name__}: {error}"})
        if progress:
            progress(f"[{n}/{studies.ngroups}] {patient} {dce_rows[-1]['status']}")
    return pd.DataFrame(dce_rows), pd.DataFrame(mask_rows)


# ============================================================================ tables
def study_table(dce_report: pd.DataFrame, *, phases: str = "all") -> pd.DataFrame:
    """Duke-like study table from the conversion report: ``patient_id, study_id, series_uids`` (pre -> post).

    ``phases``: ``all`` (every acquired phase), ``ser`` (pre, early, late = the UCSF SER timing indices; the
    I-SPY2 analogue of Duke's pre + early/late posts), or ``first:<n>`` (the first n phases).
    """
    ok = dce_report[dce_report["status"].isin(["converted", "skipped_existing"])].copy()
    rows = []
    for item in ok.itertuples(index=False):
        series = str(item.phase_series).split("|")
        if phases == "all":
            chosen = series
        elif phases == "ser":
            indices = [int(v) for v in str(item.ser_indices).split("|") if str(v).strip() not in ("", "nan")]
            if len(indices) != 3 or max(indices) >= len(series):
                continue
            chosen = [series[i] for i in indices]
        elif phases.startswith("first:"):
            count = int(phases.split(":", 1)[1])
            if len(series) < count:
                continue
            chosen = series[:count]
        else:
            raise Ispy2Error(f"unknown phases option {phases!r}")
        rows.append({"patient_id": item.patient_id, "study_id": item.study_uid, "series_uids": "|".join(chosen),
                     "n_phases": item.n_phases, "collection": item.collection, "timepoint": item.timepoint,
                     "manufacturer": item.manufacturer, "field_strength": item.field_strength, "site": item.site,
                     "effective_delay_s": item.effective_delay_s, "ser_indices": item.ser_indices})
    return pd.DataFrame(rows, columns=["patient_id", "study_id", "series_uids", "n_phases", "collection", "timepoint",
                                       "manufacturer", "field_strength", "site", "effective_delay_s", "ser_indices"])


def mask_manifest(mask_report: pd.DataFrame, manifest_dir: str | os.PathLike) -> pd.DataFrame:
    """Rows for ``mask_provider=local_files`` (whole-volume NIfTI on the phase-0 grid, paths relative)."""
    manifest_dir = Path(manifest_dir)
    columns = ["patient_id", "study_id", "series_id", "slice_id", "path", "class_codes", "source", "model_id",
               "model_version", "grid_source", "training_provenance", "known_overlap", "fold"]
    if mask_report.empty or "mask" not in mask_report.columns:
        return pd.DataFrame(columns=columns)
    ok = mask_report[mask_report["status"].isin(["converted", "skipped_existing"]) & mask_report["mask"].notna()]
    rows = []
    for item in ok.itertuples(index=False):
        path = Path(item.mask)
        try:
            rel = os.path.relpath(path, manifest_dir).replace("\\", "/")
        except ValueError:      # other drive (Windows)
            rel = str(path)
        rows.append({"patient_id": item.patient_id, "study_id": item.study_uid, "series_id": item.series_id,
                     "slice_id": "", "path": rel, "class_codes": MASK_CLASS_CODES, "source": "manual",
                     "model_id": "ispy2_volser_ftv", "model_version": "ftv_zero", "grid_source": item.series_id,
                     "training_provenance": "unknown", "known_overlap": "", "fold": ""})
    return pd.DataFrame(rows, columns=columns)


def label_summary(labels: pd.DataFrame) -> dict[str, Any]:
    """Aggregate counts only (no patient rows) for docs."""
    def rate(frame):
        known = frame["pcr"].dropna()
        return {"n": int(len(frame)), "pcr_known": int(len(known)), "pcr_events": int(known.sum()),
                "pcr_rate": round(float(known.mean()), 3) if len(known) else None}
    out = {"overall": rate(labels), "by_subtype": {k: rate(g) for k, g in labels.groupby("subtype4")},
           "by_arm": {k: rate(g) for k, g in labels.groupby("arm")},
           "missing": {c: int(labels[c].isna().sum()) for c in labels.columns if c != "patient_id"},
           "hr_pos": int(labels["hr_pos"].sum()), "her2_pos": int(labels["her2_pos"].sum()), "tn": int(labels["tn"].sum()),
           "age": {"median": float(labels["age"].median()), "q1": float(labels["age"].quantile(.25)),
                   "q3": float(labels["age"].quantile(.75))},
           "race_group": {str(k): int(v) for k, v in labels["race_group"].value_counts(dropna=False).items()},
           "menopause": {str(k): int(v) for k, v in labels["menopause"].value_counts(dropna=False).items()}}
    if "collection" in labels.columns:
        out["by_collection"] = {k: rate(g) for k, g in labels.groupby("collection")}
    return out


def _read_selected(path: str | os.PathLike) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"patient_id": str, "series_uid": str, "study_uid": str})
    missing = [c for c in ("patient_id", "study_uid", "series_uid", "series_type") if c not in frame.columns]
    if missing:
        raise Ispy2Error(f"{path}: selected series table lacks {missing}")
    return frame


def _write_csv(frame: pd.DataFrame, path: str | os.PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def _merge_shards(directory: Path, stem: str) -> pd.DataFrame:
    files = sorted(directory.glob(f"{stem}_shard*.csv"))
    frames = [pd.read_csv(f, dtype=str, keep_default_na=False) for f in files if f.stat().st_size]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ============================================================================ CLI
def _cmd_select(args: argparse.Namespace) -> int:
    clinical = read_clinical(args.clinical_file) if args.clinical_file else None
    records: list[dict] = []
    if args.series_json:
        for path in args.series_json:
            records.extend(json.loads(Path(path).read_text(encoding="utf-8")))
    else:  # pragma: no cover - network
        for collection in args.collections:
            records.extend(fetch_collection_series(collection, base_url=args.base_url))
    series = series_frame(records)
    selected, audit = select_series(series, clinical, timepoints=args.timepoints, series_types=args.series_types,
                                    require_labels=args.require_labels if clinical is not None else (),
                                    collections=args.collections)
    out = Path(args.output)
    _write_csv(selected, out)
    if args.pilot:
        pilot = stratified_pilot(selected, args.pilot, seed=args.seed)
        _write_csv(pd.DataFrame({"patient_id": pilot}), out.with_name(f"{out.stem}_pilot.csv"))
        audit["pilot"] = size_summary(selected[selected["patient_id"].isin(pilot)])
        audit["pilot"]["cells"] = {f"pcr={k[0]}|{k[1]}": int(v) for k, v in selected[selected["patient_id"].isin(pilot)]
                                   .drop_duplicates("patient_id").groupby(["pcr", "subtype4"]).size().items()}
    summary = out.with_name(f"{out.stem}_summary.json")
    summary.write_text(json.dumps(audit, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, sort_keys=True, default=str))
    print(f"ispy2-select: {out}")
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    from mribreast.prepare import nbia

    selected = _read_selected(args.selected)
    patients = _patients_in(selected, args.patients_file, args.limit, args.shard, args.num_shards)
    chosen = selected[selected["patient_id"].astype(str).isin(patients)]
    gb = float(pd.to_numeric(chosen["file_size_bytes"], errors="coerce").fillna(0).sum()) / 1e9
    print(f"ispy2-download: shard {args.shard}/{args.num_shards}: {len(patients)} patients, {len(chosen)} series, "
          f"{gb:.2f} GB -> {args.dest}")
    if args.max_gb and gb > args.max_gb:
        print(f"error: {gb:.2f} GB exceeds --max_gb {args.max_gb}")
        return 2
    if args.dry_run:
        return 0
    client = nbia.RestNbiaClient(base_url=args.base_url)
    manifest = download_selected(client, chosen, args.dest, overwrite=args.overwrite, progress=print)
    path = nbia.write_manifest(manifest, Path(args.dest) / "_manifests" / f"download_shard{args.shard:04d}.csv")
    print(manifest["status"].value_counts().to_string() if len(manifest) else "nothing to download")
    print(f"manifest: {path}")
    return int(manifest["status"].astype(str).str.startswith("failed").any())


def _cmd_convert(args: argparse.Namespace) -> int:
    selected = _read_selected(args.selected)
    patients = _patients_in(selected, args.patients_file, args.limit, args.shard, args.num_shards)
    chosen = selected[selected["patient_id"].astype(str).isin(patients)]
    dce, masks = convert_selected(chosen, args.download_root, args.image_root, args.mask_root, rule=args.seg_rule,
                                  backend=args.backend, overwrite=args.overwrite, progress=print)
    reports = Path(args.report_dir or Path(args.image_root) / "_conversion" / "ispy2")
    _write_csv(dce, reports / f"dce_shard{args.shard:04d}.csv")
    _write_csv(masks, reports / f"mask_shard{args.shard:04d}.csv")
    for name, frame in (("dce", dce), ("mask", masks)):
        print(name, frame["status"].value_counts().to_dict() if len(frame) else {})
    bad = lambda f: len(f) and f["status"].isin(["failed"]).any()  # noqa: E731
    return int(bool(bad(dce) or bad(masks)))


def _cmd_tables(args: argparse.Namespace) -> int:
    out = Path(args.output_dir)
    labels = read_clinical(args.clinical_file)
    selected = _read_selected(args.selected) if args.selected else None
    if selected is not None:
        coll = selected.drop_duplicates("patient_id").set_index("patient_id")["collection"]
        labels["collection"] = labels["patient_id"].map(coll)
        labels = labels[labels["patient_id"].isin(set(selected["patient_id"].astype(str)))]
    if args.ancillary_file:
        anc = pd.read_excel(args.ancillary_file, sheet_name=0, dtype={"I-SPY 2 Research ID": str})
        anc = anc.rename(columns={"I-SPY 2 Research ID": "patient_id", "SBRgrade": "sbr_grade", "Ltype": "lesion_type",
                                  "BMMR2_TRAIN": "bmmr2_train", "BMMR2_TEST": "bmmr2_test"})
        keep = [c for c in ("patient_id", "sbr_grade", "lesion_type", "bmmr2_train", "bmmr2_test") if c in anc.columns]
        anc["patient_id"] = anc["patient_id"].astype(str).str.strip()
        labels = labels.merge(anc[keep], on="patient_id", how="left")
    _write_csv(labels, out / "ispy2_labels.csv")
    summary: dict[str, Any] = {"labels": label_summary(labels)}
    if args.report_dir:
        reports = Path(args.report_dir)
        dce, masks = _merge_shards(reports, "dce"), _merge_shards(reports, "mask")
        if len(dce):
            _write_csv(dce, out / "dce_conversion_report.csv")
            for option in args.phases:
                tag = option.replace(":", "")
                _write_csv(study_table(dce, phases=option), out / f"ispy2_studies_{tag}.csv")
            summary["dce_status"] = dce["status"].value_counts().to_dict()
            ok = dce[dce["status"].isin(["converted", "skipped_existing"])]
            summary["n_phases"] = ok["n_phases"].value_counts().to_dict()
            summary["split_method"] = ok["split_method"].value_counts().to_dict()
            summary["field_strength"] = ok["field_strength"].value_counts().to_dict()
            summary["manufacturer"] = ok["manufacturer"].value_counts().to_dict()
            summary["sites"] = int(ok["site"].replace("", np.nan).nunique())
        if len(masks):
            manifest = mask_manifest(masks, out)
            _write_csv(manifest, out / "mask_manifest.csv")
            summary["mask_status"] = masks["status"].value_counts().to_dict()
    (out / "ispy2_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n",
                                            encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


def _shard_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--patients_file", default=None, help="CSV with patient_id (e.g. selected_series_pilot.csv)")
    p.add_argument("--limit", type=int, default=0, help="first N patients only")
    p.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0) or 0),
                   help="this task's shard (default $SLURM_ARRAY_TASK_ID)")
    p.add_argument("--num_shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1) or 1),
                   help="number of shards (default $SLURM_ARRAY_TASK_COUNT)")


def add_parser(sub) -> None:
    from mribreast.prepare import nbia

    p = sub.add_parser("ispy2-select", help="I-SPY2 series selection -> selected_series.csv (+ pilot, sizes)")
    p.add_argument("--clinical_file", default=None, help="ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx (or CSV)")
    p.add_argument("--series_json", nargs="*", default=None, help="saved getSeries JSON files (offline); default: NBIA API")
    p.add_argument("--collections", nargs="+", default=list(COLLECTIONS))
    p.add_argument("--timepoints", nargs="+", default=["T0"], choices=TIMEPOINTS)
    p.add_argument("--series_types", nargs="+", default=list(DEFAULT_SERIES_TYPES), choices=SERIES_TYPES)
    p.add_argument("--require_labels", nargs="*", default=list(LABEL_COLUMNS))
    p.add_argument("--pilot", type=int, default=0, help="also write a pCR x subtype balanced pilot of N patients")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--base_url", default=nbia.DEFAULT_BASE_URL)
    p.add_argument("--output", required=True)
    p.set_defaults(func=_cmd_select)
    p = sub.add_parser("ispy2-download", help="download selected I-SPY2 series (resumable, sharded)")
    p.add_argument("--selected", required=True)
    p.add_argument("--dest", required=True, help="series land in <dest>/<SeriesInstanceUID>/")
    _shard_args(p)
    p.add_argument("--max_gb", type=float, default=0.0, help="refuse when this shard's selection is larger")
    p.add_argument("--base_url", default=nbia.DEFAULT_BASE_URL)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    p.set_defaults(func=_cmd_download)
    p = sub.add_parser("ispy2-convert", help="phase split + DICOM->NIfTI + SEG->mask for downloaded studies")
    p.add_argument("--selected", required=True)
    p.add_argument("--download_root", required=True)
    p.add_argument("--image_root", required=True, help="writes <uid>_ph<k>.nii.gz (pipeline image_root)")
    p.add_argument("--mask_root", required=True)
    p.add_argument("--report_dir", default=None, help="default <image_root>/_conversion/ispy2")
    _shard_args(p)
    p.add_argument("--seg_rule", choices=SEG_RULES, default="ftv_zero")
    p.add_argument("--backend", choices=("nibabel", "sitk"), default="nibabel")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=_cmd_convert)
    p = sub.add_parser("ispy2-tables", help="labels, Duke-like study tables, mask manifest, aggregate summary")
    p.add_argument("--clinical_file", required=True)
    p.add_argument("--selected", default=None)
    p.add_argument("--report_dir", default=None, help="conversion reports (dce_shard*.csv, mask_shard*.csv)")
    p.add_argument("--ancillary_file", default=None, help="ACRIN-6698 Full-Collection-Ancillary-Patient-Information-file.xlsx")
    p.add_argument("--phases", nargs="+", default=["all", "ser"], help="all | ser | first:<n> (one table each)")
    p.add_argument("--output_dir", required=True)
    p.set_defaults(func=_cmd_tables)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mribreast.prepare.ispy2", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
