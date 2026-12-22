"""TCGA-BRCA breast MRI for the TCIA analysis result "TCGA Breast Radiogenomics" (explicit ``prepare`` stage).

Dataset: https://www.cancerimagingarchive.net/analysis-result/tcga-breast-radiogenomics/
(doi:10.7937/K9/TCIA.2014.8SIPIY6G, CC BY 3.0), images in the TCIA collection ``TCGA-BRCA``
(doi:10.7937/K9/TCIA.2016.AB2NAZRP).  Design and inventory: ``docs/datasets/tcga-breast-radiogenomics.md``.

Steps (each a ``prepare-data`` subcommand, see :func:`add_parser`):

1. ``tcga-breast-manifest`` - list the TCGA-BRCA series of the radiogenomics patients (NBIA digest of the
   analysis result, or the NBIA REST ``getSeries?Collection=TCGA-BRCA`` listing), pick one **pre-treatment
   study per patient** and its **DCE series** (:func:`classify_series`, :func:`select_dce_series`);
2. ``tcga-breast-download`` - download the selected series with :func:`mribreast.prepare.nbia.download_series`
   (atomic per series, resumable);
3. ``tcga-breast-convert`` - split each DCE series into its contrast phases from the DICOM headers
   (:func:`group_phases`; TCGA sites store several phases in one series) and convert every phase with
   :mod:`mribreast.prepare.dicom_to_nifti` (UID + geometry verification) to ``<phase_key>.nii.gz``;
4. ``tcga-breast-tables`` - from the analysis-result files and the GDC open-access clinical supplement write a
   clean label table (target ids of ``docs/research/multi-target-design.md``), the UChicago phenotype table,
   the radiologist-read consensus, the lesion boxes of the UChicago ``.les`` segmentations, and - when a phase
   table exists - a Duke-style study table and an NBIA-style metadata file with ``Phase Index``
   (readable by cohort profile ``general``).

Phase keys: a series holding one phase keeps its SeriesInstanceUID; a series holding ``k > 1`` phases gives
``<SeriesInstanceUID>.p<j>`` (``j`` = 0-based order inside the series); a bilateral sagittal series stored as
two slabs gives ``...s<m>`` suffixes.  The NIfTI file is ``<image_root>/<phase_key>.nii.gz`` as for Duke.

Nothing touches the network or imports pydicom at import time; HTTP clients are injected.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast.prepare import nbia

COLLECTION = "TCGA-BRCA"
ANALYSIS_DOI = "10.7937/K9/TCIA.2014.8SIPIY6G"
COLLECTION_DOI = "10.7937/K9/TCIA.2016.AB2NAZRP"
LICENCE = "CC BY 3.0"

# analysis-result files (https://www.cancerimagingarchive.net/wp-content/uploads/<name>)
TCIA_UPLOADS = "https://www.cancerimagingarchive.net/wp-content/uploads/"
FILE_READS = "tcga-breast-radiologist-reads.xls"
FILE_LESIONS = "TCGA_Segmented_Lesions_UofC.zip"
FILE_FEATURES = "TCGA-Run-2014_91cases_features_UChicago-V2010-MRI-Workstation.xls"
FILE_ASSAYS = "Perou-TCGA-BRCA-MRIsPAM50GHI21NKI70-MAILED.xlsx"
FILE_CLINICAL = "brca-clinicalforwiki.xls"
FILE_TCIA_MANIFEST = "doiJNLP-I50pw3Gc.tcia"
FILE_DIGEST = "doiJNLP-I50pw3G-nbia-digest.xlsx"
ANALYSIS_FILES = (FILE_READS, FILE_LESIONS, FILE_FEATURES, FILE_ASSAYS, FILE_CLINICAL, FILE_TCIA_MANIFEST, FILE_DIGEST)
GDC_PATIENT_FILE = "nationwidechildrens.org_clinical_patient_brca.txt"

SITES = {"AO": "Memorial Sloan Kettering", "AR": "Mayo Clinic", "BH": "University of Pittsburgh",
         "E2": "Roswell Park"}

DCE_ROLES = ("pre", "post", "multiphase", "unnamed")
MANIFEST_COLUMNS = ("patient_id", "study_id", "study_date", "series_uid", "series_number", "series_description",
                    "dce_role", "image_count", "file_size", "manufacturer", "model", "site", "annotated",
                    "study_reason")
PHASE_COLUMNS = ("patient_id", "study_id", "series_uid", "phase_key", "series_description", "dce_role",
                 "series_phase", "n_series_phases", "stack", "laterality", "files", "time_s", "time_source",
                 "shape", "spacing", "orientation", "plane", "status", "error")


# =========================================================================== series classification
_EXCLUDE = re.compile(
    r"cad~|\bsub\b|sub\d|mip|reform|\bref\b|volume|loc(aliz|alis|\b)|plane loc|scout|calib|asset cal|"
    r"\bt2\b|stir|dwi|diffusion|\badc\b|b=\d|ideal|screen save|derived|moco|\bpjn\b|^left$|^right$|brease",
    re.IGNORECASE)
_SUBTRACTION = re.compile(r"^\(\s*\d+/\d+/\d+\s*\)\s*-\s*\(\s*\d+/\d+/\d+\s*\)$")
_PRE = re.compile(r"\bpre\b|pre[-_ ]?contrast|\(pre\)", re.IGNORECASE)
_POST = re.compile(r"\bpost\b|post[-_ ]?contrast|\+c\b|\bdyn|multiphase|\bph(ase)?\s*\d|\bhires post", re.IGNORECASE)
_T1_DCE = re.compile(r"vibrant|\b3d\b|brava|\bt1\b|bind\(|multiphase|fat sat|\bdyn", re.IGNORECASE)


def classify_series(description: Any) -> str:
    """DCE role of a TCGA-BRCA series from its ``SeriesDescription``.

    Returns ``pre`` (pre-contrast T1), ``post`` (one or more post-contrast phases), ``multiphase`` (pre and
    post phases in one series, or phase content unknown: decided from the headers), ``unnamed`` (empty
    description; at MSKCC these are the per-phase sagittal DCE series, decided from the headers), ``subtraction``
    (scanner subtraction ``(a/b/c)-(d/e/f)``, never used as a phase), or ``other`` (localizer, calibration,
    T2/STIR, DWI, CAD derived series, MIPs, reformats).  The rules are documented in the dataset doc §5.2;
    unknown T1-like series fall into ``multiphase`` so that the headers, not the name, decide.
    """
    text = "" if description is None or (isinstance(description, float) and np.isnan(description)) \
        else str(description).strip()
    if not text or text.lower() == "nan":
        return "unnamed"                                   # MSKCC: per-phase, per-breast series without a name
    if _SUBTRACTION.match(text):
        return "subtraction"
    lower = text.lower()
    if "not fat sat" in lower or "t1 (pre)" == lower.replace("sag ", "") or re.search(r"fse t1|ax t1$|^sag t1", lower):
        return "other"                                     # non-fat-sat / 2D T1 anatomy series
    if _EXCLUDE.search(text):
        return "other"
    if not _T1_DCE.search(text):
        return "other"
    if "multiphase" in lower:
        return "multiphase"
    if _PRE.search(text):
        return "pre"
    if _POST.search(text):
        return "post"
    return "multiphase"


def site_of(patient_id: str) -> str:
    """TCGA tissue-source-site code (``TCGA-<site>-<case>``)."""
    parts = str(patient_id).split("-")
    return parts[1] if len(parts) >= 3 else ""


# =========================================================================== series listing / manifest
@dataclass
class TcgaNbiaClient:
    """NBIA REST v1 listing by collection (+ zip download via :class:`nbia.RestNbiaClient`)."""

    base_url: str = nbia.DEFAULT_BASE_URL
    http_get: Callable[..., bytes] | None = None
    timeout: float = 300.0

    def _get(self, endpoint: str, params: Mapping[str, str]) -> bytes:
        getter = self.http_get or nbia.urllib_get
        return getter(f"{self.base_url.rstrip('/')}/{endpoint}", params, self.timeout)

    def list_series(self, collection: str = COLLECTION, patient_id: str | None = None) -> list[dict[str, Any]]:
        params = {"Collection": collection, "format": "json"}
        if patient_id:
            params["PatientID"] = patient_id
        payload = self._get("getSeries", params)
        if not payload.strip():
            return []
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"unexpected getSeries payload: {type(data).__name__}")
        return data

    def get_series(self, collection: str, study_uid: str) -> list[dict[str, Any]]:
        return nbia.RestNbiaClient(self.base_url, self.http_get, self.timeout).get_series(collection, study_uid)

    def get_series_zip(self, series_uid: str) -> bytes:
        return self._get("getImage", {"SeriesInstanceUID": series_uid})


_DIGEST_RENAME = {"Patient ID": "patient_id", "Study Instance UID": "study_id", "Series Instance UID": "series_uid",
                  "Series Description": "series_description", "Series Number": "series_number",
                  "Image Count": "image_count", "File Size": "file_size", "Manufacturer": "manufacturer",
                  "Manufacturer Model Name": "model", "Study Date": "study_date", "Modality": "modality"}
_API_RENAME = {"PatientID": "patient_id", "StudyInstanceUID": "study_id", "SeriesInstanceUID": "series_uid",
               "SeriesDescription": "series_description", "SeriesNumber": "series_number",
               "ImageCount": "image_count", "FileSize": "file_size", "Manufacturer": "manufacturer",
               "ManufacturerModelName": "model", "StudyDate": "study_date", "Modality": "modality"}


def series_frame(records: pd.DataFrame | Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """NBIA digest frame or ``getSeries`` JSON records -> canonical series columns (MR only)."""
    frame = pd.DataFrame(records).copy()
    frame = frame.rename(columns=_DIGEST_RENAME if "Patient ID" in frame.columns else _API_RENAME)
    for column in _DIGEST_RENAME.values():
        if column not in frame.columns:
            frame[column] = ""
    frame = frame[list(dict.fromkeys(_DIGEST_RENAME.values()))]
    for column in ("patient_id", "study_id", "series_uid", "modality"):
        frame[column] = frame[column].astype(str).str.strip()
    frame = frame[frame["modality"].isin(["MR", ""])].drop(columns="modality")
    frame["study_date"] = pd.to_datetime(frame["study_date"].astype(str).str[:10], errors="coerce")
    frame["image_count"] = pd.to_numeric(frame["image_count"], errors="coerce")
    frame["file_size"] = pd.to_numeric(frame["file_size"], errors="coerce")
    return frame.reset_index(drop=True)


def select_dce_series(series: pd.DataFrame, *, patients: Iterable[str] | None = None,
                      annotated_series: Iterable[str] = ()) -> pd.DataFrame:
    """One pre-treatment study per patient and its DCE series (``pre``/``post``/``multiphase``).

    Study choice: the study holding a series that the TCGA radiologists annotated (``annotated_series``,
    from the reads file ``SERIES_UID``; reason ``annotated``), else the earliest dated study with at least one
    DCE series (``earliest_with_dce``).  TCGA-BRCA MRI is the diagnostic, pre-surgery examination; a later
    study of the same patient (12 of 91 have two) is treated as follow-up/biopsy and dropped.
    """
    frame = series.copy()
    if patients is not None:
        frame = frame[frame["patient_id"].isin(set(patients))]
    frame["dce_role"] = frame["series_description"].map(classify_series)
    annotated = set(map(str, annotated_series))
    frame["annotated"] = frame["series_uid"].isin(annotated)
    rows = []
    for patient_id, group in frame.groupby("patient_id", sort=True):
        dce = group[group["dce_role"].isin(DCE_ROLES)]
        studies_annotated = list(dict.fromkeys(group.loc[group["annotated"], "study_id"]))
        if studies_annotated:
            study, reason = studies_annotated[0], "annotated" if len(studies_annotated) == 1 else "annotated_first"
        elif not dce.empty:
            dates = dce.groupby("study_id")["study_date"].min().sort_values(kind="stable")
            study, reason = dates.index[0], "earliest_with_dce"
        else:
            continue
        chosen = dce[dce["study_id"] == study].copy()
        chosen["study_reason"] = reason
        rows.append(chosen)
    if not rows:
        return pd.DataFrame(columns=list(MANIFEST_COLUMNS))
    out = pd.concat(rows, ignore_index=True)
    out["site"] = out["patient_id"].map(site_of)
    out["series_number"] = pd.to_numeric(out["series_number"], errors="coerce")
    out = out.sort_values(["patient_id", "series_number", "series_uid"], kind="stable")
    return out[list(MANIFEST_COLUMNS)].reset_index(drop=True)


def read_annotated_series(reads_path: str | os.PathLike) -> list[str]:
    reads = pd.read_excel(reads_path)
    return sorted(set(reads["SERIES_UID"].dropna().astype(str).str.strip()))


def download_manifest_series(client: nbia.NbiaClient, manifest: pd.DataFrame, dest_root: str | os.PathLike, *,
                             max_series: int | None = None, overwrite: bool = False, stop_on_error: bool = False,
                             progress: Callable[[str], None] | None = None) -> pd.DataFrame:
    """Download the manifest's series with :func:`nbia.download_series` (atomic, resumable)."""
    rows = []
    selected = manifest if max_series is None else manifest.head(max_series)
    for index, item in enumerate(selected.itertuples(index=False), start=1):
        series = {"SeriesInstanceUID": item.series_uid, "StudyInstanceUID": item.study_id,
                  "PatientID": item.patient_id, "Modality": "MR", "SeriesDescription": item.series_description,
                  "ImageCount": "" if pd.isna(item.image_count) else int(item.image_count)}
        try:
            rows.append(nbia.download_series(client, series, dest_root, overwrite=overwrite))
        except Exception as error:  # noqa: BLE001 - recorded in the manifest
            if stop_on_error:
                raise
            rows.append({"study_uid": item.study_id, "series_uid": item.series_uid, "patient_id": item.patient_id,
                         "status": "failed", "error": repr(error)})
        if progress:
            progress(f"[{index}/{len(selected)}] {item.series_uid} {rows[-1]['status']}")
    frame = pd.DataFrame(rows)
    for column in nbia.MANIFEST_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    return frame[list(nbia.MANIFEST_COLUMNS)]


# =========================================================================== phase splitting
@dataclass
class PhaseGroup:
    files: list[str]
    time_s: float | None            # acquisition time (s after midnight) or trigger time (s), None if unknown
    time_source: str                # TemporalPositionIdentifier | TriggerTime | AcquisitionTime | ContentTime | InstanceNumber | single
    stack: int = 0                  # slab index for series stored as several separated slabs (bilateral sagittal)
    laterality: str = ""            # "L" / "R" from the slab's mean LPS x (patient left = +x), "" when one slab
    extra: dict = field(default_factory=dict)


def _dicom_time(value: Any) -> float | None:
    text = str(value or "").strip()
    if not text:
        return None
    match = re.match(r"^(\d{2})(\d{2})?(\d{2})?(\.\d+)?$", text.replace(":", ""))
    if not match:
        return None
    h, m, s, frac = match.groups()
    return int(h) * 3600 + int(m or 0) * 60 + int(s or 0) + float(frac or 0)


def _position(ds: Any) -> np.ndarray:
    return np.asarray([float(v) for v in ds.ImagePositionPatient], dtype=np.float64)


def _normal(ds: Any) -> np.ndarray:
    iop = np.asarray([float(v) for v in ds.ImageOrientationPatient], dtype=np.float64)
    return np.cross(iop[:3], iop[3:])


def _split_by(headers: list[tuple[str, Any]], key: Callable[[Any], Any]) -> dict[Any, list[tuple[str, Any]]]:
    groups: dict[Any, list[tuple[str, Any]]] = {}
    for item in headers:
        groups.setdefault(key(item[1]), []).append(item)
    return groups


def _unique_positions(items: list[tuple[str, Any]]) -> bool:
    positions = {tuple(np.round(_position(ds), 2)) for _, ds in items}
    return len(positions) == len(items)


def group_phases(headers: Sequence[tuple[str, Any]], *, gap_factor: float = 3.0) -> list[PhaseGroup]:
    """Split one DCE series (file path, pydicom header) into contrast phases and slabs.

    Phase key, first that separates the files into groups whose slice positions are unique:

    1. ``TemporalPositionIdentifier`` (0020,0100) with more than one value (GE VIBRANT multiphase);
    2. ``TriggerTime`` (0018,1060) with more than one value;
    3. ``AcquisitionTime`` (0008,0032), then ``ContentTime`` (0008,0033);
    4. ``InstanceNumber`` order cut into ``n_files / n_positions`` equal chunks (last resort, checked);
    5. one group when every slice position occurs once.

    Groups are ordered by time (earliest first; temporal position when no time).  Within a group, a gap along
    the slice normal larger than ``gap_factor`` x the median step splits it into slabs (bilateral sagittal
    acquisitions store left and right breast in one series); slab laterality comes from the mean LPS x.
    """
    items = [(str(p), ds) for p, ds in headers]
    if not items:
        return []
    groups: list[tuple[list[tuple[str, Any]], float | None, str]] = []
    if _unique_positions(items):
        groups = [(items, _first_time(items), "single")]
    else:
        for tag, cast in (("TemporalPositionIdentifier", int), ("TriggerTime", float),
                          ("AcquisitionTime", _dicom_time), ("ContentTime", _dicom_time)):
            values = [getattr(ds, tag, None) for _, ds in items]
            if any(v in (None, "") for v in values):
                continue
            try:
                split = _split_by(items, lambda ds, t=tag, c=cast: c(getattr(ds, t)))
            except (TypeError, ValueError):
                continue
            if len(split) > 1 and all(_unique_positions(g) for g in split.values()):
                ordered = sorted(split.items(), key=lambda kv: kv[0])
                if tag in ("TemporalPositionIdentifier",):
                    groups = [(g, _first_time(g), tag) for _, g in ordered]
                elif tag == "TriggerTime":
                    groups = [(g, float(k) / 1000.0, tag) for k, g in ordered]
                else:
                    groups = [(g, float(k), tag) for k, g in ordered]
                break
        if not groups:
            positions = {tuple(np.round(_position(ds), 2)) for _, ds in items}
            n_phases, remainder = divmod(len(items), len(positions))
            by_instance = sorted(items, key=lambda it: int(getattr(it[1], "InstanceNumber", 0) or 0))
            chunks = [by_instance[k * len(positions):(k + 1) * len(positions)] for k in range(n_phases)]
            if remainder or not all(_unique_positions(c) for c in chunks):
                raise ValueError("cannot separate phases: no temporal tag splits the files and instance order "
                                 "does not give equal chunks of unique positions")
            groups = [(c, _first_time(c), "InstanceNumber") for c in chunks]
    result: list[PhaseGroup] = []
    for files, time_s, source in groups:
        for stack, (slab, laterality) in enumerate(_split_slabs(files, gap_factor)):
            result.append(PhaseGroup(files=[p for p, _ in slab], time_s=time_s, time_source=source, stack=stack,
                                     laterality=laterality))
    return result


def _first_time(items: list[tuple[str, Any]]) -> float | None:
    for tag in ("AcquisitionTime", "ContentTime"):
        times = [_dicom_time(getattr(ds, tag, None)) for _, ds in items]
        times = [t for t in times if t is not None]
        if times:
            return float(min(times))
    return None


def _split_slabs(items: list[tuple[str, Any]], gap_factor: float) -> list[tuple[list[tuple[str, Any]], str]]:
    if len(items) < 3:
        return [(items, "")]
    normal = _normal(items[0][1])
    distance = np.asarray([_position(ds) @ normal for _, ds in items])
    order = np.argsort(distance, kind="stable")
    steps = np.diff(distance[order])
    median = float(np.median(steps)) if len(steps) else 0.0
    cuts = [i + 1 for i, s in enumerate(steps) if median > 0 and s > gap_factor * median]
    if not cuts:
        return [(items, _side(items) if _plane(normal) == "sagittal" else "")]
    bounds = [0, *cuts, len(items)]
    slabs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        slab = [items[i] for i in order[a:b]]
        slabs.append((slab, _side(slab)))
    return slabs


def _side(items: list[tuple[str, Any]]) -> str:
    """``L``/``R`` from the mean LPS x of the slices (DICOM +x points to the patient's left)."""
    x = float(np.mean([_position(ds)[0] for _, ds in items]))
    return "L" if x > 0 else "R"


def phase_key(series_uid: str, series_phase: int, n_series_phases: int, stack: int, n_stacks: int) -> str:
    key = str(series_uid)
    if n_series_phases > 1:
        key += f".p{series_phase}"
    if n_stacks > 1:
        key += f".s{stack}"
    return key


def _plane(normal: Sequence[float]) -> str:
    axis = int(np.argmax(np.abs(np.asarray(normal, dtype=float))))
    return ("sagittal", "coronal", "axial")[axis]


def _link_or_copy(source: str, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def convert_series_phases(series_dir: str | os.PathLike, item: Mapping[str, Any], output_root: str | os.PathLike, *,
                          backend: str = "nibabel", overwrite: bool = False) -> list[dict[str, Any]]:
    """Split one downloaded DCE series into phases/slabs and convert each with ``dicom_to_nifti``."""
    from mribreast.prepare import dicom_to_nifti as d2n

    series_dir, output_root = Path(series_dir), Path(output_root)
    series_uid = str(item["series_uid"])
    base = {"patient_id": item.get("patient_id", ""), "study_id": item.get("study_id", ""), "series_uid": series_uid,
            "series_description": item.get("series_description", ""), "dce_role": item.get("dce_role", "")}
    headers = [(str(p), ds) for p, ds in d2n._read_headers(series_dir)]
    if not headers:
        return [base | {"phase_key": series_uid, "status": "failed", "error": "no DICOM image files"}]
    uids = {str(ds.SeriesInstanceUID) for _, ds in headers}
    if uids != {series_uid}:
        return [base | {"phase_key": series_uid, "status": "uid_mismatch", "error": f"headers carry {sorted(uids)}"}]
    try:
        groups = group_phases(headers)
    except (ValueError, AttributeError) as error:
        return [base | {"phase_key": series_uid, "status": "phase_error", "error": str(error)}]
    times = sorted({(g.time_s if g.time_s is not None else float("inf"), i) for i, g in enumerate(groups)})
    phase_index: dict[float | None, int] = {}
    for _, i in times:
        phase_index.setdefault(groups[i].time_s if groups[i].time_s is not None else i, len(phase_index))
    n_phases = len(phase_index)
    n_stacks = max(g.stack for g in groups) + 1
    rows = []
    staging = output_root / "_staging"            # short names: Windows paths are limited to 260 characters
    for i, group in enumerate(groups):
        series_phase = phase_index[group.time_s if group.time_s is not None else i]
        key = phase_key(series_uid, series_phase, n_phases, group.stack, n_stacks)
        row = base | {"phase_key": key, "series_phase": series_phase, "n_series_phases": n_phases,
                      "stack": group.stack, "laterality": group.laterality, "files": len(group.files),
                      "time_s": group.time_s, "time_source": group.time_source}
        target = output_root / f"{key}.nii.gz"
        if target.exists() and not overwrite:
            rows.append(row | {"status": "skipped_existing", "error": ""})
            continue
        try:
            if key == series_uid:
                report = d2n.convert_series(series_dir, series_uid, output_root, backend=backend, overwrite=overwrite)
            else:
                staging.mkdir(parents=True, exist_ok=True)
                stage = Path(tempfile.mkdtemp(prefix="p", dir=staging))
                try:
                    report = _convert_group(d2n, group, stage, series_uid, target, backend)
                    sidecar = stage / "o" / d2n.SIDE_CAR_DIR / f"{series_uid}.json"
                    if sidecar.exists():
                        info = json.loads(sidecar.read_text(encoding="utf-8"))
                        info.update(phase_key=key, series_phase=series_phase, stack=group.stack,
                                    laterality=group.laterality, time_s=group.time_s, time_source=group.time_source)
                        (output_root / d2n.SIDE_CAR_DIR).mkdir(parents=True, exist_ok=True)
                        (output_root / d2n.SIDE_CAR_DIR / f"{key}.json").write_text(
                            json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                finally:
                    shutil.rmtree(stage, ignore_errors=True)
            normal = _normal(dict(headers)[group.files[0]])
            rows.append(row | {"status": "converted", "error": "", "shape": report.get("shape", ""),
                               "spacing": report.get("spacing", ""), "orientation": report.get("orientation", ""),
                               "plane": _plane(normal)})
        except d2n.ConversionError as error:
            rows.append(row | {"status": type(error).__name__, "error": str(error)})
    if staging.exists() and not any(staging.iterdir()):
        staging.rmdir()
    return rows


def _convert_group(d2n: Any, group: PhaseGroup, stage: Path, series_uid: str, target: Path,
                   backend: str) -> dict[str, Any]:
    """Link the group's files into ``stage/i``, convert into ``stage/o`` and publish ``target`` atomically."""
    stage_in, stage_out = stage / "i", stage / "o"
    stage_in.mkdir()
    for k, source in enumerate(group.files):
        _link_or_copy(source, stage_in / f"{k:05d}.dcm")
    report = d2n.convert_series(stage_in, series_uid, stage_out, backend=backend, overwrite=True)
    os.replace(stage_out / f"{series_uid}.nii.gz", target)
    return report


def convert_manifest(download_root: str | os.PathLike, manifest: pd.DataFrame, output_root: str | os.PathLike, *,
                     backend: str = "nibabel", overwrite: bool = False,
                     progress: Callable[[str], None] | None = None) -> pd.DataFrame:
    """Convert every downloaded manifest series (``<download_root>/<SeriesInstanceUID>/``) -> phase table."""
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(manifest.to_dict("records"), start=1):
        series_dir = Path(download_root) / str(item["series_uid"])
        if not nbia.is_complete(series_dir):
            rows.append({k: item.get(k, "") for k in ("patient_id", "study_id", "series_uid", "series_description",
                                                      "dce_role")} | {"phase_key": item["series_uid"],
                                                                      "status": "not_downloaded", "error": ""})
            continue
        rows.extend(convert_series_phases(series_dir, item, output_root, backend=backend, overwrite=overwrite))
        if progress:
            progress(f"[{index}/{len(manifest)}] {item['series_uid']}")
    frame = pd.DataFrame(rows)
    for column in PHASE_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    return frame[list(PHASE_COLUMNS)]


# =========================================================================== study table
def order_study_phases(phases: pd.DataFrame, *, laterality: Mapping[str, str] | None = None) -> pd.DataFrame:
    """Choose one DCE geometry per study, order its phases pre -> post and assign ``phase_index``.

    Per study: keep converted phases; drop phases of the other breast when ``laterality`` maps the patient to
    ``L``/``R`` (sagittal unilateral acquisitions); group the rest by geometry (shape, orientation, side) and keep
    the group that contains a ``pre`` or ``multiphase``/``unnamed`` phase and has the most phases (e.g. BH: the
    axial ``Ax Vibrant MULTIPHASE`` wins over the delayed sagittal ``Sag Vibrant +C``).  Inside the group a
    dedicated ``pre`` series goes first, the rest follows by acquisition time.  ``study_status``: ``ok``,
    ``missing_pre_contrast`` (only ``post`` series), ``insufficient_phases`` (< 2), ``no_time`` (phases of
    different series without acquisition times, order unknown).
    """
    ok = phases[phases["status"].isin(["converted", "skipped_existing"])].copy()
    for column in PHASE_COLUMNS:
        if column not in ok.columns:
            ok[column] = ""
    ok["time_sort"] = pd.to_numeric(ok["time_s"], errors="coerce")
    ok["laterality"] = ok["laterality"].fillna("").astype(str)
    out = []
    for (patient_id, study_id), group in ok.groupby(["patient_id", "study_id"], sort=True):
        side = (laterality or {}).get(patient_id, "")
        if side:
            lateral = group[group["laterality"].isin(["", side])]
            group = lateral if not lateral.empty else group
        group = group.assign(
            role_rank=group["dce_role"].map({"pre": 0, "multiphase": 1, "unnamed": 1, "post": 2}).fillna(3),
            geometry=group["shape"].astype(str) + "|" + group["orientation"].astype(str) + "|" + group["laterality"])
        best = max((g for _, g in group.groupby("geometry", sort=True)),
                   key=lambda g: (bool((g["role_rank"] <= 1).any()), len(g)))
        dropped = len(group) - len(best)
        pre = best[best["role_rank"] == 0].sort_values(["time_sort", "series_uid"], kind="stable").head(1)
        rest = best.drop(index=pre.index).sort_values(["time_sort", "series_uid", "series_phase"], kind="stable",
                                                      na_position="last")
        ordered = pd.concat([pre, rest])
        status = "ok"
        if ordered["role_rank"].min() >= 2:
            status = "missing_pre_contrast"
        elif len(ordered) < 2:
            status = "insufficient_phases"
        elif ordered["series_uid"].nunique() > 1 and ordered["time_sort"].isna().any():
            status = "no_time"
        ordered = ordered.assign(phase_index=range(len(ordered)), study_status=status, dropped_phases=dropped)
        out.append(ordered.drop(columns=["time_sort", "role_rank", "geometry"]))
    if not out:
        return pd.DataFrame(columns=[*PHASE_COLUMNS, "phase_index", "study_status", "dropped_phases"])
    return pd.concat(out, ignore_index=True)


def build_study_table(ordered: pd.DataFrame, series: pd.DataFrame | None = None) -> pd.DataFrame:
    """Duke-style study table: ``patient_id, study_id, series_uids`` (``|``-joined, pre -> post) + phase info."""
    rows = []
    info = series.drop_duplicates("series_uid").set_index("series_uid") if series is not None else None
    for (patient_id, study_id), group in ordered.groupby(["patient_id", "study_id"], sort=True):
        group = group.sort_values("phase_index")
        times = pd.to_numeric(group["time_s"], errors="coerce")
        rel = (times - times.iloc[0]).round(1) if times.notna().all() else pd.Series([np.nan] * len(group))
        row = {"patient_id": patient_id, "study_id": study_id, "series_uids": "|".join(group["phase_key"]),
               "n_phases": len(group), "phase_times_s": "|".join("" if pd.isna(v) else f"{v:g}" for v in rel),
               "phase_series_descriptions": "|".join(group["series_description"].astype(str)),
               "plane": "|".join(sorted(set(group["plane"].astype(str)))), "laterality":
                   "".join(sorted(set(group["laterality"].fillna("").astype(str)))) or "both_or_unknown",
               "shape": group["shape"].iloc[0], "spacing": group["spacing"].iloc[0], "site": site_of(patient_id),
               "study_status": group["study_status"].iloc[0], "dropped_phases": group["dropped_phases"].iloc[0]}
        if info is not None:
            first = group["series_uid"].iloc[0]
            if first in info.index:
                row.update(manufacturer=info.at[first, "manufacturer"], model=info.at[first, "model"])
        rows.append(row)
    return pd.DataFrame(rows)


def metadata_for_general_profile(ordered: pd.DataFrame) -> pd.DataFrame:
    """NBIA-style metadata (``Patient ID, Study Instance UID, Series Instance UID, Series Description, Phase Index``).

    ``Series Instance UID`` is the phase key (file ``<image_root>/<phase_key>.nii.gz``), so cohort profile
    ``general`` with ``phase_order=explicit`` reads TCGA studies like Duke ones.
    """
    keep = ordered[ordered["study_status"] == "ok"].sort_values(["patient_id", "study_id", "phase_index"])
    return pd.DataFrame({"Patient ID": keep["patient_id"].to_numpy(), "Study Instance UID": keep["study_id"].to_numpy(),
                         "Series Instance UID": keep["phase_key"].to_numpy(),
                         "Series Description": keep["series_description"].to_numpy(),
                         "Phase Index": keep["phase_index"].astype(int).to_numpy()})


# =========================================================================== analysis-result tables
_MISSING = {"", "nan", "[not available]", "[not evaluated]", "[unknown]", "[not applicable]", "[discrepancy]",
            "indeterminate", "equivocal", "not performed", "performed but not available", "[not reported]"}


def _clean(value: Any) -> str:
    text = "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value).strip()
    return "" if text.lower() in _MISSING else text


def _posneg(value: Any) -> float:
    text = _clean(value).lower()
    return 1.0 if text == "positive" else 0.0 if text == "negative" else np.nan


def her2_status(ihc_status: Any = None, ihc_score: Any = None, fish_status: Any = None) -> float:
    """ASCO/CAP-style HER2: FISH decides when present; IHC 3+ positive, 0/1+ negative; 2+ without FISH -> NaN."""
    fish = _posneg(fish_status)
    if not np.isnan(fish):
        return fish
    score = _clean(ihc_score).replace("+", "")
    if score in ("3",):
        return 1.0
    if score in ("0", "1"):
        return 0.0
    if score == "2":
        return np.nan
    status = _posneg(ihc_status)
    return status


def _node_positive(value: Any) -> float:
    text = _clean(value).upper().replace(" ", "")
    if not text or text.startswith("NX"):
        return np.nan
    if text.startswith("N0"):
        return 0.0                         # N0, N0(i-), N0(i+), N0(mol+) are node-negative in AJCC
    if re.match(r"^N[1-3]", text):
        return 1.0                         # includes N1mi (micrometastasis)
    return np.nan


def _t_stage_2plus(value: Any) -> float:
    text = _clean(value).upper()
    if not text or text.startswith("TX"):
        return np.nan
    match = re.match(r"^T([0-4])", text)
    return np.nan if not match else float(int(match.group(1)) >= 2)


def read_gdc_patient(path: str | os.PathLike) -> pd.DataFrame:
    """GDC BCR Biotab ``clinical_patient_brca`` (two extra header rows after the column names)."""
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    return frame.iloc[2:].reset_index(drop=True) if len(frame) > 2 and frame.iloc[0, 0].startswith("bcr_") \
        else frame


def build_label_table(assays: pd.DataFrame, clinical_wiki: pd.DataFrame | None = None,
                      gdc_patient: pd.DataFrame | None = None, patients: Iterable[str] | None = None) -> pd.DataFrame:
    """Patient-level labels named by the target ids of ``multi-target-design.md`` (NaN = not evaluable).

    Receptors: GDC ``*_status_by_ihc`` (+ ``her2_fish_status``) first, TCIA wiki clinical file as fallback.
    ``luminal_a`` is receptor-defined (HR+/HER2-) as in Duke; PAM50 is kept separately (``pam50``,
    ``pam50_luma``).  The research recurrence score (``research_rs``) is the UNC/Perou RNA-based
    re-implementation of the 21-gene algorithm on a different scale (capped at 100, 74 % "High"); it is **not**
    the clinical Oncotype DX RS and must not be thresholded at 18/25 as if it were (dataset doc §4.3).
    """
    a = assays.rename(columns={"CLID": "patient_id"}).copy()
    a["patient_id"] = a["patient_id"].astype(str).str.strip()
    out = pd.DataFrame({"patient_id": a["patient_id"]})
    out["pam50"] = a["Pam50.Call"].map(_clean).replace("", np.nan)
    out["pam50_luma"] = out["pam50"].map(lambda v: np.nan if pd.isna(v) else float(v == "LumA"))
    out["pam50_basal"] = out["pam50"].map(lambda v: np.nan if pd.isna(v) else float(v == "Basal"))
    out["research_rs"] = pd.to_numeric(a["GHI_RS Score"], errors="coerce")
    out["research_rs_group"] = a["GHI_RS_3Group"].map(_clean).replace("", np.nan)
    out["mammaprint_high"] = a["Mammaprint Predict.type"].map(
        lambda v: {"NKI70_Bad": 1.0, "NKI70_Good": 0.0}.get(_clean(v), np.nan))
    ror = [c for c in a.columns if c.startswith("ROR-P Group")]
    if ror:
        out["ror_p_group"] = a[ror[0]].map(_clean).replace("", np.nan)
    ids = set(out["patient_id"])
    if patients is not None:
        ids |= set(patients)
    base = pd.DataFrame({"patient_id": sorted(ids)})
    out = base.merge(out, on="patient_id", how="left")

    wiki = None
    if clinical_wiki is not None:
        wiki = clinical_wiki.rename(columns={"bcr_patient_barcode": "patient_id"}).drop_duplicates("patient_id")
        wiki = wiki.set_index("patient_id")
    gdc = None
    if gdc_patient is not None:
        gdc = gdc_patient.drop_duplicates("bcr_patient_barcode").set_index("bcr_patient_barcode")

    def pick(pid: str, gdc_col: str | None, wiki_col: str | None) -> Any:
        if gdc is not None and gdc_col in gdc.columns and pid in gdc.index and _clean(gdc.at[pid, gdc_col]):
            return gdc.at[pid, gdc_col]
        if wiki is not None and wiki_col in wiki.columns and pid in wiki.index and _clean(wiki.at[pid, wiki_col]):
            return wiki.at[pid, wiki_col]
        return ""

    rows = []
    for pid in out["patient_id"]:
        er = _posneg(pick(pid, "er_status_by_ihc", "breast_carcinoma_estrogen_receptor_status"))
        pr = _posneg(pick(pid, "pr_status_by_ihc", "breast_carcinoma_progesterone_receptor_status"))
        her2 = her2_status(pick(pid, "her2_status_by_ihc", None),
                           pick(pid, "her2_ihc_score", "her2_immunohistochemistry_level_result"),
                           pick(pid, "her2_fish_status", None))
        hr = 1.0 if (er == 1 or pr == 1) else 0.0 if (er == 0 and pr == 0) else np.nan
        tn = 0.0 if (er == 1 or pr == 1 or her2 == 1) else 1.0 if (er == 0 and pr == 0 and her2 == 0) else np.nan
        luminal_a = 1.0 if (hr == 1 and her2 == 0) else 0.0 if (hr == 0 or her2 == 1) else np.nan
        age = pd.to_numeric(pick(pid, "age_at_diagnosis", "age_at_initial_pathologic_diagnosis"), errors="coerce")
        meno = _clean(pick(pid, "menopause_status", "menopause_status")).lower()
        histology = _clean(pick(pid, "histological_type", "breast_cancer_optical_measurement_histologic_type")).lower()
        rows.append({
            "patient_id": pid, "site": site_of(pid), "er_pos": er, "pr_pos": pr, "hr_pos": hr, "her2_pos": her2,
            "tn": tn, "luminal_a": luminal_a,
            "node_pos": _node_positive(pick(pid, "ajcc_nodes_pathologic_pn", "ajcc_neoplasm_disease_lymph_node_stage")),
            "t_stage_2plus": _t_stage_2plus(pick(pid, "ajcc_tumor_pathologic_pt", "ajcc_tumor_stage_code")),
            "age_at_diagnosis": age, "age_ge50": np.nan if pd.isna(age) else float(age >= 50),
            "postmeno": 1.0 if meno.startswith("post") else 0.0 if meno.startswith(("pre", "peri")) else np.nan,
            "lobular": np.nan if not histology else float("lobular" in histology and "ductal" not in histology),
            "neoadjuvant_history": _clean(pick(pid, "history_neoadjuvant_treatment", "pretreatment_history")).lower(),
            "er_pos_her2_neg": np.nan if np.isnan(er) or np.isnan(her2) else float(er == 1 and her2 == 0),
        })
    labels = pd.DataFrame(rows)
    out = labels.merge(out, on="patient_id", how="left")
    rs = out["research_rs"]
    # rank-based research-RS targets inside ER+/HER2- (the Oncotype-eligible population); see doc §4.3
    eligible = out["er_pos_her2_neg"] == 1
    out["research_rs_top_tercile_erpos"] = np.nan
    if eligible.any():
        cut = rs[eligible].quantile(2 / 3)
        out.loc[eligible & rs.notna(), "research_rs_top_tercile_erpos"] = (rs[eligible & rs.notna()] > cut).astype(float)
    return out


def read_uchicago_features(path: str | os.PathLike) -> pd.DataFrame:
    """UChicago V2010 workstation phenotypes: ``patient_id, lesion, sequence`` + 36 ``uc_<code>`` columns."""
    frame = pd.read_excel(path)
    name_col = frame.columns[0]
    parsed = frame[name_col].astype(str).str.extract(r"^(TCGA-\w{2}-\w{4})(?:-S(\d+))?-(\d+)\.les$")
    out = pd.DataFrame({"patient_id": parsed[0], "dce_sequence": pd.to_numeric(parsed[1], errors="coerce").fillna(1)
                        .astype(int), "lesion": pd.to_numeric(parsed[2], errors="coerce").astype("Int64"),
                        "lesion_file": frame[name_col].astype(str)})
    for column in frame.columns[1:]:
        code = re.search(r"\(([A-Z]+\d*|SER)\)\s*$", str(column))
        key = code.group(1) if code else re.sub(r"\W+", "_", str(column)).strip("_")
        out[f"uc_{key}"] = pd.to_numeric(frame[column], errors="coerce")
    return out


def read_les(payload: bytes) -> tuple[tuple[int, int, int, int, int, int], np.ndarray]:
    """UChicago ``.les``: six little-endian uint16 (y0, x0, z0, y1, x1, z1; inclusive) + int8 mask.

    The mask is MATLAB column-major with shape ``(y, x, z)``; returned as a C-order ``(y, x, z)`` array.
    Coordinates are returned as stored (the base, 0 or 1, is not documented; see the dataset doc §5.4).
    """
    if len(payload) < 12:
        raise ValueError("truncated .les header")
    y0, x0, z0, y1, x1, z1 = (int(v) for v in np.frombuffer(payload[:12], "<u2"))
    shape = (y1 - y0 + 1, x1 - x0 + 1, z1 - z0 + 1)
    if min(shape) <= 0:
        raise ValueError(f"invalid .les extent {(y0, x0, z0, y1, x1, z1)}")
    mask = np.frombuffer(payload[12:], np.int8)
    if mask.size != int(np.prod(shape)):
        raise ValueError(f".les mask has {mask.size} voxels, header extent needs {int(np.prod(shape))}")
    return (y0, x0, z0, y1, x1, z1), mask.reshape(shape, order="F")


def read_lesion_boxes(zip_path: str | os.PathLike) -> pd.DataFrame:
    """One row per ``.les`` file: box (as stored), extent, voxel count of the mask."""
    rows = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".les"):
                continue
            name = Path(info.filename).name
            match = re.match(r"^(TCGA-\w{2}-\w{4})(?:-S(\d+))?-(\d+)\.les$", name)
            box, mask = read_les(archive.read(info))
            rows.append({"patient_id": match.group(1) if match else "", "dce_sequence": int(match.group(2) or 1)
                         if match else 1, "lesion": int(match.group(3)) if match else 0, "lesion_file": name,
                         "y0": box[0], "x0": box[1], "z0": box[2], "y1": box[3], "x1": box[4], "z1": box[5],
                         "mask_voxels": int((mask == 1).sum())})
    return pd.DataFrame(rows)


READ_FEATURES = ("EXTENT", "EXT_HETERO", "FIBROGLANDULAR", "BACKGROUND", "DOMINANT_FINDING", "BREAST_SIDE", "SHAPE",
                 "INTERNAL_ENHANCEMENT", "RIM_ENHANCEMENT", "MARGIN", "T2_SIGNAL_INTENSITY", "T2_PERITUMORAL_EDEMA",
                 "ASSOCIATED_NONMASS_ENHANCEMENT")


def reads_consensus(reads: pd.DataFrame) -> pd.DataFrame:
    """Per patient: majority vote over readers for categorical BI-RADS-style reads, median ``MEASUREMENTS``."""
    rows = []
    for patient_id, group in reads.groupby("PATIENT_ID", sort=True):
        row: dict[str, Any] = {"patient_id": str(patient_id).strip(), "n_readers": len(group),
                               "annotated_series_uid": group["SERIES_UID"].dropna().astype(str).mode().iloc[0]
                               if group["SERIES_UID"].notna().any() else ""}
        for column in READ_FEATURES:
            if column not in group.columns:
                continue
            values = group[column].dropna().astype(str).str.strip()
            counts = values.value_counts()
            row[f"read_{column.lower()}"] = counts.index[0] if len(counts) and counts.iloc[0] > len(values) / 2 \
                else (np.nan if not len(counts) else "no_majority")
        row["read_longest_diameter_mm"] = pd.to_numeric(group.get("MEASUREMENTS"), errors="coerce").median()
        rows.append(row)
    return pd.DataFrame(rows)


def build_tables(raw_dir: str | os.PathLike, out_dir: str | os.PathLike, *, gdc_patient_file: str | None = None,
                 phases_file: str | None = None, series: pd.DataFrame | None = None) -> dict[str, Path]:
    """Write the clean tables of the analysis result into ``out_dir`` (atomic CSV writes)."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    digest = series_frame(pd.read_excel(raw_dir / FILE_DIGEST, sheet_name="Metadata")) \
        if (raw_dir / FILE_DIGEST).exists() else None
    patients = sorted(set(digest["patient_id"])) if digest is not None else None
    assays = pd.read_excel(raw_dir / FILE_ASSAYS)
    wiki = pd.read_excel(raw_dir / FILE_CLINICAL) if (raw_dir / FILE_CLINICAL).exists() else None
    gdc = read_gdc_patient(gdc_patient_file) if gdc_patient_file else None
    written: dict[str, Path] = {}
    labels = build_label_table(assays, wiki, gdc, patients)
    if patients is not None:
        labels["in_analysis_mri"] = labels["patient_id"].isin(set(patients))
    written["labels"] = _write_csv(labels, out_dir / "tcga_labels.csv")
    if (raw_dir / FILE_FEATURES).exists():
        written["features"] = _write_csv(read_uchicago_features(raw_dir / FILE_FEATURES),
                                         out_dir / "tcga_uchicago_features.csv")
    if (raw_dir / FILE_LESIONS).exists():
        written["boxes"] = _write_csv(read_lesion_boxes(raw_dir / FILE_LESIONS), out_dir / "tcga_lesion_boxes.csv")
    if (raw_dir / FILE_READS).exists():
        written["reads"] = _write_csv(reads_consensus(pd.read_excel(raw_dir / FILE_READS)),
                                      out_dir / "tcga_reads_consensus.csv")
    if phases_file:
        phases = pd.read_csv(phases_file, dtype={"series_uid": str, "study_id": str, "patient_id": str,
                                                 "phase_key": str, "laterality": str})
        side = {}
        if (raw_dir / FILE_READS).exists():
            consensus = reads_consensus(pd.read_excel(raw_dir / FILE_READS))
            if "read_breast_side" in consensus.columns:
                side = {pid: {"Left": "L", "Right": "R"}.get(str(v), "")
                        for pid, v in zip(consensus["patient_id"], consensus["read_breast_side"])}
        ordered = order_study_phases(phases, laterality=side)
        written["study_table"] = _write_csv(build_study_table(ordered, series if series is not None else digest),
                                            out_dir / "tcga_study_table.csv")
        written["metadata"] = _write_csv(metadata_for_general_profile(ordered), out_dir / "tcga_metadata_general.csv")
    return written


def _write_csv(frame: pd.DataFrame, path: Path) -> Path:
    return nbia.write_manifest(frame, path)


# =========================================================================== provenance
def file_manifest_rows(paths: Iterable[tuple[Path, str]], licence: str = LICENCE,
                       when: str | None = None) -> pd.DataFrame:
    """``file, source_url, licence, sha256, bytes, download_date`` for downloaded files."""
    import hashlib

    def sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()

    rows = []
    for path, url in paths:
        path = Path(path)
        rows.append({"file": path.as_posix(), "source_url": url, "licence": licence, "sha256": sha256_file(path),
                     "bytes": path.stat().st_size, "download_date": when or date.today().isoformat()})
    return pd.DataFrame(rows)


# =========================================================================== CLI
def shard_rows(frame: pd.DataFrame, shard: str | None) -> pd.DataFrame:
    """Rows ``i`` with ``i % n == k`` for ``shard = "k/n"`` (Slurm array task ``k`` of ``n``)."""
    if not shard:
        return frame
    k, n = (int(v) for v in str(shard).split("/"))
    if n <= 0 or not 0 <= k < n:
        raise ValueError(f"shard must be k/n with 0 <= k < n, got {shard!r}")
    return frame.iloc[[i for i in range(len(frame)) if i % n == k]]


def _read_manifest(path: str | os.PathLike) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"series_uid": str, "study_id": str, "patient_id": str})


def _manifest(args: argparse.Namespace) -> int:
    if args.digest:
        series = series_frame(pd.read_excel(args.digest, sheet_name="Metadata"))
    else:  # pragma: no cover - network
        series = series_frame(TcgaNbiaClient(base_url=args.base_url).list_series(COLLECTION))
    patients = None
    if args.patients:
        patients = set(pd.read_csv(args.patients, dtype=str)["patient_id"].str.strip())
    elif args.digest:
        patients = set(series["patient_id"])
    if args.limit and patients is not None:
        patients = set(sorted(patients)[:args.limit])
    elif args.limit:
        patients = set(sorted(set(series["patient_id"]))[:args.limit])
    annotated = read_annotated_series(args.reads) if args.reads else []
    manifest = select_dce_series(series, patients=patients, annotated_series=annotated)
    nbia.write_manifest(manifest, args.output)
    gb = manifest["file_size"].sum() / 1e9
    print(json.dumps({"output": str(args.output), "patients": int(manifest["patient_id"].nunique()),
                      "studies": int(manifest["study_id"].nunique()), "series": len(manifest),
                      "images": int(manifest["image_count"].sum()), "gigabytes": round(float(gb), 2),
                      "roles": {str(k): int(v) for k, v in manifest["dce_role"].value_counts().items()}}, indent=2))
    return 0


def _download(args: argparse.Namespace) -> int:  # pragma: no cover - network
    manifest = shard_rows(_read_manifest(args.manifest), args.shard)
    if args.dry_run:
        print(f"{len(manifest)} series, {manifest['file_size'].sum() / 1e9:.2f} GB -> {args.dest}")
        return 0
    client = TcgaNbiaClient(base_url=args.base_url)
    report = download_manifest_series(client, manifest, args.dest, max_series=args.max_series,
                                      overwrite=args.overwrite, progress=print)
    suffix = "" if not args.shard else "." + args.shard.replace("/", "of")
    nbia.write_manifest(report, Path(args.dest) / f"download_manifest{suffix}.csv")
    print(report["status"].value_counts().to_string())
    return int((report["status"] == "failed").any())


def _convert(args: argparse.Namespace) -> int:
    manifest = shard_rows(_read_manifest(args.manifest), args.shard)
    phases = convert_manifest(args.download_root, manifest, args.output_root, backend=args.backend,
                              overwrite=args.overwrite, progress=print)
    default = Path(args.output_root) / "_phases" / (
        "tcga_phases.csv" if not args.shard else f"tcga_phases.{args.shard.replace('/', 'of')}.csv")
    path = nbia.write_manifest(phases, args.phases or default)
    print(f"{path}: " + json.dumps({str(k): int(v) for k, v in phases["status"].value_counts().items()}))
    failed = ~phases["status"].isin(["converted", "skipped_existing", "not_downloaded"])
    return int(failed.any())


def _tables(args: argparse.Namespace) -> int:
    phases_file = None
    if args.phases:
        frames = [pd.read_csv(p, dtype={"series_uid": str, "study_id": str, "patient_id": str, "phase_key": str})
                  for p in args.phases]
        merged = pd.concat(frames, ignore_index=True).drop_duplicates("phase_key", keep="last")
        phases_file = nbia.write_manifest(merged, Path(args.output_dir) / "tcga_phases.csv")
    written = build_tables(args.raw_dir, args.output_dir, gdc_patient_file=args.gdc_patient, phases_file=phases_file)
    print(json.dumps({k: str(v) for k, v in written.items()}, indent=2))
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("tcga-breast-manifest", help="TCGA-BRCA DCE series of the radiogenomics patients -> CSV")
    p.add_argument("--digest", help="analysis-result NBIA digest xlsx (offline); default: NBIA REST listing")
    p.add_argument("--reads", help="tcga-breast-radiologist-reads.xls (annotated series pick the study)")
    p.add_argument("--patients", help="CSV with patient_id restricting the cohort")
    p.add_argument("--limit", type=int, default=0, help="first N patients only (smoke runs)")
    p.add_argument("--output", required=True)
    p.add_argument("--base_url", default=nbia.DEFAULT_BASE_URL)
    p.set_defaults(func=_manifest)

    p = sub.add_parser("tcga-breast-download", help="download the manifest's series (atomic, resumable)")
    p.add_argument("--manifest", required=True)
    p.add_argument("--dest", required=True)
    p.add_argument("--shard", help="k/n: only manifest rows i with i %% n == k (Slurm array)")
    p.add_argument("--max_series", type=int)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--base_url", default=nbia.DEFAULT_BASE_URL)
    p.set_defaults(func=_download)

    p = sub.add_parser("tcga-breast-convert", help="split DCE series into phases and convert to NIfTI")
    p.add_argument("--manifest", required=True)
    p.add_argument("--download_root", required=True)
    p.add_argument("--output_root", required=True)
    p.add_argument("--shard", help="k/n: only manifest rows i with i %% n == k (Slurm array)")
    p.add_argument("--phases", help="phase table CSV (default <output_root>/_phases/tcga_phases[.<k>of<n>].csv)")
    p.add_argument("--backend", default="nibabel", choices=("nibabel", "sitk"))
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=_convert)

    p = sub.add_parser("tcga-breast-tables", help="labels, UChicago features, boxes, reads, study table")
    p.add_argument("--raw_dir", required=True, help="folder with the analysis-result files")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--gdc_patient", help=f"GDC open-access {GDC_PATIENT_FILE}")
    p.add_argument("--phases", nargs="+", help="phase tables from tcga-breast-convert (adds study table + metadata)")
    p.set_defaults(func=_tables)


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone entry (``python -m mribreast.prepare.tcga_breast <command>``) until ``prepare/cli.py`` wires it."""
    parser = argparse.ArgumentParser(prog="python -m mribreast.prepare.tcga_breast", description=__doc__.split("\n")[0])
    add_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
