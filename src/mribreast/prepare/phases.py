"""Pre-specified DCE phase selection by acquisition time, and the per-study phase records of the pooled cohort.

Rule (docs/research/pooled-design.md section 2.3 item 2; docs/imaging.md "Phase selection for pooled runs"):

* **time-based (primary).** Times are seconds relative to the pre-contrast phase (phase 0, t = 0).
  *pre* = phase 0. *early post* = the post-contrast phase whose time lies in 120-180 s, nearest to the window
  centre (150 s; ties: the earlier phase); if no post phase lies in the window, the first post phase.
  *late post* = among the post phases after the early one, the one in 450-600 s nearest to 525 s; if none lies
  in the window, the last post phase. With only one post phase, late = early (``late_rule=same_as_early``).
* **index-based (fallback, pre-specified sensitivity analysis).** Phases 0, 1, 2 (late = 1 with only two phases).
* Time-based selection is used whenever the study has valid times (one per phase, strictly increasing);
  otherwise the index-based selection is primary and ``time_status`` says why. Both are recorded per study.

``late`` is chosen *after* ``early`` so that the two post-contrast channels are never the same phase when the study
has a second post phase (a first post inside the late window would otherwise be both early and late).

Phase records (``pooled-phases``) are one row per usable study with the phases in acquisition order, the times and
both selections; ``phase_audit.csv`` lists every candidate study with its inclusion status. The module is pure (no
I/O at import time); file readers are only called by the command.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

RULE_VERSION = "pooled-phases-v1"
EARLY_WINDOW_S = (120.0, 180.0)
LATE_WINDOW_S = (450.0, 600.0)
INDEX_FALLBACK = (0, 1, 2)
DAY_S = 86400.0
TIME_TAGS = ("AcquisitionTime", "ContentTime", "SeriesTime")   # series start: earliest value of the first tag present
SOURCES = ("mama_mia", "tcga_breast", "duke")

RECORD_COLUMNS = (
    "patient_id", "study_id", "collection", "source", "plane", "image_root", "series_uids", "n_phases",
    "phase_times_s", "time_source", "time_status", "primary_rule", "pre_series", "early_series", "late_series",
    "time_phases", "time_series", "time_early_s", "time_late_s", "early_rule", "late_rule", "index_phases",
    "index_series", "rules_agree", "rule_version")
AUDIT_COLUMNS = ("patient_id", "study_id", "collection", "source", "status", "reason")


class IncompleteCohort(RuntimeError):
    """Selected studies were never processed: no phase records are published (``prepare/completeness.py``)."""


class PhaseError(ValueError):
    """Invalid input to the phase records (missing file, duplicate patient across sources, ...)."""


# =========================================================================== times
def parse_times(value: Any) -> list[float] | None:
    """Acquisition times from a list, a MAMA-MIA string (``"[0, 132, 223]"``) or ``|``-joined text.

    Returns ``None`` when unknown (empty, NaN, unparseable, or any element missing)."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (list, tuple)):
        items = list(value)
    else:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "[]"}:
            return None
        if text.startswith("["):
            try:
                items = list(ast.literal_eval(text))
            except (ValueError, SyntaxError):
                return None
        else:
            items = [part.strip() for part in re.split(r"[|;,]", text)]
    out: list[float] = []
    for item in items:
        try:
            number = float(item)
        except (TypeError, ValueError):
            return None
        if math.isnan(number):
            return None
        out.append(number)
    return out or None


def dicom_time_seconds(value: Any) -> float | None:
    """DICOM TM (``HHMMSS.ffffff``, also ``HH:MM:SS``) -> seconds after midnight; ``None`` when unreadable."""
    text = str(value or "").strip().replace(":", "")
    match = re.fullmatch(r"(\d{2})(\d{2})?(\d{2})?(\.\d+)?", text)
    if not match:
        return None
    hours, minutes, seconds = (int(g) if g else 0 for g in match.groups()[:3])
    if hours > 23 or minutes > 59 or seconds > 60:
        return None
    return hours * 3600.0 + minutes * 60.0 + seconds + (float(match.group(4)) if match.group(4) else 0.0)


def series_start_time(headers: Iterable[Any]) -> tuple[float | None, str]:
    """Earliest time of a series from its DICOM headers: the first of :data:`TIME_TAGS` that any file carries."""
    datasets = [h[1] if isinstance(h, tuple) else h for h in headers]
    for tag in TIME_TAGS:
        times = [t for t in (dicom_time_seconds(getattr(ds, tag, None)) for ds in datasets) if t is not None]
        if times:
            return float(min(times)), tag
    return None, ""


def relative_times(times: Sequence[float]) -> list[float]:
    """Seconds after the first (pre-contrast) phase; a clock time before the pre's is taken as after midnight."""
    first = float(times[0])
    out = []
    for value in times:
        delta = float(value) - first
        out.append(delta + DAY_S if delta < 0 else delta)
    return out


# =========================================================================== selection
@dataclass(frozen=True)
class PhaseSelection:
    """Both selections for one study (phase indices into the acquisition-ordered phases)."""

    n_phases: int
    time_status: str                  # ok | missing | length_mismatch | not_increasing | insufficient_phases
    time_phases: tuple[int, ...]      # (pre, early, late) or () when the time rule is not applicable
    early_rule: str                   # window | first_post | ''
    late_rule: str                    # window | last_post | same_as_early | ''
    index_phases: tuple[int, ...]     # (0, 1, 2) / (0, 1, 1) / ()
    times_s: tuple[float, ...]        # relative times (empty when unknown)

    @property
    def primary_rule(self) -> str:
        if self.time_phases:
            return "time"
        return "index" if self.index_phases else "none"

    @property
    def selected(self) -> tuple[int, ...]:
        return self.time_phases or self.index_phases

    @property
    def usable(self) -> bool:
        return bool(self.selected)


def _nearest_in_window(candidates: Sequence[int], times: Sequence[float], window: tuple[float, float]) -> int | None:
    low, high = window
    centre = (low + high) / 2.0
    inside = [k for k in candidates if low <= times[k] <= high]
    if not inside:
        return None
    return min(inside, key=lambda k: (abs(times[k] - centre), k))


def index_selection(n_phases: int) -> tuple[int, ...]:
    """Pre-specified fallback: phases 0, 1, 2 (late = 1 when the study has only two phases)."""
    if n_phases < 2:
        return ()
    return (0, 1, min(INDEX_FALLBACK[2], n_phases - 1))


def select_phases(times: Sequence[float] | None, n_phases: int, *, early_window: tuple[float, float] = EARLY_WINDOW_S,
                  late_window: tuple[float, float] = LATE_WINDOW_S) -> PhaseSelection:
    """Time-based (primary) and index-based (fallback) phase selection for one study.

    ``times`` are per-phase acquisition times in phase order (absolute or relative; made relative to phase 0)."""
    index = index_selection(n_phases)
    empty = dict(n_phases=n_phases, time_phases=(), early_rule="", late_rule="", index_phases=index, times_s=())
    if n_phases < 2:
        return PhaseSelection(time_status="insufficient_phases", **empty)
    if times is None:
        return PhaseSelection(time_status="missing", **empty)
    if len(times) != n_phases:
        return PhaseSelection(time_status="length_mismatch", **empty)
    rel = relative_times(times)
    if any(b <= a for a, b in zip(rel, rel[1:])):
        return PhaseSelection(time_status="not_increasing", **{**empty, "times_s": tuple(rel)})
    posts = list(range(1, n_phases))
    early = _nearest_in_window(posts, rel, early_window)
    early_rule = "window"
    if early is None:
        early, early_rule = posts[0], "first_post"
    after = [k for k in posts if k > early]
    late = _nearest_in_window(after, rel, late_window)
    late_rule = "window"
    if late is None:
        late, late_rule = (after[-1], "last_post") if after else (early, "same_as_early")
    return PhaseSelection(n_phases=n_phases, time_status="ok", time_phases=(0, early, late), early_rule=early_rule,
                          late_rule=late_rule, index_phases=index, times_s=tuple(rel))


# =========================================================================== records
def _fmt(value: float) -> str:
    return f"{value:g}"


def phase_record(*, patient_id: str, study_id: str, collection: str, source: str, series: Sequence[str],
                 times: Sequence[float] | None, time_source: str, plane: str = "", image_root: str = "") -> dict[str, Any]:
    """One row of ``phase_records.csv`` (:data:`RECORD_COLUMNS`)."""
    sel = select_phases(times, len(series))
    pick = lambda phases: "|".join(series[k] for k in phases)  # noqa: E731
    primary = sel.selected
    return {
        "patient_id": patient_id, "study_id": study_id, "collection": collection, "source": source, "plane": plane,
        "image_root": image_root, "series_uids": "|".join(series), "n_phases": len(series),
        "phase_times_s": "|".join(_fmt(t) for t in sel.times_s), "time_source": time_source if times else "",
        "time_status": sel.time_status, "primary_rule": sel.primary_rule,
        "pre_series": series[primary[0]] if primary else "", "early_series": series[primary[1]] if primary else "",
        "late_series": series[primary[2]] if primary else "",
        "time_phases": "|".join(map(str, sel.time_phases)), "time_series": pick(sel.time_phases),
        "time_early_s": _fmt(sel.times_s[sel.time_phases[1]]) if sel.time_phases else "",
        "time_late_s": _fmt(sel.times_s[sel.time_phases[2]]) if sel.time_phases else "",
        "early_rule": sel.early_rule, "late_rule": sel.late_rule,
        "index_phases": "|".join(map(str, sel.index_phases)), "index_series": pick(sel.index_phases),
        "rules_agree": "" if not sel.time_phases else str(int(sel.time_phases == sel.index_phases)),
        "rule_version": RULE_VERSION,
    }


def _split(value: Any) -> list[str]:
    return [part for part in str(value or "").split("|") if part and part != "nan"]


def _audit(patient_id: str, study_id: str, collection: str, source: str, status: str, reason: str = "") -> dict:
    return {"patient_id": patient_id, "study_id": study_id, "collection": collection, "source": source,
            "status": status, "reason": reason}


def mama_mia_records(study_table: pd.DataFrame, info: pd.DataFrame, image_root: str | os.PathLike = ""
                     ) -> tuple[list[dict], list[dict]]:
    """Records of MAMA-MIA studies converted by ``mama-mia-convert`` (``study_table.csv``) with the
    ``acquisition_times`` and ``view`` of the clinical/imaging table. DUKE rows are refused (our own Duke NIfTI is
    the only Duke image source: one canonical image source per patient)."""
    from mribreast.prepare import mama_mia

    table = info.copy()
    table["patient_id"] = table["patient_id"].astype(str).str.strip()
    by_case = table.set_index("patient_id").to_dict("index")
    records, audit = [], []
    for row in study_table.astype(str).to_dict("records"):
        case = row["case_id"]
        collection = row.get("collection") or mama_mia.collection_of(case)
        if collection.upper() == "DUKE":
            audit.append(_audit(row["patient_id"], row["study_id"], collection, "mama_mia", "excluded",
                                "duke_images_from_mama_mia (Duke images come from our own Duke NIfTI)"))
            continue
        item = by_case.get(case, {})
        series = _split(row["series_uids"])
        record = phase_record(patient_id=row["patient_id"], study_id=row["study_id"], collection=collection,
                              source="mama_mia", series=series, times=parse_times(item.get("acquisition_times")),
                              time_source="mama_mia_table", plane=str(item.get("view", "") or "").strip().lower(),
                              image_root=str(image_root))
        _keep(record, records, audit)
    return records, audit


def tcga_records(cohort: pd.DataFrame, study_table: pd.DataFrame | None, image_root: str | os.PathLike = ""
                 ) -> tuple[list[dict], list[dict]]:
    """Records of the TCGA studies in ``cohort.csv`` (phase keys pre first); times and plane from
    ``tables/tcga_study_table.csv`` (``phase_times_s`` relative to the pre phase, from the DICOM headers)."""
    info = {} if study_table is None else {r["study_id"]: r for r in study_table.astype(str).to_dict("records")}
    records, audit = [], []
    for row in cohort.astype(str).to_dict("records"):
        st = info.get(row["study_id"], {})
        series = _split(row["series_uids"])
        times = parse_times(st.get("phase_times_s")) if _split(st.get("series_uids")) == series else None
        record = phase_record(patient_id=row["patient_id"], study_id=row["study_id"],
                              collection=row.get("collection") or "TCGA-BRCA", source="tcga_breast", series=series,
                              times=times, time_source="dicom_headers", plane=str(st.get("plane", "") or ""),
                              image_root=str(image_root))
        _keep(record, records, audit)
    return records, audit


def sidecar_time(image_root: str | os.PathLike, series_uid: str) -> float | None:
    """``acquisition_time_s`` of a Duke series from its converter sidecar (``_conversion/<uid>.json``)."""
    from mribreast.prepare.dicom_to_nifti import SIDE_CAR_DIR

    path = Path(image_root) / SIDE_CAR_DIR / f"{series_uid}.json"
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8")).get("acquisition_time_s")
    except (OSError, ValueError):
        return None
    return None if value is None else float(value)


def duke_records(metadata: pd.DataFrame, image_root: str | os.PathLike, mama_info: pd.DataFrame | None = None
                 ) -> tuple[list[dict], list[dict]]:
    """Records of every Duke study (full cohort, no label filter) whose DCE phases are all converted.

    Phases come from the NBIA digest (``Series Description`` -> phase index, as the ``general`` profile reads
    them): pre + every post pass in phase order. Times: the converter sidecars (``acquisition_time_s``, DICOM
    AcquisitionTime); else the MAMA-MIA table (``acquisition_times`` of ``DUKE_<nnn>``, 291 NAC patients)."""
    from mribreast.data.duke import assign_phase_indices
    from mribreast.prepare import mama_mia

    image_root = Path(image_root)
    mama_times: dict[str, Any] = {}
    if mama_info is not None and len(mama_info):
        duke = mama_info[mama_info["dataset"].astype(str).str.upper() == "DUKE"]
        mama_times = {mama_mia.duke_patient_id(c): t for c, t in zip(duke["patient_id"], duke["acquisition_times"])}
    meta = assign_phase_indices(metadata)
    records, audit = [], []
    for study, group in meta.groupby("study_id", sort=True):
        patient = str(group["patient_id"].iloc[0]).strip()
        phased = group[group["phase_index"].notna()].sort_values("phase_index", kind="stable")
        indices = phased["phase_index"].astype(int).tolist()
        reason = ""
        if not indices:
            reason = "phase_unparseable"
        elif len(set(indices)) != len(indices):
            reason = "ambiguous_phase_index"
        elif indices[0] != 0:
            reason = "missing_pre_contrast"
        elif len(indices) < 2:
            reason = "missing_post_contrast"
        elif indices != list(range(len(indices))):
            reason = "non_contiguous_phases"
        series = phased["series_uid"].astype(str).tolist()
        if not reason:
            missing = [s for s in series if not (image_root / f"{s}.nii.gz").is_file()]
            if missing:
                reason = f"not_converted ({len(missing)} of {len(series)} phases)"
        if reason:
            audit.append(_audit(patient, str(study), "DUKE", "duke", "excluded", reason))
            continue
        times: list[float] | None = [t for t in (sidecar_time(image_root, s) for s in series) if t is not None]
        source = "dicom_acquisition_time"
        if len(times) != len(series):
            times, source = parse_times(mama_times.get(patient)), "mama_mia_table"
        record = phase_record(patient_id=patient, study_id=str(study), collection="DUKE", source="duke", series=series,
                              times=times, time_source=source, plane="axial", image_root=str(image_root))
        _keep(record, records, audit)
    return records, audit


def _keep(record: dict, records: list[dict], audit: list[dict]) -> None:
    status = record["time_status"]
    if record["primary_rule"] == "none":
        audit.append(_audit(record["patient_id"], record["study_id"], record["collection"], record["source"],
                            "excluded", status))
        return
    records.append(record)
    note = "time-based" if record["primary_rule"] == "time" else f"index fallback ({status})"
    audit.append(_audit(record["patient_id"], record["study_id"], record["collection"], record["source"],
                        "included", note))


def combine(parts: Iterable[tuple[list[dict], list[dict]]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Records + audit of all sources. A canonical patient key may appear in one source only."""
    records, audit = [], []
    for rec, aud in parts:
        records += rec
        audit += aud
    frame = pd.DataFrame(records, columns=list(RECORD_COLUMNS))
    sources = frame.groupby("patient_id")["source"].nunique()
    clash = sorted(sources[sources > 1].index)
    if clash:
        raise PhaseError(f"{len(clash)} patient(s) appear in several image sources, e.g. {clash[:3]}: one canonical "
                         "image source per patient")
    if frame["study_id"].duplicated().any():
        raise PhaseError(f"duplicate study ids: {sorted(frame.loc[frame['study_id'].duplicated(), 'study_id'])[:3]}")
    frame = frame.sort_values(["source", "collection", "patient_id", "study_id"], kind="stable").reset_index(drop=True)
    return frame, pd.DataFrame(audit, columns=list(AUDIT_COLUMNS))


def summarize(records: pd.DataFrame, audit: pd.DataFrame, inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Aggregates only (no patient ids): per collection the rule use, time status, agreement and median times."""
    def counts(series: pd.Series) -> dict[str, int]:
        return {str(k): int(v) for k, v in series.value_counts().sort_index().items()}

    per = {}
    for collection, group in records.groupby("collection", sort=True):
        early = pd.to_numeric(group["time_early_s"], errors="coerce").dropna()
        late = pd.to_numeric(group["time_late_s"], errors="coerce").dropna()
        timed = group[group["primary_rule"] == "time"]
        per[str(collection)] = {
            "studies": int(len(group)), "plane": counts(group["plane"]), "n_phases": counts(group["n_phases"].astype(str)),
            "time_status": counts(group["time_status"]), "primary_rule": counts(group["primary_rule"]),
            "time_source": counts(group["time_source"]), "early_rule": counts(timed["early_rule"]),
            "late_rule": counts(timed["late_rule"]),
            "rules_agree": int((timed["rules_agree"] == "1").sum()),
            "median_early_s": float(early.median()) if len(early) else None,
            "median_late_s": float(late.median()) if len(late) else None}
    excluded = audit[audit["status"] == "excluded"]
    return {"rule_version": RULE_VERSION, "early_window_s": list(EARLY_WINDOW_S), "late_window_s": list(LATE_WINDOW_S),
            "index_fallback": list(INDEX_FALLBACK), "studies": int(len(records)),
            "patients": int(records["patient_id"].nunique()), "collections": per,
            "excluded": {f"{s}:{r.split(' (')[0]}": int(n) for (s, r), n in
                         excluded.groupby(["source", "reason"]).size().items()},
            "inputs": dict(inputs)}


# =========================================================================== command
def _read_csv(path: str | os.PathLike) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _need(path: str | os.PathLike | None, what: str) -> Path:
    if not path or not Path(path).exists():
        raise PhaseError(f"pooled-phases: {what} missing: {path}")
    return Path(path)


def write_mama_cohort(path: str | os.PathLike, info: pd.DataFrame, study_table: pd.DataFrame,
                      study_table_file: str | os.PathLike, mask_manifest: str | os.PathLike | None) -> dict[str, Any]:
    """``cohort.csv`` + ``cohort_audit.csv`` of the pooled MAMA-MIA conversion (``mama_mia_cohort_file``).

    Same harmonised columns as ``external-cohort`` but for ISPY1, ISPY2 **and** NACT and with the study ids of this
    conversion, i.e. those of the phase records and the unified masks (the external stage converts ISPY1/NACT only)."""
    from mribreast.prepare.external import build_mama_cohort, write_csv_atomic

    audit_file = Path(study_table_file).parent / "convert_audit.csv"
    cohort, audit, _ = build_mama_cohort(
        info, study_table, _read_csv(audit_file) if audit_file.is_file() else None,
        _read_csv(mask_manifest) if mask_manifest and Path(mask_manifest).is_file() else None,
        ("ISPY1", "ISPY2", "NACT"))
    path = Path(path)
    write_csv_atomic(cohort, path)
    write_csv_atomic(audit, path.with_name(f"{path.stem}_audit.csv"))
    return {"file": str(path), "patients": {str(k): int(v) for k, v in cohort["collection"].value_counts().items()}}


def build(args: argparse.Namespace) -> dict[str, Any]:
    from mribreast.artifacts.core import write_json_atomic, write_text_atomic
    from mribreast.prepare import completeness, mama_mia

    sources = list(dict.fromkeys(args.sources))
    mama_info = None
    if args.mama_table:
        mama_info = mama_mia.read_dataset_info(_need(args.mama_table, "--mama_table"))
    parts, inputs, checks = [], {"sources": sources}, []
    if "mama_mia" in sources:
        if mama_info is None:
            raise PhaseError("pooled-phases: source mama_mia needs --mama_table")
        study_table = _read_csv(_need(args.mama_study_table, "--mama_study_table"))
        parts.append(mama_mia_records(study_table, mama_info, args.mama_image_root or ""))
        checks += completeness.mama_mia_outcomes(mama_info, *parts[-1], args.mama_study_table)
        inputs.update(mama_study_table=str(args.mama_study_table), mama_table=str(args.mama_table),
                      mama_image_root=str(args.mama_image_root or ""), mama_mask_manifest=str(args.mama_mask_manifest or ""))
        if args.mama_cohort:
            inputs["mama_cohort"] = write_mama_cohort(args.mama_cohort, mama_info, study_table, args.mama_study_table,
                                                      args.mama_mask_manifest)
    if "tcga_breast" in sources:
        cohort = _read_csv(_need(args.tcga_cohort, "--tcga_cohort"))
        study = _read_csv(args.tcga_study_table) if args.tcga_study_table and Path(args.tcga_study_table).is_file() else None
        parts.append(tcga_records(cohort, study, args.tcga_image_root or ""))
        checks += completeness.tcga_outcomes(*parts[-1], args.tcga_cohort, args.tcga_image_root or "")
        inputs.update(tcga_cohort=str(args.tcga_cohort), tcga_study_table=str(args.tcga_study_table or ""),
                      tcga_image_root=str(args.tcga_image_root or ""))
    if "duke" in sources:
        from mribreast.data.duke import read_metadata_digest

        metadata = read_metadata_digest(_need(args.duke_metadata_file, "--duke_metadata_file"))
        parts.append(duke_records(metadata, _need(args.duke_image_root, "--duke_image_root"), mama_info))
        checks += completeness.duke_outcomes(metadata, *parts[-1], args.duke_image_root)
        inputs.update(duke_metadata_file=str(args.duke_metadata_file), duke_image_root=str(args.duke_image_root))
    records, audit = combine(parts)
    summary = summarize(records, audit, inputs)
    out = Path(args.out_dir)
    write_text_atomic(out / "phase_audit.csv", audit.to_csv(index=False, lineterminator="\n"))
    write_json_atomic(out / "phase_summary.json", summary)
    text = records.to_csv(index=False, lineterminator="\n")
    records_file = out / "phase_records.csv"
    collections = {"mama_mia": completeness.MAMA_COLLECTIONS, "tcga_breast": ("TCGA-BRCA",), "duke": ("DUKE",)}
    expected = {k: v for k, v in completeness.parse_expected(args.expected).items()
                if any(k in collections[s] for s in sources)}

    def check(files: Mapping[str, Path]) -> dict[str, Any]:
        return completeness.write_part(out / "completeness", "images", checks, expected=expected,
                                       absent=set(SOURCES) - set(sources),
                                       sources={s: collections[s] for s in sources}, files=files)

    result = check({})
    print(completeness.describe(result))
    if result["n_missing"] and not args.allow_incomplete:
        raise IncompleteCohort(f"{result['n_missing']} selected studies were never processed "
                               f"({out / 'completeness' / 'images_missing.csv'}): no phase records written. Run the data "
                               "stage again; --allow_incomplete writes them for a test, and the study stays blocked")
    # presence marks the stage as done (pipeline.sh pooled_data); then the check is pinned to exactly this file
    write_text_atomic(records_file, text)
    check({"records": records_file})
    return summary


def _cmd_pooled_phases(args: argparse.Namespace) -> int:
    try:
        summary = build(args)
    except IncompleteCohort as error:
        print(f"pooled-phases: {error}", file=sys.stderr)
        return 3
    print(json.dumps({k: summary[k] for k in ("rule_version", "studies", "patients", "excluded")}, sort_keys=True))
    print(f"pooled-phases: {Path(args.out_dir) / 'phase_records.csv'}")
    return 0 if summary["studies"] else 1


def add_parser(sub) -> None:
    """Subcommand ``pooled-phases`` (registered in ``mribreast.prepare.cli``)."""
    p = sub.add_parser("pooled-phases", help="per-study DCE phase records (time-based + index fallback) of the pooled cohort",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", required=True, help="writes phase_records.csv, phase_audit.csv, phase_summary.json")
    p.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES),
                   help="image sources that must be present (each one's inputs are required)")
    p.add_argument("--mama_study_table", help="mama-mia-convert study_table.csv (ISPY1/ISPY2/NACT)")
    p.add_argument("--mama_table", help="MAMA-MIA clinical/imaging table (acquisition_times, view); also Duke times")
    p.add_argument("--mama_image_root", help="mama-mia-convert nifti/ (recorded in the image_root column)")
    p.add_argument("--mama_mask_manifest", help="mama-mia-convert mask_manifest.csv (recorded in the summary)")
    p.add_argument("--mama_cohort", help="also write the harmonised cohort.csv of ISPY1/ISPY2/NACT to this path")
    p.add_argument("--tcga_cohort", help="<external_root>/tcga_breast/cohort.csv")
    p.add_argument("--tcga_study_table", help="<external_root>/tcga_breast/tables/tcga_study_table.csv (phase times)")
    p.add_argument("--tcga_image_root", help="<external_root>/tcga_breast/nifti")
    p.add_argument("--duke_metadata_file", help="Duke NBIA digest (xlsx or CSV)")
    p.add_argument("--duke_image_root", help="Duke NIfTI with _conversion/ sidecars")
    p.add_argument("--expected", nargs="*", metavar="COLLECTION=PATIENTS",
                   help="published patient counts; a different number selected becomes a line to review")
    p.add_argument("--allow_incomplete", action="store_true",
                   help="tests only: write the records although studies were never processed (GPU jobs stay blocked)")
    p.set_defaults(func=_cmd_pooled_phases)


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m mribreast.prepare.phases pooled-phases ...`` (the Slurm job's light environment)."""
    parser = argparse.ArgumentParser(prog="python -m mribreast.prepare.phases")
    add_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["PhaseSelection", "select_phases", "index_selection", "parse_times", "dicom_time_seconds",
           "series_start_time", "relative_times", "phase_record", "mama_mia_records", "tcga_records", "duke_records",
           "combine", "summarize", "build", "add_parser", "main"]
