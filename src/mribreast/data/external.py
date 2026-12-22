"""``CohortSource`` for harmonised external cohorts (TCGA, I-SPY2, MAMA-MIA, ...).

Reads ONLY ``<external_root>/<dataset>/cohort.csv`` (docs/datasets/external-contract.md section 3) plus the
layout next to it (``nifti/``, ``masks_manifest.csv``); never a dataset's raw tables. The frame it returns has
the columns the image branch expects (``patient_id, study_id, series_uids``) plus every harmonised optional
column (surrogate targets, collection/scanner columns for audits). It never carries Oncotype: external cohorts
are used for external checks of Duke-trained models and (later) for multi-target training, so the
``label`` column is a placeholder ``-1`` and ``oncotype_score`` is dropped if a cohort carries one.

Phase rule (identical for every external cohort): ``series_uids`` lists pre-contrast first, then post-contrast
1..k. A study needs at least ``phase_count`` phases; the first ``phase_count`` are used (truncation noted).
Studies with fewer phases are excluded with reason ``insufficient_phases`` (no zero-padded phases for external
data, so a missing late phase never looks like an unenhanced one).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from mribreast.contracts import (LABEL, ONCOTYPE_SCORE, PATIENT_ID, SERIES_UIDS, STUDY_ID, CohortTable,
                                 label_definition)

REQUIRED_COLUMNS = (PATIENT_ID, STUDY_ID, "collection", SERIES_UIDS, "phase_count")
OPTIONAL_COLUMNS = ("timepoint", "manufacturer", "field_strength", "age", "er", "pr", "her2", "hr_pos", "subtype",
                    "grade", "pcr", "rs_research", ONCOTYPE_SCORE, "mask_available")
BINARY_COLUMNS = ("er", "pr", "her2", "hr_pos", "pcr", "mask_available")
NUMERIC_COLUMNS = ("age", "field_strength", "rs_research", ONCOTYPE_SCORE)
SUBTYPES = ("luminal_a", "luminal_b", "her2_enriched", "triple_negative")
GRADES = (1, 2, 3)
#: harmonised target/surrogate columns that flow through to predictions (multi-target training reads them later)
TARGET_COLUMNS = ("er", "pr", "her2", "hr_pos", "subtype", "grade", "pcr", "rs_research")
#: acquisition/site columns kept for audits and stratified reporting
AUDIT_COLUMNS = ("collection", "timepoint", "manufacturer", "field_strength", "age")
AUDIT_FRAME_COLUMNS = (PATIENT_ID, STUDY_ID, "collection", "phases_available", "phases_used", "status", "reason",
                       "notes")
_UID = re.compile(r"^[A-Za-z0-9._\-]+$")


class ExternalCohortError(ValueError):
    """cohort.csv violates the external contract (missing columns, bad codes, duplicate ids)."""


@dataclass(frozen=True)
class ExternalLayout:
    """Files of one external dataset directory (contract section 2)."""
    cohort_file: Path
    root: Path
    image_root: Path
    masks_manifest: Path

    @property
    def dataset(self) -> str:
        """Short dataset name for ids: the directory name, lower-case ``[a-z0-9_]``."""
        name = re.sub(r"[^a-z0-9]+", "_", self.root.name.lower()).strip("_")
        return name or "external"


def external_layout(cohort_file: str | Path) -> ExternalLayout:
    path = Path(cohort_file)
    if path.is_dir():   # tolerate the dataset directory itself
        path = path / "cohort.csv"
    root = path.parent
    return ExternalLayout(cohort_file=path, root=root, image_root=root / "nifti",
                          masks_manifest=root / "masks_manifest.csv")


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == ""


def _codes(frame: pd.DataFrame, column: str, allowed: tuple[Any, ...], cast) -> list[str]:
    bad = []
    for index, value in frame[column].items():
        if _blank(value):
            continue
        try:
            number = float(value)
            parsed = cast(number) if float(cast(number)) == number else None
        except (TypeError, ValueError):
            parsed = None
        if parsed is None or parsed not in allowed:
            bad.append(f"row {index + 2}: {column}={value!r}")
    return bad


def validate_cohort_frame(frame: pd.DataFrame, source: str = "cohort.csv") -> None:
    """Raise :class:`ExternalCohortError` listing every contract violation (strings as read, all columns)."""
    problems: list[str] = []
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ExternalCohortError(f"{source}: missing required column(s) {missing} "
                                  f"(docs/datasets/external-contract.md section 3)")
    for column in (PATIENT_ID, STUDY_ID, "collection", SERIES_UIDS, "phase_count"):
        empty = [i + 2 for i, v in frame[column].items() if _blank(v)]
        if empty:
            problems.append(f"empty {column} in row(s) {empty[:5]}")
    dup = frame[STUDY_ID][frame[STUDY_ID].duplicated()]
    if len(dup):
        problems.append(f"duplicate study_id {sorted(set(dup))[:5]}")
    for index, row in frame.iterrows():
        if _blank(row[SERIES_UIDS]) or _blank(row["phase_count"]):
            continue
        uids = [u.strip() for u in str(row[SERIES_UIDS]).split("|")]
        if any(not u or not _UID.match(u) for u in uids):
            problems.append(f"row {index + 2}: series_uids {row[SERIES_UIDS]!r} has an empty or invalid UID")
        elif len(set(uids)) != len(uids):
            problems.append(f"row {index + 2}: series_uids repeats a series")
        try:
            count = int(str(row["phase_count"]).strip())
        except ValueError:
            problems.append(f"row {index + 2}: phase_count={row['phase_count']!r} is not an integer")
            continue
        if count != len(uids):
            problems.append(f"row {index + 2}: phase_count={count} but series_uids lists {len(uids)} phases")
    for column in BINARY_COLUMNS:
        if column in frame:
            problems += _codes(frame, column, (0, 1), int)
    if "grade" in frame:
        problems += _codes(frame, "grade", GRADES, int)
    for column in NUMERIC_COLUMNS:
        if column in frame:
            bad = pd.to_numeric(frame[column].where(~frame[column].map(_blank)), errors="coerce")
            wrong = [i + 2 for i, (raw, num) in enumerate(zip(frame[column], bad)) if not _blank(raw) and pd.isna(num)]
            if wrong:
                problems.append(f"{column} is not numeric in row(s) {wrong[:5]}")
    if "subtype" in frame:
        wrong = sorted({str(v) for v in frame["subtype"] if not _blank(v) and str(v).strip() not in SUBTYPES})
        if wrong:
            problems.append(f"subtype codes {wrong[:5]} not in {SUBTYPES}")
    if problems:
        raise ExternalCohortError(f"{source}: " + "; ".join(problems[:20])
                                  + (f" (+{len(problems) - 20} more)" if len(problems) > 20 else ""))


def read_cohort_csv(path: str | Path) -> pd.DataFrame:
    """Raw cohort.csv as strings (validated against the contract)."""
    path = Path(path)
    if not path.is_file():
        raise ExternalCohortError(f"external cohort table not found: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.columns = [c.strip() for c in frame.columns]
    validate_cohort_frame(frame, str(path))
    return frame


def _typed(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in OPTIONAL_COLUMNS:
        if column not in out:
            out[column] = ""
    for column in (*BINARY_COLUMNS, "grade", *NUMERIC_COLUMNS):
        out[column] = pd.to_numeric(out[column].where(~out[column].map(_blank)), errors="coerce")
    for column in (PATIENT_ID, STUDY_ID, "collection", "timepoint", "manufacturer", "subtype"):
        out[column] = out[column].astype(str).str.strip()
    return out


class ExternalCohortSource:
    """``contracts.CohortSource`` for one external dataset (cohort.csv per the external contract)."""

    def __init__(self, cohort_file: str | Path):
        self.layout = external_layout(cohort_file)

    def load(self, cfg: Mapping[str, Any]) -> CohortTable:
        phase_count = int(cfg.get("phase_count", 5))
        raw = read_cohort_csv(self.layout.cohort_file)
        frame = _typed(raw)
        from mribreast.data.targets import DEFAULT_TARGET, get_target

        target = cfg.get("target", DEFAULT_TARGET)
        label_def = (label_definition(cfg.get("label_scheme", "oncotype_binary_18"), int(cfg.get("positive_class", 1)))
                     if target == DEFAULT_TARGET else get_target(target).label_definition(int(cfg.get("positive_class", 1))))
        rows, audit = [], []
        for record in frame.to_dict("records"):
            uids = tuple(u.strip() for u in str(record[SERIES_UIDS]).split("|"))
            notes = []
            base = {PATIENT_ID: record[PATIENT_ID], STUDY_ID: record[STUDY_ID], "collection": record["collection"],
                    "phases_available": len(uids)}
            if len(uids) < phase_count:
                audit.append({**base, "phases_used": 0, "status": "excluded", "reason": "insufficient_phases",
                              "notes": f"have {len(uids)} phases; the Duke configuration uses phase_count={phase_count}"})
                continue
            if len(uids) > phase_count:
                notes.append(f"truncated_{len(uids)}_to_{phase_count}")
            record = dict(record)
            record[SERIES_UIDS] = uids[:phase_count]
            record["phases_available"] = len(uids)
            rows.append(record)
            audit.append({**base, "phases_used": phase_count, "status": "included", "reason": "included",
                          "notes": ";".join(notes)})
        columns = [PATIENT_ID, STUDY_ID, LABEL, SERIES_UIDS, "phases_available", *AUDIT_COLUMNS,
                   *[c for c in TARGET_COLUMNS if c not in AUDIT_COLUMNS], "mask_available"]
        kept = pd.DataFrame(rows)
        if kept.empty:
            kept = pd.DataFrame(columns=[c for c in columns if c != LABEL])
        kept[LABEL] = -1   # no Oncotype outside Duke: placeholder, never evaluated
        kept = kept[columns].reset_index(drop=True)
        notes = [f"external cohort {self.layout.dataset}: {len(kept)} of {len(frame)} studies included "
                 f"(phase_count={phase_count}); label is a placeholder (-1), surrogate columns: "
                 + (",".join(c for c in TARGET_COLUMNS if kept[c].map(lambda v: not _blank(v)).any()) or "none")]
        if (ONCOTYPE_SCORE in raw) and raw[ONCOTYPE_SCORE].map(lambda v: not _blank(v)).any():
            notes.append("oncotype_score present in cohort.csv: dropped (never a predictor, not used externally)")
        return CohortTable(frame=kept, continuous_columns=[], categorical_columns=[], label=label_def,
                           audit=pd.DataFrame(audit, columns=list(AUDIT_FRAME_COLUMNS)), notes=notes,
                           default_collection="EXTERNAL")


__all__ = ["ExternalCohortSource", "ExternalCohortError", "ExternalLayout", "external_layout", "read_cohort_csv",
           "validate_cohort_frame", "REQUIRED_COLUMNS", "OPTIONAL_COLUMNS", "TARGET_COLUMNS", "AUDIT_COLUMNS"]
