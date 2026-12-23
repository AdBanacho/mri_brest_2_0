"""Reader and column rules shared by the pooled per-study image feature files (``mricore_*``, ``radiomics_*``).

A file holds one row per study: ``patient_id`` (canonical key), ``study_id``, ``collection`` and prefixed feature
columns, nothing else. The feature names are checked against a whitelist pattern, so a collection, scanner, spacing,
plane, field-strength or phase-time value cannot enter as a "feature", whatever its prefix.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from mribreast.contracts import COLLECTION, PATIENT_ID, STUDY_ID

ID_COLUMNS = (PATIENT_ID, STUDY_ID, COLLECTION)
PHASE_KEYS = ("pre", "early", "late", "enh")     # order of the feature blocks in every pooled file


def unexpected_columns(columns: Iterable[str], pattern: re.Pattern[str]) -> list[str]:
    """Columns that are neither an id column nor a feature name allowed by ``pattern``."""
    return [str(c) for c in columns if c not in ID_COLUMNS and not pattern.fullmatch(str(c))]


def read_pooled_features(path: str | Path, pattern: re.Pattern[str], error: type[ValueError], *,
                         allow_missing: bool = False) -> pd.DataFrame:
    """``patient_id, study_id, collection`` + float features; one row per ``study_id`` (sorted as in the file)."""
    path = Path(path)
    frame = pd.read_csv(path, dtype={c: str for c in ID_COLUMNS})
    missing = [c for c in ID_COLUMNS if c not in frame.columns]
    if missing:
        raise error(f"{path}: lacks columns {missing}")
    bad = unexpected_columns(frame.columns, pattern)
    if bad:
        raise error(f"{path}: unexpected columns {bad[:5]} (only {list(ID_COLUMNS)} and names like "
                    f"/{pattern.pattern}/ are allowed)")
    features = [c for c in frame.columns if c not in ID_COLUMNS]
    if not features:
        raise error(f"{path}: no feature columns")
    ids = frame[list(ID_COLUMNS)].fillna("").apply(lambda col: col.str.strip())
    if (ids == "").any().any():
        raise error(f"{path}: empty {list(ID_COLUMNS)} values")
    dup = ids[STUDY_ID].duplicated()
    if dup.any():
        raise error(f"{path}: duplicate studies {ids.loc[dup, STUDY_ID].tolist()[:3]}")
    values = frame[features].apply(pd.to_numeric, errors="coerce").astype(float)
    invalid = np.isinf(values.to_numpy()) | (values.isna() & (frame[features].notna() | (not allow_missing))).to_numpy()
    if invalid.any():
        raise error(f"{path}: non-numeric or non-finite values in feature columns "
                    f"{[c for c, hit in zip(features, invalid.any(axis=0)) if hit][:3]}")
    return pd.concat([ids, values], axis=1)


__all__ = ["ID_COLUMNS", "PHASE_KEYS", "read_pooled_features", "unexpected_columns"]
