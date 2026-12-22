"""Header-only geometry audit of external cohorts before a Duke-trained image model is applied.

The loader keeps nibabel's voxel axes without reorientation (docs/imaging.md section 1), so a network trained on
Duke volumes (axial, converter axis codes e.g. ``LPS``) would silently read a sagittal or flipped external volume
with other axis meanings. This audit compares the NIfTI axis codes of each external study's first series with the
codes of the Duke training series and, per ``external_orientation_policy``, excludes (default) or flags studies
that differ. It also excludes studies whose series files are missing or whose phases do not share one grid when a
subtraction mode needs them to. Only headers are read.
"""

from __future__ import annotations

import os
from collections import Counter
from typing import Iterable

import numpy as np
import pandas as pd

from mribreast.contracts import PATIENT_ID, SERIES_UIDS, STUDY_ID
from mribreast.imaging.geometry import parse_series_uids, read_header_geometry, same_grid, series_path

AUDIT_COLUMNS = (PATIENT_ID, STUDY_ID, "series_uid", "shape", "spacing", "orientation", "reference_orientations",
                 "orientation_match", "phases_same_grid", "action", "reason")


def reference_orientations(first_uids: Iterable[str], image_root: str | os.PathLike) -> Counter:
    """Axis codes of the given (Duke training) series, counted; unreadable series are skipped."""
    counts: Counter = Counter()
    for uid in first_uids:
        try:
            counts[read_header_geometry(series_path(image_root, uid)).orientation] += 1
        except Exception:  # noqa: BLE001 - a reference set, not a check of the Duke data
            continue
    return counts


def _fmt(values) -> str:
    return "x".join(f"{v:g}" if isinstance(v, float) else str(v) for v in values)


def geometry_audit(frame: pd.DataFrame, image_root: str | os.PathLike, reference: Iterable[str] | None, *,
                   subtraction_mode: str, orientation_policy: str) -> pd.DataFrame:
    """One row per study of ``frame``; ``action`` in ``include|flag|exclude`` with a reason."""
    allowed = sorted(set(reference or ()))
    rows = []
    for row in frame.itertuples(index=False):
        uids = parse_series_uids(getattr(row, SERIES_UIDS))
        base = {PATIENT_ID: str(getattr(row, PATIENT_ID)), STUDY_ID: str(getattr(row, STUDY_ID)),
                "series_uid": uids[0] if uids else "", "reference_orientations": "|".join(allowed)}
        paths, missing = [], []
        for uid in uids:
            try:
                paths.append(series_path(image_root, uid))
            except (ValueError, FileNotFoundError):
                missing.append(uid)
        if missing or not uids:
            rows.append({**base, "shape": "", "spacing": "", "orientation": "", "orientation_match": None,
                         "phases_same_grid": None, "action": "exclude",
                         "reason": "missing_series_file" + (f":{'|'.join(missing[:3])}" if missing else "")})
            continue
        geometries = [read_header_geometry(p) for p in paths]
        first = geometries[0]
        same = all(same_grid(first.shape, np.asarray(first.affine), g.shape, np.asarray(g.affine))
                   for g in geometries[1:])
        match = (first.orientation in allowed) if allowed else None
        action, reason = "include", "ok"
        if subtraction_mode != "none" and not same:
            action, reason = "exclude", "phase_grid_mismatch"
        elif match is False:
            action = "exclude" if orientation_policy == "exclude" else "flag"
            reason = "orientation_mismatch"
        elif match is None:
            action, reason = "flag", "no_reference_orientation"
        rows.append({**base, "shape": _fmt(first.shape), "spacing": _fmt(tuple(round(s, 4) for s in first.spacing)),
                     "orientation": first.orientation, "orientation_match": match, "phases_same_grid": same,
                     "action": action, "reason": reason})
    return pd.DataFrame(rows, columns=list(AUDIT_COLUMNS))


__all__ = ["geometry_audit", "reference_orientations", "AUDIT_COLUMNS"]
