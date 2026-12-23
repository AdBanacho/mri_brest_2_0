"""Completeness of the pooled cohort: every selected study is included, listed with a reason, or missing.

Two outcomes stop the study (``configs/pooled/guard.sh`` reads the result before any GPU job):

* *missing*: never processed (not downloaded, not converted, no row in any report). It cannot be approved: the data
  stage has to run again;
* *failed* / *reduced*: processed, but unusable or with fewer phases than published. These go to
  ``<part>_review.csv``. The user reads the list and approves exactly that content
  (``bash pipeline.sh approve <part>``); a changed list needs a new approval.

Parts: ``images`` (``pooled-phases``), ``masks`` and ``masks_tcga`` (``pooled-seg-unify``; TCGA apart, because only the
final models need its masks). Files per part: ``<part>.json`` (counts only, no patient ids), ``<part>_review.csv``,
``<part>_missing.csv``.
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

COLUMNS = ("collection", "patient_id", "study_id", "outcome", "reason")
OUTCOMES = ("included", "failed", "reduced", "missing")
REVIEW = ("failed", "reduced")
CONVERTED = ("converted", "skipped_existing")
MAMA_COLLECTIONS = ("ISPY1", "ISPY2", "NACT")
MASK_WORKERS = 4


def outcome(collection: str, patient_id: str, study_id: str, kind: str, reason: str = "") -> dict[str, str]:
    if kind not in OUTCOMES:
        raise ValueError(f"unknown outcome {kind!r}")
    return dict(zip(COLUMNS, (str(collection), str(patient_id), str(study_id), kind, " ".join(str(reason).split()))))


def sha256(path: str | os.PathLike) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.is_file() else pd.DataFrame()


def _rows(frame: pd.DataFrame) -> list[dict[str, str]]:
    return frame.to_dict("records")


# =========================================================================== images
def mama_mia_outcomes(info: pd.DataFrame, records: Iterable[Mapping[str, Any]], audit: Iterable[Mapping[str, Any]],
                      study_table: str | os.PathLike) -> list[dict]:
    """Every ISPY1/ISPY2/NACT case of the published table against the conversion."""
    from mribreast.prepare import mama_mia
    from mribreast.prepare.phases import parse_times

    converted = {r["case_id"]: r for r in _rows(_csv(Path(study_table)))}
    status = {r["case_id"]: r for r in _rows(_csv(Path(study_table).parent / "convert_audit.csv"))}
    included = {r["study_id"]: r for r in records if r["source"] == "mama_mia"}
    excluded = {a["study_id"]: a["reason"] for a in audit if a["source"] == "mama_mia" and a["status"] == "excluded"}
    out = []
    for item in info[info["dataset"].isin(MAMA_COLLECTIONS)].to_dict("records"):
        case, collection = item["patient_id"], item["dataset"]
        study = converted.get(case, {}).get("study_id", f"mamamia-{case}")
        base = (collection, mama_mia.patient_id_for_case(case), study)
        if case in converted and study in included:
            n, published = int(included[study]["n_phases"]), len(parse_times(item.get("acquisition_times")) or [])
            short = n < published
            out.append(outcome(*base, "reduced" if short else "included",
                               f"{n} of {published} published phases" if short else ""))
        elif study in excluded:
            out.append(outcome(*base, "failed", excluded[study]))
        elif case in status and status[case]["status"] != "missing_images" and case not in converted:
            out.append(outcome(*base, "failed", f"{status[case]['status']}: {status[case].get('detail', '')}"))
        else:
            out.append(outcome(*base, "missing", "not downloaded" if case in status else "not converted"))
    return out


def tcga_outcomes(records: Iterable[Mapping[str, Any]], audit: Iterable[Mapping[str, Any]],
                  cohort_file: str | os.PathLike, image_root: str | os.PathLike) -> list[dict]:
    """Every selected TCGA study (``tcga_dce_manifest.csv``) against its series in ``_phases/tcga_phases*.csv``."""
    root = Path(cohort_file).parent
    manifest = _csv(root / "tcga_dce_manifest.csv")
    if manifest.empty:
        return [outcome("TCGA-BRCA", "", "", "missing", "no selection (tcga_dce_manifest.csv)")]
    states: dict[str, set[str]] = {}
    for path in sorted((Path(image_root) / "_phases").glob("tcga_phases*.csv")):
        for row in _rows(_csv(path)):
            states.setdefault(row["series_uid"], set()).add(row["status"])
    included = {r["study_id"] for r in records if r["source"] == "tcga_breast"}
    reasons = {r["study_id"]: r["reason"] for r in _rows(_csv(root / "cohort_audit.csv")) if r["status"] == "excluded"}
    reasons.update({a["study_id"]: a["reason"] for a in audit if a["source"] == "tcga_breast" and a["status"] == "excluded"})
    out = []
    for study, group in manifest.groupby("study_id", sort=True):
        base = ("TCGA-BRCA", group["patient_id"].iloc[0], study)
        series = list(dict.fromkeys(group["series_uid"]))
        # a converted phase wins: phase tables of an interrupted and a repeated run lie side by side
        absent = [s for s in series if not (states.get(s, set()) - {"not_downloaded"})]
        broken = sorted({x for s in series for x in states.get(s, set()) - {"not_downloaded"} if x not in CONVERTED})
        if absent:
            out.append(outcome(*base, "missing", f"{len(absent)} of {len(series)} series not downloaded or converted"))
        elif study in included:
            out.append(outcome(*base, "reduced" if broken else "included",
                               f"phases left out: {', '.join(broken)}" if broken else ""))
        elif study in reasons:
            out.append(outcome(*base, "failed", ", ".join([reasons[study], *broken])))
        else:
            out.append(outcome(*base, "missing", "not in cohort.csv"))
    return out


def duke_outcomes(metadata: pd.DataFrame, records: Iterable[Mapping[str, Any]], audit: Iterable[Mapping[str, Any]],
                  image_root: str | os.PathLike) -> list[dict]:
    """Every Duke study; an unconverted phase needs a row in the conversion report or the download manifests."""
    from mribreast.data.duke import assign_phase_indices

    root = Path(image_root)
    failures: dict[str, str] = {}
    for path in sorted((root.parent / "download_manifests").glob("*.csv")):
        failures.update({r["series_uid"]: "download failed" for r in _rows(_csv(path)) if r["status"].startswith("failed")})
    # after the downloads: a series that reached the converter was downloaded
    failures.update({r["series_uid"]: f"conversion: {r['status']}" for r in
                     _rows(_csv(root / "_conversion" / "conversion_report.csv")) if r["status"] not in CONVERTED})
    phased = assign_phase_indices(metadata)
    phased = phased[phased["phase_index"].notna()]
    series = {s: list(g["series_uid"].astype(str)) for s, g in phased.groupby("study_id")}
    out = [outcome("DUKE", r["patient_id"], r["study_id"], "included") for r in records if r["source"] == "duke"]
    for row in audit:
        if row["source"] != "duke" or row["status"] != "excluded":
            continue
        base = ("DUKE", row["patient_id"], row["study_id"])
        if not row["reason"].startswith("not_converted"):
            out.append(outcome(*base, "failed", row["reason"]))
            continue
        lost = [s for s in series[row["study_id"]] if not (root / f"{s}.nii.gz").is_file()]
        silent = [s for s in lost if s not in failures]
        if silent:
            out.append(outcome(*base, "missing", f"{len(silent)} phases neither converted nor reported as failed"))
        else:
            out.append(outcome(*base, "failed", f"{row['reason']}: {', '.join(sorted({failures[s] for s in lost}))}"))
    return out


# =========================================================================== masks
def _empty(path: str) -> bool | None:
    """True for a mask without lesion voxels, None when the file cannot be read."""
    import nibabel as nib
    import numpy as np

    try:
        return not bool(np.any(np.asanyarray(nib.load(path).dataobj) > 0))
    except Exception:  # noqa: BLE001 - reported per study
        return None


def mask_outcomes(records: pd.DataFrame, manifest: pd.DataFrame, *, mama_manifest: str | os.PathLike | None = None,
                  tcga_manifest: str | os.PathLike | None = None,
                  predicted_manifest: str | os.PathLike | None = None) -> list[dict]:
    """Every study of the phase records against the unified mask manifest; reasons from each source's own audit."""
    why: dict[tuple[str, str], str] = {}
    if mama_manifest:
        for r in _rows(_csv(Path(mama_manifest).parent / "convert_audit.csv")):
            if r["status"] != "ok":
                why["mama_mia", f"mamamia-{r['case_id']}"] = f"{r['status']}: {r.get('detail', '')}"
    if tcga_manifest:
        for r in _rows(_csv(Path(tcga_manifest).parent / "conversion_audit.csv")):
            if not r["status"].startswith("ok"):
                why["tcga_breast", r["patient_id"]] = f"{r['status']}: {r.get('detail', '')}"
    if predicted_manifest:
        for r in _rows(_csv(Path(predicted_manifest).parent / "segmentation_qc.csv")):
            if r["status"] != "segmented":
                why["duke", r["study_id"]] = f"{r['status']}: {r.get('detail', '')}"
    path_of = {(r["patient_id"], r["study_id"]): r["path"] for r in _rows(manifest.astype(str))}
    rows = _rows(records.astype(str))
    paths = [path_of.get((r["patient_id"], r["study_id"])) for r in rows]
    with ThreadPoolExecutor(MASK_WORKERS) as pool:
        empty = list(pool.map(lambda p: _empty(p) if p else False, paths))
    out = []
    for row, path, is_empty in zip(rows, paths, empty):
        base = (row["collection"], row["patient_id"], row["study_id"])
        reason = why.get((row["source"], row["patient_id" if row["source"] == "tcga_breast" else "study_id"]))
        if path and is_empty is False:
            out.append(outcome(*base, "included"))
        elif path:
            out.append(outcome(*base, "failed", "empty mask" if is_empty else "unreadable mask"))
        elif reason:
            out.append(outcome(*base, "failed", reason.rstrip(": ")))
        else:
            out.append(outcome(*base, "missing", "no mask and no reason reported"))
    return out


# =========================================================================== result
def parse_expected(values: Iterable[str] | None) -> dict[str, int]:
    """``COLLECTION=patients`` pairs."""
    out = {}
    for value in values or ():
        name, _, number = value.partition("=")
        if not name or not number.isdigit():
            raise ValueError(f"expected counts are COLLECTION=NUMBER, got {value!r}")
        out[name] = int(number)
    return out


def write_part(directory: str | os.PathLike, part: str, rows: Iterable[Mapping[str, str]], *,
               expected: Mapping[str, int] | None = None, absent: Iterable[str] = (),
               sources: Mapping[str, Iterable[str]] | None = None,
               files: Mapping[str, str | os.PathLike] | None = None) -> dict[str, Any]:
    """Write one part and return its summary. ``status``: ``incomplete`` (something is missing), ``review`` (a list to
    approve) or ``complete``. ``expected`` are published patient counts: a shorter selection becomes a line to review.
    ``absent`` names inputs that were not given at all; ``files`` pins the checked files by their SHA-256."""
    from mribreast.artifacts.core import write_json_atomic, write_text_atomic

    frame = pd.DataFrame(list(rows), columns=list(COLUMNS))
    counts = {str(c): {"listed": int(g["patient_id"].nunique()),
                       **{k: int(g.loc[g["outcome"] == k, "patient_id"].nunique()) for k in OUTCOMES}}
              for c, g in frame.groupby("collection", sort=True)}
    short = []
    for collection, number in sorted((expected or {}).items()):
        entry = counts.setdefault(collection, {"listed": 0, **{k: 0 for k in OUTCOMES}})
        entry["expected"] = int(number)
        if entry["listed"] != number:
            short.append(outcome(collection, "", "", "failed", f"{entry['listed']} patients selected, {number} published"))
    frame = pd.concat([frame, pd.DataFrame(short, columns=list(COLUMNS))], ignore_index=True)
    frame = frame.sort_values(list(COLUMNS), kind="stable")
    missing, review = frame[frame["outcome"] == "missing"], frame[frame["outcome"].isin(REVIEW)]
    absent = sorted(absent)
    out = Path(directory)
    text = {name: part_frame.to_csv(index=False, lineterminator="\n") for name, part_frame in
            (("missing", missing), ("review", review))}
    status = "incomplete" if len(missing) or absent else "review" if len(review) else "complete"
    states = {}
    for source, collections in (sources or {}).items():
        gone = missing["collection"].isin(list(collections)).any()
        states[f"source_{source}"] = "incomplete" if gone else "processed"
    (out / f"{part}.json").unlink(missing_ok=True)      # published last: never a new result beside an old list
    for name, content in text.items():
        write_text_atomic(out / f"{part}_{name}.csv", content)
    summary = {"schema_version": 1, "part": part, "status": status, **states,
               **{f"{k}_sha256": sha256(v) for k, v in (files or {}).items()},
               "review_sha256": hashlib.sha256(text["review"].encode("utf-8")).hexdigest(),
               "n_missing": int(len(missing)), "n_review": int(len(review)), "absent_inputs": absent,
               "collections": counts}
    write_json_atomic(out / f"{part}.json", summary)
    return summary


def describe(summary: Mapping[str, Any]) -> str:
    lines = [f"completeness {summary['part']}: {summary['status']} ({summary['n_missing']} missing, "
             f"{summary['n_review']} to review)"]
    lines += [f"  {name}: " + ", ".join(f"{k} {v}" for k, v in entry.items())
              for name, entry in summary["collections"].items()]
    lines += [f"  not given: {name}" for name in summary["absent_inputs"]]
    return "\n".join(lines)


__all__ = ["COLUMNS", "OUTCOMES", "describe", "duke_outcomes", "mama_mia_outcomes", "mask_outcomes", "outcome",
           "parse_expected", "tcga_outcomes", "write_part"]
