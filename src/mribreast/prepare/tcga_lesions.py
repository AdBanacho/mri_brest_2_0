"""TCGA lesion masks: UChicago ``.les`` files -> mask manifest for ``TCGA_MASK_MANIFEST`` (origin ``tcga_lesion``).

What is documented: six uint16 ``(y0, x0, z0, y1, x1, z1)``, inclusive, then an int8 mask in MATLAB column-major order
(:func:`mribreast.prepare.tcga_breast.read_les`). What is not: whether coordinates start at 0 or 1, how the slices are
numbered against our NIfTI, and the DCE series they refer to. A wrong guess moves every mask by a voxel, or mirrors it,
without any error. So two commands:

``tcga-les-check``    places every lesion under each candidate convention, measures the enhancement (early - pre) inside
                      the mask against a shell around it, and writes ``les_check.csv``, ``report.json`` and overlay PNGs.
                      It names the best-supported convention or says ``unresolved``; it converts nothing.
``tcga-les-convert``  needs ``--convention`` (chosen by a person who looked at the overlays) and ``--check_report``. A
                      choice that the report does not support needs ``--accept_unsupported "<reason>"``, kept in the
                      output manifest.

A convention is ``base<0|1>-<yx|xy>-<up|down>``: first index of the coordinates; whether file ``x`` is our array axis 0
(column) and ``y`` axis 1 (row) (``yx``, the documented order) or the other way round; whether file slice 1 is the first
(``up``) or last (``down``) slice of our volume.

The files count voxels of the series as published, while our images were turned to LPS afterwards (``external-reorient``).
A mask is therefore placed on the original grid, whose axes ``<dataset root>/reorient_report.csv`` records, and then
turned with the image; "our array" and "our volume" above mean that original grid. An image without a ``reoriented`` row
counts as never turned; ``original_axes`` in the report lists the axes used.

Lesion 1 of the first DCE sequence is used. Other lesions and files of the second sequence (``-S2-``) are left out and
listed in the audit: whether they lie on the series we use is unknown."""

from __future__ import annotations

import argparse
import re
import zipfile
from itertools import product
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast.prepare.tcga_breast import ANALYSIS_DOI, read_les

CONVENTIONS = tuple(f"base{b}-{order}-{z}" for b, order, z in product((1, 0), ("yx", "xy"), ("up", "down")))
MIN_CASES, MIN_WINS, SHELL = 10, 0.7, 4          # support rule: cases, share of paired wins; shell width in voxels
_NAME = re.compile(r"^(TCGA-\w{2}-\w{4})(?:-S(\d+))?-(\d+)\.les$")
_CHOICE = re.compile(r"^base([01])-(yx|xy)-(up|down)$")


class LesionError(ValueError):
    """The lesion files or the chosen convention cannot be used."""


def place(box: Sequence[int], mask: np.ndarray, shape: Sequence[int], convention: str) -> np.ndarray:
    """Mask ``(y, x, z)`` with its stored box -> boolean array on the ``shape`` grid; :class:`LesionError` when it does
    not fit inside."""
    match = _CHOICE.match(convention)
    if match is None:
        raise LesionError(f"unknown convention {convention!r}; one of {', '.join(CONVENTIONS)}")
    base, order, direction = int(match[1]), match[2], match[3]
    y0, x0, z0 = (int(v) - base for v in box[:3])
    block, start = mask == 1, [y0, x0, z0]
    if order == "yx":                            # file (y, x, z) -> array (column = x, row = y, slice)
        block, start = block.transpose(1, 0, 2), [x0, y0, z0]
    if direction == "down":
        block, start[2] = block[:, :, ::-1], shape[2] - (start[2] + block.shape[2])
    stop = [s + n for s, n in zip(start, block.shape)]
    if min(start) < 0 or any(e > n for e, n in zip(stop, shape)):
        raise LesionError(f"box {tuple(start)}-{tuple(stop)} lies outside the image {tuple(shape)}")
    out = np.zeros(tuple(int(n) for n in shape), dtype=bool)
    out[tuple(slice(s, e) for s, e in zip(start, stop))] = block
    return out


class OriginalGrid:
    """Axes of the image before ``external-reorient`` turned it (the axes now, when it did not)."""

    def __init__(self, path: Path, affine: np.ndarray, shape: Sequence[int], turned: Mapping[str, str]):
        from nibabel.orientations import aff2axcodes, axcodes2ornt, ornt_transform

        now = "".join(aff2axcodes(affine))
        self.codes = turned.get(Path(path).name, now)
        self.transform = ornt_transform(axcodes2ornt(tuple(self.codes)), axcodes2ornt(tuple(now)))
        self.shape = tuple(int(shape[int(axis)]) for axis in self.transform[:, 0])

    def place(self, lesion: Mapping[str, Any], convention: str) -> np.ndarray:
        """:func:`place` on the original grid, turned to the image as it is now."""
        from nibabel.orientations import apply_orientation

        return np.ascontiguousarray(apply_orientation(place(lesion["box"], lesion["mask"], self.shape, convention),
                                                      self.transform))


def _turned(image_root: str | Path) -> dict[str, str]:
    """Image file name -> original axis codes, from ``reorient_report.csv`` next to the image folder."""
    path = Path(image_root).parent / "reorient_report.csv"
    if not path.is_file():
        return {}
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame = frame[(frame["action"] == "reoriented") & (frame["path"].map(lambda p: Path(p).parent.name) != "masks")]
    return {Path(p).name: codes for p, codes in zip(frame["path"], frame["from"])}


def enhancement_contrast(enhancement: np.ndarray, mask: np.ndarray) -> float:
    """Mean enhancement inside the mask minus the mean of a shell around it, in standard deviations of the shell."""
    from scipy.ndimage import binary_dilation

    hits = np.argwhere(mask)
    if not hits.size:
        return float("nan")
    window = tuple(slice(max(0, a - SHELL - 1), b + SHELL + 2) for a, b in zip(hits.min(0), hits.max(0)))
    inside, values = mask[window], enhancement[window]
    # one voxel next to the edge is left out of the shell: partial volume
    shell = binary_dilation(inside, iterations=SHELL) & ~binary_dilation(inside, iterations=1)
    if not shell.any():
        return float("nan")
    return float((values[inside].mean() - values[shell].mean()) / (values[shell].std() + 1e-6))


def read_lesions(zip_path: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Usable lesions (lesion 1, first sequence) and audit rows of the files left out."""
    rows, audit = [], []
    with zipfile.ZipFile(zip_path) as archive:
        for info in sorted(archive.infolist(), key=lambda i: i.filename):
            name = Path(info.filename).name
            if info.is_dir() or not name.lower().endswith(".les"):
                continue
            match = _NAME.match(name)
            base = {"patient_id": match[1] if match else "", "lesion_file": name}
            if match is None:
                audit.append({**base, "status": "bad_file_name", "detail": ""})
            elif int(match[2] or 1) != 1:
                audit.append({**base, "status": "other_dce_sequence", "detail": f"sequence {match[2]}"})
            elif int(match[3]) != 1:
                audit.append({**base, "status": "additional_lesion", "detail": f"lesion {match[3]}"})
            else:
                try:
                    box, mask = read_les(archive.read(info))
                except ValueError as error:
                    audit.append({**base, "status": "unreadable", "detail": str(error)})
                    continue
                if not (mask == 1).any():
                    audit.append({**base, "status": "empty_mask", "detail": ""})
                    continue
                rows.append({**base, "box": box, "mask": mask})
    if not rows and not audit:
        raise LesionError(f"{zip_path}: no .les files")
    return rows, audit


def _studies(records_path: str | Path) -> dict[str, dict[str, str]]:
    frame = pd.read_csv(records_path, dtype=str, keep_default_na=False)
    frame = frame[(frame["source"] == "tcga_breast") | frame["patient_id"].str.startswith("TCGA-")]
    if frame["patient_id"].duplicated().any():
        raise LesionError(f"{records_path}: several TCGA studies for one patient")
    return {r["patient_id"]: r for r in frame.to_dict("records")}


def _load(record: Mapping[str, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, OriginalGrid]:
    """Early image, early - pre, affine of the pre-contrast grid, its original axes."""
    from mribreast.imaging.geometry import load_series, series_path

    path = series_path(record["image_root"], record["pre_series"])
    pre, affine = load_series(path)
    if not record["early_series"] or record["early_series"] == record["pre_series"]:
        raise LesionError("no post-contrast phase")
    early, _ = load_series(series_path(record["image_root"], record["early_series"]))
    if early.shape != pre.shape:
        raise LesionError(f"pre {pre.shape} and early {early.shape} grids differ")
    return early, early - pre, affine, OriginalGrid(Path(path), affine, pre.shape, _turned(record["image_root"]))


def verdict(scores: pd.DataFrame) -> dict[str, Any]:
    """Compare conventions on the cases: a mask outside the image counts as the worst score. The best median needs at
    least :data:`MIN_CASES` cases and must win against every other convention in :data:`MIN_WINS` of the cases."""
    table = scores.pivot(index="patient_id", columns="convention", values="contrast").reindex(columns=list(CONVENTIONS))
    filled = table.fillna(-np.inf)
    order = filled.median().sort_values(ascending=False, kind="stable")
    best = str(order.index[0])
    wins = {c: float((filled[best] > filled[c]).mean()) for c in CONVENTIONS if c != best}
    supported = len(table) >= MIN_CASES and np.isfinite(order.iloc[0]) and min(wins.values()) >= MIN_WINS and \
        bool(table[best].notna().all()) and float(order.iloc[0]) > 0
    per = {c: {"median_contrast": None if not np.isfinite(filled[c].median()) else round(float(filled[c].median()), 4),
               "inside_image": int(table[c].notna().sum()), "best_in": int((filled.idxmax(axis=1) == c).sum())} for c in CONVENTIONS}
    return {"cases": len(table), "best": best, "supported": bool(supported), "result": best if supported else "unresolved",
            "share_of_cases_won_against": wins, "conventions": per,
            "rule": f">= {MIN_CASES} cases, every mask inside the image, median contrast > 0, wins >= {MIN_WINS:.0%} against each other one"}


def _overlay(early: np.ndarray, masks: Mapping[str, np.ndarray], path: Path, meta: Mapping[str, Any]) -> None:
    from mribreast.imaging.masks.preview import write_mask_preview

    for name, mask in masks.items():
        k = int(np.argmax(mask.sum(axis=(0, 1))))
        write_mask_preview(early[:, :, k].T, mask[:, :, k].T, path / f"{meta['patient_id']}__{name}", metadata={
            **meta, "convention": name, "slice_index": k})


def check(args: argparse.Namespace) -> int:
    from mribreast.artifacts import write_json_atomic, write_text_atomic

    out, records = Path(args.out_dir), _studies(args.phase_records)
    lesions, audit = read_lesions(args.lesions_zip)
    rows, done, axes = [], 0, []
    for lesion in lesions:
        patient, record = lesion["patient_id"], records.get(lesion["patient_id"])
        base = {"patient_id": patient, "lesion_file": lesion["lesion_file"]}
        if args.limit and done >= args.limit:
            break
        try:
            if record is None:
                raise LesionError("patient not in the phase records")
            early, enhancement, _, grid = _load(record)
        except (LesionError, OSError, ValueError) as error:
            audit.append({**base, "status": "not_checked", "detail": str(error)})
            continue
        placed = {}
        for convention in CONVENTIONS:
            try:
                placed[convention] = grid.place(lesion, convention)
                contrast, detail = enhancement_contrast(enhancement, placed[convention]), ""
            except LesionError as error:
                contrast, detail = float("nan"), str(error)
            rows.append({**base, "convention": convention, "contrast": contrast, "detail": detail})
        done += 1
        axes.append(grid.codes)
        if done <= args.overlays:
            _overlay(early, placed, out / "overlays", base)
    if not rows:
        raise LesionError("no lesion could be checked: " + "; ".join(sorted({a["status"] + " " + a["detail"] for a in audit})[:5]))
    frame = pd.DataFrame(rows)
    report = {"schema_version": 1, "lesions_zip": str(args.lesions_zip), **verdict(frame),
              "original_axes": pd.Series(axes, dtype=object).value_counts().to_dict(),
              "left_out": pd.Series([a["status"] for a in audit], dtype=object).value_counts().to_dict(),
              "note": "Open the overlays before choosing a convention; this report is evidence, not a decision."}
    write_text_atomic(out / "les_check.csv", frame.to_csv(index=False, lineterminator="\n"))
    write_text_atomic(out / "check_audit.csv", pd.DataFrame(audit, columns=["patient_id", "lesion_file", "status", "detail"])
                      .to_csv(index=False, lineterminator="\n"))
    write_json_atomic(out / "report.json", report)
    print(f"tcga-les-check: {report['cases']} cases, best {report['best']}, result {report['result']} -> {out}")
    return 0


def convert(args: argparse.Namespace) -> int:
    from mribreast.artifacts import read_json, write_json_atomic, write_text_atomic
    from mribreast.imaging.masks.local import mask_manifest_frame
    from mribreast.prepare.segmentation.pooled import CLASS_CODES_JSON, _save_mask_atomic

    report = read_json(Path(args.check_report))
    if "conventions" not in report or args.convention not in report["conventions"]:
        raise LesionError(f"{args.check_report} is not a tcga-les-check report")
    reason = (args.accept_unsupported or "").strip()
    if report["result"] != args.convention and not reason:
        raise LesionError(f"the check says {report['result']!r} (best {report['best']}, {report['cases']} cases), not "
                          f"{args.convention!r}: look at the overlays, then repeat with --accept_unsupported \"<reason>\"")
    out, records = Path(args.out_dir), _studies(args.phase_records)
    lesions, audit = read_lesions(args.lesions_zip)
    rows = []
    for lesion in lesions:
        patient, record = lesion["patient_id"], records.get(lesion["patient_id"])
        base = {"patient_id": patient, "lesion_file": lesion["lesion_file"]}
        try:
            if record is None:
                raise LesionError("patient not in the phase records")
            _, enhancement, affine, grid = _load(record)
            mask = grid.place(lesion, args.convention)
        except (LesionError, OSError, ValueError) as error:
            audit.append({**base, "status": "not_converted", "detail": str(error)})
            continue
        target = out / "masks" / f"{patient}.nii.gz"
        _save_mask_atomic(mask.astype(np.uint8), affine, target)
        contrast = enhancement_contrast(enhancement, mask)
        # kept, but listed: a lesion darker than its surroundings is probably on another series
        audit.append({**base, "status": "ok" if contrast > 0 else "ok_no_enhancement", "detail": f"contrast {contrast:.3f}"})
        rows.append({"patient_id": patient, "study_id": record["study_id"], "series_id": record["pre_series"], "slice_id": "",
                     "path": str(target.resolve()), "class_codes": CLASS_CODES_JSON, "source": "manual",
                     "model_id": "uchicago-les", "model_version": ANALYSIS_DOI, "grid_source": record["pre_series"],
                     "training_provenance": "frozen_external", "known_overlap": "none", "fold": ""})
    if not rows:
        raise LesionError("no lesion was converted: " + "; ".join(sorted({a["status"] + " " + a["detail"] for a in audit})[:5]))
    write_text_atomic(out / "mask_manifest.csv", mask_manifest_frame(rows).to_csv(index=False, lineterminator="\n"))
    write_text_atomic(out / "conversion_audit.csv", pd.DataFrame(audit, columns=["patient_id", "lesion_file", "status", "detail"])
                      .to_csv(index=False, lineterminator="\n"))
    write_json_atomic(out / "conversion.json", {
        "schema_version": 1, "convention": args.convention, "check_result": report["result"], "check_cases": report["cases"],
        "accepted_unsupported": reason, "masks": len(rows), "audit": pd.Series([a["status"] for a in audit]).value_counts().to_dict()})
    print(f"tcga-les-convert: {len(rows)} masks ({args.convention}) -> {out / 'mask_manifest.csv'}")
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    for name, func, text in (("tcga-les-check", check, "compare coordinate conventions of the TCIA .les lesions on the images"),
                             ("tcga-les-convert", convert, "TCIA .les lesions -> mask manifest, with a convention chosen by you")):
        p = sub.add_parser(name, help=text, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        p.add_argument("--lesions_zip", required=True, help="TCGA_Segmented_Lesions_UofC.zip")
        p.add_argument("--phase_records", required=True, help="phase_records.csv of stage pooled_data")
        p.add_argument("--out_dir", required=True)
        if func is check:
            p.add_argument("--overlays", type=int, default=10, help="patients with overlay PNGs (one per convention)")
            p.add_argument("--limit", type=int, default=0, help="first N patients only")
        else:
            p.add_argument("--convention", required=True, choices=CONVENTIONS)
            p.add_argument("--check_report", required=True, help="report.json of tcga-les-check")
            p.add_argument("--accept_unsupported", metavar="REASON", help="use a convention the report does not support")
        p.set_defaults(func=func)
