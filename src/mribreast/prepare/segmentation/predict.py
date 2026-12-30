"""S3: predicted lesion masks for the Duke patients without an expert mask, their QC, and the unified mask manifest
of the pooled study (docs/research/pooled-design.md section 3).

``pooled-seg-predict``
    The S1 ``final`` model (``--checkpoint``, loaded as ``--weights state_dict``) prompted with the Duke annotation
    boxes (``tcia`` convention) on every Duke study of the phase records whose patient has no expert mask (the 631
    non-NAC patients on the full cohort). Same pipeline and input as the evaluation (early minus pre). Output
    ``<out_dir>/``: the ``segment-mri-core`` layout (``masks/``, ``mask_manifest.csv`` with ``source=predicted``,
    ``training_provenance=frozen_external``, ``prompt_source=annotation_box`` and ``known_overlap`` = the collections
    that trained the segmenter), plus

    * ``qc_flags.csv``: per study ``mask_ml``, ``flag_empty`` (no voxel), ``flag_outside_box`` (> 10 % of the raw
      prediction fell outside the box +- 10 % and was clipped), ``flag_volume_outlier`` (log10 volume outside the
      Tukey fences, 1.5 IQR, of the non-empty masks), ``any_flag``;
    * ``qc_sheet.csv`` + ``qc_sheet/<study>.png``: 30 studies drawn with a fixed seed for visual review (blank
      ``reviewer_verdict``/``reviewer_note`` columns), the slice with the largest mask, image | overlay;
    * ``qc_summary.json``: flag counts (ESM S4 "QC counts").

``pooled-seg-unify``
    One mask manifest over all collections for the pooled image branch: MAMA-MIA expert masks (ISPY1/ISPY2/NACT),
    Duke expert masks mapped onto our grid (291 NAC), TCGA lesion masks when a manifest is supplied (the UChicago
    ``.les`` convention is still unverified, TC-D-TCGA-07), and the predicted Duke masks. Expert masks win over
    predictions for the same study. Extra columns ``collection, mask_origin, image_root, qc_flag``; ``source`` stays
    ``manual`` or ``predicted`` per row (``mask_kind`` must accept both, see ``unified_summary.json`` limitations).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast.prepare.segmentation import pooled

QC_SAMPLE = 30
QC_SEED = 20261223
OUTSIDE_BOX_LIMIT = 0.10
TUKEY_K = 1.5
FLAG_COLUMNS = ("patient_id", "study_id", "status", "mask_voxels", "mask_ml", "frac_removed_by_clip",
                "flag_empty", "flag_outside_box", "flag_volume_outlier", "any_flag")
SHEET_COLUMNS = ("sample_rank", "patient_id", "study_id", "mask_path", "preview", "mask_ml", "any_flag",
                 "flag_empty", "flag_outside_box", "flag_volume_outlier", "reviewer_verdict", "reviewer_note")
UNIFIED_EXTRA = ("collection", "mask_origin", "image_root", "qc_flag")
ORIGINS = ("expert_mama_mia", "expert_duke_mapped", "tcga_lesion", "predicted_mri_core")


# =========================================================================== studies to predict
def duke_studies(records: pd.DataFrame, exclude_patients: Sequence[str] = ()) -> pd.DataFrame:
    """Duke studies of the phase records (pre|early series) whose patient is not in ``exclude_patients``."""
    duke = records[records["source"].astype(str) == "duke"].astype(str)
    duke = duke[~duke["patient_id"].isin(set(exclude_patients))]
    duke = duke[duke["early_series"].ne("") & duke["early_series"].ne(duke["pre_series"])]
    out = duke.loc[:, ["patient_id", "study_id", "image_root"]].copy()
    out["series_uids"] = duke["pre_series"] + "|" + duke["early_series"]
    return out.sort_values(["patient_id", "study_id"], kind="stable").reset_index(drop=True)


# =========================================================================== QC
def _flag(value: Any) -> bool:
    return str(value).strip().lower() in ("true", "1", "1.0")


def qc_flags(qc: pd.DataFrame, manifest: pd.DataFrame, *, outside_limit: float = OUTSIDE_BOX_LIMIT,
             tukey_k: float = TUKEY_K) -> pd.DataFrame:
    """Flags per segmented study (``qc``: ``segmentation_qc.csv``; ``manifest``: its mask manifest, absolute paths)."""
    import nibabel as nib

    done = qc[qc["status"] == "segmented"].copy()
    paths = dict(zip(manifest["study_id"].astype(str), manifest["path"]))
    volumes = []
    for row in done.to_dict("records"):
        path = paths.get(str(row["study_id"]))
        zooms = nib.load(str(path)).header.get_zooms()[:3] if path else (np.nan,) * 3
        volumes.append(float(row["mask_voxels"]) * float(np.prod(zooms)) / 1000.0)
    done["mask_ml"] = volumes
    done["flag_empty"] = done["mask_voxels"].astype(float) <= 0
    done["flag_outside_box"] = pd.to_numeric(done["frac_removed_by_clip"], errors="coerce").fillna(0.0) > outside_limit
    positive = done.loc[~done["flag_empty"], "mask_ml"].astype(float)
    done["flag_volume_outlier"] = False
    if len(positive) >= 4:
        logs = np.log10(positive)
        q1, q3 = float(logs.quantile(0.25)), float(logs.quantile(0.75))
        low, high = q1 - tukey_k * (q3 - q1), q3 + tukey_k * (q3 - q1)
        outlier = (logs < low) | (logs > high)
        done.loc[outlier.index, "flag_volume_outlier"] = outlier.values
    done["any_flag"] = done["flag_empty"] | done["flag_outside_box"] | done["flag_volume_outlier"]
    return done.loc[:, list(FLAG_COLUMNS)].reset_index(drop=True)


def qc_sample(flags: pd.DataFrame, n: int = QC_SAMPLE, seed: int = QC_SEED) -> pd.DataFrame:
    """``n`` segmented studies drawn without replacement with a fixed seed (order = draw order)."""
    if flags.empty:
        return flags.iloc[0:0]
    ordered = flags.sort_values("study_id", kind="stable").reset_index(drop=True)
    picks = np.random.default_rng(seed).permutation(len(ordered))[: min(n, len(ordered))]
    sample = ordered.iloc[picks].reset_index(drop=True)
    sample.insert(0, "sample_rank", np.arange(1, len(sample) + 1))
    return sample


def write_preview(study: Mapping[str, Any], mask_path: str | Path, out: Path, *, slice_axis: int = 2) -> str:
    """Image | overlay PNG of the slice with the largest mask; returns the PNG path (relative to ``out``'s parent)."""
    import nibabel as nib

    from mribreast.imaging.masks.preview import write_mask_preview
    from mribreast.imaging.slices import extract_slice
    from mribreast.prepare.segmentation.pipeline import clip_range, clipped_slice, load_input_volume

    volume, _, _ = load_input_volume(str(study["series_uids"]).split("|"), study["image_root"], pooled.INPUT_SPEC)
    mask = np.asanyarray(nib.load(str(mask_path)).dataobj) > 0
    areas = mask.sum(axis=tuple(a for a in range(3) if a != slice_axis))
    best = int(np.argmax(areas))
    lo, hi = clip_range(volume, pooled.CLIP_PERCENTILES)
    png, _ = write_mask_preview(clipped_slice(volume, slice_axis, best, lo, hi),
                                extract_slice(mask.astype(np.uint8), slice_axis, best, channel_first=False),
                                # a suffix for write_mask_preview to replace: with_suffix() here would cut study ids
                                out.with_name(out.name + ".preview"), metadata={"slice_index": best, "slice_axis": slice_axis})
    return png.name


# =========================================================================== unified manifest
def unified_manifest(parts: Sequence[tuple[pd.DataFrame, str]], records: pd.DataFrame | None = None,
                     flags: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Concatenate mask manifests (absolute paths) labelled with their origin; expert rows win over predicted ones
    for the same study. Returns the manifest and per-collection/origin counts."""
    from mribreast.imaging.masks.local import MASK_MANIFEST_OPTIONAL, MASK_MANIFEST_REQUIRED

    info = {}
    if records is not None and len(records):
        info = {(r["patient_id"], r["study_id"]): r for r in records.astype(str).to_dict("records")}
    flagged = set() if flags is None else set(flags.loc[flags["any_flag"].map(_flag), "study_id"].astype(str))
    frames = []
    for frame, origin in parts:
        if origin not in ORIGINS:
            raise ValueError(f"unknown mask origin {origin!r}")
        if frame is None or not len(frame):
            continue
        part = frame.astype(str).copy()
        part["mask_origin"] = origin
        frames.append(part)
    columns = [*MASK_MANIFEST_REQUIRED, *MASK_MANIFEST_OPTIONAL, "prompt_source", *UNIFIED_EXTRA]
    if not frames:
        return pd.DataFrame(columns=columns), {"rows": 0}
    merged = pd.concat(frames, ignore_index=True)
    for column in ("prompt_source", *MASK_MANIFEST_OPTIONAL):
        merged[column] = merged[column].fillna("") if column in merged else ""
    merged["_expert"] = ~merged["mask_origin"].eq("predicted_mri_core")
    merged = merged.sort_values("_expert", ascending=False, kind="stable")
    duplicated = merged.duplicated(["patient_id", "study_id"], keep="first")
    dropped = int(duplicated.sum())
    merged = merged[~duplicated].drop(columns="_expert")
    key_dup = merged.duplicated(["patient_id", "study_id", "series_id", "slice_id", "fold"])
    if key_dup.any():
        raise ValueError(f"duplicate mask keys in the unified manifest: {merged.loc[key_dup, 'study_id'].tolist()[:3]}")
    merged["collection"] = [info.get((p, s), {}).get("collection", "") for p, s in zip(merged["patient_id"], merged["study_id"])]
    merged["image_root"] = [info.get((p, s), {}).get("image_root", "") for p, s in zip(merged["patient_id"], merged["study_id"])]
    merged["qc_flag"] = [("1" if s in flagged else "0") if o == "predicted_mri_core" else ""
                         for s, o in zip(merged["study_id"], merged["mask_origin"])]
    merged = merged.loc[:, columns].sort_values(["collection", "mask_origin", "patient_id"], kind="stable")
    counts = {f"{c or '(no phase record)'}:{o}": int(n) for (c, o), n in
              merged.groupby(["collection", "mask_origin"]).size().items()}
    return merged.reset_index(drop=True), {"rows": int(len(merged)), "counts": counts,
                                           "predicted_dropped_for_expert": dropped,
                                           "no_phase_record": int((merged["collection"] == "").sum())}


# =========================================================================== commands
def make_predict_segmenter(args: argparse.Namespace):
    """The fine-tuned final model (tests replace this with a fake)."""
    from mribreast.prepare.segmentation.mri_core import MriCoreSegmenter
    from mribreast.prepare.segmentation.train import _device

    return MriCoreSegmenter(args.mri_foundation_repo, "state_dict", checkpoint=args.checkpoint,
                            device=_device(args.device), batch_size=args.batch_size)


def _read(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def predict(args: argparse.Namespace) -> dict[str, Any]:
    from mribreast.artifacts.core import write_json_atomic, write_text_atomic
    from mribreast.imaging.annotations import load_annotation_boxes
    from mribreast.imaging.masks.local import read_mask_manifest
    from mribreast.prepare.segmentation import pipeline

    out = Path(args.out_dir)
    records = _read(args.phase_records)
    exclude: set[str] = set()
    for manifest in args.exclude_mask_manifest:
        exclude |= set(read_mask_manifest(manifest)["patient_id"])
    studies = duke_studies(records, sorted(exclude))
    if args.limit:
        studies = studies.head(args.limit)
    roots = sorted(set(studies["image_root"]))
    if len(roots) > 1:
        raise ValueError(f"Duke studies come from several image roots: {roots}")
    segmenter = make_predict_segmenter(args)
    training = segmenter.describe().get("training") or {}
    overlap = training.get("known_overlap") or pipeline.DEFAULT_KNOWN_OVERLAP
    settings = pipeline.SegmentSettings(input=pooled.INPUT_SPEC, slice_axis=2, known_overlap=overlap,
                                        training_provenance="frozen_external")
    boxes = load_annotation_boxes(args.annotation_boxes_file, args.box_convention)
    result = pipeline.run_nifti(studies.loc[:, ["patient_id", "study_id", "series_uids"]], boxes,
                                roots[0] if roots else ".", segmenter, out, settings, previews=args.previews,
                                overwrite=args.overwrite,
                                inputs={"phase_records": str(args.phase_records), "excluded_patients": len(exclude),
                                        "exclude_mask_manifest": list(args.exclude_mask_manifest),
                                        "box_convention": args.box_convention, "fold": training.get("fold", "")})
    qc = pd.read_csv(out / "segmentation_qc.csv", dtype={"patient_id": str, "study_id": str})
    manifest = read_mask_manifest(out / "mask_manifest.csv")
    flags = qc_flags(qc, manifest)
    write_text_atomic(out / "qc_flags.csv", flags.to_csv(index=False, lineterminator="\n"))
    sample = qc_sample(flags, args.qc_sample, args.qc_seed)
    paths = dict(zip(manifest["study_id"].astype(str), manifest["path"]))
    by_study = {r["study_id"]: r for r in studies.to_dict("records")}
    previews = []
    for row in sample.to_dict("records"):
        name = pooled.safe_name(row["study_id"])
        preview = ""
        if args.qc_previews and not _flag(row["flag_empty"]):
            try:
                preview = "qc_sheet/" + write_preview(by_study[row["study_id"]], paths[row["study_id"]],
                                                      out / "qc_sheet" / name)
            except (OSError, ValueError, KeyError) as error:
                preview = f"error: {error}"
        previews.append(preview)
    sheet = sample.assign(mask_path=[paths.get(s, "") for s in sample["study_id"]], preview=previews,
                          reviewer_verdict="", reviewer_note="")
    sheet = sheet.reindex(columns=list(SHEET_COLUMNS))
    write_text_atomic(out / "qc_sheet.csv", sheet.to_csv(index=False, lineterminator="\n"))
    summary = {"n_studies": int(len(studies)), "n_segmented": int(len(flags)),
               "status_counts": result["summary"]["status_counts"],
               "flag_empty": int(flags["flag_empty"].sum()), "flag_outside_box": int(flags["flag_outside_box"].sum()),
               "flag_volume_outlier": int(flags["flag_volume_outlier"].sum()), "any_flag": int(flags["any_flag"].sum()),
               "outside_box_limit": OUTSIDE_BOX_LIMIT, "tukey_k": TUKEY_K, "qc_sample": int(len(sheet)),
               "qc_seed": args.qc_seed, "known_overlap": overlap, "segmenter_fold": training.get("fold", "")}
    write_json_atomic(out / "qc_summary.json", summary)
    return {**summary, "n_errors": result["summary"]["n_errors"]}


def _cmd_predict(args: argparse.Namespace) -> int:
    summary = predict(args)
    print(json.dumps({k: summary[k] for k in ("n_studies", "n_segmented", "any_flag", "n_errors")}, sort_keys=True))
    return 1 if summary["n_errors"] else 0


def unify(args: argparse.Namespace) -> dict[str, Any]:
    from mribreast.artifacts.core import mark_complete, read_json, write_json_atomic, write_text_atomic
    from mribreast.imaging.masks.local import read_mask_manifest

    out = Path(args.out_dir)
    (out / "COMPLETE").unlink(missing_ok=True)
    parts: list[tuple[pd.DataFrame, str]] = []
    limitations = []
    sources = {"mama_mask_manifest": ("expert_mama_mia", args.mama_mask_manifest),
               "duke_expert_manifest": ("expert_duke_mapped", args.duke_expert_manifest),
               "tcga_mask_manifest": ("tcga_lesion", args.tcga_mask_manifest),
               "predicted_manifest": ("predicted_mri_core", args.predicted_manifest)}
    for name, (origin, path) in sources.items():
        if path and Path(path).is_file():
            parts.append((read_mask_manifest(path), origin))
        else:
            limitations.append(f"no {origin} masks ({name} {'missing' if path else 'not given'})")
    records = _read(args.phase_records) if args.phase_records else None
    flags = _read(args.qc_flags) if args.qc_flags and Path(args.qc_flags).is_file() else None
    frame, counts = unified_manifest(parts, records, flags)
    gate = read_json(args.gate) if args.gate and Path(args.gate).is_file() else {"status": "not evaluated"}
    if not (args.tcga_mask_manifest and Path(args.tcga_mask_manifest).is_file()):
        limitations.append("TCGA lesion masks not included: the UChicago .les coordinate base/axes are unverified "
                           "(docs/datasets/tcga-breast-radiogenomics.md TC-D-TCGA-07)")
    if frame["source"].nunique() > 1:
        limitations.append("rows mix source=manual (expert) and source=predicted: train with mask_kind=mixed "
                           "(manual or predicted accept one kind only)")
    if gate.get("status") != "pass":
        limitations.append(f"gate G-S is '{gate.get('status')}': no mask-based run on Duke non-NAC patients before it "
                           "passes (pooled-design section 8)")
    write_text_atomic(out / "mask_manifest.csv", frame.to_csv(index=False, lineterminator="\n"))
    if args.completeness_dir:
        _check_masks(args, records, frame, out / "mask_manifest.csv")
    summary = {"schema_version": 1, **counts, "gate_g_s": gate.get("status"), "limitations": limitations,
               "inputs": {k: str(v or "") for k, (_, v) in sources.items()},
               "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    write_json_atomic(out / "unified_summary.json", summary)
    mark_complete(out, {"rows": counts.get("rows", 0)})
    return summary


def _check_masks(args: argparse.Namespace, records: pd.DataFrame | None, frame: pd.DataFrame, manifest: Path) -> None:
    """Completeness parts ``masks`` and ``masks_tcga``: every study of the phase records has a lesion mask or a reason."""
    from mribreast.prepare import completeness

    if records is None:
        raise ValueError("--completeness_dir needs --phase_records")
    rows = completeness.mask_outcomes(records, frame, mama_manifest=args.mama_mask_manifest,
                                      tcga_manifest=args.tcga_mask_manifest, predicted_manifest=args.predicted_manifest)
    files = {"records": args.phase_records, "manifest": manifest}
    for part, tcga in (("masks", False), ("masks_tcga", True)):
        chosen = [r for r in rows if (r["collection"] == "TCGA-BRCA") == tcga]
        print(completeness.describe(completeness.write_part(
            args.completeness_dir, part, chosen, files=files, absent=() if chosen else ("studies in the phase records",))))


def _cmd_unify(args: argparse.Namespace) -> int:
    summary = unify(args)
    print(json.dumps({k: summary.get(k) for k in ("rows", "counts", "gate_g_s")}, sort_keys=True))
    return 0 if summary.get("rows") else 1


def add_parser(sub) -> None:
    """Subcommands ``pooled-seg-predict`` and ``pooled-seg-unify`` (registered in ``mribreast.prepare.cli``)."""
    p = sub.add_parser("pooled-seg-predict", help="S3: final segmenter on Duke patients without expert masks + QC",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase_records", required=True)
    p.add_argument("--checkpoint", required=True, help="pooled-seg-train final/segmenter_state_dict.pt")
    p.add_argument("--annotation_boxes_file", required=True)
    p.add_argument("--box_convention", choices=("tcia", "legacy"), default="tcia")
    p.add_argument("--exclude_mask_manifest", action="append", default=[],
                   help="patients of these manifests are not predicted (the Duke expert masks)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--mri_foundation_repo", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--previews", type=int, default=0)
    p.add_argument("--qc_sample", type=int, default=QC_SAMPLE)
    p.add_argument("--qc_seed", type=int, default=QC_SEED)
    p.add_argument("--no_qc_previews", dest="qc_previews", action="store_false")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=_cmd_predict)
    p = sub.add_parser("pooled-seg-unify", help="one mask manifest over all collections (expert + predicted)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--phase_records", default=None, help="adds collection and image_root per row")
    p.add_argument("--mama_mask_manifest", default=None)
    p.add_argument("--duke_expert_manifest", default=None, help="pooled-seg-items duke_expert/mask_manifest.csv")
    p.add_argument("--tcga_mask_manifest", default=None)
    p.add_argument("--predicted_manifest", default=None, help="pooled-seg-predict mask_manifest.csv")
    p.add_argument("--qc_flags", default=None, help="pooled-seg-predict qc_flags.csv (qc_flag column)")
    p.add_argument("--completeness_dir", default=None, help="writes masks.json, masks_tcga.json and their review lists")
    p.add_argument("--gate", default=None, help="pooled-seg-eval gate_g_s.json")
    p.set_defaults(func=_cmd_unify)


__all__ = ["FLAG_COLUMNS", "ORIGINS", "QC_SAMPLE", "QC_SEED", "SHEET_COLUMNS", "UNIFIED_EXTRA", "duke_studies",
           "predict", "qc_flags", "qc_sample", "unified_manifest", "unify", "add_parser"]
