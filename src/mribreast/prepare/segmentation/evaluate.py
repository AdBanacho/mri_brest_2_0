"""S0/S1/S2 evaluation of lesion segmentation and gate G-S (docs/research/pooled-design.md sections 3 and 8).

Every method is run through the same box-prompted pipeline as the final masks (``segment-mri-core``'s
:func:`.pipeline.run_nifti`: early-minus-pre input, context window, clip to the box +- 10 %), against the expert
masks of the segmentation items (``pooled-seg-items``):

* ``mri_core_zero_shot`` / ``sam_zero_shot`` (S0): MRI-CORE encoder + SAM decoder (``num_cls=3``) and plain SAM
  ViT-B, no training.
* ``mri_core_finetuned`` (S1): the ``loco-<collection>`` model on its held-out collection only (never the
  ``final`` model, which saw every collection).
* ``nnunet`` (S2): MAMA-MIA's nnU-Net predictions supplied as mask manifests (no nnU-Net code or weights here). The
  MAMA-MIA nnU-Net was trained on the MAMA-MIA training cases, i.e. on these patients: it is an **optimistic**
  comparator, not a leave-collection-out one.

Prompts: Duke items use the Duke annotation boxes (``tcia`` convention), as at prediction time; the other
collections have no boxes and use the expert mask's tight 3D bounding box (``mask_bbox``).

Outputs (``--out_dir``): ``runs/<method>/<collection>[_axis<k>]/`` (the pipeline's own layout, Dice in
``segmentation_qc.csv``), ``dice_per_case.csv``, ``esm_s4_segmentation.csv`` (ESM S4: Dice by method, held-out
collection and lesion size), ``gate_g_s.json`` and ``evaluation_manifest.json``.

Gate G-S: median Dice of ``mri_core_finetuned`` on the held-out Duke masks >= 0.75; ``incomplete`` when it is missing.
The comparison with nnU-Net (>= its median on the same Duke cases - 0.05) is reported and does not decide. It decided
until 2026-12-30: the user changed the rule after the result was seen (``fail`` under the old rule), because the expert
masks are corrected nnU-Net outputs. ``original_rule_status`` keeps the answer of the old rule. ``pooled-seg-gate``
applies the rule to an existing ``dice_per_case.csv``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast.prepare.segmentation import pooled

EVAL_VERSION = "pooled-seg-eval-v2"   # v2: gate G-S no longer decided by the nnU-Net comparison
GATE_MIN_MEDIAN = 0.75
GATE_NNUNET_MARGIN = 0.05
GATE_RULE = "2026-12-30: held-out Duke median Dice only; nnU-Net comparison reported"
GATE_COLLECTION = "DUKE"
FINETUNED = "mri_core_finetuned"
NNUNET = "nnunet"
ZERO_SHOT = {"mri_core": "mri_core_zero_shot", "sam": "sam_zero_shot"}
METHOD_ORDER = ("mri_core_zero_shot", "sam_zero_shot", FINETUNED, NNUNET)
CASE_COLUMNS = ("method", "fold", "collection", "prompt", "patient_id", "study_id", "status", "dice", "iou",
                "mask_voxels", "reference_voxels", "empty_mask", "size_bin", "longest_mm", "lesion_ml")
SUMMARY_COLUMNS = ("method", "collection", "size_bin", "n_items", "n_evaluated", "dice_median", "dice_q1", "dice_q3",
                   "dice_mean", "empty_rate")


@dataclass(frozen=True)
class MethodSpec:
    method: str                         # one of METHOD_ORDER (not nnunet)
    weights: str                        # mri_core | sam | state_dict
    collections: tuple[str, ...]        # collections evaluated with this model
    fold: str = ""                      # loco-<collection> for fine-tuned models
    checkpoint: str = ""

    @property
    def run_name(self) -> str:
        return self.method if not self.fold else f"{self.method}__{self.fold}"


def method_specs(items: pd.DataFrame, train_dir: str | Path | None, folds: Mapping[str, Mapping[str, Any]], *,
                 zero_shot: Sequence[str] = ("mri_core", "sam"), zero_shot_collections: Sequence[str] | None = None
                 ) -> tuple[list[MethodSpec], list[str]]:
    """Runs to evaluate and notes about runs that cannot be (missing or skipped fold models)."""
    from mribreast.artifacts.core import is_complete, read_json
    from mribreast.prepare.segmentation.train import CHECKPOINT_NAME

    present = [c for c in pooled.SEG_COLLECTIONS if c in set(items["collection"])]
    present += sorted(set(items["collection"]) - set(present))
    notes: list[str] = []
    specs = [MethodSpec(ZERO_SHOT[w], w, tuple(c for c in (zero_shot_collections or present) if c in present))
             for w in zero_shot]
    for name, fold in folds.items():
        if name == "final" or train_dir is None:
            continue
        test = tuple(c for c in fold["test"] if c in present)
        if not test:
            continue
        out = Path(train_dir) / name
        manifest = out / "train_manifest.json"
        if not (is_complete(out) and (out / CHECKPOINT_NAME).is_file()):
            notes.append(f"{name}: no complete fine-tuned model under {out}")
            continue
        if manifest.is_file() and read_json(manifest).get("skipped"):
            notes.append(f"{name}: skipped at training ({read_json(manifest).get('skipped')})")
            continue
        specs.append(MethodSpec(FINETUNED, "state_dict", test, fold=name, checkpoint=str(out / CHECKPOINT_NAME)))
    return specs, notes


def eval_groups(items: pd.DataFrame, collections: Sequence[str]) -> list[tuple[str, str, int, pd.DataFrame]]:
    """``(collection, image_root, slice_axis, items)`` groups: one pipeline run each."""
    chosen = items[items["collection"].isin(collections)]
    groups = []
    for (collection, root, axis), group in chosen.groupby(["collection", "image_root", "slice_axis"], sort=True):
        groups.append((str(collection), str(root), int(axis), group.reset_index(drop=True)))
    return groups


def _run_dir(out_dir: Path, spec: MethodSpec, collection: str, axis: int, n_axes: int, root_index: int,
             n_roots: int) -> Path:
    name = collection + (f"_axis{axis}" if n_axes > 1 else "") + (f"_root{root_index}" if n_roots > 1 else "")
    return out_dir / "runs" / spec.run_name / name


def run_methods(items: pd.DataFrame, specs: Sequence[MethodSpec], out_dir: str | Path,
                make_segmenter: Callable[[MethodSpec], Any], *, reference_manifest: str | Path,
                duke_boxes=None, previews: int = 0, overwrite: bool = False,
                log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Run every spec on its collections; returns one record per pipeline run."""
    from mribreast.imaging.masks.local import LocalFileMaskProvider
    from mribreast.prepare.segmentation import pipeline

    out_dir = Path(out_dir)
    runs = []
    for spec in specs:
        groups = eval_groups(items, spec.collections)
        if not groups:
            continue
        segmenter = make_segmenter(spec)
        overlap = (segmenter.describe().get("training") or {}).get("known_overlap") or pipeline.DEFAULT_KNOWN_OVERLAP
        for collection, root, axis, group in groups:
            same = [g for g in groups if g[0] == collection]
            axes, roots = sorted({g[2] for g in same}), sorted({g[1] for g in same})
            run_dir = _run_dir(out_dir, spec, collection, axis, len(axes), roots.index(root), len(roots))
            use_boxes = collection == GATE_COLLECTION and duke_boxes is not None
            boxes = duke_boxes if use_boxes else pooled.mask_bbox_boxes(group)
            prompt = "annotation_box" if use_boxes else "mask_bbox"
            settings = pipeline.SegmentSettings(input=pooled.INPUT_SPEC, slice_axis=axis, known_overlap=overlap)
            reference = LocalFileMaskProvider(reference_manifest, slice_axis=axis)
            studies = group.loc[:, ["patient_id", "study_id", "series_uids"]]
            log(f"[eval] {spec.run_name} on {collection} (axis {axis}, {len(studies)} studies, prompt {prompt})")
            result = pipeline.run_nifti(studies, boxes, root, segmenter, run_dir, settings, previews=previews,
                                        reference=reference, overwrite=overwrite,
                                        inputs={"method": spec.method, "fold": spec.fold, "collection": collection,
                                                "prompt": prompt, "eval_version": EVAL_VERSION}, log=log)
            runs.append({"method": spec.method, "fold": spec.fold, "collection": collection, "prompt": prompt,
                         "slice_axis": axis, "run_dir": str(run_dir), "n_errors": result["summary"]["n_errors"]})
    return runs


def nnunet_cases(items: pd.DataFrame, manifests: Sequence[str | Path], *, reference_manifest: str | Path
                 ) -> pd.DataFrame:
    """Dice of nnU-Net predicted masks (mask manifests keyed like the items) against the expert masks."""
    from mribreast.contracts import ImageKey
    from mribreast.imaging.masks.local import LocalFileMaskProvider

    reference = LocalFileMaskProvider(reference_manifest)
    providers = [LocalFileMaskProvider(m) for m in manifests]
    rows = []
    for item in items.to_dict("records"):
        key = ImageKey(item["patient_id"], item["study_id"], item["mask_series_id"], "")
        base = {"method": NNUNET, "fold": "", "collection": item["collection"], "prompt": "none",
                "patient_id": item["patient_id"], "study_id": item["study_id"]}
        record = next((r for r in (p.get(key) for p in providers) if r is not None), None)
        if record is None:
            rows.append({**base, "status": "missing_prediction"})
            continue
        pred = np.asarray(record.array) > 0
        ref = np.asarray(reference.get(key).array) > 0
        if pred.shape != ref.shape:
            rows.append({**base, "status": "grid_mismatch"})
            continue
        inter, union = int((pred & ref).sum()), int((pred | ref).sum())
        rows.append({**base, "status": "segmented", "dice": pooled.dice(pred, ref),
                     "iou": inter / union if union else 1.0, "mask_voxels": int(pred.sum()),
                     "reference_voxels": int(ref.sum()), "empty_mask": not pred.any()})
    return pd.DataFrame(rows)


def collect_cases(items: pd.DataFrame, runs: Sequence[Mapping[str, Any]], extra: Sequence[pd.DataFrame] = ()
                  ) -> pd.DataFrame:
    """One row per (method, item): status, Dice, lesion size."""
    frames = []
    for run in runs:
        qc = pd.read_csv(Path(run["run_dir"]) / "segmentation_qc.csv", dtype={"patient_id": str, "study_id": str})
        qc = qc[qc["study_id"].astype(str) != ""]
        frames.append(qc.assign(method=run["method"], fold=run["fold"], collection=run["collection"],
                                prompt=run["prompt"]))
    frames += [f for f in extra if len(f)]
    if not frames:
        return pd.DataFrame(columns=list(CASE_COLUMNS))
    cases = pd.concat(frames, ignore_index=True)
    sizes = items.loc[:, ["study_id", "size_bin", "longest_mm", "lesion_ml"]].astype({"study_id": str})
    cases = cases.drop(columns=[c for c in ("size_bin", "longest_mm", "lesion_ml") if c in cases]).merge(
        sizes, on="study_id", how="left")
    for column in CASE_COLUMNS:
        if column not in cases:
            cases[column] = np.nan
    cases = cases.loc[:, list(CASE_COLUMNS)]
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    cases["_m"] = cases["method"].map(order).fillna(len(order))
    return cases.sort_values(["_m", "collection", "patient_id"], kind="stable").drop(columns="_m").reset_index(drop=True)


def _stats(group: pd.DataFrame) -> dict[str, Any]:
    dice = pd.to_numeric(group["dice"], errors="coerce").dropna()
    evaluated = group[group["status"] == "segmented"]
    empty = evaluated["empty_mask"].astype(str).str.lower().isin(("true", "1"))
    return {"n_items": int(len(group)), "n_evaluated": int(len(dice)),
            "dice_median": float(dice.median()) if len(dice) else np.nan,
            "dice_q1": float(dice.quantile(0.25)) if len(dice) else np.nan,
            "dice_q3": float(dice.quantile(0.75)) if len(dice) else np.nan,
            "dice_mean": float(dice.mean()) if len(dice) else np.nan,
            "empty_rate": float(empty.mean()) if len(evaluated) else np.nan}


def summarize_cases(cases: pd.DataFrame) -> pd.DataFrame:
    """ESM S4: per method x held-out collection (and ``ALL``) x lesion size bin (and ``all``)."""
    rows = []
    for method, by_method in cases.groupby("method", sort=False):
        for collection, group in [*by_method.groupby("collection", sort=True), ("ALL", by_method)]:
            rows.append({"method": method, "collection": collection, "size_bin": "all", **_stats(group)})
            for label in pooled.SIZE_BIN_LABELS:
                part = group[group["size_bin"] == label]
                if len(part):
                    rows.append({"method": method, "collection": collection, "size_bin": label, **_stats(part)})
    return pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))


def gate_g_s(cases: pd.DataFrame, *, min_median: float = GATE_MIN_MEDIAN, margin: float = GATE_NNUNET_MARGIN,
             collection: str = GATE_COLLECTION) -> dict[str, Any]:
    """Gate G-S on the held-out Duke masks (paired with nnU-Net on the cases both segmented)."""
    def dice_of(method: str) -> pd.Series:
        part = cases[(cases["method"] == method) & (cases["collection"] == collection)]
        return pd.to_numeric(part.set_index("study_id")["dice"], errors="coerce").dropna()

    tuned, nnunet = dice_of(FINETUNED), dice_of(NNUNET)
    checks: list[dict[str, Any]] = []
    median = float(tuned.median()) if len(tuned) else None
    checks.append({"check": f"median Dice {FINETUNED} on held-out {collection} >= {min_median}",
                   "value": median, "threshold": min_median, "decides": True,
                   "passed": None if median is None else bool(median >= min_median)})
    paired = sorted(set(tuned.index) & set(nnunet.index))
    if paired:
        ours, theirs = float(tuned[paired].median()), float(nnunet[paired].median())
        checks.append({"check": f"median Dice {FINETUNED} >= nnU-Net - {margin} (paired {collection} cases)",
                       "value": ours, "threshold": theirs - margin, "nnunet_median": theirs, "n_paired": len(paired),
                       "decides": False,
                       "passed": bool(ours >= theirs - margin)})
    else:
        checks.append({"check": f"median Dice {FINETUNED} >= nnU-Net - {margin} (paired {collection} cases)",
                       "value": None, "threshold": None, "n_paired": 0, "decides": False, "passed": None})

    def verdict(outcomes: list[bool | None]) -> str:
        return "fail" if False in outcomes else ("incomplete" if None in outcomes else "pass")

    zero = {m: (float(d.median()) if len(d := dice_of(m)) else None) for m in ZERO_SHOT.values()}
    return {"gate": "G-S", "status": verdict([c["passed"] for c in checks if c["decides"]]),
            "rule": GATE_RULE, "original_rule_status": verdict([c["passed"] for c in checks]), "collection": collection, "n_heldout_cases": int(len(tuned)),
            "checks": checks, "zero_shot_median": zero,
            "s1_needed_by_design": None if zero.get("mri_core_zero_shot") is None
            else bool(zero["mri_core_zero_shot"] < min_median),
            "note": "nnU-Net (MAMA-MIA) was trained on the MAMA-MIA training cases, i.e. on these patients, and the "
                    "expert masks are corrected nnU-Net outputs: an optimistic comparator, reported only"}


def regate(evaluation_dir: str | Path) -> dict[str, Any]:
    """Apply the current gate rule to an existing ``dice_per_case.csv``; a replaced gate file with another content is
    kept as ``gate_g_s.superseded-<n>.json``."""
    from mribreast.artifacts.core import write_json_atomic, write_text_atomic

    out = Path(evaluation_dir)
    gate = gate_g_s(pd.read_csv(out / "dice_per_case.csv", dtype={"study_id": str, "patient_id": str}))
    path = out / "gate_g_s.json"
    if path.is_file():
        previous = path.read_text(encoding="utf-8")
        if json.loads(previous) == json.loads(json.dumps(gate)):
            return gate
        n = 1
        while (kept := out / f"gate_g_s.superseded-{n}.json").exists():
            n += 1
        write_text_atomic(kept, previous)
    write_json_atomic(path, gate)
    return gate


# =========================================================================== command: pooled-seg-eval
def make_eval_segmenter(args: argparse.Namespace, spec: MethodSpec):
    """Segmenter of one method (tests replace this with a fake)."""
    from mribreast.prepare.segmentation.mri_core import MriCoreSegmenter
    from mribreast.prepare.segmentation.train import _device

    repo = Path(args.mri_foundation_repo)
    weights = repo / "pretrained_weights"
    return MriCoreSegmenter(repo, spec.weights, sam_checkpoint=args.sam_checkpoint or weights / "sam_vit_b_01ec64.pth",
                            mri_core_checkpoint=args.mri_core_checkpoint or weights / "mri_foundation.pth",
                            checkpoint=spec.checkpoint or None, device=_device(args.device),
                            batch_size=args.batch_size)


def build(args: argparse.Namespace) -> dict[str, Any]:
    from mribreast.artifacts.core import (code_version, environment_versions, mark_complete, write_json_atomic,
                                          write_text_atomic)
    from mribreast.prepare.segmentation.train import parse_groups

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "COMPLETE").unlink(missing_ok=True)
    items = pooled.read_items(args.items_dir)
    reference = Path(args.items_dir) / "expert_mask_manifest.csv"
    folds = pooled.loco_folds(args.collections, parse_groups(args.group))
    zero_shot = [] if args.zero_shot == ["none"] else list(dict.fromkeys(args.zero_shot))
    specs, notes = method_specs(items, args.train_dir, folds, zero_shot=zero_shot,
                                zero_shot_collections=args.zero_shot_collections)
    duke_boxes = None
    if args.annotation_boxes_file:
        from mribreast.imaging.annotations import load_annotation_boxes

        duke_boxes = load_annotation_boxes(args.annotation_boxes_file, args.box_convention)
    else:
        notes.append("no --annotation_boxes_file: Duke items prompted with their expert-mask boxes")
    runs = run_methods(items, specs, out, lambda spec: make_eval_segmenter(args, spec), reference_manifest=reference,
                       duke_boxes=duke_boxes, previews=args.previews, overwrite=args.overwrite)
    extra = []
    manifests = list(args.nnunet_mask_manifest)
    if args.nnunet_duke_masks_root:
        if duke_boxes is None:
            raise ValueError("--nnunet_duke_masks_root needs --annotation_boxes_file: the boxes decide the slice direction")
        records = pd.read_csv(args.phase_records, dtype=str, keep_default_na=False)
        rows, audit = pooled.map_duke_masks(records, args.nnunet_duke_masks_root, out / "nnunet_duke",
                                            boxes=duke_boxes, model_id="mama-mia-automatic",
                                            known_overlap="MAMA-MIA automatic (nnU-Net) masks mapped onto our Duke grid",
                                            case_series=pooled.duke_case_series(args.mama_table) if args.mama_table else None)
        if len(rows):
            from mribreast.imaging.masks.local import mask_manifest_frame

            path = out / "nnunet_duke" / "mask_manifest.csv"
            write_text_atomic(path, mask_manifest_frame(rows.to_dict("records")).to_csv(index=False, lineterminator="\n"))
            manifests.append(str(path))
        write_text_atomic(out / "nnunet_duke" / "mapping_audit.csv", audit.to_csv(index=False, lineterminator="\n"))
    if manifests:
        extra.append(nnunet_cases(items, manifests, reference_manifest=reference))
    else:
        notes.append("no nnU-Net predictions supplied (S2 not evaluated)")
    cases = collect_cases(items, runs, extra)
    summary = summarize_cases(cases)
    gate = gate_g_s(cases)
    write_text_atomic(out / "dice_per_case.csv", cases.to_csv(index=False, lineterminator="\n"))
    write_text_atomic(out / "esm_s4_segmentation.csv", summary.to_csv(index=False, lineterminator="\n"))
    write_json_atomic(out / "gate_g_s.json", gate)
    payload = {"schema_version": 1, "version": EVAL_VERSION, "runs": runs, "notes": notes,
               "methods": [s.__dict__ for s in specs], "nnunet_manifests": manifests, "gate": gate["status"],
               "items_dir": str(args.items_dir), "train_dir": str(args.train_dir or ""),
               "code_version": code_version(), "environment": environment_versions(),
               "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    write_json_atomic(out / "evaluation_manifest.json", payload)
    if not any(r["n_errors"] for r in runs):
        mark_complete(out, {"gate": gate["status"]})
    return payload


def _cmd_eval(args: argparse.Namespace) -> int:
    payload = build(args)
    print(json.dumps({"gate": payload["gate"], "runs": len(payload["runs"]), "notes": payload["notes"]}, sort_keys=True))
    return 1 if any(r["n_errors"] for r in payload["runs"]) else 0


def _cmd_gate(args: argparse.Namespace) -> int:
    print(json.dumps(regate(args.evaluation_dir), sort_keys=True))
    return 0


def add_parser(sub) -> None:
    """Subcommands ``pooled-seg-eval`` and ``pooled-seg-gate`` (registered in ``mribreast.prepare.cli``)."""
    g = sub.add_parser("pooled-seg-gate", help="apply the gate G-S rule to an existing dice_per_case.csv")
    g.add_argument("--evaluation_dir", required=True)
    g.set_defaults(func=_cmd_gate)
    p = sub.add_parser("pooled-seg-eval", help="S0/S1/S2: Dice per held-out collection and lesion size, gate G-S",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--items_dir", required=True)
    p.add_argument("--train_dir", default=None, help="pooled-seg-train output (<fold>/segmenter_state_dict.pt)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--mri_foundation_repo", required=True)
    p.add_argument("--sam_checkpoint", default=None)
    p.add_argument("--mri_core_checkpoint", default=None)
    p.add_argument("--annotation_boxes_file", default=None, help="Duke boxes: prompts of the Duke items")
    p.add_argument("--box_convention", choices=("tcia", "legacy"), default="tcia")
    p.add_argument("--zero_shot", nargs="+", choices=("mri_core", "sam", "none"), default=["mri_core", "sam"])
    p.add_argument("--zero_shot_collections", nargs="+", type=str.upper, default=None,
                   help="collections of the zero-shot runs (default: all; the design's S0 needs DUKE)")
    p.add_argument("--nnunet_mask_manifest", action="append", default=[],
                   help="mask manifest of nnU-Net predictions keyed like the items (repeatable)")
    p.add_argument("--nnunet_duke_masks_root", default=None,
                   help="MAMA-MIA automatic (nnU-Net) DUKE masks <DUKE_nnn>.nii.gz, mapped onto our Duke grid")
    p.add_argument("--phase_records", default=None, help="needed with --nnunet_duke_masks_root")
    p.add_argument("--mama_table", default=None, help="MAMA-MIA table: assigns the --nnunet_duke_masks_root masks by series uid")
    p.add_argument("--collections", nargs="+", type=str.upper, default=list(pooled.SEG_COLLECTIONS))
    p.add_argument("--group", action="append", default=[], metavar="NAME=C1,C2")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--previews", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=_cmd_eval)


__all__ = ["CASE_COLUMNS", "FINETUNED", "GATE_MIN_MEDIAN", "GATE_NNUNET_MARGIN", "MethodSpec", "NNUNET",
           "SUMMARY_COLUMNS", "collect_cases", "eval_groups", "gate_g_s", "method_specs", "nnunet_cases",
           "regate", "run_methods", "summarize_cases", "add_parser"]
