"""Validation: load saved fold artifacts, verify identity, tune thresholds on the threshold split,
evaluate once on the outer fold, publish ``<validation_root>/<train_id>/<eval_id>/`` atomically.

Data usage per ``selection_split`` (recorded in ``evaluation_manifest.json``):

=========  =======================  ======================  ===========
mode       checkpoint selection     threshold tuning        evaluation
=========  =======================  ======================  ===========
shared     calibration              calibration             outer_eval
separate   selection                threshold               outer_eval
outer      outer_eval (historical)  outer_eval              outer_eval
=========  =======================  ======================  ===========

Order inside one fold (every fitted step uses the threshold-tuning rows only): branch probabilities (seed-ensemble
mean) -> alpha (``fusion_alpha_selection=inner``) and fusion on raw probabilities -> aggregation to the report unit ->
recalibration of every branch and of the fused probability (``recalibration=platt``) -> thresholds on the recalibrated
scale -> one evaluation of the outer fold.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from mribreast import CONFIG_SCHEMA_VERSION, MANIFEST_SCHEMA_VERSION
from mribreast.artifacts import (ArtifactMismatch, atomic_dir, code_version, environment_versions, file_fingerprint,
                                 is_complete, mark_complete, read_json, write_json_atomic, write_text_atomic)
from mribreast.config import schema
from mribreast.contracts import (LABEL, PATIENT_ID, STUDY_ID, BranchTrainer, CohortTable, FoldData, predictions_frame)
from mribreast.protocol import splits
from mribreast.protocol.auxiliary import auxiliary_fingerprint
from mribreast.protocol.fusion import branch_frame, choose_alpha, fuse_aligned, fuse_probabilities
from mribreast.protocol.heads import TRAINED_EVERY_FOLD, HeadInputs, head_fold, never_evaluated
from mribreast.protocol.manifests import (EVALUATION_MANIFEST, SPLIT_MANIFEST, TRAIN_MANIFEST, check_schema,
                                          cohort_csv_text, prepared_frame, text_fingerprint, verify_fold,
                                          verify_train_manifest)
from mribreast.protocol.recalibration import PlattModel, fit_platt
from mribreast.protocol.thresholds import decide, tune_branch_thresholds
from mribreast.reporting import plots, tables
from mribreast.reporting.report import validation_report

log = logging.getLogger(__name__)


def _units(table: pd.DataFrame, probs: Mapping[str, np.ndarray], unit: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Aggregate study rows to the report unit. ``patient``: mean probability per patient (first-seen order)."""
    if unit == "study":
        return table.reset_index(drop=True), dict(probs)
    if unit != "patient":
        raise ValueError(f"unknown report_unit {unit!r}")
    codes, uniques = pd.factorize(table[PATIENT_ID].astype(str), sort=False)
    out = pd.DataFrame({PATIENT_ID: uniques.astype(str)})
    out[STUDY_ID] = [ "|".join(table[STUDY_ID].astype(str).to_numpy()[codes == i]) for i in range(len(uniques))]
    labels = table[LABEL].astype(int).to_numpy()
    out[LABEL] = [int(labels[codes == i][0]) for i in range(len(uniques))]
    aggregated = {}
    for branch, p in probs.items():
        sums = np.zeros((len(uniques), p.shape[1]))
        np.add.at(sums, codes, p)
        aggregated[branch] = sums / np.bincount(codes)[:, None]
    return out, aggregated


def _predict(trainers: Mapping[str, BranchTrainer], predictors: Mapping[str, Any], frame: pd.DataFrame,
             num_classes: int, alpha: float) -> tuple[pd.DataFrame, dict[str, np.ndarray], list[str]]:
    """Predict every branch; drop studies a branch could not score (all-NaN rows, e.g. mask policy ``drop``).

    A study excluded by ANY branch is excluded from ALL branches and fusion, so every branch is
    evaluated on the same denominator.  Returns (kept frame, fused probabilities, excluded study ids).
    """
    raw = {b: np.asarray(predictors[b].predict_proba(frame), dtype=float) for b in predictors}
    keep = np.ones(len(frame), dtype=bool)
    for b, p in raw.items():
        if p.shape[0] != len(frame):
            raise ValueError(f"branch {b} returned {p.shape[0]} rows for {len(frame)} studies")
        nan_rows = np.isnan(p).any(axis=1)
        if np.isnan(p[nan_rows]).sum() != nan_rows.sum() * p.shape[1]:
            raise ValueError(f"branch {b} returned partially missing probability rows")
        keep &= ~nan_rows
    excluded = frame.loc[~keep, STUDY_ID].astype(str).tolist()
    kept = frame.loc[keep].reset_index(drop=True)
    if kept.empty:
        raise ValueError("every study was excluded by the branch policies; nothing to evaluate")
    ids = kept[STUDY_ID].astype(str).tolist()
    per_branch = {b: branch_frame(ids, p[keep], num_classes, b) for b, p in raw.items()}
    return kept, fuse_aligned(ids, per_branch, num_classes, alpha), excluded


def _refuse(predictions: Mapping[str, np.ndarray], alpha: float) -> dict[str, np.ndarray]:
    """The same branch probabilities with another fusion weight."""
    return {**predictions, "fusion": fuse_probabilities(predictions["image"], predictions["tabular"], alpha)}


RECALIBRATION_FILE = "recalibration_parameters.csv"
MEMBERS_FILE = "predictions_members.csv"


def _member_rows(fold: int, image: Any, frame: pd.DataFrame, kept: pd.DataFrame, predictions: Mapping[str, np.ndarray],
                 alpha: float, unit: str, positive: int) -> list[pd.DataFrame]:
    """Outer predictions of every member of an image seed ensemble (as trained, not recalibrated), so that the spread
    over training seeds can be reported without more trainings. ``fusion`` uses the weight of the ensemble. Uses the
    probabilities of the predict call just made on ``frame``; nothing is selected or tuned on them."""
    members = getattr(image, "last_member_probabilities", None)
    if members is None:
        return []
    keep = frame[STUDY_ID].astype(str).isin(set(kept[STUDY_ID].astype(str))).to_numpy()
    out = []
    for seed, p in zip(image.seeds, members):
        probs = {"image": p[keep]}
        if "tabular" in predictions:
            probs["fusion"] = fuse_probabilities(probs["image"], predictions["tabular"], alpha)
        units, values = _units(kept, probs, unit)
        out += [pd.DataFrame({"fold": fold, "seed": int(seed), "branch": b, PATIENT_ID: units[PATIENT_ID],
                              STUDY_ID: units[STUDY_ID], LABEL: units[LABEL], "probability_raw": v[:, positive]})
                for b, v in values.items()]
    return out


def _with_raw(rows: pd.DataFrame, raw: np.ndarray | None, reported: np.ndarray, positive: int) -> pd.DataFrame:
    """Recalibrated runs: positive-class probability before and after recalibration (``prob_*`` = after)."""
    if raw is None:
        return rows
    return rows.assign(probability_raw=raw[:, positive], probability_recalibrated=reported[:, positive])


def _recalibration_report(params: pd.DataFrame, roles: tuple[str, ...]) -> str:
    lines = ["", "## Probability recalibration", "",
             "Every probability, threshold and metric above is on the recalibrated scale: "
             "`logit(p) = intercept + slope * logit(p_raw)`, fitted per fold and branch on the inner "
             f"{'+'.join(roles)} rows. The fused probability is mixed from the raw branch probabilities and then "
             "recalibrated itself. `intercept_only` = the fitted slope was not positive (or the scores were constant), "
             "so only the intercept was fitted and the ranking is unchanged.", "",
             "| fold | branch | method | intercept | slope | rows | positive |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r.fold} | {r.branch} | {r.method} | {r.intercept:.4f} | {r.slope:.4f} | {r.n} | {r.n_positive} |"
              for r in params.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def _check_applied_once(out_dir: Path, head: str | None) -> None:
    """split_scheme=final: the external test set is evaluated once per trained model and head, with one evaluation
    setting. ``head``: the evaluated extra head, ``None`` = the main target."""
    others = sorted(p.name for p in out_dir.parent.glob("ev-*") if p != out_dir and is_complete(p)
                    and read_json(p / EVALUATION_MANIFEST).get("evaluated_head", {}).get("head") == head) \
        if out_dir.parent.is_dir() else []
    if others:
        raise ArtifactMismatch(f"split_scheme=final evaluates the external test set once; {out_dir.parent} already holds "
                               f"{others}. A second evaluation setting would be chosen on the test set")


def _head_report(info: Mapping[str, Any]) -> str:
    lines = ["", "## Evaluated head", "",
             f"Head `{info['head']}` of a multi-task network trained with main target "
             f"`{info['trained_with_main_target']}`. {info['note'][0].upper()}{info['note'][1:]}.", "",
             "| fold | fit | threshold | evaluated | of these without a main label |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {k} | {v['fit_studies']} | {v['threshold_studies']} | {v['outer_studies']} | "
              f"{v['outer_studies_without_main_label']} |" for k, v in info["folds"].items()]
    lines += ["", f"Never evaluated (no main label, so they trained every fold): {info['never_evaluated_studies']}."]
    return "\n".join(lines) + "\n"


def _csv(frame: pd.DataFrame) -> str:
    return frame.to_csv(index=False, lineterminator="\n")


def _fit_partner(head: HeadInputs, rows: Any, fold: int, seed: int, directory: Path) -> Any:
    """Tabular partner (T0 / AGE) of an evaluated head, fitted on the head's fit rows of this fold."""
    out = directory / f"fold_{fold}" / "tabular"
    out.mkdir(parents=True)
    predictor = head.tabular.fit(FoldData(fold=fold, fit=rows.fit.copy(), selection=rows.selection.copy(), seed=seed,
                                          output_dir=out))
    predictor.save(out)
    return predictor


def _check_head_classes(name: str, fold: int, head: str, frame: pd.DataFrame, num_classes: int) -> None:
    missing = sorted(set(range(num_classes)) - set(frame[LABEL].astype(int)))
    if missing:
        raise ValueError(f"fold {fold}: head {head} has no {name} patient of class(es) {missing}; its thresholds cannot "
                         "be set without held-out labels")


PARTNER_DIR = "head_models"


def run_validation(cfg: Mapping[str, Any], cohort: CohortTable, trainers: Mapping[str, BranchTrainer], *,
                   checkpoint_root: Path, validation_root: Path, input_fingerprints: Mapping[str, str],
                   head: HeadInputs | None = None) -> Path:
    """Evaluate a complete training run; return the published evaluation directory.

    ``cohort`` is always the cohort of the main target: it identifies the training. ``head`` (required when
    ``eval_head`` is not ``main``) supplies the labels of the evaluated head and its tabular partner."""
    if schema.evaluates_head(cfg) != (head is not None) or (head and head.target != cfg["eval_head"]):
        raise ValueError(f"eval_head={cfg.get('eval_head', 'main')} does not match the head inputs supplied")
    if head is None:
        return _run_validation(cfg, cohort, trainers, None, None, checkpoint_root, validation_root, input_fingerprints)
    with tempfile.TemporaryDirectory(prefix="mribreast-head-") as work:
        return _run_validation(cfg, cohort, trainers, head, Path(work), checkpoint_root, validation_root,
                               input_fingerprints)


def _run_validation(cfg: Mapping[str, Any], cohort: CohortTable, trainers: Mapping[str, BranchTrainer],
                    head: HeadInputs | None, work: Path | None, checkpoint_root: Path, validation_root: Path,
                    input_fingerprints: Mapping[str, str]) -> Path:
    num_classes = schema.eval_num_classes(cfg)
    positive = int(cfg["positive_class"])
    tid = schema.train_id(cfg, input_fingerprints)
    eid = schema.eval_id(cfg)
    run_id = f"{tid}/{eid}"
    train_dir = Path(checkpoint_root) / tid
    out_dir = Path(validation_root) / tid / eid
    branches = list(cfg["branches"])
    supplied = set(trainers) if head is None else {b for b, t in (("image", trainers.get("image")),
                                                                  ("tabular", head.tabular)) if t is not None}
    missing = [b for b in branches if b not in supplied]
    if missing:
        raise ValueError(f"no trainer supplied for branch(es) {missing}")

    # ---------------------------------------------------------------- verify training artifacts
    manifest_path = train_dir / TRAIN_MANIFEST
    split_path = train_dir / SPLIT_MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(f"no training run for this configuration: {manifest_path} (train_id={tid})")
    if not is_complete(train_dir):
        raise FileNotFoundError(f"training run {train_dir} is not complete; rerun train to resume")
    frame = prepared_frame(cohort, schema.num_classes(cfg))
    cohort_fp = text_fingerprint(cohort_csv_text(frame))
    s_hash = file_fingerprint(split_path)
    train_manifest = verify_train_manifest(manifest_path, train_id=tid, label_definition=cohort.label.to_json(),
                                           input_fingerprints=input_fingerprints, cohort_fingerprint=cohort_fp,
                                           split_hash=s_hash)
    plan = splits.load_split_plan(split_path)
    splits.validate_split_plan(plan, frame, check_labels=False)
    splits.check_plan_classes(plan, frame)
    mode = cfg["selection_split"]
    folds = splits.fold_numbers(plan)
    label = cohort.label
    if head is not None:
        recorded = (train_manifest.get("auxiliary_labels") or {}).get("fingerprint")
        if recorded != auxiliary_fingerprint(head.auxiliary):
            raise ArtifactMismatch(f"{manifest_path}: the labels of the extra heads changed since training")
        head_frame, label = prepared_frame(head.cohort, num_classes), head.cohort.label

    if is_complete(out_dir):
        existing = read_json(out_dir / EVALUATION_MANIFEST)
        check_schema(existing, out_dir / EVALUATION_MANIFEST)
        if (existing.get("train_id"), existing.get("eval_id"), existing.get("split_hash")) != (tid, eid, s_hash):
            raise ArtifactMismatch(f"{out_dir}: existing evaluation belongs to another run")
        log.info("evaluation %s already complete", run_id)
        return out_dir

    if splits.is_final_plan(plan):
        _check_applied_once(out_dir, head.target if head else None)
    strategy = cfg["threshold_strategy"] if num_classes == 2 else "argmax"
    alpha = float(cfg["fusion_alpha"])
    alpha_inner = schema.selects_alpha(cfg)
    alpha_folds: dict[str, dict[str, Any]] = {}
    recalibrate = schema.recalibrates(cfg)
    if recalibrate and (num_classes != 2 or mode == "outer"):
        raise ValueError("recalibration needs a binary target and inner threshold rows")
    recalibration_rows: list[dict[str, Any]] = []
    unit = cfg["report_unit"]
    primary = schema.primary_branch(cfg)
    eval_branches = tables.ordered_branches(branches + (["fusion"] if set(branches) == {"image", "tabular"} else []))
    thr_roles = splits.threshold_roles(mode)
    class_names = list(label.class_names)
    head_folds: dict[str, dict[str, Any]] = {}

    fold_rows: list[dict[str, Any]] = []
    threshold_tables: list[pd.DataFrame] = []
    calibration_preds: list[pd.DataFrame] = []
    validation_preds: list[pd.DataFrame] = []
    member_preds: list[pd.DataFrame] = []
    thresholds_json: dict[str, dict[str, float | None]] = {}
    pooled: dict[str, dict[str, list[np.ndarray]]] = {b: {"labels": [], "probs": [], "decisions": []}
                                                      for b in eval_branches}
    fold_curves: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {b: [] for b in eval_branches}
    confusion: dict[str, dict[str, Any]] = {b: {"folds": {}} for b in eval_branches}
    exclusions: list[dict[str, Any]] = []
    if head is not None:
        exclusions.extend({"fold": "", "split": "outer_eval", STUDY_ID: sid, "reason": TRAINED_EVERY_FOLD}
                          for sid in never_evaluated(head_frame, plan, frame)[STUDY_ID])

    for fold in list(folds):
        fold_dir = train_dir / f"fold_{fold}"
        if not is_complete(fold_dir):
            raise FileNotFoundError(f"{fold_dir} is not complete")
        verify_fold(fold_dir, train_id=tid, split_hash=s_hash, fold=fold, check_files=True)
        meta = splits.fold_meta(plan, fold)
        if head is None:
            predictors = {b: trainers[b].load(fold_dir / b, fold) for b in branches}
            thr_frame = splits.role_frame(plan, frame, fold, thr_roles)
            eval_frame = splits.role_frame(plan, frame, fold, ("outer_eval",))
            fit_rows = len(splits.role_rows(plan, fold, ("fit",)))
            heldout_rows = len(splits.role_rows(plan, fold, splits.inner_heldout_roles()))
        else:
            rows = head_fold(head, head_frame, plan, frame, fold, mode)
            head_folds[str(fold)] = {
                "fit_studies": len(rows.fit), "threshold_studies": len(rows.threshold),
                "outer_studies": len(rows.outer), "outer_studies_without_main_label": rows.without_main_label}
            if rows.outer.empty:     # e.g. ER in I-SPY2: the collection has no label for this head
                log.warning("fold %d: no held-out patient is labelled for %s; fold left out", fold, head.target)
                folds.remove(fold)
                continue
            thr_frame, eval_frame = rows.threshold, rows.outer
            _check_head_classes("threshold", fold, head.target, thr_frame, num_classes)
            fit_rows, heldout_rows = len(rows.fit), len(rows.selection) + len(rows.threshold)
            predictors = {"image": trainers["image"].load(fold_dir / "image", fold).for_head(head.target)}
            if "tabular" in branches:
                predictors["tabular"] = _fit_partner(head, rows, fold, int(cfg["seed"]), work)

        thr_kept, thr_pred, thr_excluded = _predict(trainers, predictors, thr_frame, num_classes, alpha)
        ev_kept, ev_pred, ev_excluded = _predict(trainers, predictors, eval_frame, num_classes, alpha)
        for split_name, ids in (("+".join(thr_roles), thr_excluded), ("outer_eval", ev_excluded)):
            exclusions.extend({"fold": fold, "split": split_name, STUDY_ID: sid,
                               "reason": "no prediction from at least one branch (e.g. mask policy drop)"}
                              for sid in ids)
        cal_units, cal_probs = _units(thr_kept, thr_pred, unit)
        if alpha_inner:   # inner rows only; the outer fold is predicted with the weight chosen here
            chosen, scores = choose_alpha(cal_units[LABEL].to_numpy(dtype=np.int64), cal_probs["image"],
                                          cal_probs["tabular"], schema.alpha_grid(cfg))
            alpha_folds[str(fold)] = {"alpha": chosen, "auc_by_alpha": {f"{a:g}": v for a, v in scores.items()},
                                      "rows": len(cal_units)}
            cal_probs = _units(thr_kept, _refuse(thr_pred, chosen), unit)[1]
            ev_pred = _refuse(ev_pred, chosen)
        if num_classes == 2 and "image" in predictors:
            member_preds += _member_rows(fold, predictors["image"], eval_frame, ev_kept, ev_pred,
                                         alpha_folds[str(fold)]["alpha"] if alpha_inner else alpha, unit, positive)
        ev_units, ev_probs = _units(ev_kept, ev_pred, unit)
        cal_labels = cal_units[LABEL].to_numpy(dtype=np.int64)
        ev_labels = ev_units[LABEL].to_numpy(dtype=np.int64)
        cal_raw, ev_raw = cal_probs, ev_probs
        if recalibrate:   # fitted on inner rows; the outer fold is only transformed
            models: dict[str, PlattModel] = {
                b: fit_platt((cal_labels == positive).astype(int), cal_raw[b][:, positive]) for b in eval_branches}
            cal_probs = {b: m.apply_matrix(cal_raw[b], positive) for b, m in models.items()}
            ev_probs = {b: m.apply_matrix(ev_raw[b], positive) for b, m in models.items()}
            recalibration_rows.extend({"fold": fold, "branch": b, **m.to_json(), "fit_roles": "+".join(thr_roles),
                                       "report_unit": unit} for b, m in models.items())

        thresholds, table = tune_branch_thresholds(strategy if num_classes == 2 else "fixed_0.5", cal_labels,
                                                   {b: cal_probs[b] for b in eval_branches}, num_classes, positive)
        table.insert(0, "fold", fold)
        table["calibration_rows"] = len(cal_units)
        table["threshold_split"] = "+".join(thr_roles)
        table["report_unit"] = unit
        threshold_tables.append(table)
        thresholds_json[str(fold)] = {b: thresholds[b] for b in eval_branches}

        image_pred = predictors.get("image")
        checkpoint = getattr(image_pred, "checkpoint_path", None) if image_pred is not None else None
        row: dict[str, Any] = {
            "fold": fold,
            **({splits.HELD_OUT_GROUP: meta[splits.HELD_OUT_GROUP]} if splits.HELD_OUT_GROUP in meta else {}),
            **({splits.TRAIN_GROUPS: "+".join(splits.train_groups_of(plan))} if splits.train_groups_of(plan) else {}),
            "checkpoint_path": str(checkpoint) if checkpoint else str(fold_dir / branches[0]),
            "inner_fit_rows": fit_rows,
            "inner_calibration_rows": heldout_rows,
            "effective_inner_calibration_folds": meta["effective_inner_folds"],
            "outer_validation_rows": len(eval_frame),
            "excluded_threshold_studies": len(thr_excluded),
            "excluded_outer_validation_studies": len(ev_excluded),
            "evaluated_outer_validation_studies": len(ev_kept),
        }
        for b in eval_branches:
            cal_dec = decide(cal_probs[b], thresholds[b], positive)
            ev_dec = decide(ev_probs[b], thresholds[b], positive)
            metrics = tables.branch_metrics(ev_labels, ev_probs[b], thresholds[b], num_classes, positive)
            row.update(tables.prefixed(b, metrics, num_classes))
            calibration_preds.append(_with_raw(
                predictions_frame(fold, cal_units, cal_probs[b], b, "+".join(thr_roles)).assign(decision=cal_dec),
                cal_raw[b] if recalibrate else None, cal_probs[b], positive))
            validation_preds.append(_with_raw(
                predictions_frame(fold, ev_units, ev_probs[b], b, "outer_eval").assign(decision=ev_dec),
                ev_raw[b] if recalibrate else None, ev_probs[b], positive))
            pooled[b]["labels"].append(ev_labels)
            pooled[b]["probs"].append(ev_probs[b])
            pooled[b]["decisions"].append(ev_dec)
            fold_curves[b].append((f"fold {fold}", ev_labels, ev_probs[b]))
            confusion[b]["folds"][str(fold)] = tables.confusion_payload(ev_labels, ev_dec, num_classes)
        row.update({
            "requested_inner_folds": meta["requested_inner_folds"],
            "selection_rows": len(splits.role_rows(plan, fold, splits.selection_roles(mode)) if head is None
                                  else rows.selection),
            "threshold_rows": len(thr_frame),
            "evaluation_units": len(ev_units),
            "report_unit": unit,
            "selection_split": mode,
            "run_id": run_id,
        })
        if alpha_inner:
            row["fusion_alpha_selected"] = alpha_folds[str(fold)]["alpha"]
        fold_rows.append(row)
        log.info("fold %d evaluated", fold)

    if not fold_rows:
        raise ValueError(f"no fold has a held-out patient labelled for head {head.target if head else 'main'}")

    # ---------------------------------------------------------------- pooled + tables
    metrics_df = pd.DataFrame(fold_rows)
    pooled_metrics: dict[str, dict[str, float]] = {}
    pooled_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for b in eval_branches:
        y = np.concatenate(pooled[b]["labels"])
        p = np.concatenate(pooled[b]["probs"])
        d = np.concatenate(pooled[b]["decisions"])
        pooled_arrays[b] = (y, p, d)
        pooled_metrics[b] = tables.decision_metrics(y, d, p, num_classes, positive)
        confusion[b]["pooled"] = tables.confusion_payload(y, d, num_classes)
    summary = tables.summary_table(metrics_df, pooled_metrics)
    comparison = tables.branch_comparison(metrics_df, pooled_metrics, eval_branches, primary)

    selection_uses_outer = mode == "outer"
    eval_manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "config_schema_version": CONFIG_SCHEMA_VERSION,
        "train_id": tid,
        "eval_id": eid,
        "run_id": run_id,
        "eval_identity": schema.eval_identity(cfg),
        "code_version": code_version(),
        "environment": environment_versions(),
        "train_code_version": train_manifest.get("code_version"),
        "split_hash": s_hash,
        "cohort_fingerprint": cohort_fp,
        "label_definition": label.to_json(),
        **({"evaluated_head": {
            "head": head.target, "trained_with_main_target": cfg["target"], "was_checkpoint_selection_target": False,
            "note": f"checkpoints were selected on {cfg['target']}, not on {head.target}; thresholds, recalibration, "
                    "fusion weight and the tabular partner use the inner labels of this head only",
            "cohort_fingerprint": text_fingerprint(cohort_csv_text(head_frame)),
            "label_studies": int(len(head_frame)),
            "never_evaluated_studies": int(len(never_evaluated(head_frame, plan, frame))),
            "folds_without_labels": sorted(int(f) for f, v in head_folds.items() if not v["outer_studies"]),
            "tabular_partner": (f"fitted for {head.target} at validation, saved in {PARTNER_DIR}/"
                                if "tabular" in branches else None),
            "folds": head_folds}} if head is not None else {}),
        "num_classes": num_classes,
        "num_folds": len(folds),
        **({"held_out_groups": {str(k): v for k, v in splits.held_out_groups(plan).items()}}
           if splits.is_loco_plan(plan) else {}),
        **({splits.TRAIN_GROUPS: list(splits.train_groups_of(plan))} if splits.train_groups_of(plan) else {}),
        "branches_trained": branches,
        "branches_evaluated": eval_branches,
        "primary_branch": primary,
        "fusion_alpha": None if alpha_inner else alpha,
        **({"fusion_alpha_selection": {"mode": "inner", "grid": list(schema.alpha_grid(cfg)), "criterion": "auc_roc",
                                       "roles": list(thr_roles), "folds": alpha_folds}} if alpha_inner else {}),
        **({"recalibration": cfg["recalibration"],
            "recalibration_details": {"fit_roles": list(thr_roles), "report_unit": unit,
                                      "order": ["alpha selection and fusion on raw probabilities",
                                                "recalibration per branch and of the fused probability",
                                                "thresholds on recalibrated probabilities"],
                                      "parameters": recalibration_rows}} if recalibrate else {}),
        "threshold_strategy": strategy,
        "decision_rule": "p[:, positive_class] >= threshold" if num_classes == 2 else "argmax",
        "report_unit": unit,
        "selection_split": mode,
        "roles": {"fit": ["fit"], "selection": list(splits.selection_roles(mode)), "threshold": list(thr_roles),
                  "evaluation": ["outer_eval"]},
        "selection_uses_outer_eval": selection_uses_outer,
        "threshold_uses_outer_eval": "outer_eval" in thr_roles,
        "pooled_metrics": pooled_metrics,
        "excluded_studies": len(exclusions),
        "denominator_note": ("metrics use evaluated studies only; see excluded_studies.csv"
                             if exclusions else "no studies excluded"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    # folds actually evaluated: leave_collection_out and final do not use num_folds (read by summarize)
    folds_view: dict[str, Any] = {"num_folds": len(folds)} if splits.is_loco_plan(plan) else {}
    if head is not None:    # readers of the evaluation see the target its labels belong to
        folds_view.update(target=head.target, trained_target=cfg["target"], recalibration=cfg["recalibration"]
                          if recalibrate else "none")
    if alpha_inner:
        folds_view["fusion_alpha"] = None
    validation_config = {**schema.to_jsonable(cfg), **folds_view, "train_id": tid, "eval_id": eid, "run_id": run_id,
                         "primary_branch_resolved": primary, "num_classes": num_classes,
                         "threshold_strategy_effective": strategy, "experiment_name": tid}

    recalibration_params = pd.DataFrame(recalibration_rows)
    with atomic_dir(out_dir) as staging:
        write_json_atomic(staging / EVALUATION_MANIFEST, eval_manifest)
        write_json_atomic(staging / "validation_config.json", validation_config)
        write_text_atomic(staging / "validation_metrics.csv", _csv(metrics_df))
        write_text_atomic(staging / "validation_summary.csv", _csv(summary))
        write_json_atomic(staging / "decision_thresholds.json", {
            "threshold_strategy": strategy, "positive_class": positive if num_classes == 2 else None,
            "threshold_split": list(thr_roles), "report_unit": unit, "folds": thresholds_json})
        write_text_atomic(staging / "threshold_calibration_metrics.csv",
                          _csv(pd.concat(threshold_tables, ignore_index=True)))
        write_text_atomic(staging / "predictions_calibration.csv", _csv(pd.concat(calibration_preds, ignore_index=True)))
        write_text_atomic(staging / "predictions_validation.csv", _csv(pd.concat(validation_preds, ignore_index=True)))
        if member_preds:
            write_text_atomic(staging / MEMBERS_FILE, _csv(pd.concat(member_preds, ignore_index=True)))
        if recalibrate:
            write_text_atomic(staging / RECALIBRATION_FILE, _csv(recalibration_params))
        write_text_atomic(staging / "branch_comparison.csv", _csv(comparison))
        if work is not None and any(work.iterdir()):
            shutil.copytree(work, staging / PARTNER_DIR)
        write_text_atomic(staging / "excluded_studies.csv",
                          _csv(pd.DataFrame(exclusions, columns=["fold", "split", STUDY_ID, "reason"])))
        write_json_atomic(staging / "confusion_matrices.json", {"class_names": class_names, "labels": list(range(num_classes)),
                                                               "rows": "true", "columns": "predicted",
                                                               "branches": confusion})
        for b in eval_branches:
            y, p, d = pooled_arrays[b]
            plots.save_roc(staging / f"roc_{b}.png", f"{b}: pooled outer-fold ROC", fold_curves[b], y, p,
                           num_classes, positive)
            plots.save_confusion(staging / f"confusion_{b}.png",
                                 f"{b}: pooled confusion (fold-specific decisions)",
                                 np.asarray(confusion[b]["pooled"]), class_names)
        write_text_atomic(staging / "validation_report.md", validation_report(
            manifest=eval_manifest, cfg=cfg, metrics=metrics_df, summary=summary, comparison=comparison,
            thresholds=thresholds_json, class_names=class_names)
            + (_head_report(eval_manifest["evaluated_head"]) if head is not None else "")
            + (_recalibration_report(recalibration_params, thr_roles) if recalibrate else ""))
        mark_complete(staging, {"train_id": tid, "eval_id": eid, "folds": folds})
    return out_dir
