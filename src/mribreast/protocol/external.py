"""External check: apply a COMPLETE Duke training to an external cohort without refitting anything.

``validate`` with ``external_cohort_file`` set lands here (``cli.cmd_validate``). Steps:

1. Recompute the Duke ``train_id`` from the same train arguments and verify the training exactly as ``validate``
   does (train manifest, cohort fingerprint, split hash, every fold's artifacts).
2. Exclude external studies that (a) overlap the Duke training cohort by patient, study or series id (MAMA-MIA
   carries Duke cases), (b) were flagged ``exclude`` by the header geometry audit (missing series files, other axis
   codes than the Duke series, phase grids that a subtraction mode cannot use), or (c) got no prediction from some
   fold (mask policy ``drop``); every exclusion is written to ``external_cohort_audit.csv``.
3. Predict with the image branch of every fold and with the fold ensemble (mean probability). The tabular branch
   and fusion are never applied: the Duke clinical/imaging features do not exist in external cohorts.
4. Binary decisions use the Duke thresholds of a complete Duke evaluation of the same training with the same
   ``threshold_strategy``/``report_unit`` (per fold; ensemble = mean of the fold thresholds). Nothing is tuned on
   the external cohort.
5. Surrogate analyses (``reporting.external``), published atomically to
   ``<validation_root>/<train_id>/ext-<dataset>-<hash8>/`` with ``COMPLETE``.
6. A training on a target with a harmonised external column (``data/targets.tsv`` column ``external``) also gets
   proper external validation rows (``analysis`` = ``target_*``: AUC with CI, Brier, calibration, sensitivity and
   specificity at the Duke threshold) for that target.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from mribreast import CONFIG_SCHEMA_VERSION, MANIFEST_SCHEMA_VERSION
from mribreast.artifacts import (ArtifactMismatch, atomic_dir, code_version, environment_versions, file_fingerprint,
                                 is_complete, mark_complete, read_json, write_json_atomic, write_text_atomic)
from mribreast.config import schema
from mribreast.contracts import PATIENT_ID, SERIES_UIDS, STUDY_ID, BranchTrainer, CohortTable, prob_columns
from mribreast.data.targets import get_target
from mribreast.protocol import splits
from mribreast.protocol.manifests import (EVALUATION_MANIFEST, SPLIT_MANIFEST, TRAIN_MANIFEST, check_schema,
                                          cohort_csv_text, prepared_frame, text_fingerprint, verify_fold,
                                          verify_train_manifest)
from mribreast.reporting import external as ext_report
from mribreast.reporting import stats

log = logging.getLogger(__name__)

#: columns carried from the external cohort into external_predictions.csv (surrogates + audit columns)
CARRIED_COLUMNS = ("collection", "timepoint", "manufacturer", "field_strength", "age", "er", "pr", "her2", "hr_pos",
                   "subtype", "grade", "pcr", "rs_research")


def _uids(value: Any) -> tuple[str, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(str(v) for v in value)
    return tuple(s for s in str(value or "").split("|") if s)


def _csv(frame: pd.DataFrame) -> str:
    return frame.to_csv(index=False, lineterminator="\n")


def verified_training(cfg: Mapping[str, Any], cohort: CohortTable, checkpoint_root: Path,
                      input_fingerprints: Mapping[str, str]) -> dict[str, Any]:
    """Same checks as ``validate``: the training of this configuration exists, is complete and is unchanged."""
    num_classes = schema.num_classes(cfg)
    tid = schema.train_id(cfg, input_fingerprints)
    train_dir = Path(checkpoint_root) / tid
    manifest_path, split_path = train_dir / TRAIN_MANIFEST, train_dir / SPLIT_MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(f"no training run for this configuration: {manifest_path} (train_id={tid})")
    if not is_complete(train_dir):
        raise FileNotFoundError(f"training run {train_dir} is not complete; rerun train to resume")
    frame = prepared_frame(cohort, num_classes)
    cohort_fp = text_fingerprint(cohort_csv_text(frame))
    s_hash = file_fingerprint(split_path)
    manifest = verify_train_manifest(manifest_path, train_id=tid, label_definition=cohort.label.to_json(),
                                     input_fingerprints=input_fingerprints, cohort_fingerprint=cohort_fp,
                                     split_hash=s_hash)
    plan = splits.load_split_plan(split_path)
    return {"train_id": tid, "train_dir": train_dir, "frame": frame, "cohort_fingerprint": cohort_fp,
            "split_hash": s_hash, "manifest": manifest, "folds": splits.fold_numbers(plan)}


def duke_thresholds(validation_root: Path, train_id: str, cfg: Mapping[str, Any], folds: list[int]
                    ) -> tuple[dict[int, float], str]:
    """Image-branch thresholds per fold from a complete Duke evaluation with the same threshold settings."""
    wanted = {k: schema.format_value(schema.FIELDS[k], cfg[k]) for k in ("threshold_strategy", "report_unit")}
    wanted["recalibration"] = "none"     # the external check applies uncalibrated probabilities
    for run_dir in sorted((Path(validation_root) / train_id).glob("ev-*")):
        if not is_complete(run_dir) or not (run_dir / "decision_thresholds.json").is_file():
            continue
        manifest = read_json(run_dir / EVALUATION_MANIFEST)
        identity = manifest.get("eval_identity") or {}
        if manifest.get("train_id") != train_id or any(
                identity.get(k, "none" if k == "recalibration" else None) != v for k, v in wanted.items()):
            continue
        per_fold = read_json(run_dir / "decision_thresholds.json").get("folds", {})
        try:
            values = {f: float(per_fold[str(f)]["image"]) for f in folds}
        except (KeyError, TypeError, ValueError):
            continue
        return values, (f"Duke evaluation {train_id}/{run_dir.name} (image branch, threshold_strategy="
                        f"{wanted['threshold_strategy']}, report_unit={wanted['report_unit']}, tuned on the Duke "
                        "threshold split of each fold); fold ensemble uses the mean of the fold thresholds")
    raise FileNotFoundError(
        f"the external check applies the Duke decision thresholds, but no complete Duke evaluation of {train_id} with "
        f"threshold_strategy={wanted['threshold_strategy']} and report_unit={wanted['report_unit']} (recalibration=none) "
        f"exists below "
        f"{Path(validation_root) / train_id}; run validate without external_cohort_file first")


def _units(frame: pd.DataFrame, probs: np.ndarray, unit: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Study rows -> report units (``patient``: mean probability; carried columns: first known value)."""
    if unit == "study":
        return frame.reset_index(drop=True), probs
    codes, uniques = pd.factorize(frame[PATIENT_ID].astype(str), sort=False)
    rows = []
    out_probs = np.zeros((len(uniques), probs.shape[1]))
    for i, patient in enumerate(uniques):
        part = frame[codes == i]
        row = {PATIENT_ID: patient, STUDY_ID: "|".join(part[STUDY_ID].astype(str))}
        for column in CARRIED_COLUMNS:
            if column in part:
                known = part[column][part[column].notna() & (part[column].astype(str) != "")]
                row[column] = known.iloc[0] if len(known) else np.nan
        rows.append(row)
        out_probs[i] = probs[codes == i].mean(axis=0)
    return pd.DataFrame(rows), out_probs


def _decide(probs: np.ndarray, threshold: float | None, positive: int) -> np.ndarray:
    if threshold is None or probs.shape[1] != 2:
        return probs.argmax(axis=1)
    return np.where(probs[:, positive] >= threshold, positive, 1 - positive)


def run_external_evaluation(cfg: Mapping[str, Any], cohort: CohortTable, external: CohortTable,
                            trainer: BranchTrainer, *, checkpoint_root: Path, validation_root: Path,
                            input_fingerprints: Mapping[str, str], external_fingerprints: Mapping[str, str],
                            dataset: str, geometry: pd.DataFrame | None = None) -> Path:
    """Evaluate a complete Duke training on ``external``; return the published ``ext-*`` directory."""
    if "image" not in cfg["branches"]:
        raise ValueError("the external check applies the image branch; this training has none")
    num_classes = schema.num_classes(cfg)
    positive = int(cfg["positive_class"])
    spec = get_target(cfg.get("target", "oncotype"))
    training = verified_training(cfg, cohort, checkpoint_root, input_fingerprints)
    tid, train_dir, folds = training["train_id"], training["train_dir"], training["folds"]
    eid = schema.external_eval_id(cfg, external_fingerprints, dataset)
    run_id = f"{tid}/{eid}"
    out_dir = Path(validation_root) / tid / eid
    if is_complete(out_dir):
        existing = read_json(out_dir / EVALUATION_MANIFEST)
        check_schema(existing, out_dir / EVALUATION_MANIFEST)
        if (existing.get("train_id"), existing.get("eval_id"), existing.get("split_hash")) != (
                tid, eid, training["split_hash"]):
            raise ArtifactMismatch(f"{out_dir}: existing external evaluation belongs to another run")
        log.info("external evaluation %s already complete", run_id)
        return out_dir
    thresholds: dict[int, float] | None = None
    thresholds_source = "argmax (multiclass)"
    if num_classes == 2:
        thresholds, thresholds_source = duke_thresholds(Path(validation_root), tid, cfg, folds)

    # ---------------------------------------------------------------- exclusions (audited)
    frame = external.frame.reset_index(drop=True).copy()
    frame[PATIENT_ID] = frame[PATIENT_ID].astype(str)
    frame[STUDY_ID] = frame[STUDY_ID].astype(str)
    duke = training["frame"]
    duke_patients, duke_studies = set(duke[PATIENT_ID].astype(str)), set(duke[STUDY_ID].astype(str))
    duke_series = {uid for value in duke[SERIES_UIDS] for uid in _uids(value)}
    reasons: dict[str, str] = {}
    for row in frame.itertuples(index=False):
        sid = getattr(row, STUDY_ID)
        hits = [name for name, hit in (("patient_id", getattr(row, PATIENT_ID) in duke_patients),
                                       ("study_id", sid in duke_studies),
                                       ("series_uid", bool(set(_uids(getattr(row, SERIES_UIDS))) & duke_series))) if hit]
        if hits:
            reasons[sid] = "overlaps_duke_training:" + "+".join(hits)
    if geometry is not None and len(geometry):
        for row in geometry.itertuples(index=False):
            if row.action == "exclude" and str(getattr(row, STUDY_ID)) not in reasons:
                reasons[str(getattr(row, STUDY_ID))] = str(row.reason)
    eval_frame = frame[~frame[STUDY_ID].isin(reasons)].reset_index(drop=True)
    if eval_frame.empty:
        raise ValueError(f"no external study left to evaluate ({len(frame)} candidates; reasons "
                         f"{sorted(set(reasons.values()))[:5]}); see the cohort and geometry audits")

    # ---------------------------------------------------------------- predictions per fold (no refitting)
    probs_by_fold: dict[int, np.ndarray] = {}
    for fold in folds:
        fold_dir = train_dir / f"fold_{fold}"
        if not is_complete(fold_dir):
            raise FileNotFoundError(f"{fold_dir} is not complete")
        verify_fold(fold_dir, train_id=tid, split_hash=training["split_hash"], fold=fold, check_files=True)
        predictor = trainer.load(fold_dir / "image", fold)
        p = np.asarray(predictor.predict_proba(eval_frame), dtype=float)
        if p.shape != (len(eval_frame), num_classes):
            raise ValueError(f"fold {fold}: image branch returned {p.shape}, expected {(len(eval_frame), num_classes)}")
        probs_by_fold[fold] = p
        log.info("external %s: fold %d predicted", dataset, fold)
    missing = np.zeros(len(eval_frame), dtype=bool)
    for fold, p in probs_by_fold.items():
        missing |= np.isnan(p).any(axis=1)
    for sid in eval_frame.loc[missing, STUDY_ID]:
        reasons[str(sid)] = "no_prediction_in_some_fold (mask policy drop)"
    kept = eval_frame.loc[~missing].reset_index(drop=True)
    if kept.empty:
        raise ValueError("every external study was dropped by the image branch policies")
    probs_by_fold = {f: p[~missing] for f, p in probs_by_fold.items()}
    models: dict[str, tuple[int | None, np.ndarray, float | None]] = {
        f"fold_{f}": (f, p, thresholds[f] if thresholds else None) for f, p in probs_by_fold.items()}
    ensemble = np.mean(np.stack(list(probs_by_fold.values())), axis=0)
    models["ensemble"] = (None, ensemble, float(np.mean(list(thresholds.values()))) if thresholds else None)

    # ---------------------------------------------------------------- tables
    unit = cfg["report_unit"]
    cutoff = schema.external_cutoff(cfg)
    prediction_frames, metric_frames = [], []
    for name, (fold, p, threshold) in models.items():
        units, unit_probs = _units(kept, p, unit)
        score = unit_probs[:, positive]
        decision = _decide(unit_probs, threshold, positive)
        pred = pd.DataFrame({"model": name, "fold": "" if fold is None else fold, PATIENT_ID: units[PATIENT_ID],
                             STUDY_ID: units[STUDY_ID], "branch": "image"})
        for k, column in enumerate(prob_columns(num_classes)):
            pred[column] = unit_probs[:, k]
        pred["score"] = score
        pred["threshold"] = threshold
        pred["decision"] = decision
        for column in CARRIED_COLUMNS:
            if column in units:
                pred[column] = units[column].to_numpy()
        prediction_frames.append(pred)
        analyses = ext_report.surrogate_analyses(pred, rs_cutoff=cutoff)
        if spec.external:
            analyses = pd.concat([ext_report.target_validation(units, unit_probs, spec, threshold=threshold,
                                                               positive=positive), analyses], ignore_index=True)
        n_pos = int((decision == positive).sum())
        rate, lo, hi = stats.wilson_ci(n_pos, len(decision))
        overview = pd.DataFrame([
            {"surrogate": "score", "analysis": "score_summary", "definition": f"P(class {positive}) per {unit}",
             "n": len(score), "estimate": float(np.mean(score)), "ci_low": float(np.quantile(score, 0.25)),
             "ci_high": float(np.quantile(score, 0.75)), "note": "mean; ci_low/ci_high = interquartile range"},
            {"surrogate": "decision", "analysis": "positive_rate",
             "definition": f"share predicted class {positive} at the Duke threshold" if threshold is not None
             else f"share predicted class {positive} (argmax)", "n": len(decision), "n_positive": n_pos,
             "estimate": rate, "ci_low": lo, "ci_high": hi, "cutoff": threshold, "note": "Wilson 95% CI"}])
        block = pd.concat([overview, analyses], ignore_index=True)
        block.insert(0, "model", name)
        metric_frames.append(block)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics = pd.concat(metric_frames, ignore_index=True)[list(ext_report.METRIC_COLUMNS)]

    audit = external.audit.copy()
    if len(audit):
        audit[STUDY_ID] = audit[STUDY_ID].astype(str)
        hit = audit[STUDY_ID].isin(reasons) & (audit["status"] == "included")
        audit.loc[hit, "reason"] = audit.loc[hit, STUDY_ID].map(reasons)
        audit.loc[hit, "status"] = "excluded"
    excluded_counts = {str(k): int(v) for k, v in audit.loc[audit["status"] == "excluded", "reason"]
                       .str.split(":").str[0].value_counts().items()} if len(audit) else {}

    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "config_schema_version": CONFIG_SCHEMA_VERSION,
        "evaluation_kind": "external",
        "train_id": tid,
        "eval_id": eid,
        "run_id": run_id,
        "dataset": dataset,
        "external_cohort_file": str(cfg["external_cohort_file"]),
        "external_fingerprints": dict(external_fingerprints),
        "eval_identity": schema.external_eval_identity(cfg, external_fingerprints),
        "code_version": code_version(),
        "environment": environment_versions(),
        "train_code_version": training["manifest"].get("code_version"),
        "split_hash": training["split_hash"],
        "cohort_fingerprint": training["cohort_fingerprint"],
        "label_definition": cohort.label.to_json(),
        "num_classes": num_classes,
        "num_folds": len(folds),
        "branches_trained": list(cfg["branches"]),
        "branches_evaluated": ["image"],
        "branches_not_transferred": [b for b in cfg["branches"] if b != "image"]
                                    + (["fusion"] if set(cfg["branches"]) == {"image", "tabular"} else []),
        "models": list(models),
        "ensemble_rule": "mean of the fold probabilities; threshold = mean of the fold thresholds",
        "thresholds_source": thresholds_source,
        "thresholds": {str(k): v for k, v in (thresholds or {}).items()},
        "report_unit": unit,
        "external_rs_cutoff": cfg["external_rs_cutoff"],
        "external_orientation_policy": cfg["external_orientation_policy"],
        "candidate_studies": int(len(audit)) if len(audit) else int(len(frame)),
        "evaluated_studies": int(len(kept)),
        "excluded_by_reason": excluded_counts,
        "surrogate_note": ext_report.surrogate_note(spec.key),
        "target": spec.describe(),
        "target_validation": (f"{spec.key} <-> external {spec.external} (analysis target_*)" if spec.external
                              else "none: the target has no harmonised external column (surrogates only)"),
        "cohort_notes": list(external.notes),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    config = {**schema.to_jsonable(cfg), "train_id": tid, "eval_id": eid, "run_id": run_id, "dataset": dataset,
              "evaluation_kind": "external", "num_classes": num_classes, "experiment_name": tid}
    with atomic_dir(out_dir) as staging:
        write_json_atomic(staging / EVALUATION_MANIFEST, manifest)
        write_json_atomic(staging / "validation_config.json", config)
        write_text_atomic(staging / "external_predictions.csv", _csv(predictions))
        write_text_atomic(staging / ext_report.EXTERNAL_METRICS, _csv(metrics))
        write_text_atomic(staging / "external_cohort_audit.csv", _csv(audit))
        if geometry is not None:
            write_text_atomic(staging / "external_geometry_audit.csv", _csv(geometry))
        write_text_atomic(staging / "external_report.md", ext_report.external_report(manifest, metrics,
                                                                                     excluded_counts))
        mark_complete(staging, {"train_id": tid, "eval_id": eid, "folds": folds, "evaluation_kind": "external"})
    return out_dir


__all__ = ["run_external_evaluation", "verified_training", "duke_thresholds", "CARRIED_COLUMNS"]
