"""Manuscript tables, figures and numbers from finished evaluations (``python -m mribreast paper``).

Input: ``<validation_root>/<train_id>/<eval_id>/`` directories written by ``validate``
(``predictions_validation.csv``, ``predictions_calibration.csv``, manifests) and,
for the cohort table and the flowchart, the training directory's ``cohort.csv`` and
``cohort_audit.csv``. Nothing is retrained; every number comes from pooled
out-of-fold predictions, so each patient is evaluated exactly once.

The outputs follow the European Radiology Original Article rules collected in
``docs/article/``: tables without colour, standalone draft captions, 95% CIs on every
AUC, *p* written as "*p* < 0.001" / two decimals, Figure 1 = study flowchart.
``docs/article/figures-and-tables.md`` maps each output to the manuscript slot.

Statistical choices (also written into ``paper_report.md``):

* AUC and Brier score: percentile patient-level cluster bootstrap (``n_boot``).
* Paired AUC comparisons: DeLong on common units, Benjamini–Hochberg FDR within each
  family of comparisons.
* Sensitivity / specificity / PPV / NPV: Wilson intervals, at the decision of each
  fold's own pre-specified threshold (never tuned on the outer fold).
* Rule-out operating points: threshold for a target sensitivity tuned per fold on that
  fold's threshold patients, applied to the outer fold. A pooled out-of-fold variant
  is reported next to it and labelled optimistic.

A model is (training, branch) for ``image``/``tabular`` and (training, α) for ``fusion``.
Evaluations of one training at several α share the image and tabular predictions, so
duplicates are removed before tables, forest plots and FDR families are built.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast.artifacts import is_complete, write_json_atomic, write_text_atomic
from mribreast.reporting import paper_figures as figs
from mribreast.reporting import stats
from mribreast.reporting.external import SURROGATE_NOTE, collect_external, external_check_table
from mribreast.reporting.report import GENERALISATION_NOTE
from mribreast.reporting.summarize import collect_results, discover_runs
from mribreast.reporting.targets import (DEFAULT_TARGET, TABLE_S6_COLUMNS, run_target, target_results,
                                         write_table_s6)

log = logging.getLogger(__name__)

#: Config keys used to describe how configurations differ (auto labels, configuration table).
DESCRIBE_KEYS = ("branches", "image_dim", "mri_model", "subtraction_mode", "use_annotation_boxes", "box_mode",
                 "box_convention", "mask_mode", "mask_provider", "slice_selection", "feature_groups", "feature_model",
                 "feature_selector", "loss", "sensitivity_lambda", "optimizer", "scheduler", "early_stopping", "lr",
                 "batch_size", "target_size", "selection_split", "threshold_strategy", "label_scheme", "phase_order",
                 "phase_count", "profile", "seed", "report_unit")
FEATURE_PREFIXES = ("kinetic_", "morphology_", "heterogeneity_", "mricore_", "density_", "imaging_")
NON_PREDICTOR_COLUMNS = {"patient_id", "study_id", "label", "series_uids", "series_descriptions", "fold"}
PRETTY_VARIABLES = {
    "age_at_diagnosis_years": "Age at diagnosis, years",
    "menopause": "Menopausal status (workbook code)",
    "race_ethnicity": "Race/ethnicity (workbook code)",
    "tumor_laterality": "Tumour laterality",
    "multicentric_multifocal": "Multicentric/multifocal (code)",
    "contralateral_breast_involvement": "Contralateral breast involvement (code)",
    "suspicious_lymph_nodes": "Suspicious lymph nodes on MRI (code)",
    "skin_nipple_involvement": "Skin/nipple involvement (code)",
    "pectoral_chest_involvement": "Pectoral/chest wall involvement (code)",
}
WITHIN_RUN_PAIRS = (("fusion", "tabular"), ("image", "tabular"), ("fusion", "image"))
BRANCHES = ("image", "tabular", "fusion")
LOWER_NAMES = {"image": "MRI", "tabular": "tabular", "fusion": "fused"}
DEFAULT_TARGETS = (0.90, 0.95)
#: The Duke box reading of the v1 campaign (``runs/archive/oncotype_v1``): 0-based, no slice flip. Series that
#: start at their highest slice (32 of 40 in a random sample) had their boxes mirrored (docs/imaging.md section 4).
LEGACY_BOX_NOTE = ("Duke annotation boxes read with the v1 convention (box_convention=legacy or unset: 0-based, no "
                   "slice flip; mirrored along the slices in 32 of 40 series sampled, docs/imaging.md section 4). Superseded by "
                   "box_convention=tcia: do not report these box-based results in the manuscript")


def box_reading(config: Mapping[str, Any]) -> str | None:
    """How a run read the Duke annotation boxes: ``tcia``, ``legacy`` (also runs from before the field existed), or
    ``None`` when the run uses no box. Box use is direct (background erasing, ``box_mode``) or through inputs
    derived from the boxes: MRI-CORE embeddings (ROI-pooled in the box) and predicted masks (MRI-CORE prompted
    with the box)."""
    groups = config.get("feature_groups") or []
    groups = groups.split(",") if isinstance(groups, str) else list(groups)
    uses = (str(config.get("use_annotation_boxes", "")).lower() in ("true", "1")
            or str(config.get("box_mode") or "none") != "none"
            or "mricore" in [str(g).strip() for g in groups]
            or (config.get("mask_provider") == "local_files" and config.get("mask_kind") == "predicted"))
    if not uses:
        return None
    return str(config.get("box_convention") or "legacy")


# ============================================================================ loading
@dataclass
class Run:
    run_id: str
    path: Path
    config: dict[str, Any]
    manifest: dict[str, Any]
    validation: pd.DataFrame
    calibration: pd.DataFrame
    label: str = ""
    fold_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def train_id(self) -> str:
        return str(self.manifest.get("train_id") or self.path.parent.name)

    @property
    def branches(self) -> list[str]:
        return list(self.manifest.get("branches_evaluated") or sorted(self.validation["branch"].unique()))

    @property
    def alpha(self) -> float:
        value = self.manifest.get("fusion_alpha")      # None: chosen per fold (fusion_alpha_selection=inner)
        return float("nan") if value is None else float(value)

    @property
    def positive(self) -> int:
        return int(self.manifest.get("label_definition", {}).get("positive_class", 1))

    @property
    def primary(self) -> str:
        return str(self.manifest.get("primary_branch") or self.branches[-1])

    @property
    def eval_group(self) -> str:
        """Evaluation settings other than α: evaluations with the same group share image/tabular predictions."""
        identity = {k: v for k, v in (self.manifest.get("eval_identity") or {}).items()
                    if k not in ("fusion_alpha", "fusion_alpha_selection", "fusion_alpha_grid")}
        return self.train_id + "|" + json.dumps(identity, sort_keys=True, default=str)

    def branch_label(self, branch: str) -> str:
        """Display name; the tabular branch is named after this run's feature groups."""
        return figs.branch_name(branch, self.config.get("feature_groups"))

    def branch_lower(self, branch: str) -> str:
        """Name inside a sentence: "MRI", "clinical + radiomics", "fused"."""
        if branch == "tabular":
            return figs.feature_groups_text(self.config.get("feature_groups")) or "tabular"
        return LOWER_NAMES.get(branch, branch)

    def frame(self, branch: str, split: str = "validation") -> pd.DataFrame:
        """Units of one branch, sorted by (patient, study): patient_id, study_id, fold, y (0/1), prob, decision."""
        source = self.validation if split == "validation" else self.calibration
        f = source[source["branch"] == branch]
        out = pd.DataFrame({
            "patient_id": f["patient_id"].astype(str).to_numpy(),
            "study_id": f["study_id"].astype(str).to_numpy(),
            "fold": f["fold"].astype(int).to_numpy(),
            "y": (f["label"].astype(int).to_numpy() == self.positive).astype(int),
            "prob": f[f"prob_{self.positive}"].astype(float).to_numpy(),
            "decision": ((f["decision"].astype(int).to_numpy() == self.positive).astype(int)
                         if "decision" in f else np.zeros(len(f), dtype=int)),
        })
        return out.sort_values(["patient_id", "study_id", "fold"], kind="mergesort").reset_index(drop=True)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def load_runs(validation_root: Path, include_incomplete: bool = False) -> tuple[list[Run], list[str]]:
    """Every binary Oncotype evaluation below ``validation_root`` that has out-of-fold predictions.

    Evaluations of other targets (``validation_config.json::target``) are skipped with a warning: they are reported
    only in Table S6 (:func:`multi_target_table`)."""
    runs: list[Run] = []
    warnings: list[str] = []
    root = Path(validation_root)
    for run_dir in discover_runs(root):
        run_id = run_dir.relative_to(root).as_posix()
        if not is_complete(run_dir) and not include_incomplete:
            warnings.append(f"{run_id}: no COMPLETE flag, skipped")
            continue
        pred = run_dir / "predictions_validation.csv"
        if not pred.is_file():
            warnings.append(f"{run_id}: no predictions_validation.csv (imported legacy run?), skipped")
            continue
        manifest = _read_json(run_dir / "evaluation_manifest.json")
        config = _read_json(run_dir / "validation_config.json")
        if run_target(config) != DEFAULT_TARGET:
            warnings.append(f"{run_id}: target {run_target(config)}, reported only in Table S6 (multi-target)")
            continue
        num_classes = int(manifest.get("num_classes", config.get("num_classes", 2)))
        if num_classes != 2:
            warnings.append(f"{run_id}: {num_classes}-class evaluation, not part of the binary manuscript analyses")
            continue
        cal_path = run_dir / "predictions_calibration.csv"
        metrics_path = run_dir / "validation_metrics.csv"
        runs.append(Run(run_id=run_id, path=run_dir, config=config, manifest=manifest,
                        validation=pd.read_csv(pred, dtype={"patient_id": str, "study_id": str}),
                        calibration=(pd.read_csv(cal_path, dtype={"patient_id": str, "study_id": str})
                                     if cal_path.is_file() else pd.DataFrame()),
                        fold_metrics=pd.read_csv(metrics_path) if metrics_path.is_file() else pd.DataFrame()))
        if box_reading(config) == "legacy":
            warnings.append(f"{run_id}: {LEGACY_BOX_NOTE}")
        if manifest.get("selection_uses_outer_eval"):
            warnings.append(f"{run_id}: selection_split=outer - checkpoint and threshold were chosen on the evaluated "
                            "fold; its metrics are optimistic and must not be reported as unbiased")
    return runs, warnings


def multi_target_table(validation_root: Path, include_incomplete: bool = False) -> pd.DataFrame:
    """Table S6 rows (one per non-Oncotype evaluation and branch); empty when there are none."""
    try:
        _, configurations, _ = collect_results(Path(validation_root), expected_folds=2)
    except (FileNotFoundError, RuntimeError):
        return pd.DataFrame(columns=list(TABLE_S6_COLUMNS))
    rows = target_results(Path(validation_root), configurations)
    if not include_incomplete:
        rows = rows[rows["is_complete"].astype(bool)]
    return rows.drop(columns="is_complete").reset_index(drop=True)


def _config_matches(actual: Any, wanted: str) -> bool:
    """``key=value`` selector test: lists as ``a+b`` (or ``a,b``), numbers by value, booleans as true/false."""
    if isinstance(actual, (list, tuple)):
        items = [str(v) for v in actual]
        return wanted in ("+".join(items), ",".join(items))
    if isinstance(actual, bool):
        return wanted.lower() == str(actual).lower()
    if isinstance(actual, (int, float)):
        try:
            return math.isclose(float(actual), float(wanted), rel_tol=0, abs_tol=1e-12)
        except ValueError:
            return False
    return str(actual if actual is not None else "") == wanted


def is_selector(key: str) -> bool:
    """A config filter (``experiment_id=B01_models,mri_model=densenet121,fusion_alpha=0.5``), not a run id."""
    return "=" in key and not key.startswith("tr-")


def match_run(runs: Sequence[Run], key: str) -> Run:
    """Exact run id, else a unique prefix (``tr-abc/ev-a0.5``), else a config filter ``k=v,k=v``.

    A filter compares each ``k`` with the evaluation's ``validation_config.json`` (train and validate settings,
    e.g. ``experiment_id``, ``mri_model``, ``fusion_alpha``); list values are written ``a+b``. It must match
    exactly one evaluation, so name ``fusion_alpha`` when a training was evaluated at several α."""
    if is_selector(key):
        filters = []
        for part in key.split(","):
            k, sep, v = part.partition("=")
            if not sep or not k.strip():
                raise ValueError(f"selector {key!r}: expected key=value items separated by ',', got {part!r}")
            filters.append((k.strip(), v.strip()))
        hits = [r for r in runs if all(k in r.config and _config_matches(r.config[k], v) for k, v in filters)]
        if len(hits) != 1:
            raise ValueError(f"selector {key!r} matches {len(hits)} evaluations: {[r.run_id for r in hits][:10]}")
        return hits[0]
    exact = [r for r in runs if r.run_id == key]
    if exact:
        return exact[0]
    hits = [r for r in runs if r.run_id.startswith(key)]
    if len(hits) != 1:
        raise ValueError(f"run {key!r} matches {len(hits)} evaluations: {[r.run_id for r in hits][:10]}")
    return hits[0]


def split_label(item: str) -> tuple[str, str]:
    """``RUN=TEXT`` -> (RUN, TEXT). RUN may be a selector (which contains ``=``): then TEXT follows the last ``=``."""
    key, sep, text = item.rpartition("=") if is_selector(item.rpartition("=")[0]) else item.partition("=")
    if not sep or not key:
        raise ValueError(f"label expects RUN=TEXT, got {item!r}")
    return key, text


def resolve_labels(runs: Sequence[Run], labels: Mapping[str, str] | None) -> dict[str, str]:
    """Label keys (run id, prefix or selector) -> run ids."""
    return {match_run(runs, key).run_id: text for key, text in (labels or {}).items()}


def model_spec(runs: Sequence[Run], spec: str) -> tuple[Run, str]:
    """``RUN[:BRANCH]`` -> (run, branch). RUN is an id or unique prefix; BRANCH defaults to the run's primary."""
    key, sep, branch = spec.rpartition(":")
    if not sep or branch not in BRANCHES:
        key, branch = spec, ""
    run = match_run(runs, key)
    branch = branch or run.primary
    if branch not in run.branches:
        raise ValueError(f"{spec!r}: evaluation {run.run_id} has no {branch!r} branch (has {run.branches})")
    if branch == "fusion" and run.alpha in (0.0, 1.0):
        raise ValueError(f"{spec!r}: fusion at alpha={run.alpha:g} is a single branch; name image or tabular instead")
    return run, branch


def _value_text(value: Any) -> str:
    if isinstance(value, list):
        return "+".join(str(v) for v in value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def auto_labels(runs: Sequence[Run], reference: Run | None = None) -> dict[str, str]:
    """Short labels from the config keys that differ (vs the reference, else vs the most common value).

    When every evaluation carries an ``experiment_id`` (the campaign sets it to the run file name), the label is
    that id plus the keys that vary within it, e.g. ``B01_models; mri_model=resnet10``."""
    labels = {}
    experiment = {r.run_id: str(r.config.get("experiment_id") or "") for r in runs}
    if runs and all(experiment.values()):
        for exp in sorted(set(experiment.values())):
            group = [r for r in runs if experiment[r.run_id] == exp]
            varying = [k for k in DESCRIBE_KEYS if len({_value_text(r.config.get(k)) for r in group}) > 1]
            for r in group:
                parts = [f"{k}={_value_text(r.config.get(k))}" for k in varying]
                labels[r.run_id] = "; ".join([exp, *parts])
    else:
        varying = [k for k in DESCRIBE_KEYS if len({_value_text(r.config.get(k)) for r in runs}) > 1]
        base = {}
        for key in varying:
            if reference is not None:
                base[key] = _value_text(reference.config.get(key))
            else:
                base[key] = pd.Series([_value_text(r.config.get(k)) for r in runs for k in [key]]).mode().iloc[0]
        for r in runs:
            parts = [f"{k}={_value_text(r.config.get(k))}" for k in varying if _value_text(r.config.get(k)) != base[k]]
            labels[r.run_id] = "; ".join(parts) if parts else ("reference" if reference is not None else "baseline")
    counts = pd.Series(list(labels.values())).value_counts()
    for r in runs:  # same description from different trainings (e.g. seeds outside DESCRIBE_KEYS)
        if counts[labels[r.run_id]] > 1 and len({x.train_id for x in runs if labels[x.run_id] == labels[r.run_id]}) > 1:
            labels[r.run_id] += f" [{r.train_id}]"
    return labels


# ============================================================================ models
@dataclass
class Model:
    """One distinct prediction vector: (training, branch) or (training, α) for fusion."""
    key: str
    run: Run
    branch: str
    label: str
    frame: pd.DataFrame

    @property
    def name(self) -> str:
        return self.run.branch_label(self.branch)


def content_key(branch: str, frame: pd.DataFrame) -> str:
    """Identity of a prediction vector: same units and probabilities (to 1e-9) = same model.

    Catches the image branch of trainings that differ only in tabular settings, and the
    image/tabular branches shared by every α evaluation of one training."""
    import hashlib

    h = hashlib.sha1(branch.encode())
    h.update("\n".join(frame["patient_id"] + "/" + frame["study_id"]).encode())
    h.update(np.round(frame["prob"].to_numpy(dtype=np.float64), 9).tobytes())
    return h.hexdigest()[:16]


def unique_models(runs: Sequence[Run], labels: Mapping[str, str]) -> list[Model]:
    models: dict[str, Model] = {}
    for r in runs:
        for b in r.branches:
            if b == "fusion" and r.alpha in (0.0, 1.0):
                continue  # identical to the tabular / image branch
            frame = r.frame(b)
            key = content_key(b, frame)
            text = (f"{labels[r.run_id]} · fused α={r.alpha:g}" if b == "fusion"
                    else f"{labels[r.run_id]} · {r.branch_label(b)}")
            models.setdefault(key, Model(key, r, b, text, frame))
    return list(models.values())


# ============================================================================ metrics
def model_metrics(frame: pd.DataFrame, n_boot: int, seed: int) -> dict[str, Any]:
    y, p, d = frame["y"].to_numpy(), frame["prob"].to_numpy(), frame["decision"].to_numpy()
    idx = stats.bootstrap_indices(frame["patient_id"], n_boot, seed)
    a, a_lo, a_hi = stats.bootstrap_ci(lambda i: stats.auc(y[i], p[i]), len(y), idx)
    _, se, d_lo, d_hi = stats.delong_ci(y, p)
    b, b_lo, b_hi = stats.bootstrap_ci(lambda i: stats.brier(y[i], p[i]), len(y), idx)
    cal_int, cal_slope = stats.calibration_intercept_slope(y, p)
    op = stats.operating_point(y, d)
    return {
        "n_units": len(y), "n_patients": int(frame["patient_id"].nunique()), "n_events": int(y.sum()),
        "prevalence": float(y.mean()) if len(y) else float("nan"),
        "auc": a, "auc_lo": a_lo, "auc_hi": a_hi, "auc_delong_se": se, "auc_delong_lo": d_lo, "auc_delong_hi": d_hi,
        "brier": b, "brier_lo": b_lo, "brier_hi": b_hi,
        "brier_reference": float(y.mean() * (1 - y.mean())) if len(y) else float("nan"),
        "calibration_intercept": cal_int, "calibration_slope": cal_slope,
        **{k: op[k] for k in op},
    }


def _paired(a: pd.DataFrame, b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    m = a.merge(b, on=["patient_id", "study_id"], suffixes=("_a", "_b"))
    if len(m) and not np.array_equal(m["y_a"].to_numpy(), m["y_b"].to_numpy()):
        raise ValueError("labels differ between the compared evaluations (different label schemes?)")
    return m["y_a"].to_numpy(), m["prob_a"].to_numpy(), m["prob_b"].to_numpy(), len(m)


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, Any]:
    y, pa, pb, n = _paired(a, b)
    if n == 0 or len(np.unique(y)) < 2:
        return {"n_common": n, "auc_a": float("nan"), "auc_b": float("nan"), "delta": float("nan"),
                "delta_lo": float("nan"), "delta_hi": float("nan"), "p": float("nan")}
    return {"n_common": n, **stats.delong_paired(y, pa, pb)}


def rule_out(run: Run, branch: str, targets: Sequence[float]) -> list[dict[str, Any]]:
    """Operating points for a target sensitivity: per-fold thresholds from threshold patients, and pooled OOF."""
    ev = run.frame(branch)
    cal = run.frame(branch, "calibration") if len(run.calibration) else pd.DataFrame()
    rows = []
    for target in targets:
        decisions = np.zeros(len(ev), dtype=int)
        thresholds = {}
        ok = len(cal) > 0
        for fold in sorted(ev["fold"].unique()):
            c = cal[cal["fold"] == fold] if ok else cal
            t = stats.threshold_for_sensitivity(c["y"].to_numpy(), c["prob"].to_numpy(), target) if len(c) else math.nan
            if not math.isfinite(t):
                ok = False
                break
            thresholds[int(fold)] = t
            mask = (ev["fold"] == fold).to_numpy()
            decisions[mask] = (ev["prob"].to_numpy()[mask] >= t).astype(int)
        if ok:
            rows.append({"target_sensitivity": target, "threshold_source": "per fold, threshold patients",
                         "thresholds": json.dumps({k: round(v, 6) for k, v in thresholds.items()}),
                         **stats.operating_point(ev["y"].to_numpy(), decisions)})
        t_pool = stats.threshold_for_sensitivity(ev["y"].to_numpy(), ev["prob"].to_numpy(), target)
        rows.append({"target_sensitivity": target, "threshold_source": "pooled out-of-fold (optimistic)",
                     "thresholds": json.dumps({"pooled": round(t_pool, 6)}),
                     **stats.operating_point(ev["y"].to_numpy(), (ev["prob"].to_numpy() >= t_pool).astype(int))})
    return rows


# ============================================================================ cohort tables
def _class_names(label_definition: Mapping[str, Any]) -> list[str]:
    cutoffs = [float(c) for c in label_definition.get("cutoffs", [18.0])]
    names = [f"RS ≤ {cutoffs[0]:g}"]
    names += [f"RS {lo:g}–{hi:g}" for lo, hi in zip(cutoffs, cutoffs[1:])]
    names.append(f"RS > {cutoffs[-1]:g}")
    return names


def _score_class(score: float, cutoffs: Sequence[float]) -> int | None:
    if score is None or not np.isfinite(score):
        return None
    return int(sum(score > c for c in cutoffs))


def flowchart_counts(audit: pd.DataFrame, label_definition: Mapping[str, Any],
                     evaluated: pd.DataFrame | None, eval_exclusions: pd.DataFrame | None) -> pd.DataFrame:
    """One row per flowchart stage: studies, patients, and the score class split where the score is known."""
    cutoffs = [float(c) for c in label_definition.get("cutoffs", [18.0])]
    names = _class_names(label_definition)
    a = audit.copy()
    a["patient_id"] = a["patient_id"].astype(str)
    a["included"] = a["included"].astype(str).str.lower().isin(("true", "1"))
    a["cls"] = [_score_class(s, cutoffs) for s in pd.to_numeric(a.get("oncotype_score"), errors="coerce")]

    def row(stage: str, kind: str, frame: pd.DataFrame) -> dict[str, Any]:
        out = {"stage": stage, "kind": kind, "studies": len(frame), "patients": int(frame["patient_id"].nunique()),
               "score_missing": int(frame["cls"].isna().sum())}
        for k, name in enumerate(names):
            out[name] = int((frame["cls"] == k).sum())
        return out

    rows = [row("Studies in the source collection", "start", a)]
    excluded = a[~a["included"]]
    for reason, group in excluded.groupby(excluded["reason"].fillna("unspecified").astype(str), sort=False):
        rows.append(row(f"Excluded: {reason}", "excluded", group))
    rows.append(row("Included in the study cohort", "included", a[a["included"]]))
    if eval_exclusions is not None and len(eval_exclusions):
        ex = eval_exclusions[eval_exclusions.get("split", "outer_eval").astype(str).str.contains("outer")] \
            if "split" in eval_exclusions else eval_exclusions
        for reason, group in ex.groupby(ex["reason"].astype(str)):
            sub = a[a["study_id"].astype(str).isin(group["study_id"].astype(str))]
            rows.append(row(f"Not evaluable: {reason}", "excluded_eval", sub))
    if evaluated is not None:
        sub = a[a["study_id"].astype(str).isin(evaluated["study_id"].astype(str).str.split("|").explode())]
        rows.append(row("Analysed (out-of-fold predictions)", "analysed", sub))
    return pd.DataFrame(rows)


def patient_characteristics(cohort: pd.DataFrame, label_definition: Mapping[str, Any]) -> pd.DataFrame:
    """Table 1: one row per variable/level; median (IQR) or n (%), by class, with a univariable *p*."""
    from scipy import stats as sps

    names = _class_names(label_definition)
    pat = cohort.drop_duplicates("patient_id", keep="first").copy()
    y = pat["label"].astype(int)
    classes = list(range(len(names)))
    header = {"Total": len(pat), **{names[k]: int((y == k).sum()) for k in classes}}
    rows: list[dict[str, Any]] = [{"variable": "Patients, n", "level": "", **{k: str(v) for k, v in header.items()},
                                   "p": "", "test": ""}]
    columns = [c for c in pat.columns if c not in NON_PREDICTOR_COLUMNS and not c.startswith(FEATURE_PREFIXES)]
    for col in columns:
        values = pat[col]
        numeric = pd.to_numeric(values, errors="coerce")
        name = PRETTY_VARIABLES.get(col, col)
        is_continuous = numeric.notna().sum() == values.notna().sum() and numeric.nunique() > 8
        if is_continuous:
            def summary(v: pd.Series) -> str:
                v = v.dropna()
                if not len(v):
                    return "n/a"
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                return f"{med:.1f} ({q1:.1f}–{q3:.1f})"
            groups = [numeric[y == k].dropna() for k in classes]
            groups_ok = [g for g in groups if len(g)]
            p = float("nan")
            if len(groups_ok) == 2:
                p = float(sps.mannwhitneyu(groups_ok[0], groups_ok[1]).pvalue)
                test = "Mann–Whitney U"
            elif len(groups_ok) > 2:
                p = float(sps.kruskal(*groups_ok).pvalue)
                test = "Kruskal–Wallis"
            else:
                test = ""
            rows.append({"variable": f"{name}, median (IQR)", "level": "", "Total": summary(numeric),
                         **{names[k]: summary(numeric[y == k]) for k in classes}, "p": stats.format_p(p), "test": test})
            missing = int(numeric.isna().sum())
            if missing:
                rows.append({"variable": "", "level": "Missing", "Total": str(missing),
                             **{names[k]: str(int(numeric[y == k].isna().sum())) for k in classes}, "p": "", "test": ""})
            continue
        integral = (numeric.notna().sum() == values.notna().sum() and numeric.notna().any()
                    and bool(np.all(np.mod(numeric.dropna(), 1) == 0)))
        levels = (numeric.astype("Int64") if integral else values).astype("string").fillna("Missing")
        known = levels[levels != "Missing"]
        table = pd.crosstab(known, y[levels != "Missing"]).reindex(columns=classes, fill_value=0)
        p, test = float("nan"), ""
        if table.shape[0] >= 2 and (table.sum(axis=0) > 0).sum() >= 2:
            if table.shape == (2, 2):
                expected = sps.contingency.expected_freq(table.to_numpy())
                if (expected < 5).any():
                    p, test = float(sps.fisher_exact(table.to_numpy()).pvalue), "Fisher exact"
            if not test:
                p, test = float(sps.chi2_contingency(table.to_numpy())[1]), "χ²"
        first = True
        for level in sorted(levels.unique(), key=lambda v: (v == "Missing", v)):
            in_level = levels == level
            cells = {"Total": f"{int(in_level.sum())} ({100 * in_level.mean():.1f})"}
            for k in classes:
                n_k = int((y == k).sum())
                c = int((in_level & (y == k)).sum())
                cells[names[k]] = f"{c} ({100 * c / n_k:.1f})" if n_k else "0"
            rows.append({"variable": f"{name}, n (%)" if first else "", "level": level, **cells,
                         "p": stats.format_p(p) if first else "", "test": test if first else ""})
            first = False
    return pd.DataFrame(rows)


# ============================================================================ formatting helpers
def _md(frame: pd.DataFrame, columns: Sequence[str] | None = None) -> str:
    columns = [c for c in (columns or list(frame.columns)) if c in frame.columns]
    def cell(v: Any) -> str:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return ""
        if isinstance(v, float):
            return f"{v:.3f}"
        return str(v).replace("|", "\\|")
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame[columns].itertuples(index=False)]
    return "\n".join(lines)


def _write_table(out: Path, name: str, frame: pd.DataFrame, md_columns: Sequence[str] | None = None,
                 title: str = "", footnotes: Sequence[str] = ()) -> str:
    write_text_atomic(out / f"{name}.csv", frame.to_csv(index=False, lineterminator="\n"))
    md = (f"**{title}**\n\n" if title else "") + _md(frame, md_columns)
    if footnotes:
        md += "\n\n" + "\n".join(footnotes)
    write_text_atomic(out / f"{name}.md", md + "\n")
    return md


def _evaluated(x: Mapping[str, Any], run: Run) -> str:
    """Evaluated units; with report_unit=study the patient count is given too (CIs resample patients)."""
    unit = str(run.manifest.get("report_unit", "patient"))
    if unit == "patient" or x["n_units"] == x["n_patients"]:
        return str(x["n_patients"])
    plural = {"study": "studies"}.get(unit, unit + "s")
    return f"{x['n_units']} {plural} ({x['n_patients']} patients)"


def _pp(est: float) -> str:
    return f"{est:.2f}" if np.isfinite(est) else "n/a"


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-." else "_" for ch in text)


# ============================================================================ main entry
def paper(validation_root: Path, out_dir: Path, *, reference: str | None = None, runs: Sequence[str] = (),
          labels: Mapping[str, str] | None = None, checkpoint_root: Path | None = None,
          cohort_dir: Path | None = None, n_boot: int = 2000, seed: int = 20261201,
          targets: Sequence[float] = DEFAULT_TARGETS, formats: Sequence[str] = ("pdf", "png"),
          include_incomplete: bool = False, primary_comparison: Sequence[str] | None = None) -> dict[str, Any]:
    """Write ``tables/``, ``figures/``, ``paper_report.md`` and ``numbers.json`` below ``out_dir``.

    ``primary_comparison``: two ``RUN[:BRANCH]`` specs, the pre-specified primary hypothesis (model A vs model B),
    possibly across configurations (e.g. the reference's fused model vs a clinical-only training). It heads
    Table 4 unadjusted, and model B joins Tables 2-3 and the reference's Figures 3-4 when it is not already there."""
    if n_boot < 100:
        raise ValueError("n_boot must be at least 100 (2000 recommended for the manuscript)")
    out_dir = Path(out_dir)
    tables_dir, figures_dir, source_dir = out_dir / "tables", out_dir / "figures", out_dir / "source_data"
    for d in (tables_dir, figures_dir, source_dir):
        d.mkdir(parents=True, exist_ok=True)
    all_runs, warnings = load_runs(Path(validation_root), include_incomplete)
    s6 = multi_target_table(Path(validation_root), include_incomplete)
    if not s6.empty:
        write_table_s6(tables_dir, s6)
    if not all_runs and not s6.empty:
        return {"out_dir": str(out_dir), "runs": 0, "models": 0, "main_runs": [], "figures": {},
                "warnings": warnings, "multi_target_rows": int(len(s6))}
    if not all_runs:
        raise FileNotFoundError(f"no binary evaluations with predictions below {validation_root}\n" + "\n".join(warnings))
    ref = match_run(all_runs, reference) if reference else None
    main = [match_run(all_runs, k) for k in runs] if runs else ([ref] if ref else
                                                                (list(all_runs) if len(all_runs) <= 4 else []))
    if not main:
        warnings.append(f"{len(all_runs)} evaluations and no --reference/--runs: per-model tables and figures "
                        "(Tables 2-4, Figures 3-4) were skipped; pass the pre-specified configuration")
    names = auto_labels(all_runs, ref)
    names.update(resolve_labels(all_runs, labels))
    for r in all_runs:
        r.label = names[r.run_id]
    primary: tuple[Run, str, Run, str] | None = None
    if primary_comparison:
        if len(primary_comparison) != 2:
            raise ValueError("primary_comparison takes two RUN[:BRANCH] specs (model A, model B)")
        (pa_run, pa_branch), (pb_run, pb_branch) = (model_spec(all_runs, sp) for sp in primary_comparison)
        if (pa_run.run_id, pa_branch) == (pb_run.run_id, pb_branch):
            raise ValueError("primary_comparison compares a model with itself")
        primary = (pa_run, pa_branch, pb_run, pb_branch)
        if not main:
            main = [pa_run]
    # (run, branches) shown in Tables 2-3: the main runs, plus primary-comparison models from other runs.
    table_runs: list[tuple[Run, list[str]]] = [(r, list(r.branches)) for r in main]
    if primary:
        for r, b in ((primary[0], primary[1]), (primary[2], primary[3])):
            if r not in main:
                table_runs.append((r, [b]))
    numbers: dict[str, Any] = {"n_boot": n_boot, "seed": seed, "validation_root": str(validation_root),
                               "reference": ref.run_id if ref else None, "main_runs": [r.run_id for r in main],
                               "models": {}, "comparisons": {}}
    report: list[str] = []
    written: dict[str, list[str]] = {}

    # ------------------------------------------------------------------ cohort: Table 1 + Figure 1
    cohort_run = ref or (main[0] if main else all_runs[0])
    cdir = Path(cohort_dir) if cohort_dir else (Path(checkpoint_root) / cohort_run.train_id if checkpoint_root else None)
    label_def = cohort_run.manifest.get("label_definition", {"cutoffs": [18.0]})
    if cdir is not None and (cdir / "cohort.csv").is_file():
        cohort = pd.read_csv(cdir / "cohort.csv", dtype={"patient_id": str, "study_id": str})
        # Copies: the training root usually sits on purged scratch; --cohort_dir <out>/source_data reruns Table 1/Fig. 1.
        for name in ("cohort.csv", "cohort_audit.csv"):
            if (cdir / name).is_file() and (cdir / name).resolve() != (source_dir / name).resolve():
                write_text_atomic(source_dir / name, (cdir / name).read_text(encoding="utf-8"))
        t1 = patient_characteristics(cohort, label_def)
        report.append(_write_table(
            tables_dir, "table1_patient_characteristics", t1,
            title="Table 1 Patient characteristics by Oncotype DX recurrence score (RS) group",
            footnotes=["Values are n (%) or median (interquartile range), one row per patient. *p*: univariable test "
                       "named in the last column, not adjusted for multiple testing. Workbook codes as in the Duke "
                       "clinical table; translate them to categories before submission."]))
        audit_path = cdir / "cohort_audit.csv"
        audit = (pd.read_csv(audit_path, dtype={"patient_id": str, "study_id": str})
                 if audit_path.is_file() and audit_path.stat().st_size > 2 else pd.DataFrame())
        if not {"patient_id", "study_id", "included"} <= set(audit.columns):
            warnings.append(f"{audit_path} lacks patient_id/study_id/included: Figure 1 (flowchart) skipped")
        else:
            ex_path = cohort_run.path / "excluded_studies.csv"
            ex = pd.read_csv(ex_path, dtype={"study_id": str}) if ex_path.is_file() and ex_path.stat().st_size > 1 else None
            evaluated = cohort_run.validation[cohort_run.validation["branch"] == cohort_run.branches[0]]
            counts = flowchart_counts(audit, label_def, evaluated, ex)
            report.append(_write_table(tables_dir, "flowchart_counts", counts,
                                       title="Flowchart counts (Figure 1)",
                                       footnotes=["RS classes count studies whose score is known; excluded studies "
                                                  "keep their score so the class balance of exclusions is reported."]))
            cls = _class_names(label_def)

            def text(r: pd.Series) -> str:
                split = ", ".join(f"{c}: {int(r[c])}" for c in cls)
                miss = f", RS missing: {int(r['score_missing'])}" if r["score_missing"] else ""
                return f"{r['stage']}\n{int(r['patients'])} patients, {int(r['studies'])} studies\n({split}{miss})"

            mains = counts[counts["kind"].isin(["start", "included", "analysed"])]
            boxes = [text(r) for _, r in mains.iterrows()]
            sides: list[str | None] = []
            for kinds in (("excluded",), ("excluded_eval",)):
                ex_rows = counts[counts["kind"].isin(kinds)]
                def side(r: pd.Series) -> str:
                    reason = r["stage"].split(": ", 1)[-1].replace("_", " ")
                    split = ", ".join(f"{c}: {int(r[c])}" for c in cls if r[c])
                    miss = f"RS missing: {int(r['score_missing'])}" if r["score_missing"] else ""
                    detail = "; ".join(t for t in (split, miss) if t)
                    return f"{reason}: {int(r['patients'])} patients, {int(r['studies'])} studies ({detail})"
                sides.append("Excluded\n" + "\n".join(side(r) for _, r in ex_rows.iterrows())
                             if len(ex_rows) else None)
            written["fig1_flowchart"] = figs.flowchart(figures_dir / "fig1_flowchart", boxes, sides, formats)
    else:
        warnings.append("cohort.csv not found (pass --checkpoint_root or --cohort_dir): Table 1 and Figure 1 skipped")

    # ------------------------------------------------------------------ per-model metrics
    models = unique_models(all_runs, names)
    metrics: dict[str, dict[str, Any]] = {}
    for m in models:
        metrics[m.key] = model_metrics(m.frame, n_boot, seed)
        numbers["models"][m.label] = {k: v for k, v in metrics[m.key].items() if isinstance(v, (int, float))}

    by_key = {m.key: m for m in models}

    def model_of(run: Run, branch: str) -> Model | None:
        if branch not in run.branches or (branch == "fusion" and run.alpha in (0.0, 1.0)):
            return None
        return by_key.get(content_key(branch, run.frame(branch)))

    # ------------------------------------------------------------------ Table 2: discrimination of main runs
    # Main runs that are α variants of one training share their image/tabular models: each model and each
    # comparison appears once (also keeps the FDR family honest).
    t2_rows, seen_t2 = [], set()
    for r, branches in table_runs:
        for b in branches:
            m = model_of(r, b)
            if m is None or m.key in seen_t2:
                continue
            seen_t2.add(m.key)
            x = metrics[m.key]
            t2_rows.append({
                "configuration": r.label, "run_id": r.run_id, "model": r.branch_label(b), "branch": b,
                "fusion_alpha": r.alpha if b == "fusion" else None,
                "Evaluated": _evaluated(x, r), "High RS": x["n_events"],
                "AUC (95% CI)": stats.format_ci(x["auc"], x["auc_lo"], x["auc_hi"]),
                "Sensitivity": stats.format_proportion(x["sensitivity_num"], x["sensitivity_den"], x["sensitivity"],
                                                       x["sensitivity_lo"], x["sensitivity_hi"]),
                "Specificity": stats.format_proportion(x["specificity_num"], x["specificity_den"], x["specificity"],
                                                       x["specificity_lo"], x["specificity_hi"]),
                "PPV": stats.format_proportion(x["ppv_num"], x["ppv_den"], x["ppv"], x["ppv_lo"], x["ppv_hi"]),
                "NPV": stats.format_proportion(x["npv_num"], x["npv_den"], x["npv"], x["npv_lo"], x["npv_hi"]),
                "Brier (95% CI)": stats.format_ci(x["brier"], x["brier_lo"], x["brier_hi"], 3),
                "Calibration intercept": _pp(x["calibration_intercept"]),
                "Calibration slope": _pp(x["calibration_slope"]),
                **{k: v for k, v in x.items()}})
    if t2_rows:
        t2 = pd.DataFrame(t2_rows)
        report.append(_write_table(
            tables_dir, "table2_discrimination", t2,
            ["configuration", "model", "Evaluated", "High RS", "AUC (95% CI)", "Sensitivity", "Specificity", "PPV",
             "NPV", "Brier (95% CI)", "Calibration intercept", "Calibration slope"],
            title="Table 2 Discrimination, classification and calibration on pooled outer-fold predictions",
            footnotes=[f"AUC and Brier score: 95% percentile bootstrap CI ({n_boot} patient-level resamples). "
                       "Sensitivity, specificity, PPV and NPV: % (n/N; 95% Wilson CI) at the decision threshold "
                       "pre-specified in each fold on its threshold patients, never on the evaluated fold. "
                       "Calibration intercept 0 and slope 1 are ideal. A Brier score of prevalence × (1 − prevalence) "
                       "corresponds to a non-informative model. PPV, positive predictive value; NPV, negative "
                       "predictive value; AUC, area under the ROC curve."]))

    # ------------------------------------------------------------------ Table 3: rule-out operating points
    t3_rows, seen_t3 = [], set()
    for r, branches in table_runs:
        for b in branches:
            m = model_of(r, b)
            if m is None or m.key in seen_t3:
                continue
            seen_t3.add(m.key)
            for row in rule_out(r, b, targets):
                t3_rows.append({
                    "configuration": r.label, "model": r.branch_label(b), "run_id": r.run_id, "branch": b,
                    "Target sensitivity": f"{100 * row['target_sensitivity']:.0f}%",
                    "Threshold": row["threshold_source"],
                    "Sensitivity": stats.format_proportion(row["sensitivity_num"], row["sensitivity_den"],
                                                           row["sensitivity"], row["sensitivity_lo"], row["sensitivity_hi"]),
                    "Specificity": stats.format_proportion(row["specificity_num"], row["specificity_den"],
                                                           row["specificity"], row["specificity_lo"], row["specificity_hi"]),
                    "NPV": stats.format_proportion(row["npv_num"], row["npv_den"], row["npv"], row["npv_lo"], row["npv_hi"]),
                    "Classified low risk": f"{100 * row['test_negative_fraction']:.1f}% ({row['tn'] + row['fn']})",
                    "Missed high risk": row["fn"], **row})
    if t3_rows:
        report.append(_write_table(
            tables_dir, "table3_rule_out", pd.DataFrame(t3_rows),
            ["configuration", "model", "Target sensitivity", "Threshold", "Sensitivity", "Specificity", "NPV",
             "Classified low risk", "Missed high risk"],
            title="Table 3 Rule-out operating points: patients the model would classify as low risk (RS group 0) "
                  "at a fixed target sensitivity for high risk",
            footnotes=["'per fold, threshold patients': the threshold reaching the target sensitivity was tuned in each "
                       "fold on that fold's threshold patients and applied to its evaluated patients, so the achieved "
                       "sensitivity can fall below the target. 'pooled out-of-fold (optimistic)': one threshold chosen "
                       "on the same pooled predictions it is reported on; descriptive only. % (n/N; 95% Wilson CI). "
                       "'Classified low risk' = patients for whom the assay could have been omitted under this rule."]))

    # ------------------------------------------------------------------ Table 4: paired comparisons
    t4_rows, seen_t4 = [], set()
    if primary:
        pa_run, pa_branch, pb_run, pb_branch = primary
        ma, mb = model_of(pa_run, pa_branch), model_of(pb_run, pb_branch)
        if ma is not None and mb is not None:
            seen_t4.add((ma.key, mb.key))
            c = compare(ma.frame, mb.frame)
            same = pa_run is pb_run
            text = (f"{pa_run.branch_label(pa_branch)} vs {pb_run.branch_label(pb_branch)}" if same else
                    f"{pa_run.label} · {pa_run.branch_label(pa_branch)} vs {pb_run.label} · "
                    f"{pb_run.branch_label(pb_branch)}")
            t4_rows.append({"family": "primary (pre-specified)", "configuration": pa_run.label if same else
                            "across configurations", "run_id": pa_run.run_id, "run_id_b": pb_run.run_id,
                            "comparison": text, **c})
            numbers["primary_comparison"] = {"a": f"{pa_run.run_id}:{pa_branch}", "b": f"{pb_run.run_id}:{pb_branch}",
                                             "text": text, **{k: c.get(k) for k in ("auc_a", "auc_b", "delta",
                                                                                     "delta_lo", "delta_hi", "p",
                                                                                     "n_common")}}
    for r in main:
        for a_b, b_b in WITHIN_RUN_PAIRS:
            ma, mb = model_of(r, a_b), model_of(r, b_b)
            if ma is None or mb is None or (ma.key, mb.key) in seen_t4:
                continue
            seen_t4.add((ma.key, mb.key))
            c = compare(r.frame(a_b), r.frame(b_b))
            t4_rows.append({"family": "secondary", "configuration": r.label, "run_id": r.run_id,
                            "comparison": f"{r.branch_label(a_b)} vs {r.branch_label(b_b)}", **c})
    if t4_rows:
        t4 = pd.DataFrame(t4_rows)
        # The pre-specified primary comparison is tested alone at 0.05; FDR adjusts the secondary family.
        secondary = (t4["family"] == "secondary").to_numpy()
        t4["q"] = np.nan
        if secondary.any():
            t4.loc[secondary, "q"] = stats.benjamini_hochberg(t4.loc[secondary, "p"].to_numpy(dtype=float))
        t4["ΔAUC (95% CI)"] = [stats.format_ci(d, lo, hi) for d, lo, hi in zip(t4["delta"], t4["delta_lo"], t4["delta_hi"])]
        t4["AUC A"] = t4["auc_a"].map(_pp)
        t4["AUC B"] = t4["auc_b"].map(_pp)
        t4["p (DeLong)"] = t4["p"].map(stats.format_p)
        t4["q (FDR)"] = [stats.format_p(q) if f == "secondary" else "–" for f, q in zip(t4["family"], t4["q"])]
        for row in t4[t4["family"] == "secondary"].itertuples():
            numbers["comparisons"][f"{row.configuration}: {row.comparison}"] = {
                "delta": row.delta, "lo": row.delta_lo, "hi": row.delta_hi, "p": row.p, "q": row.q, "n": row.n_common}
        report.append(_write_table(
            tables_dir, "table4_model_comparisons", t4,
            ["family", "configuration", "comparison", "n_common", "AUC A", "AUC B", "ΔAUC (95% CI)", "p (DeLong)",
             "q (FDR)"],
            title="Table 4 Paired comparison of AUCs between models on the same patients",
            footnotes=["ΔAUC = AUC A − AUC B with a DeLong 95% CI. *p*: two-sided paired DeLong test on the patients "
                       "both models evaluated (n_common). The pre-specified primary comparison is tested at "
                       "α = 0.05 without adjustment; q: Benjamini–Hochberg false-discovery-rate adjustment over the "
                       "secondary comparisons. A non-significant difference is not evidence of equivalence."]))

    # ------------------------------------------------------------------ Table S1: every configuration vs reference
    ref_models = {b: model_of(ref, b) for b in ref.branches} if ref else {}
    s1_rows = []
    for m in models:
        x = metrics[m.key]
        # α in the name: one training is scored at several α, and "Fused" alone left identical-looking rows
        name = f"{m.name} (α = {m.run.alpha:g})" if m.branch == "fusion" else m.name
        row = {"configuration": m.run.label, "model": name, "fusion_alpha": m.run.alpha if m.branch == "fusion" else None,
               "run_id": m.run.run_id, "train_id": m.run.train_id, "branch": m.branch,
               **{k: _value_text(m.run.config.get(k)) for k in DESCRIBE_KEYS},
               "Evaluated": _evaluated(x, m.run), "High RS": x["n_events"],
               "AUC (95% CI)": stats.format_ci(x["auc"], x["auc_lo"], x["auc_hi"]),
               "Brier": f"{x['brier']:.3f}", "auc": x["auc"], "auc_lo": x["auc_lo"], "auc_hi": x["auc_hi"],
               "brier": x["brier"], "calibration_slope": x["calibration_slope"],
               "selection_uses_outer_eval": bool(m.run.manifest.get("selection_uses_outer_eval", False))}
        rm = ref_models.get(m.branch)
        if rm is not None and rm.key != m.key:
            c = compare(m.frame, rm.frame)
            row.update({"vs_reference_n": c["n_common"], "delta_vs_reference": c["delta"],
                        "delta_lo": c["delta_lo"], "delta_hi": c["delta_hi"], "p_vs_reference": c["p"]})
        elif rm is not None:
            row["is_reference"] = True
        s1_rows.append(row)
    s1 = pd.DataFrame(s1_rows)
    if "p_vs_reference" in s1:
        s1["q_vs_reference"] = stats.benjamini_hochberg(s1["p_vs_reference"].to_numpy(dtype=float))
        s1["ΔAUC vs reference (95% CI)"] = [stats.format_ci(d, lo, hi) if np.isfinite(d) else ""
                                             for d, lo, hi in zip(s1["delta_vs_reference"].astype(float),
                                                                  s1["delta_lo"].astype(float), s1["delta_hi"].astype(float))]
        s1["p"] = s1["p_vs_reference"].astype(float).map(lambda p: stats.format_p(p) if np.isfinite(p) else "")
        s1["q (FDR)"] = s1["q_vs_reference"].astype(float).map(lambda p: stats.format_p(p) if np.isfinite(p) else "")
    s1 = s1.sort_values(["branch", "configuration", "fusion_alpha"], na_position="first", kind="mergesort")
    legacy_box = sorted({m.run.label for m in models if box_reading(m.run.config) == "legacy"})
    report.append(_write_table(
        tables_dir, "tableS1_configurations", s1,
        ["configuration", "model", "Evaluated", "High RS", "AUC (95% CI)", "Brier", "ΔAUC vs reference (95% CI)", "p",
         "q (FDR)"],
        title="Table S1 All evaluated configurations (sensitivity analyses)",
        footnotes=["Each row is one distinct set of out-of-fold predictions. Comparisons are against the same model "
                   f"type of the pre-specified reference configuration ({ref.label if ref else 'none given'}), paired "
                   "DeLong on common patients, Benjamini–Hochberg over the whole table. " + GENERALISATION_NOTE]
        + ([f"Configurations {', '.join(legacy_box)}: {LEGACY_BOX_NOTE}."] if legacy_box else [])))

    # ------------------------------------------------------------------ Table S2 / Figure S1: fusion weight
    groups: dict[str, list[Run]] = {}
    for r in all_runs:
        if "fusion" in r.branches:
            groups.setdefault(r.eval_group, []).append(r)
    s2_rows, sweep_series = [], []
    main_groups = {r.eval_group for r in main}
    for key, members in groups.items():
        alphas = sorted({r.alpha for r in members})
        if len(alphas) < 2:
            continue
        members = sorted({r.alpha: r for r in members}.values(), key=lambda r: r.alpha)
        series = {"label": members[0].label.split(" · ")[0], "alpha": [], "auc": [], "lo": [], "hi": []}
        for r in members:
            m = model_of(r, "fusion") or model_of(r, "image" if r.alpha == 1.0 else "tabular")
            if m is None:
                continue
            x = metrics[m.key]
            s2_rows.append({"configuration": members[0].label, "train_id": r.train_id, "fusion_alpha": r.alpha,
                            "AUC (95% CI)": stats.format_ci(x["auc"], x["auc_lo"], x["auc_hi"]),
                            "Brier": f"{x['brier']:.3f}", "auc": x["auc"], "auc_lo": x["auc_lo"], "auc_hi": x["auc_hi"]})
            for k, v in (("alpha", r.alpha), ("auc", x["auc"]), ("lo", x["auc_lo"]), ("hi", x["auc_hi"])):
                series[k].append(v)
        if key in main_groups or not main:
            sweep_series.append(series)
    if s2_rows:
        report.append(_write_table(
            tables_dir, "tableS2_fusion_weight", pd.DataFrame(s2_rows),
            ["configuration", "fusion_alpha", "AUC (95% CI)", "Brier"],
            title="Table S2 Discrimination as a function of the fusion weight α",
            footnotes=["p = α·p_MRI + (1 − α)·p_tabular; α = 0 is the tabular model alone, α = 1 the MRI model alone. "
                       "Choosing α by these outer-fold results would bias the chosen model's estimate upwards."]))
    if sweep_series:
        if len(sweep_series) > 5:
            warnings.append(f"fusion-weight figure shows the first 5 of {len(sweep_series)} configurations")
            sweep_series = sweep_series[:5]
        written["figS1_fusion_weight"] = figs.alpha_sweep(figures_dir / "figS1_fusion_weight", sweep_series, formats)

    # ------------------------------------------------------------------ Figures S2/S3: forest plots
    for branch, stem in (("image", "figS2_forest_image"), ("tabular", "figS3_forest_tabular")):
        sel = s1[s1["branch"] == branch].sort_values("auc", ascending=False)
        if len(sel) < 2:
            continue
        rows = []
        for _, r in sel.iterrows():
            q = r.get("q_vs_reference", float("nan"))
            right = stats.format_ci(r["auc"], r["auc_lo"], r["auc_hi"])
            if isinstance(q, float) and np.isfinite(q):
                right += f"  q {stats.format_p(q)}"
            rows.append({"label": r["configuration"], "estimate": r["auc"], "lo": r["auc_lo"], "hi": r["auc_hi"],
                         "is_reference": bool(r.get("is_reference", False) is True), "right": right})
        ref_auc = metrics[ref_models[branch].key]["auc"] if ref_models.get(branch) else None
        written[stem] = figs.forest(figures_dir / stem, rows, ref_auc, formats,
                                    xlabel=f"AUC (95% CI), {LOWER_NAMES[branch]} models")

    # ------------------------------------------------------------------ Figures 3/4 per main run + fold table
    grid = np.linspace(0, 1, 201)
    dca_grid = np.round(np.arange(0.05, 0.81, 0.01), 2)
    fold_rows = []
    for r in main:
        slug = _slug(r.run_id)
        shown = [b for b in r.branches if not (b == "fusion" and r.alpha in (0.0, 1.0))]
        curves, cal = [], []
        # (run, branch, style key, label): this run's models, plus the primary comparator from another run
        series = [(r, b, b, r.branch_label(b)) for b in shown]
        if primary and primary[0] is r and primary[2] is not r:
            series.append((primary[2], primary[3], "comparator",
                           f"{primary[2].label} · {primary[2].branch_label(primary[3])}"))
        for src, b, style, name in series:
            f = src.frame(b)
            y, p = f["y"].to_numpy(), f["prob"].to_numpy()
            idx = stats.bootstrap_indices(f["patient_id"], n_boot, seed)
            tpr, lo, hi = stats.roc_band(y, p, idx, grid)
            x = metrics[model_of(src, b).key]
            curves.append({"branch": style, "grid": grid, "tpr": tpr, "lo": lo, "hi": hi,
                           "label": f"{name}: AUC {stats.format_ci(x['auc'], x['auc_lo'], x['auc_hi'])}",
                           "op_fpr": 1 - x["specificity"], "op_tpr": x["sensitivity"]})
            curve_x = np.linspace(0.01, 0.99, 99)
            cal.append({"branch": style, "label": name, "bins": stats.binned_calibration(y, p),
                        "curve_x": curve_x, "curve_y": stats.recalibration_curve(y, p, curve_x), "prob": p,
                        "net_benefit": stats.net_benefit(y, p, dca_grid)})
        y_ref = r.frame(shown[0])["y"].to_numpy()
        _write_figure_source(source_dir, slug, series, curves, cal, dca_grid, stats.net_benefit_treat_all(y_ref, dca_grid))
        written[f"fig3_roc_{slug}"] = figs.roc(figures_dir / f"fig3_roc_{slug}", curves, formats)
        written[f"fig4_calibration_dca_{slug}"] = figs.calibration_and_dca(
            figures_dir / f"fig4_calibration_dca_{slug}", cal, dca_grid, stats.net_benefit_treat_all(y_ref, dca_grid),
            formats)
        for fold in sorted(r.validation["fold"].unique()):
            row: dict[str, Any] = {"configuration": r.label, "run_id": r.run_id, "fold": int(fold)}
            fm = r.fold_metrics[r.fold_metrics["fold"] == fold] if len(r.fold_metrics) else pd.DataFrame()
            for col in ("inner_fit_rows", "inner_calibration_rows", "threshold_rows", "outer_validation_rows"):
                if col in fm:
                    row[col] = int(fm[col].iloc[0])
            for b in shown:
                f = r.frame(b)
                f = f[f["fold"] == fold]
                row["evaluated"] = len(f)
                row["events"] = int(f["y"].sum())
                row[f"{b}_auc"] = stats.auc(f["y"].to_numpy(), f["prob"].to_numpy())
                if f"{b}_decision_threshold" in fm:
                    row[f"{b}_threshold"] = float(fm[f"{b}_decision_threshold"].iloc[0])
            fold_rows.append(row)
    if fold_rows:
        report.append(_write_table(tables_dir, "tableS3_folds", pd.DataFrame(fold_rows),
                                   title="Table S3 Data partitions and per-fold results",
                                   footnotes=["Rows are units (patients or studies) per role in each outer fold. "
                                              "Per-fold AUCs vary with few events per fold; the pooled estimates in "
                                              "Table 2 are primary."]))

    # ------------------------------------------------------------------ external checks (own table, never pooled)
    # Every external check below the root, the pre-specified reference first: the campaign also checks exploratory
    # trainings (e.g. B11), which are labelled as such instead of being dropped.
    external = collect_external(Path(validation_root), include_incomplete)
    if not external.empty:   # Oncotype trainings only; a target's external validation stays in its own report
        external = external[external["train_id"].isin({r.train_id for r in all_runs})]
    if not external.empty:
        train_labels: dict[str, str] = {}
        for r in all_runs:
            train_labels.setdefault(r.train_id, r.label)
        ext_table = external_check_table(external, train_labels)
        if not ext_table.empty:
            main_trains = [r.train_id for r in main]
            train_of = ext_table["run_id"].str.split("/").str[0]
            ext_table["Positive"] = [("" if pd.isna(v) else str(int(v))) for v in ext_table["Positive"]]
            ext_table.insert(1, "Role", [external_role(t, ref.train_id if ref else None, main_trains) for t in train_of])
            order = train_of.map(lambda t: (0 if ref is not None and t == ref.train_id else
                                            1 if t in main_trains else 2))
            ext_table = (ext_table.assign(_order=order).sort_values("_order", kind="mergesort")
                         .drop(columns="_order").reset_index(drop=True))
            report.append(_write_table(
                tables_dir, "tableS_external_check", ext_table,
                md_columns=[c for c in ext_table.columns if c != "run_id"],
                title="Table S4 External check of Duke-trained MRI models (surrogate analyses)",
                footnotes=[SURROGATE_NOTE,
                           "Fold ensemble (mean probability of the outer-fold models, no refitting) of the MRI branch; "
                           "AUC with DeLong 95% CI, Spearman rho with Fisher-z CI, per-fold rows in the "
                           "evaluation's external_metrics.csv. Not part of the Duke cross-validated estimates. "
                           "Role 'exploratory': a training chosen after the Duke results were seen; its external "
                           "estimates are descriptive only."]))
            numbers["external_check"] = ext_table.to_dict("records")
            rows = external_forest_rows(external, train_labels, ref.train_id if ref else None)
            if rows:
                written["figS4_external_check"] = figs.forest(
                    figures_dir / "figS4_external_check", rows, None, formats,
                    xlabel="AUC (95% CI) of the Duke-trained MRI score for the external variable")

    # ------------------------------------------------------------------ report + numbers
    write_json_atomic(out_dir / "numbers.json", _json_clean(numbers))
    write_text_atomic(out_dir / "paper_report.md", _report(report, main, metrics, model_of, all_runs, ref, written,
                                                           warnings, n_boot, seed, targets, numbers))
    return {"out_dir": str(out_dir), "runs": len(all_runs), "models": len(models), "main_runs": [r.run_id for r in main],
            "figures": written, "warnings": warnings}


#: Display names for Fig. S4 (the table keeps the definitions written by the external check).
EXTERNAL_DATASETS = {"tcga_breast": "TCGA", "ispy2": "I-SPY2", "mama_mia": "MAMA-MIA"}
EXTERNAL_VARIABLES = {"er": "ER positive", "pr": "PR positive", "her2": "HER2 positive", "hr_pos": "HR positive",
                      "pcr": "pCR", "grade": "grade 3 vs 1–2"}


def _external_variable(surrogate: str, definition: str, cutoff: Any) -> str:
    if surrogate == "rs_research":
        how = "median" if "median" in str(definition) else "fixed"
        return f"research RS > {float(cutoff):g} ({how})" if pd.notna(cutoff) else "research RS above cutoff"
    return EXTERNAL_VARIABLES.get(surrogate, definition)


def external_role(train_id: str, reference_train: str | None, main_trains: Sequence[str]) -> str:
    if reference_train is not None and train_id == reference_train:
        return "pre-specified reference"
    return "main analysis" if train_id in main_trains else "exploratory"


def external_forest_rows(external: pd.DataFrame, train_labels: Mapping[str, str],
                         reference_train: str | None) -> list[dict[str, Any]]:
    """Fig. S4 rows: fold-ensemble AUCs of every external check (binary surrogates, grade 3, research RS above the
    cutoff), grouped by cohort; the reference training first. Spearman rows stay in Table S4 (another scale)."""
    if external.empty:
        return []
    rows = external[(external["model"] == "ensemble") & (external["analysis"] == "auc")].copy()
    rows = rows[np.isfinite(pd.to_numeric(rows["estimate"], errors="coerce"))]
    if rows.empty:
        return []
    several = rows["train_id"].nunique() > 1
    rows["_ref"] = rows["train_id"].ne(reference_train or "")
    rows = rows.sort_values(["_ref", "train_id", "dataset", "definition"], kind="mergesort")
    out = []
    for r in rows.to_dict("records"):
        label = (f"{EXTERNAL_DATASETS.get(r['dataset'], r['dataset'])}: "
                 f"{_external_variable(r['surrogate'], r['definition'], r.get('cutoff'))}")
        if several:
            label = f"{train_labels.get(r['train_id'], r['train_id'])} · {label}"
        lo, hi = float(r.get("ci_low", np.nan)), float(r.get("ci_high", np.nan))
        right = stats.format_ci(float(r["estimate"]), lo, hi) + f"  n {int(r['n'])}"
        if pd.notna(r.get("n_positive")):
            right += f" ({int(r['n_positive'])} pos.)"
        out.append({"label": label, "estimate": float(r["estimate"]), "lo": lo, "hi": hi, "is_reference": False,
                    "right": right})
    return out


def _write_figure_source(source_dir: Path, slug: str, series: Sequence[tuple[Run, str, str, str]],
                         curves: Sequence[Mapping[str, Any]], cal: Sequence[Mapping[str, Any]],
                         dca_grid: np.ndarray, treat_all: np.ndarray) -> None:
    """The numbers behind Figures 3-4 (journal source data; redraw without recomputing the bootstrap)."""
    roc, bins, recal, dca = [], [], [], []
    for (src, branch, _, name), c, k in zip(series, curves, cal):
        ident = {"model": name, "run_id": src.run_id, "branch": branch}
        roc.append(pd.DataFrame({**ident, "fpr": c["grid"], "tpr": c["tpr"], "tpr_lo": c["lo"], "tpr_hi": c["hi"]}))
        roc.append(pd.DataFrame([{**ident, "fpr": c["op_fpr"], "tpr": c["op_tpr"], "operating_point": True}]))
        b = k["bins"].copy()
        for col, value in reversed(list(ident.items())):
            b.insert(0, col, value)
        bins.append(b)
        recal.append(pd.DataFrame({**ident, "predicted": k["curve_x"], "observed_recalibrated": k["curve_y"]}))
        dca.append(pd.DataFrame({**ident, "threshold": dca_grid, "net_benefit": k["net_benefit"]}))
    dca.append(pd.DataFrame({"model": "Treat all", "threshold": dca_grid, "net_benefit": treat_all}))
    dca.append(pd.DataFrame({"model": "Treat none", "threshold": dca_grid, "net_benefit": np.zeros(len(dca_grid))}))
    for name, parts in ((f"fig3_roc_{slug}", roc), (f"fig4a_calibration_bins_{slug}", bins),
                        (f"fig4a_recalibration_{slug}", recal), (f"fig4b_decision_curve_{slug}", dca)):
        frame = pd.concat(parts, ignore_index=True)
        if "operating_point" in frame:
            frame["operating_point"] = frame["operating_point"].eq(True)
        write_text_atomic(source_dir / f"{name}.csv", frame.to_csv(index=False, lineterminator="\n"))


def _json_clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else float(value)
    return value


# ============================================================================ report text
CAPTIONS = {
    "fig1_flowchart": "Fig. 1 Flowchart of study inclusion. Counts are patients and MRI studies; numbers in brackets "
                      "give the Oncotype DX recurrence score (RS) group, including the RS group of excluded patients "
                      "where the score was known.",
    "fig3_roc": "Fig. 3 Receiver operating characteristic curves of the tabular, MRI and fused models on pooled "
                "outer-fold predictions. Shaded bands are pointwise 95% bootstrap confidence intervals; markers show "
                "the operating point of the threshold pre-specified in each fold. The dotted diagonal is chance. "
                "AUC, area under the curve.",
    "fig4_calibration_dca": "Fig. 4 Calibration and clinical utility. (a) Observed proportion of high-RS patients "
                            "against predicted probability: points are quantile bins with 95% Wilson intervals, "
                            "lines are logistic recalibration fits, the dotted diagonal is perfect calibration; the "
                            "bottom panel shows the distribution of predictions. (b) Decision curves: net benefit "
                            "across threshold probabilities compared with classifying all or no patients as high risk.",
    "figS1_fusion_weight": "Fig. S1 AUC with 95% bootstrap confidence interval of the fused prediction "
                           "p = α·p_MRI + (1 − α)·p_tabular across fusion weights α. α = 0 is the tabular model, "
                           "α = 1 the MRI model.",
    "figS2_forest_image": "Fig. S2 AUC with 95% bootstrap confidence interval of every evaluated MRI model "
                          "configuration. The diamond is the pre-specified reference configuration; the dashed line "
                          "marks its AUC and the dotted line chance. q: Benjamini–Hochberg-adjusted DeLong p-value "
                          "versus the reference.",
    "figS3_forest_tabular": "Fig. S3 As Fig. S2, for the tabular model configurations.",
    "figS4_external_check": "Fig. S4 External check of the Duke-trained MRI models (surrogate analysis). Area under "
                            "the ROC curve, with DeLong 95% confidence interval, of the fold-ensemble MRI score for "
                            "variables available in each external cohort (hormone-receptor and HER2 status, "
                            "pathological complete response, grade 3, TCGA research recurrence score above its "
                            "median). No external cohort has a clinical Oncotype DX result; the dotted line is "
                            "chance, and an AUC below 0.5 means a higher score in the variable's negative group. "
                            "n, evaluated patients (pos., positive group).",
}


def _caption(stem: str) -> str:
    for prefix, text in CAPTIONS.items():
        if stem.startswith(prefix):
            return text
    return ""


def _report(tables_md: Sequence[str], main: Sequence[Run], metrics: Mapping[str, Mapping[str, Any]], model_of,
            all_runs: Sequence[Run], ref: Run | None, written: Mapping[str, list[str]], warnings: Sequence[str],
            n_boot: int, seed: int, targets: Sequence[float], numbers: Mapping[str, Any]) -> str:
    env = (main[0] if main else all_runs[0]).manifest.get("environment", {})
    code = (main[0] if main else all_runs[0]).manifest.get("code_version", {})
    lines = [
        "# Manuscript tables, figures and numbers",
        "",
        f"Generated from {len(all_runs)} evaluations. Reference configuration: "
        f"`{ref.run_id if ref else 'not given'}`. Main analyses: {', '.join(f'`{r.run_id}`' for r in main) or 'none'}.",
        f"Code `{code.get('git_sha', 'unknown')}` (dirty: {code.get('git_dirty', 'unknown')}).",
        "",
        "Only quote numbers from runs recorded in `docs/acceptance.md`. Synthetic-data runs say nothing about the "
        "research question.",
        "",
    ]
    if warnings:
        lines += ["## Warnings", ""] + [f"- {w}" for w in warnings] + [""]
    lines += ["## Draft statistics paragraph (Materials and Methods)", "",
              f"Performance was estimated on pooled out-of-fold predictions of the outer cross-validation, so each "
              f"patient contributed exactly one prediction. Discrimination was summarised by the area under the ROC "
              f"curve (AUC) with 95% confidence intervals (CI) from {n_boot} patient-level bootstrap resamples. AUCs of "
              f"models evaluated on the same patients were compared with the paired DeLong test, and *p*-values were "
              f"adjusted with the Benjamini–Hochberg procedure within each family of comparisons. Sensitivity, "
              f"specificity, positive and negative predictive values were computed at the decision threshold "
              f"pre-specified in each fold on patients not used for evaluation, with Wilson 95% CIs. Calibration was "
              f"assessed with the Brier score, calibration intercept and slope, and calibration plots; clinical utility "
              f"with decision curve analysis. Rule-out operating points used thresholds tuned per fold to reach "
              f"{' and '.join(f'{100 * t:.0f}%' for t in targets)} sensitivity on that fold's threshold patients. "
              f"Analyses used Python {env.get('python', '?')}, scikit-learn {env.get('scikit-learn', '?')}, "
              f"SciPy {env.get('scipy', '?')}, PyTorch {env.get('torch', '?')} and MONAI {env.get('monai', '?')} "
              f"(bootstrap seed {seed}). A two-sided *p* < 0.05 was considered significant.", ""]
    if main:
        lines += ["## Draft result sentences", ""]
        pc = numbers.get("primary_comparison")
        if pc:
            mn = lambda v: f"{v:.2f}".replace("-", "−")  # noqa: E731
            lines.append(f"- **Primary (pre-specified)**: {pc['text']}: AUC {pc['auc_a']:.2f} vs {pc['auc_b']:.2f}, "
                         f"ΔAUC {mn(pc['delta'])} (95% CI: {mn(pc['delta_lo'])}, {mn(pc['delta_hi'])}; "
                         f"{stats.p_phrase(pc['p'])}; n = {pc['n_common']} common units). "
                         + ("Not significant: the primary hypothesis is not supported; write 'numerically', never "
                            "'no difference'." if pc["p"] is not None and pc["p"] >= 0.05 else ""))
        for r in main:
            parts = []
            for b in r.branches:
                if b == "fusion" and r.alpha in (0.0, 1.0):
                    continue
                m = model_of(r, b)
                x = metrics[m.key]
                parts.append(f"{r.branch_lower(b)} model {x['auc']:.2f} (95% CI: {x['auc_lo']:.2f}, "
                             f"{x['auc_hi']:.2f})")
            m0 = metrics[model_of(r, r.branches[0]).key]
            lines.append(f"- *{r.label}*: of {_evaluated(m0, r)} evaluated, {m0['n_events']} "
                         f"({100 * m0['prevalence']:.1f}%) had a high recurrence score. AUC: " + "; ".join(parts) + ".")
            for key, c in numbers.get("comparisons", {}).items():
                if key.startswith(f"{r.label}: "):
                    mn = lambda v: f"{v:.2f}".replace("-", "−")  # noqa: E731
                    lines.append(f"  - {key.split(': ', 1)[1]}: ΔAUC {mn(c['delta'])} (95% CI: {mn(c['lo'])}, "
                                 f"{mn(c['hi'])}; {stats.p_phrase(c['p'])}, FDR q {stats.format_p(c['q'])}). "
                                 + ("Not significant: write 'numerically higher/lower', never 'better/worse' or 'no difference'."
                                    if c["p"] is not None and c["p"] >= 0.05 else ""))
        lines.append("")
    lines += ["## Figures (draft captions; captions must stand alone)", ""]
    for stem, files in written.items():
        lines.append(f"- `figures/{files[0]}` ({', '.join(files[1:])}): {_caption(stem)}")
    lines += ["", "Hand-made items (docs/article/figures-and-tables.md): Figure 2 (pipeline overview with an example "
              "case, docs/article/figures/make_fig2.py), Table 5 (prior studies), Table S5 (datasets) and the "
              "graphical abstract.",
              "", "## Tables", ""]
    for md in tables_md:
        lines += [md, ""]
    return "\n".join(lines)


# ============================================================================ pooled papers (--study)
def study_main(argv: Sequence[str]) -> int:
    """``paper --study pcr|receptor``: the two papers of the pooled study (:mod:`mribreast.reporting.pooled`). Also runs as
    ``python -m mribreast.reporting.paper --study ...``."""
    import argparse

    from mribreast.reporting.journals import JOURNALS, STUDIES
    from mribreast.reporting.pooled import Options, study_paper
    from mribreast.reporting.pooled_runs import parse_overrides

    p = argparse.ArgumentParser(prog="mribreast paper --study",
                                description="Tables, figures and numbers of the pooled papers (docs/article/figures-and-tables.md).")
    p.add_argument("--study", required=True, choices=STUDIES, help="pcr = paper A, receptor = paper B (virtual biopsy)")
    p.add_argument("--journal", choices=sorted(JOURNALS), help="default: radiology-ai for pcr, eur-radiol for receptor")
    p.add_argument("--validation_root", required=True, help="validation root of the pooled campaign")
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint_root", help="training root (default: the one in each run's configuration)")
    p.add_argument("--model", nargs="*", default=[], metavar="ID=RUN",
                   help="image model id of a run whose experiment_id does not say it, e.g. R2=tr-abc or R2=experiment_id=P02")
    p.add_argument("--oncotype_root", help="receptor: validation root of campaign v2 (v1 is refused)")
    p.add_argument("--segmentation_dir", help="output of the segmentation evaluation (esm_s4_segmentation.csv)")
    p.add_argument("--ispy2_clinical_file", help="pcr: TCIA I-SPY2 clinical table (treatment arm, side analysis in ESM S6 only)")
    p.add_argument("--acquisition_file", help="CSV with patient_id and e.g. slice_thickness_mm, field_strength")
    p.add_argument("--datasets_dir", default="configs/datasets")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--formats", nargs="+", default=[], choices=["pdf", "eps", "tif", "png", "svg"],
                   help="default: what the journal accepts")
    p.add_argument("--tif_dpi", type=int, help="lower resolution for drafts")
    p.add_argument("--render_images", action="store_true",
                   help="load the image models: Grad-CAM cases (Fig 6) and the R2 site probe (needs images and checkpoints)")
    a = p.parse_args(list(argv))

    def path(value: str | None) -> Path | None:
        return Path(value) if value else None
    result = study_paper(a.study, a.journal or {"pcr": "radiology-ai", "receptor": "eur-radiol"}[a.study],
                         Path(a.validation_root), Path(a.out),
                         Options(path(a.checkpoint_root), parse_overrides(a.model), path(a.oncotype_root), path(a.segmentation_dir),
                                 path(a.acquisition_file), Path(a.datasets_dir), a.n_boot, a.seed, a.formats, a.tif_dpi,
                                 a.render_images, path(a.ispy2_clinical_file)))
    print(f"paper: {json.dumps(result, ensure_ascii=True)}")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(study_main(sys.argv[1:]))
