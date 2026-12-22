"""External check of Duke-trained models: surrogate analyses, report, and collection for summarize/paper.

An external cohort has no clinical Oncotype DX result. What is reported is the **association of the Duke model's
score** (probability of the positive Oncotype class) with variables the cohort does have:

* binary surrogates (``er``, ``pr``, ``her2``, ``hr_pos``, ``pcr``): ROC-AUC of the score for code 1, DeLong 95% CI,
  two-sided z-test against 0.5. An AUC below 0.5 means the score is higher in code-0 studies (e.g. HR-negative).
* ``rs_research`` (TCGA research recurrence score; **not** the clinical test): Spearman rho (Fisher-z CI with the
  Bonett-Wright standard error) and the AUC for ``rs_research > cutoff`` (``external_rs_cutoff``: median of the
  evaluated studies or a number).
* ``grade``: Spearman rho and the AUC for grade 3 vs 1-2. ``age``: Spearman rho (sanity check).
* ``subtype``, ``collection``, ``manufacturer``: score per level and a Kruskal-Wallis test (site/scanner checks).

Every table carries :data:`SURROGATE_NOTE`. Nothing is tuned on the external cohort: thresholds come from the Duke
evaluation, the fold ensemble is the mean of the fold probabilities and its threshold the mean of the fold
thresholds.

**External validation of a target** (multi-target design): when the Duke model was trained on a target that has a
harmonised external column (``targets.tsv`` column ``external``: ``er_pos`` <-> ``er``, ``her2_pos`` <-> ``her2``,
``hr_pos``, ``grade3`` <-> ``grade == 3``, ``pcr``, ``subtype``, ``age >= 50`` ...), :func:`target_validation` adds
rows with ``analysis`` starting ``target_``: AUC of the model's own positive-class probability for the same target
(DeLong 95% CI, z-test against 0.5), Brier score, calibration-in-the-large and slope, and sensitivity/specificity at
the Duke threshold (Wilson CI); multiclass targets get one-vs-rest AUCs and their macro mean. These are proper
external validation metrics; the surrogate rows stay as they are.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

from mribreast.artifacts import is_complete
from mribreast.reporting import stats

SURROGATE_NOTE = ("Surrogate analysis: association of the Duke-trained Oncotype model score with variables available "
                  "in the external cohort. It is not a validation of Oncotype DX prediction (no external cohort has the "
                  "clinical test; TCGA rs_research is a research score).")
BINARY_SURROGATES = ("er", "pr", "her2", "hr_pos", "pcr")
GROUP_COLUMNS = ("subtype", "collection", "manufacturer")
METRIC_COLUMNS = ("model", "surrogate", "analysis", "definition", "n", "n_positive", "estimate", "ci_low", "ci_high",
                  "p_value", "cutoff", "note")
EXTERNAL_METRICS = "external_metrics.csv"
TARGET_PREFIX = "target_"
TARGET_NOTE = ("External validation: the Duke model's predicted probability for its own target, compared with the same "
               "target harmonised in the external cohort (definitions may differ between cohorts; see "
               "docs/datasets/external-contract.md). Thresholds come from the Duke evaluation; nothing is refitted.")
EXTERNAL_PREFIX = "ext-"


def _auc_row(surrogate: str, definition: str, y: np.ndarray, score: np.ndarray, cutoff: float | None = None
             ) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    n_pos = int(y.sum())
    row = {"surrogate": surrogate, "analysis": "auc", "definition": definition, "n": len(y), "n_positive": n_pos,
           "cutoff": cutoff}
    if n_pos == 0 or n_pos == len(y):
        return {**row, "estimate": float("nan"), "note": "one class only"}
    a, se, lo, hi = stats.delong_ci(y, score)
    if not np.isfinite(a):
        a = stats.auc(y, score)
    p = float(2 * sps.norm.sf(abs(a - 0.5) / se)) if np.isfinite(se) and se > 0 else float("nan")
    return {**row, "estimate": a, "ci_low": lo, "ci_high": hi, "p_value": p,
            "note": "" if min(n_pos, len(y) - n_pos) >= 10 else "fewer than 10 in one class: CI unreliable"}


def _spearman_row(surrogate: str, definition: str, x: np.ndarray, score: np.ndarray) -> dict[str, Any]:
    n = len(x)
    row = {"surrogate": surrogate, "analysis": "spearman", "definition": definition, "n": n, "n_positive": None}
    if n < 4 or np.unique(x).size < 2 or np.unique(score).size < 2:
        return {**row, "estimate": float("nan"), "note": "too few distinct values"}
    rho, p = sps.spearmanr(x, score)
    rho = float(rho)
    se = math.sqrt((1 + rho ** 2 / 2) / (n - 3))   # Bonett & Wright (2000)
    z = math.atanh(max(min(rho, 0.999999), -0.999999))
    return {**row, "estimate": rho, "ci_low": math.tanh(z - 1.96 * se), "ci_high": math.tanh(z + 1.96 * se),
            "p_value": float(p), "note": ""}


def surrogate_note(target: str = "oncotype") -> str:
    """The Oncotype note is unchanged; other targets get a neutral wording."""
    if target == "oncotype":
        return SURROGATE_NOTE
    return (f"Surrogate analysis: association of the Duke-trained {target} model score with other variables available "
            "in the external cohort (not a validation of these variables).")


def target_validation(units: pd.DataFrame, probs: np.ndarray, spec: Any, *, threshold: float | None,
                      positive: int) -> pd.DataFrame:
    """External validation rows for the model's own target (``spec``: ``mribreast.data.targets.TargetSpec``)."""
    from mribreast.data.targets import external_labels

    labels = external_labels(spec, units.reset_index(drop=True))
    if labels is None:
        return pd.DataFrame(columns=list(METRIC_COLUMNS[1:]))
    probs = np.asarray(probs, dtype=float)
    known = labels.notna().to_numpy() & np.isfinite(probs).all(axis=1)
    y = labels.to_numpy()[known].astype(int)
    p = probs[known]
    name = spec.key
    rows: list[dict[str, Any]] = []
    if len(y) < 2:
        rows.append({"surrogate": name, "analysis": "target_auc", "definition": f"{name} (external {spec.external})",
                     "n": int(len(y)), "n_positive": None, "estimate": float("nan"),
                     "note": "fewer than 2 evaluated units with a known external label"})
    elif probs.shape[1] == 2:
        event = (y == positive).astype(int)
        score = p[:, positive]
        row = _auc_row(name, f"{name} = {spec.class_names[positive]} (external {spec.external})", event, score)
        rows.append({**row, "analysis": "target_auc", "note": (row.get("note") or "") or TARGET_NOTE})
        rows.append({"surrogate": name, "analysis": "target_brier", "definition": "Brier score", "n": len(y),
                     "n_positive": int(event.sum()), "estimate": stats.brier(event, score), "note": "lower is better"})
        intercept, slope = stats.calibration_intercept_slope(event, score)
        rows.append({"surrogate": name, "analysis": "target_calibration_intercept",
                     "definition": "calibration-in-the-large (ideal 0)", "n": len(y), "n_positive": int(event.sum()),
                     "estimate": intercept, "note": ""})
        rows.append({"surrogate": name, "analysis": "target_calibration_slope", "definition": "calibration slope (ideal 1)",
                     "n": len(y), "n_positive": int(event.sum()), "estimate": slope, "note": ""})
        if threshold is not None:
            decision = (score >= threshold).astype(int)
            for analysis, mask, label in (("target_sensitivity", event == 1, "sensitivity"),
                                          ("target_specificity", event == 0, "specificity")):
                hits = int((decision[mask] == event[mask]).sum())
                est, lo, hi = stats.wilson_ci(hits, int(mask.sum()))
                rows.append({"surrogate": name, "analysis": analysis, "definition": f"{label} at the Duke threshold",
                             "n": int(mask.sum()), "n_positive": hits, "estimate": est, "ci_low": lo, "ci_high": hi,
                             "cutoff": threshold, "note": "Wilson 95% CI"})
    else:
        aucs = []
        for k, class_name in enumerate(spec.class_names):
            row = _auc_row(name, f"{class_name} vs rest (external {spec.external})", (y == k).astype(int), p[:, k])
            rows.append({**row, "analysis": "target_ovr_auc"})
            aucs.append(row["estimate"])
        finite = [a for a in aucs if np.isfinite(a)]
        rows.append({"surrogate": name, "analysis": "target_macro_auc", "definition": "macro one-vs-rest AUC",
                     "n": len(y), "n_positive": None, "estimate": float(np.mean(finite)) if finite else float("nan"),
                     "note": f"{len(finite)} of {len(aucs)} classes present"})
    frame = pd.DataFrame(rows)
    for column in METRIC_COLUMNS[1:]:
        if column not in frame:
            frame[column] = None if column not in ("estimate", "ci_low", "ci_high", "p_value") else np.nan
    return frame[list(METRIC_COLUMNS[1:])]


def surrogate_analyses(units: pd.DataFrame, *, score: str = "score", rs_cutoff: float | None = None) -> pd.DataFrame:
    """One row per (surrogate, analysis) on ``units`` (one row per evaluated unit, ``score`` + surrogate columns)."""
    rows: list[dict[str, Any]] = []
    s_all = units[score].to_numpy(dtype=float)

    def known(column: str) -> np.ndarray:
        values = pd.to_numeric(units[column], errors="coerce") if column in units else pd.Series(np.nan, index=units.index)
        return values.notna().to_numpy() & np.isfinite(s_all)

    for column in BINARY_SURROGATES:
        if column in units and known(column).sum() >= 2:
            k = known(column)
            rows.append(_auc_row(column, f"{column}=1 vs 0", pd.to_numeric(units[column])[k].to_numpy(), s_all[k]))
    if "rs_research" in units and known("rs_research").sum() >= 2:
        k = known("rs_research")
        rs = pd.to_numeric(units["rs_research"])[k].to_numpy(dtype=float)
        rows.append(_spearman_row("rs_research", "rank correlation with the research recurrence score", rs, s_all[k]))
        cut = float(np.median(rs)) if rs_cutoff is None else float(rs_cutoff)
        rows.append(_auc_row("rs_research", f"rs_research > {cut:g} ({'median' if rs_cutoff is None else 'fixed'})",
                             (rs > cut).astype(int), s_all[k], cutoff=cut))
    if "grade" in units and known("grade").sum() >= 2:
        k = known("grade")
        grade = pd.to_numeric(units["grade"])[k].to_numpy(dtype=float)
        rows.append(_spearman_row("grade", "rank correlation with histological grade (1-3)", grade, s_all[k]))
        rows.append(_auc_row("grade", "grade 3 vs 1-2", (grade >= 3).astype(int), s_all[k]))
    if "age" in units and known("age").sum() >= 4:
        k = known("age")
        rows.append(_spearman_row("age", "rank correlation with age (sanity check)",
                                  pd.to_numeric(units["age"])[k].to_numpy(dtype=float), s_all[k]))
    for column in GROUP_COLUMNS:
        if column not in units:
            continue
        values = units[column].astype(str).str.strip()
        mask = (values != "") & (values.str.lower() != "nan") & np.isfinite(s_all)
        groups = {level: s_all[(values == level) & mask] for level in sorted(values[mask].unique())}
        for level, scores in groups.items():
            rows.append({"surrogate": column, "analysis": "mean_score", "definition": f"{column}={level}",
                         "n": len(scores), "n_positive": None, "estimate": float(np.mean(scores)),
                         "ci_low": float(np.quantile(scores, 0.25)), "ci_high": float(np.quantile(scores, 0.75)),
                         "note": "ci_low/ci_high = interquartile range"})
        populated = [g for g in groups.values() if len(g)]
        if len(populated) >= 2 and np.unique(np.concatenate(populated)).size > 1:
            h, p = sps.kruskal(*populated)
            rows.append({"surrogate": column, "analysis": "kruskal_wallis", "definition": f"score differs by {column}",
                         "n": int(sum(len(g) for g in populated)), "n_positive": None, "estimate": float(h),
                         "p_value": float(p), "note": "H statistic"})
    frame = pd.DataFrame(rows)
    for column in METRIC_COLUMNS[1:]:   # "model" is set by the caller
        if column not in frame:
            frame[column] = None if column not in ("estimate", "ci_low", "ci_high", "p_value") else np.nan
    return frame


def external_report(manifest: Mapping[str, Any], metrics: pd.DataFrame, audit_counts: Mapping[str, int]) -> str:
    def cell(v: Any) -> str:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return ""
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    lines = [f"# External check `{manifest['run_id']}`", "", f"> {manifest.get('surrogate_note') or SURROGATE_NOTE}", "",
             f"- Duke training: `{manifest['train_id']}` ({manifest['num_folds']} folds), branch evaluated: "
             f"**{', '.join(manifest['branches_evaluated'])}** (no refitting; tabular/fusion not transferable)",
             f"- external cohort: `{manifest['dataset']}` ({manifest['external_cohort_file']}), "
             f"evaluated studies: {manifest['evaluated_studies']} of {manifest['candidate_studies']}",
             f"- thresholds: {manifest['thresholds_source']}",
             f"- exclusions: " + (", ".join(f"{k}={v}" for k, v in sorted(audit_counts.items())) or "none"), ""]
    shown = metrics[metrics["model"] == "ensemble"]
    columns = ["surrogate", "analysis", "definition", "n", "n_positive", "estimate", "ci_low", "ci_high", "p_value",
               "note"]
    is_target = shown["analysis"].astype(str).str.startswith(TARGET_PREFIX)
    if is_target.any():   # proper external validation of the model's own target first, then the surrogates
        lines += [f"## External validation of the target `{(manifest.get('target') or {}).get('target', '')}` "
                  "(fold ensemble)", "", f"> {TARGET_NOTE}", "",
                  "| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
        lines += ["| " + " | ".join(cell(r[c]) for c in columns) + " |" for r in shown[is_target].to_dict("records")]
        lines += ["", "## Surrogate analyses (fold ensemble)", ""]
        shown = shown[~is_target]
    else:
        lines += ["## Fold ensemble", ""]
    lines += ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    lines += ["| " + " | ".join(cell(r[c]) for c in columns) + " |" for r in shown.to_dict("records")]
    lines += ["", "Per-fold rows are in `external_metrics.csv`; predictions in `external_predictions.csv`; exclusions "
              "in `external_cohort_audit.csv` and `external_geometry_audit.csv`.", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- collection (summarize / paper)
def discover_external(validation_root: Path, include_incomplete: bool = False) -> list[Path]:
    """``<validation_root>/<train_id>/ext-*/`` directories with external metrics (complete unless asked)."""
    out = []
    for path in sorted(Path(validation_root).glob(f"*/{EXTERNAL_PREFIX}*/{EXTERNAL_METRICS}")):
        run_dir = path.parent
        if run_dir.parent.name.startswith(".") or (not include_incomplete and not is_complete(run_dir)):
            continue
        out.append(run_dir)
    return out


def collect_external(validation_root: Path, include_incomplete: bool = False) -> pd.DataFrame:
    """All external checks below ``validation_root``: metrics rows + run, dataset and Duke configuration columns."""
    frames = []
    for run_dir in discover_external(validation_root, include_incomplete):
        manifest_path = run_dir / "evaluation_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        config_path = run_dir / "validation_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
        metrics = pd.read_csv(run_dir / EXTERNAL_METRICS)
        metrics.insert(0, "run_id", f"{run_dir.parent.name}/{run_dir.name}")
        metrics.insert(1, "train_id", run_dir.parent.name)
        metrics.insert(2, "dataset", manifest.get("dataset", ""))
        metrics.insert(3, "experiment_id", config.get("experiment_id", ""))
        metrics.insert(4, "is_complete", is_complete(run_dir))
        frames.append(metrics)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def external_check_table(external: pd.DataFrame, train_labels: Mapping[str, str] | None = None,
                         train_ids: Sequence[str] | None = None) -> pd.DataFrame:
    """Manuscript "external check" table: fold-ensemble rows, one per (training, dataset, surrogate, analysis)."""
    if external.empty:
        return pd.DataFrame()
    rows = external[external["model"] == "ensemble"].copy()
    if train_ids:
        rows = rows[rows["train_id"].isin(set(train_ids))]
    rows = rows[rows["analysis"].isin(["auc", "spearman", "kruskal_wallis"])]
    if rows.empty:
        return pd.DataFrame()
    labels = dict(train_labels or {})
    out = pd.DataFrame({
        "Model": [labels.get(t, t) for t in rows["train_id"]],
        "External cohort": rows["dataset"].to_numpy(),
        "Variable": rows["definition"].to_numpy(),
        "Analysis": rows["analysis"].map({"auc": "AUC", "spearman": "Spearman rho",
                                          "kruskal_wallis": "Kruskal-Wallis H"}).to_numpy(),
        "n": rows["n"].to_numpy(),
        "Positive": rows["n_positive"].to_numpy(),
        "Estimate (95% CI)": [stats.format_ci(e, lo, hi) if a != "kruskal_wallis" else f"{e:.2f}"
                              for e, lo, hi, a in zip(rows["estimate"], rows["ci_low"], rows["ci_high"],
                                                      rows["analysis"])],
        "p": [stats.format_p(p) for p in rows["p_value"]],
        "run_id": rows["run_id"].to_numpy(),
    })
    return out.reset_index(drop=True)


__all__ = ["SURROGATE_NOTE", "TARGET_NOTE", "TARGET_PREFIX", "surrogate_note", "target_validation", "surrogate_analyses", "external_report", "discover_external", "collect_external",
           "external_check_table", "EXTERNAL_METRICS", "EXTERNAL_PREFIX"]
