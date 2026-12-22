"""Multi-target reporting: per-target summaries and the manuscript Table S6 (multi-target design, section 6).

Evaluations of a non-Oncotype target (``validation_config.json::target``; a missing key means ``oncotype``)
are never ranked together with the Oncotype runs or with each other. ``summarize`` writes, per target,
``targets/<target>/{all_validation_metrics,configuration_summary,ranked_configurations}.csv`` (a ranking
within that target only) and one ``targets/target_summary.csv``; ``paper`` writes ``tableS6_multi_target``.

Each row of :func:`target_results` is one (evaluation, branch): the pooled out-of-fold AUC of the positive
class with a DeLong 95% CI (multiclass: macro one-vs-rest AUC, no CI), the fold-mean AUC, and a flag for
the control targets (``targets.tsv`` role):

* ``control+`` (ER): the image branch should find it; lower CI <= :data:`POSITIVE_CONTROL_LOWER` is flagged
  ("positive control not reached": check the pipeline before reading any other target).
* ``control-`` (HER2): image AUC > :data:`NEGATIVE_CONTROL_AUC` is flagged ("negative control predicted":
  look for leakage or a confounder).
* ``confound`` (scanner): any AUC well above 0.5 shows how much acquisition the model can read.
* ``sanity`` (age, size): reported, not interpreted as imaging biomarkers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from mribreast.artifacts import is_complete
from mribreast.reporting import stats

DEFAULT_TARGET = "oncotype"
POSITIVE_CONTROL_LOWER = 0.55
NEGATIVE_CONTROL_AUC = 0.60
EXPLORATORY_NOTE = ("Multi-target analyses are secondary and exploratory (analysis plan amendment 2026-12-22); "
                    "targets are reported side by side and never ranked against each other or against Oncotype.")
TABLE_S6_COLUMNS = ("target", "role", "n_patients", "n_positive", "branch", "auc", "auc_lo", "auc_hi",
                    "fold_auc_mean", "fold_auc_std", "flag", "feature_groups", "run_id")


TABLE_S6 = "tableS6_multi_target"
TABLE_S6_TITLE = "Table S6 Multi-target evaluations (secondary, exploratory)"
TABLE_S6_FOOTNOTES = (
    EXPLORATORY_NOTE,
    "Pooled out-of-fold AUC of the positive class with DeLong 95% CI (multiclass: macro one-vs-rest AUC, no CI); "
    "fold mean over the outer folds. Flags: control+ (ER) lower CI <= 0.55 = positive control not reached; "
    "control- (HER2) image AUC > 0.60 = negative control predicted; confound (scanner) lower CI > 0.5 = "
    "acquisition readable from the input.",
)


def table_s6_markdown(rows: pd.DataFrame) -> str:
    def cell(v: Any) -> str:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return ""
        return f"{v:.3f}" if isinstance(v, float) else str(v).replace("|", "\|")
    columns = [c for c in TABLE_S6_COLUMNS if c != "run_id" and c in rows.columns]
    lines = [f"**{TABLE_S6_TITLE}**", "", "| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows[columns].itertuples(index=False)]
    return "\n".join([*lines, "", *TABLE_S6_FOOTNOTES]) + "\n"


def write_table_s6(directory: Path, rows: pd.DataFrame) -> None:
    """``tableS6_multi_target.{csv,md}`` (written by summarize into ``targets/`` and by paper into ``tables/``)."""
    from mribreast.artifacts import write_text_atomic

    rows = rows[[c for c in TABLE_S6_COLUMNS if c in rows.columns]]
    write_text_atomic(Path(directory) / f"{TABLE_S6}.csv", rows.to_csv(index=False, lineterminator="\n"))
    write_text_atomic(Path(directory) / f"{TABLE_S6}.md", table_s6_markdown(rows))


def run_target(config: dict[str, Any]) -> str:
    """Target of an evaluation; evaluations written before targets existed are Oncotype."""
    value = config.get("target")
    return DEFAULT_TARGET if value in (None, "", float("nan")) or (isinstance(value, float) and np.isnan(value)) \
        else str(value)


def target_of_runs(validation_root: Path, run_ids: Sequence[str]) -> dict[str, str]:
    out = {}
    for run_id in run_ids:
        path = Path(validation_root) / run_id / "validation_config.json"
        config = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        out[run_id] = run_target(config)
    return out


def _role(target: str) -> str:
    from mribreast.data.targets import REGISTRY

    spec = REGISTRY.get(target)
    return spec.role if spec else ""


def control_flag(role: str, branch: str, auc: float, lo: float, hi: float) -> str:
    if not np.isfinite(auc):
        return ""
    if role == "control+" and branch in ("image", "fusion") and np.isfinite(lo) and lo <= POSITIVE_CONTROL_LOWER:
        return f"positive control not reached (lower CI {lo:.2f} <= {POSITIVE_CONTROL_LOWER})"
    if role == "control-" and branch in ("image", "fusion") and auc > NEGATIVE_CONTROL_AUC:
        return f"negative control predicted (AUC {auc:.2f} > {NEGATIVE_CONTROL_AUC}): check leakage/confounding"
    if role == "confound" and np.isfinite(lo) and lo > 0.5:
        return "acquisition readable from the input (confounder)"
    if role in ("control+", "control-", "confound", "sanity"):
        return role
    return ""


def _pooled(pred: pd.DataFrame, branch: str, positive: int, num_classes: int) -> tuple[float, float, float, int, int]:
    rows = pred[pred["branch"] == branch]
    y = rows["label"].astype(int).to_numpy()
    if num_classes == 2:
        event = (y == positive).astype(int)
        score = rows[f"prob_{positive}"].astype(float).to_numpy()
        if event.min(initial=1) == event.max(initial=0):
            return float("nan"), float("nan"), float("nan"), len(y), int(event.sum())
        a, _, lo, hi = stats.delong_ci(event, score)
        return a, lo, hi, len(y), int(event.sum())
    aucs = []
    for k in range(num_classes):
        event = (y == k).astype(int)
        if 0 < event.sum() < len(event):
            aucs.append(stats.auc(event, rows[f"prob_{k}"].astype(float).to_numpy()))
    return (float(np.mean(aucs)) if aucs else float("nan")), float("nan"), float("nan"), len(y), -1


def target_results(validation_root: Path, configurations: pd.DataFrame) -> pd.DataFrame:
    """One row per (non-Oncotype evaluation, branch); ``configurations`` from ``summarize.collect_results``."""
    rows = []
    for record in configurations.to_dict("records"):
        target = record.get("target") or DEFAULT_TARGET
        if target == DEFAULT_TARGET:
            continue
        run_dir = Path(validation_root) / record["run_id"]
        pred_path = run_dir / "predictions_validation.csv"
        manifest_path = run_dir / "evaluation_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        num_classes = int(manifest.get("num_classes", 2))
        config_path = run_dir / "validation_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
        positive = int(config.get("positive_class", 1))
        pred = pd.read_csv(pred_path, dtype={"patient_id": str, "study_id": str}) if pred_path.is_file() else None
        role = _role(target)
        for branch in ("image", "tabular", "fusion"):
            mean_col = f"{branch}_auc_roc_mean"
            if mean_col not in record or record.get(mean_col) is None or pd.isna(record.get(mean_col)):
                continue
            if branch == "fusion" and str(record.get("branches", "")).count(",") == 0:
                continue
            auc = lo = hi = float("nan")
            n = n_pos = None
            if pred is not None and branch in set(pred["branch"]):
                auc, lo, hi, n, n_pos = _pooled(pred, branch, positive, num_classes)
                n = int(pred.loc[pred["branch"] == branch, "patient_id"].nunique())
            rows.append({"target": target, "role": role, "n_patients": n,
                         "n_positive": None if n_pos is None or n_pos < 0 else n_pos, "branch": branch,
                         "auc": auc, "auc_lo": lo, "auc_hi": hi, "fold_auc_mean": record.get(mean_col),
                         "fold_auc_std": record.get(f"{branch}_auc_roc_std"),
                         "flag": control_flag(role, branch, auc, lo, hi),
                         "feature_groups": record.get("feature_groups"), "run_id": record["run_id"],
                         "is_complete": bool(record.get("is_complete"))})
    frame = pd.DataFrame(rows, columns=[*TABLE_S6_COLUMNS, "is_complete"])
    return frame.sort_values(["target", "run_id", "branch"], kind="mergesort").reset_index(drop=True)


__all__ = ["TABLE_S6", "table_s6_markdown", "write_table_s6", "DEFAULT_TARGET", "EXPLORATORY_NOTE", "NEGATIVE_CONTROL_AUC", "POSITIVE_CONTROL_LOWER", "TABLE_S6_COLUMNS",
           "control_flag", "run_target", "target_of_runs", "target_results"]
