"""Descriptive inputs of the pooled papers: patients per collection, flowchart, partitions, probe, segmentation, datasets,
training details and the fixed rule for representative cases. Aggregates only, except :func:`representative_cases`."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast.reporting import stats
from mribreast.reporting.pooled_runs import (COLLECTION_GROUP, COLLECTION_NAMES, COLLECTIONS, GROUPS, PooledRun,
                                             collection_of)

SUBTYPES = ("HR+/HER2−", "HR+/HER2+", "HR−/HER2+", "HR−/HER2−")      # order of target subtype4_hr
CHARACTERISTICS = ("age", "hr", "her2", "er", "pr", "pcr", "manufacturer", "field_strength", "plane",
                   "slice_thickness_mm", "first_post_s")
EXTERNAL_FILES = ("mama_mia_cohort_file", "ispy2_cohort_file", "tcga_cohort_file")


def subtype_of(hr: pd.Series, her2: pd.Series) -> pd.Series:
    out = pd.Series(None, index=hr.index, dtype=object)
    for name, (a, b) in zip(SUBTYPES, ((1, 0), (1, 1), (0, 1), (0, 0))):
        out[(hr == a) & (her2 == b)] = name
    return out


def vendor(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text or text.lower() == "nan":
        return None
    for name, pattern in (("GE", r"\bge\b|general electric"), ("Siemens", "siemens"), ("Philips", "philips")):
        if re.search(pattern, text, re.I):
            return name
    return "Other"


# ------------------------------------------------------------------------------------------------- characteristics
def _duke_workbook(path: Path) -> pd.DataFrame:
    """Age, receptors, pCR and acquisition of the Duke patients from the workbook. Acquisition columns are found by
    their header; one that is absent stays missing."""
    from mribreast.data import targets as T

    raw = T.read_workbook_sheet(path)
    base = T.pooled_duke_features(path, raw=raw)
    out = pd.DataFrame({"patient_id": base["patient_id"], "age": base["age_at_diagnosis_years"],
                        "hr": base["pathology_hr"], "her2": base["pathology_her2"]})
    for column, target in (("er", "er_pos"), ("pr", "pr_pos"), ("pcr", "pcr_pooled")):
        try:
            labels, _ = T.target_labels(path, T.get_target(target), raw=raw)
            out[column] = out["patient_id"].map(dict(zip(labels["patient_id"], labels["label"])))
        except T.TargetError:
            out[column] = np.nan
    names = [T.normalise_header(v) for v in raw.iloc[1].tolist()]
    data = raw.iloc[T.HEADER_ROWS:].reset_index(drop=True)
    data = data[data[0].notna()]
    ids = data[0].astype(str).str.strip()
    for column, pattern in (("manufacturer", r"^manufacturer$"), ("field_strength", r"^field strength"),
                            ("slice_thickness_mm", r"^slice thickness")):
        hits = [j for j, n in enumerate(names) if n and re.search(pattern, n, re.I)]
        if len(hits) != 1:
            continue
        coding = T.parse_coding(raw.iloc[2, hits[0]])

        def decode(value: Any, coding: Mapping[int, Any] = coding) -> Any:
            number = pd.to_numeric(value, errors="coerce")
            return coding[int(number)] if coding and pd.notna(number) and int(number) in coding else value
        out[column] = out["patient_id"].map(dict(zip(ids, data[hits[0]].map(decode))))
    if "field_strength" in out:
        out["field_strength"] = pd.to_numeric(out["field_strength"].astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0],
                                              errors="coerce")
    return out


def _canonical(frame: pd.DataFrame, collection: str = "collection") -> pd.Series:
    from mribreast.data.pooled import canonical_patient_key

    return pd.Series([canonical_patient_key(c, p) for c, p in zip(frame[collection], frame["patient_id"])],
                     index=frame.index, dtype=object)


def load_characteristics(config: Mapping[str, Any], cohort: pd.DataFrame | None = None,
                         acquisition_file: Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    """``patient_id``-indexed table with :data:`CHARACTERISTICS` (NaN = not recorded) and notes on absent sources.

    Sources, in this order (a later one only fills gaps): ``acquisition_file`` (optional CSV: ``patient_id`` +
    any of the columns), the Duke workbook, the harmonised external ``cohort.csv`` files, ``phase_records.csv`` and
    the training's own ``cohort.csv``. The paths are the ones the run was trained with."""
    from mribreast.data.targets import external_hr

    parts, notes = [], []
    if acquisition_file:
        parts.append(pd.read_csv(acquisition_file, dtype={"patient_id": str}))
    workbook = config.get("clinical_features_file")
    if workbook and Path(workbook).is_file():
        parts.append(_duke_workbook(Path(workbook)))
    else:
        notes.append("clinical_features_file not readable here")
    for key in EXTERNAL_FILES:
        path = config.get(key)
        if not path:
            continue
        if not Path(path).is_file():
            notes.append(f"{key} not readable here")
            continue
        raw = pd.read_csv(path, dtype={"patient_id": str, "study_id": str})
        frame = pd.DataFrame({"patient_id": _canonical(raw), "hr": external_hr(raw)})
        for column in ("age", "her2", "er", "pr", "pcr", "manufacturer", "field_strength"):
            if column in raw:
                frame[column] = raw[column]
        if key == "mama_mia_cohort_file":     # Duke rows of MAMA-MIA are never used (data/pooled.py)
            frame = frame[~frame["patient_id"].str.startswith("Breast_MRI_")]
        parts.append(frame)
    path = config.get("phase_records_file")
    if path and Path(path).is_file():
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
        times = [str(t).split("|") for t in raw["phase_times_s"]] if "phase_times_s" in raw else [[]] * len(raw)
        parts.append(pd.DataFrame({
            "patient_id": _canonical(raw), "plane": raw["plane"].replace("", np.nan) if "plane" in raw else np.nan,
            "first_post_s": [float(t[1]) if len(t) > 1 and t[1] else np.nan for t in times]}))
    else:
        notes.append("phase_records_file not readable here")
    if cohort is not None:
        rename = {"age_at_diagnosis_years": "age", "pathology_hr": "hr", "pathology_her2": "her2"}
        parts.append(cohort.rename(columns=rename)[["patient_id", *[v for k, v in rename.items() if k in cohort]]])
    out = pd.DataFrame(columns=list(CHARACTERISTICS), dtype=object)
    for part in parts:
        part = part.drop_duplicates("patient_id").set_index("patient_id")
        part = part[[c for c in CHARACTERISTICS if c in part]].astype(object)
        out = out.combine_first(part)
    out = out.reindex(columns=list(CHARACTERISTICS))
    for column in CHARACTERISTICS:
        if column not in ("manufacturer", "plane"):
            out[column] = pd.to_numeric(out[column], errors="coerce")
    out["manufacturer"] = out["manufacturer"].map(vendor)
    for nominal in (1.5, 3.0):          # headers also give the measured value (1.494, 2.8936 T)
        out["field_strength"] = out["field_strength"].mask((out["field_strength"] - nominal).abs() < 0.2, nominal)
    out["subtype"] = subtype_of(out["hr"], out["her2"])
    out.index.name = "patient_id"
    return out, notes


def characteristics_table(patients: Sequence[str], info: pd.DataFrame, study: str) -> tuple[pd.DataFrame, list[str]]:
    """Table 1: one column per collection (+ all development patients); variables nobody recorded are returned, not
    filled in. ``median (IQR)`` or ``n/N (%)`` over the patients with a value, plus the number missing."""
    ids = pd.Index(sorted(set(patients)), name="patient_id")
    frame = info.reindex(ids)
    frame["collection"] = [collection_of(p) for p in ids]
    present = [c for c in COLLECTIONS if (frame["collection"] == c).any()]
    dev = [c for c in present if c != "TCGA"]
    columns = {COLLECTION_NAMES[c]: frame[frame["collection"] == c] for c in present}
    columns["All (without TCGA)" if "TCGA" in present else "All"] = frame[frame["collection"].isin(dev)]
    rows: list[dict[str, Any]] = [{"Characteristic": "Patients, n", **{k: str(len(v)) for k, v in columns.items()}}]
    absent = []

    def add(name: str, cell: Any) -> None:
        rows.append({"Characteristic": name, **{k: cell(v) for k, v in columns.items()}})

    def continuous(key: str, name: str, digits: int = 0) -> None:
        if frame[key].notna().sum() == 0:
            absent.append(name)
            return

        def cell(part: pd.DataFrame) -> str:
            v = part[key].dropna().astype(float)
            if not len(v):
                return "not recorded"
            q1, q2, q3 = np.percentile(v, [25, 50, 75])
            text = f"{q2:.{digits}f} ({q1:.{digits}f}–{q3:.{digits}f})"
            return text + (f"; {len(part) - len(v)} missing" if len(v) < len(part) else "")
        add(f"{name}, median (IQR)", cell)

    def categorical(key: str, name: str, levels: Sequence[tuple[Any, str]]) -> None:
        if frame[key].notna().sum() == 0:
            absent.append(name)
            return
        rows.append({"Characteristic": f"**{name}**, n/N (%)", **{k: "" for k in columns}})
        for value, label in levels:
            def cell(part: pd.DataFrame, value: Any = value) -> str:
                known = part[key].dropna()
                n = int((known == value).sum())
                return f"{n}/{len(known)} ({100 * n / len(known):.0f})" if len(known) else "not recorded"
            add(f"  {label}", cell)
        if frame[key].isna().any():
            add("  Missing, n", lambda part: str(int(part[key].isna().sum())))

    continuous("age", "Age, years")
    yes_no = ((1, "Positive"), (0, "Negative"))
    categorical("hr", "Hormone receptor (HR)", yes_no)
    if study == "receptor":
        categorical("er", "Estrogen receptor (ER)", yes_no)
        categorical("pr", "Progesterone receptor (PR)", yes_no)
    categorical("her2", "HER2", yes_no)
    categorical("subtype", "Subtype", [(s, s) for s in SUBTYPES])
    categorical("pcr", "Pathologic complete response (pCR)", ((1, "Yes"), (0, "No")))
    categorical("manufacturer", "MRI vendor", [(v, v) for v in ("GE", "Siemens", "Philips", "Other")
                                               if (frame["manufacturer"] == v).any()])
    categorical("field_strength", "Field strength", [(v, f"{v:g} T") for v in
                                                     sorted(frame["field_strength"].dropna().unique())])
    categorical("plane", "Acquisition plane", [(v, str(v).capitalize()) for v in sorted(frame["plane"].dropna().unique())])
    continuous("slice_thickness_mm", "Slice thickness, mm", 1)
    continuous("first_post_s", "First post-contrast phase, s after pre-contrast")
    return pd.DataFrame(rows), absent


# ------------------------------------------------------------------------------------------------- flowchart
#: (pattern on the audit reason, text); the first hit decides
REASONS = (
    (r"duplicate_patient", "Duplicate of a patient in another source"),
    (r"no_neoadjuvant_chemotherapy", "No neoadjuvant chemotherapy"),
    (r"neoadjuvant_chemotherapy_unknown", "Neoadjuvant chemotherapy not recorded"),
    (r"excluded_code_pcr_response", "pCR status unavailable"),
    (r"target_pcr\w*:", "No pCR record (no neoadjuvant therapy or not reported)"),
    (r"target_\w+:", "Receptor status unknown or HER2 borderline"),
    (r"no_clinical_record", "No clinical record"),
    (r"no_phase_record|not_converted|missing_series", "No usable converted pre-treatment DCE study"),
    (r"insufficient_phases|phase|pre_contrast|post_contrast", "Incomplete or ambiguous DCE series"),
    (r"series|study_spans", "Inconsistent series metadata"),
)


def reason_text(reason: Any) -> str:
    text = str(reason or "unspecified")
    return next((label for pattern, label in REASONS if re.search(pattern, text)), text.replace("_", " "))


def flow_table(audit: pd.DataFrame, evaluated: Mapping[str, pd.DataFrame], excluded_studies: pd.DataFrame | None = None
               ) -> tuple[pd.DataFrame, list[str]]:
    """Patients per collection: available, excluded by reason, analysed with events. ``evaluated``: held-out rows
    (``patient_id``, ``y``) per collection group. Returns the table and the collections whose counts do not add up.

    A patient with one included record is included. MAMA-MIA copies of Duke patients are no candidates (the Duke source
    holds them); a patient listed by two sources counts once."""
    a = audit.copy()
    a["reason"] = a["reason"].fillna("").astype(str)
    a = a[~a["reason"].str.startswith("duke_from_duke_source")]
    a["included"] = a["status"].astype(str) == "included"
    analysed = pd.concat([f.assign(group=g) for g, f in evaluated.items()], ignore_index=True)
    analysed["collection"] = analysed["patient_id"].map(collection_of)
    dropped = set() if excluded_studies is None or excluded_studies.empty else set(
        excluded_studies.loc[excluded_studies["split"].astype(str) == "outer_eval", "study_id"].astype(str))
    rows, problems = [], []
    for collection in [c for c in COLLECTIONS if (a["collection"] == c).any() and COLLECTION_GROUP[c] in evaluated]:
        part = a[a["collection"] == collection]
        order = part.sort_values("included", ascending=False, kind="stable").drop_duplicates("patient_id")
        done = analysed[analysed["collection"] == collection]
        rows.append({"collection": collection, "stage": "available", "reason": "", "patients": len(order)})
        lost = 0
        reasons = order.loc[~order["included"], "reason"].map(reason_text).value_counts()
        for reason, n in reasons.items():
            rows.append({"collection": collection, "stage": "excluded", "reason": reason, "patients": int(n)})
            lost += int(n)
        n_pred = int(order.loc[order["included"], "study_id"].astype(str).isin(dropped).sum())
        if n_pred:
            rows.append({"collection": collection, "stage": "excluded", "reason": "No usable lesion mask or image input",
                         "patients": n_pred})
        rows.append({"collection": collection, "stage": "analysed", "reason": "", "patients": len(done),
                     "events": int(done["y"].sum())})
        if len(order) - lost - n_pred != len(done):
            problems.append(f"{collection}: {len(order)} available − {lost + n_pred} excluded ≠ {len(done)} analysed")
    return pd.DataFrame(rows, columns=["collection", "stage", "reason", "patients", "events"]), problems


# ------------------------------------------------------------------------------------------------- ESM S3
def partitions_table(plan: pd.DataFrame, positive: int = 1) -> pd.DataFrame:
    """Studies, patients and events per LOCO fold, role and collection group (from ``split_manifest.csv``)."""
    roles = {"fit": "Training", "calibration": "Checkpoint selection, calibration, α and threshold",
             "selection": "Checkpoint selection", "threshold": "Calibration, α and threshold", "outer_eval": "Held-out test"}
    rows = []
    order = plan.assign(_g=plan["held_out_group"].map(list(GROUPS).index), _r=plan["role"].map(list(roles).index))
    for (_, _, held, role), part in order.groupby(["_g", "_r", "held_out_group", "role"], sort=True):
        events = part["label"].astype(int) == positive
        row = {"Held-out collection": held, "Role": roles.get(role, role), "Patients": int(part["patient_id"].nunique()),
               "Events": int(events.sum()), "Events, %": f"{100 * float(events.mean()):.1f}"}
        for group in GROUPS:
            inside = part["collection_group"] == group
            row[group] = f"{int(inside.sum())} ({int((events & inside).sum())})"
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- ESM S5
def collection_probe(features: pd.DataFrame, columns: Sequence[str], *, seed: int = 0, folds: int = 5,
                     max_components: int = 50) -> tuple[pd.DataFrame, int]:
    """How well a representation tells the collections apart: multinomial logistic regression on (at most 50) principal
    components, patient-grouped stratified CV, everything fitted inside the training folds. One-vs-rest AUC per
    collection and the macro mean over the out-of-fold probabilities. Documentation only."""
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    data = features[features[list(columns)].notna().any(axis=1)].reset_index(drop=True)
    y, groups = data["collection"].astype(str).to_numpy(), data["patient_id"].astype(str).to_numpy()
    names = [c for c in COLLECTIONS if c in set(y)]
    smallest = min((len(set(groups[y == c])) for c in names), default=0)
    if len(names) < 2 or smallest < 2:
        raise ValueError(f"the probe needs two collections with at least two patients each, got {names}")
    k = min(folds, smallest)
    x = data[list(columns)].to_numpy(dtype=float)
    prob = np.zeros((len(y), len(names)))
    for train, test in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(x, y, groups):
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              PCA(min(max_components, x.shape[1], len(train) - 1), random_state=seed),
                              LogisticRegression(max_iter=2000, class_weight="balanced"))
        model.fit(x[train], y[train])
        p = model.predict_proba(x[test])
        for i, name in enumerate(names):
            if name in model.classes_:
                prob[test, i] = p[:, list(model.classes_).index(name)]
    aucs = [stats.auc(y == c, prob[:, i]) for i, c in enumerate(names)]
    rows = [{"Collection": COLLECTION_NAMES[c], "Patients": len(set(groups[y == c])), "auc": a} for c, a in zip(names, aucs)]
    rows.append({"Collection": "Macro mean", "Patients": len(set(groups)), "auc": float(np.mean(aucs))})
    return pd.DataFrame(rows), k


def feature_table(path: Path, prefix: str) -> tuple[pd.DataFrame, list[str]]:
    """Development-collection rows of a pooled feature file with canonical patient ids."""
    from mribreast.data.pooled import canonical_collection

    raw = pd.read_csv(path, dtype={"patient_id": str, "study_id": str})
    raw["collection"] = raw["collection"].map(canonical_collection)
    raw = raw[raw["collection"] != "TCGA"].reset_index(drop=True)
    raw["patient_id"] = _canonical(raw)
    return raw, [c for c in raw.columns if c.startswith(prefix)]


# ------------------------------------------------------------------------------------------------- ESM S4, S7, S8
def segmentation_qc(manifest_file: Path, patients: Sequence[str]) -> pd.DataFrame:
    """Masks of the analysed patients per collection: origin and QC flags (counts only)."""
    from mribreast.data.pooled import canonical_patient_key

    raw = pd.read_csv(manifest_file, dtype=str, keep_default_na=False).drop_duplicates("study_id")
    wanted, rows = set(patients), []
    for item in raw.to_dict("records"):
        for collection in COLLECTIONS:
            try:
                key = canonical_patient_key(collection, item["patient_id"])
            except ValueError:
                continue
            if key in wanted:
                rows.append({"Collection": collection, "Mask": item.get("mask_origin") or item.get("source", ""),
                             "flag": item.get("qc_flag", "")})
                break
    frame = pd.DataFrame(rows, columns=["Collection", "Mask", "flag"])
    out = frame.groupby(["Collection", "Mask"], sort=True).agg(
        Patients=("flag", "size"), Flagged=("flag", lambda v: int(v.isin(("1", "True", "true")).sum()))).reset_index()
    return out.rename(columns={"Flagged": "QC flag raised"})


DATASET_FILES = {"DUKE": "duke", "ISPY1": "mama_mia", "ISPY2": "mama_mia", "NACT": "mama_mia", "TCGA": "tcga_breast"}


def datasets_table(datasets_dir: Path, flow: pd.DataFrame) -> pd.DataFrame:
    """Source and licence of every collection as recorded in ``configs/datasets/*.files.csv``, with the flow counts."""
    rows = []
    for collection in [c for c in COLLECTIONS if (flow["collection"] == c).any()]:
        files = pd.read_csv(Path(datasets_dir) / f"{DATASET_FILES[collection]}.files.csv", dtype=str)
        part = flow[flow["collection"] == collection]
        n = {s: int(part.loc[part["stage"] == s, "patients"].sum()) for s in ("available", "excluded", "analysed")}
        rows.append({"Collection": COLLECTION_NAMES[collection],
                     "Source and licence": "; ".join(files["licence"].dropna().unique()),
                     "Patients available": n["available"], "Excluded": n["excluded"], "Analysed": n["analysed"],
                     "Use": "External test only" if collection == "TCGA" else "Training and held-out test"})
    return pd.DataFrame(rows)


DETAIL_KEYS = ("image_arch", "mri_model", "pretrained_weights_file", "image_dim", "channel_set", "target_size",
               "target_size_2d", "crop_spacing", "slice_selection", "slices_per_study", "phase_selection",
               "image_feature_groups", "multitask_targets", "seg_loss_weight", "augmentation", "batch_sampling",
               "batch_size", "optimizer", "lr", "weight_decay", "scheduler", "epoch", "early_stopping",
               "early_stopping_patience", "ensemble_seeds", "seed", "loss", "feature_model", "feature_groups", "logreg_cs",
               "logreg_cv_folds", "selection_split", "threshold_calibration_folds", "threshold_strategy",
               "fusion_alpha_selection", "fusion_alpha_grid", "recalibration")
_NETWORK_ONLY = {"mri_model", "image_dim", "crop_spacing", "epoch", "batch_size", "lr", "optimizer", "scheduler",
                 "weight_decay", "augmentation", "batch_sampling", "early_stopping", "early_stopping_patience",
                 "ensemble_seeds", "target_size", "target_size_2d", "slice_selection", "slices_per_study", "loss",
                 "pretrained_weights_file", "phase_selection", "seg_loss_weight", "channel_set"}
#: settings of the networks that read images; the MLP on frozen features (R1-mt) carries unused defaults for them
_IMAGE_INPUT_ONLY = {"mri_model", "image_dim", "crop_spacing", "augmentation", "target_size", "target_size_2d",
                     "slice_selection", "slices_per_study", "pretrained_weights_file", "seg_loss_weight", "channel_set"}


def model_details(runs: Mapping[str, PooledRun]) -> pd.DataFrame:
    """ESM S8: the resolved settings of every reported model, one column per model (from ``validation_config.json``)."""
    def text(value: Any) -> str:
        if isinstance(value, (list, tuple)):
            return " ".join(str(v) for v in value)
        return "" if value is None else str(value)

    columns = {}
    for name, run in runs.items():
        cfg, out = run.config, {}
        no_network = cfg.get("image_arch") == "feature_lr" or name in ("T0", "AGE")
        for key in DETAIL_KEYS:
            value = text(cfg.get(key))
            if key == "pretrained_weights_file" and value:
                value = re.split(r"[\\/]", value)[-1]          # no local paths in the paper
            if (no_network and key in _NETWORK_ONLY) or (cfg.get("image_arch") == "feature_mlp" and key in _IMAGE_INPUT_ONLY):
                value = ""
            if name in ("T0", "AGE") and key in ("image_arch", "image_feature_groups", "multitask_targets"):
                value = ""
            if key in ("target_size_2d", "slice_selection", "slices_per_study") and cfg.get("image_dim") != "2d":
                value = ""
            if key == "target_size" and cfg.get("image_dim") == "2d":
                value = ""
            out[key] = value
        env = run.manifest.get("environment", {})
        out["software"] = ", ".join(f"{k} {env[k]}" for k in ("python", "torch", "monai", "scikit-learn") if env.get(k))
        columns[name] = out
    frame = pd.DataFrame(columns).fillna("")
    frame = frame[(frame != "").any(axis=1)]
    return frame.rename_axis("Setting").reset_index()


# ------------------------------------------------------------------------------------------------- Fig 6 candidates
CASE_RULE = ("For every subtype and true class on the primary held-out collection: the patients with the highest and the "
             "lowest predicted probability (ties: smaller patient id). No other information is used.")


def representative_cases(frame: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    """Candidates by :data:`CASE_RULE`. ``frame``: one held-out collection (``patient_id, y, prob, decision``). Holds
    patient ids: the caller writes them to the private key file only."""
    data = frame.assign(subtype=info["subtype"].reindex(frame["patient_id"]).to_numpy()).dropna(subset=["subtype"])
    rows = []
    for subtype in SUBTYPES:
        for y in (1, 0):
            part = data[(data["subtype"] == subtype) & (data["y"] == y)]
            if part.empty:
                continue
            high = part.sort_values(["prob", "patient_id"], ascending=[False, True], kind="stable").iloc[0]
            low = part.sort_values(["prob", "patient_id"], kind="stable").iloc[0]
            picks = [("highest", high)] + ([("lowest", low)] if low["patient_id"] != high["patient_id"] else [])
            for which, r in picks:
                rows.append({"subtype": subtype, "true_class": y, "probability_rank": which, "patient_id": r["patient_id"],
                             "prob": float(r["prob"]), "decision": int(r["decision"]), "correct": bool(r["decision"] == y)})
    out = pd.DataFrame(rows, columns=["subtype", "true_class", "probability_rank", "patient_id", "prob", "decision",
                                      "correct"])
    out.insert(0, "case", [f"C{i + 1:02d}" for i in range(len(out))])
    return out
