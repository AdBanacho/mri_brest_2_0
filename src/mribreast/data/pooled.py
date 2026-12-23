"""Pooled multi-collection cohort (``cohort_profile=pooled``; docs/research/pooled-design.md section 2, task P1).

Collections and where their rows come from (one source per patient, fixed precedence ``duke > mama_mia > ispy2 >
tcga_breast``):

* ``DUKE``: our Duke source (:class:`~mribreast.data.duke.DukeCohortSource`: clinical workbook + NBIA digest, our
  NIfTI under ``image_root``). MAMA-MIA ``DUKE`` rows are **never** used (audited ``duke_from_duke_source``); when
  present they only feed the Duke pCR cross-check (:func:`duke_pcr_crosscheck`).
* ``ISPY1``, ``ISPY2``, ``NACT``: MAMA-MIA ``cohort.csv`` (``mama_mia_cohort_file``).
* ``ISPY2`` (also ``ACRIN-6698`` cohort 1): TCIA I-SPY2 ``cohort.csv`` (``ispy2_cohort_file``); patients already
  loaded from MAMA-MIA are dropped (``duplicate_patient``).
* ``TCGA``: TCGA breast ``cohort.csv`` (``tcga_cohort_file``); every row gets ``cohort_role=external_test``.

External ``cohort.csv`` files are read only through :class:`~mribreast.data.external.ExternalCohortSource`
(docs/datasets/external-contract.md section 3: harmonised columns, phase rule), never a dataset's raw tables.

Canonical patient keys (:func:`canonical_patient_key`) are the ``patient_id`` of every row: ``Breast_MRI_<nnn>``,
``ISPY2_<research id>`` (``ISPY2-``/``ACRIN-6698-`` prefixes stripped), ``ISPY1_<id>``, ``NACT_<id>``, the
12-character TCGA barcode. The source id stays in ``source_patient_id``. A key belongs to one collection (test
TC-P-01, :func:`check_canonical_keys`); a study id appears once.

Labels come from the target registry (``data/targets.tsv``): Duke rows from the workbook encoder of the target,
other rows from its ``external`` rule over the harmonised columns (:func:`~mribreast.data.targets.external_labels`).
Rows without a label for the configured target are audited and left out.

Columns added to the frame (contracts: ``COLLECTION``, ``COLLECTION_GROUP``, ``COHORT_ROLE``; plus ``source``,
``source_patient_id``, ``image_root``, ``mask_manifest``, ``phases_available``) are bookkeeping and are **never**
predictors: they are not in ``continuous_columns``/``categorical_columns`` and the policy profile ``pooled``
forbids them by name. Tabular predictors are the harmonised ``age_at_diagnosis_years`` (feature group
``clinical``) and ``pathology_hr``/``pathology_her2`` (feature group ``pathology``, prediction_time=post_biopsy,
pCR targets only).

Series and image roots (task P5): with ``phase_records_file`` (``prepare-data pooled-phases``) ``series_uids`` is
exactly ``(pre, early, late)`` of ``phase_selection`` (early and late may be the same series) and ``image_root`` the
root of that study; studies without a record are left out (``no_phase_record``). Frozen image features
(``mricore_*``, ``radiomics_*``) are merged by study id from ``pooled_mricore_file`` / ``pooled_radiomics_file``.
:func:`load_auxiliary` builds the label table of the extra heads of the multi-task models.

Nothing is read at import time.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast.contracts import (COHORT_ROLE, COLLECTION, COLLECTION_GROUP, IMAGE_ROOT, LABEL, PATIENT_ID, SERIES_UIDS,
                                 STUDY_ID, AuxiliaryTable, CohortTable, target_column)
from mribreast.data import targets as target_registry
from mribreast.data.predictor_policy import check_cfg, check_label_leakage, policy_from_cfg, target_forbidden

COLLECTIONS = ("DUKE", "ISPY1", "ISPY2", "NACT", "TCGA")
COLLECTION_ALIASES = {"DUKE": "DUKE", "ISPY1": "ISPY1", "ISPY2": "ISPY2", "ACRIN-6698": "ISPY2", "ACRIN6698": "ISPY2",
                      "NACT": "NACT", "TCGA": "TCGA", "TCGA-BRCA": "TCGA", "TCGA-BREAST": "TCGA"}
#: leave-collection-out unit (pooled design 5.1): NACT (64 cases) is merged with ISPY1 into one sagittal fold
COLLECTION_GROUPS = {"DUKE": "DUKE", "ISPY2": "ISPY2", "ISPY1": "UCSF_SAGITTAL", "NACT": "UCSF_SAGITTAL",
                     "TCGA": "TCGA"}
EXTERNAL_TEST_COLLECTIONS = ("TCGA",)
#: precedence order: a patient is taken from the first source that has it
SOURCES = ("duke", "mama_mia", "ispy2", "tcga_breast")
SOURCE_PATH_FIELDS = {"mama_mia": "mama_mia_cohort_file", "ispy2": "ispy2_cohort_file",
                      "tcga_breast": "tcga_cohort_file"}
SOURCE_COLLECTIONS = {"duke": ("DUKE",), "mama_mia": ("DUKE", "ISPY1", "ISPY2", "NACT"), "ispy2": ("ISPY2",),
                      "tcga_breast": ("TCGA",)}
#: harmonised tabular predictors per feature group (cohort_profile=pooled)
POOLED_PREDICTORS = {"clinical": ("age_at_diagnosis_years",), "pathology": ("pathology_hr", "pathology_her2")}
POOLED_CONTINUOUS = ("age_at_diagnosis_years",)
BOOKKEEPING_COLUMNS = (COLLECTION, COLLECTION_GROUP, COHORT_ROLE, "source", "source_patient_id", "image_root",
                       "mask_manifest", "phases_available")
AUDIT_COLUMNS = (PATIENT_ID, STUDY_ID, COLLECTION, "source", "status", "reason", "notes")
#: split schemes that keep COHORT_ROLE=external_test rows out of every fit/selection/threshold/calibration/outer_eval
#: role themselves (``protocol.splits`` splits only the development rows); for every other scheme
#: :func:`drop_external_test` removes them before splitting.
SPLITS_HONOURING_COHORT_ROLE: frozenset[str] = frozenset({"leave_collection_out", "final"})
#: columns of phase_records.csv this module reads (written by prepare/phases.py, rule pooled-phases-v1)
PHASE_RECORD_COLUMNS = (PATIENT_ID, STUDY_ID, "image_root", "n_phases", "pre_series", "early_series", "late_series",
                        "index_series")
#: frozen image feature groups: (column prefix, configured file)
IMAGE_FEATURE_GROUPS = {"mricore": ("mricore_", "pooled_mricore_file"),
                        "radiomics_pooled": ("radiomics_", "pooled_radiomics_file")}
#: development collection groups (the leave-collection-out folds; values of the ``collection_filter`` field)
DEVELOPMENT_GROUPS = ("DUKE", "ISPY2", "UCSF_SAGITTAL")


class PooledCohortError(ValueError):
    """The pooled inputs cannot produce a valid cohort (unknown collection or key, duplicate key across
    collections, duplicate study, no rows)."""


# ------------------------------------------------------------------------------------------------- keys
def canonical_collection(name: Any) -> str:
    text = str(name or "").strip().upper()
    if text not in COLLECTION_ALIASES:
        raise PooledCohortError(f"unknown collection {name!r}; known: {sorted(COLLECTION_ALIASES)}")
    return COLLECTION_ALIASES[text]


_KEY_RULES: dict[str, tuple[re.Pattern[str], Any]] = {
    "DUKE": (re.compile(r"^(?:BREAST_MRI_|DUKE_)(\d+)$"), lambda m: f"Breast_MRI_{int(m.group(1)):03d}"),
    "ISPY2": (re.compile(r"^(?:ISPY2[-_]|ACRIN-6698-)?(\d+)$"), lambda m: f"ISPY2_{m.group(1)}"),
    "ISPY1": (re.compile(r"^(?:ISPY1[-_])?(\d+)$"), lambda m: f"ISPY1_{m.group(1)}"),
    "NACT": (re.compile(r"^NACT[-_]?([A-Z0-9]+)$"), lambda m: f"NACT_{m.group(1)}"),
    "TCGA": (re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})(?:-.*)?$"), lambda m: m.group(1)),
}


def canonical_patient_key(collection: str, patient_id: Any) -> str:
    """One canonical TCIA patient key per patient (pooled design 2.1). Unknown id formats raise: nothing is guessed."""
    collection = canonical_collection(collection)
    text = str(patient_id or "").strip().upper()
    pattern, build = _KEY_RULES[collection]
    match = pattern.match(text)
    if not match:
        raise PooledCohortError(f"{collection}: patient id {patient_id!r} does not match the canonical key pattern "
                                f"/{pattern.pattern}/")
    return build(match)


def check_canonical_keys(frame: pd.DataFrame) -> None:
    """TC-P-01: every canonical key belongs to exactly one collection; every study id appears once."""
    per_key = frame.groupby(PATIENT_ID)[COLLECTION].nunique()
    shared = sorted(per_key[per_key > 1].index)
    if shared:
        detail = {k: sorted(frame.loc[frame[PATIENT_ID] == k, COLLECTION].unique()) for k in shared[:5]}
        raise PooledCohortError(f"canonical patient keys in more than one collection: {detail}")
    dup = frame[STUDY_ID][frame[STUDY_ID].duplicated()]
    if len(dup):
        raise PooledCohortError(f"study ids loaded twice: {sorted(set(dup))[:5]}")


# ------------------------------------------------------------------------------------------------- loading
def _audit(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=list(AUDIT_COLUMNS)).fillna("")


def _duke_rows(cfg: Mapping[str, Any], spec: "target_registry.TargetSpec") -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    from mribreast.data.duke import DukeCohortSource

    duke_cfg = {**cfg, "branches": ("image",), "cohort_profile": "duke", "split_scheme": "per_run",
                "target": spec.key}
    table = DukeCohortSource(duke_cfg).load(duke_cfg)
    frame = table.frame.drop(columns=["series_descriptions"], errors="ignore").copy()
    frame["source_patient_id"] = frame[PATIENT_ID].astype(str)
    frame[PATIENT_ID] = [canonical_patient_key("DUKE", p) for p in frame[PATIENT_ID]]
    frame[COLLECTION] = "DUKE"
    frame["source"] = "duke"
    frame["image_root"] = str(cfg.get("image_root") or "")
    frame["mask_manifest"] = str(cfg.get("mask_manifest_file") or "")
    frame["phases_available"] = frame[SERIES_UIDS].map(len)   # Duke source reports the selected phases only
    audit = table.audit
    rows = [{PATIENT_ID: r[PATIENT_ID], STUDY_ID: r[STUDY_ID], COLLECTION: "DUKE", "source": "duke",
             "status": "included" if bool(r.get("included")) else "excluded", "reason": r.get("reason", ""),
             "notes": r.get("notes", "")} for r in audit.to_dict("records")]
    return frame, _audit(rows), [f"DUKE (duke source): {n}" for n in table.notes if n.startswith("target")]


def _external_rows(source: str, path: str, cfg: Mapping[str, Any], spec: "target_registry.TargetSpec"
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    from mribreast.data.external import ExternalCohortSource

    ext = ExternalCohortSource(path)
    table = ext.load({**cfg, "target": spec.key})
    frame = table.frame.copy()
    collections = [canonical_collection(c) for c in frame[COLLECTION]] if len(frame) else []
    wrong = sorted({c for c in collections if c not in SOURCE_COLLECTIONS[source]})
    if wrong:
        raise PooledCohortError(f"{path}: collections {wrong} cannot come from source {source} "
                                f"(allowed {SOURCE_COLLECTIONS[source]})")
    frame[COLLECTION] = collections
    frame["source_patient_id"] = frame[PATIENT_ID].astype(str)
    frame[PATIENT_ID] = [canonical_patient_key(c, p) for c, p in zip(frame[COLLECTION], frame[PATIENT_ID])]
    frame["source"] = source
    frame["image_root"] = str(ext.layout.image_root)
    frame["mask_manifest"] = str(ext.layout.masks_manifest) if ext.layout.masks_manifest.is_file() else ""
    labels = target_registry.external_labels(spec, frame)
    frame[LABEL] = np.nan if labels is None else labels.to_numpy(dtype=float)
    rows = []
    for r in table.audit.to_dict("records"):
        collection = canonical_collection(r[COLLECTION])
        rows.append({PATIENT_ID: canonical_patient_key(collection, r[PATIENT_ID]), STUDY_ID: r[STUDY_ID],
                     COLLECTION: collection, "source": source, "status": r["status"], "reason": r["reason"],
                     "notes": r.get("notes", "")})
    return frame, _audit(rows)


def _external_predictors(frame: pd.DataFrame) -> pd.DataFrame:
    her2 = pd.to_numeric(frame["her2"], errors="coerce") if "her2" in frame else pd.Series(np.nan, index=frame.index)
    return pd.DataFrame({"age_at_diagnosis_years": pd.to_numeric(frame.get("age"), errors="coerce"),
                         "pathology_hr": target_registry.external_hr(frame),
                         "pathology_her2": her2.where(her2.isin([0, 1]))}, index=frame.index)


def duke_pcr_crosscheck(path: str | Path, mama_duke: pd.DataFrame, *, raw: pd.DataFrame | None = None
                        ) -> dict[str, int]:
    """Duke pCR from the workbook vs MAMA-MIA's Duke ``pcr`` (pooled design 2.2, docs/datasets/mama-mia.md 3).

    MAMA-MIA's Duke ``pcr`` is the strict definition (DCIS/LCIS only = no pCR), so ``strict_agree`` should equal
    ``n_compared``; ``flips`` counts patients that are pCR under ``pcr_pooled`` (ypT0/is) but not in MAMA-MIA (12 in the
    real data: 11 DCIS only + 1 LCIS only). ``mama_duke``: rows with ``patient_id`` (canonical) and ``pcr``."""
    pooled, _ = target_registry.target_labels(path, target_registry.get_target("pcr_pooled"), raw=raw)
    strict, _ = target_registry.target_labels(path, target_registry.get_target("pcr_pooled_strict"), raw=raw)
    keys = [canonical_patient_key("DUKE", p) for p in pooled["patient_id"]]
    both = pd.DataFrame({PATIENT_ID: keys, "pooled": pooled["label"].to_numpy(), "strict": strict["label"].to_numpy()})
    mama = pd.DataFrame({PATIENT_ID: mama_duke[PATIENT_ID].astype(str),
                         "mama": pd.to_numeric(mama_duke["pcr"], errors="coerce")}).drop_duplicates(PATIENT_ID)
    merged = both.merge(mama, on=PATIENT_ID, how="inner").dropna(subset=["mama", "strict"])
    return {"n_compared": int(len(merged)), "strict_agree": int((merged["strict"] == merged["mama"]).sum()),
            "flips": int(((merged["pooled"] == 1) & (merged["mama"] == 0)).sum()),
            "workbook_ypt0is_vs_ypt0_differ": int((both["pooled"].notna() & both["strict"].notna()
                                                    & (both["pooled"] != both["strict"])).sum())}


# ------------------------------------------------------------------------------------------------- phase records
def read_phase_records(path: str | Path, selection: str = "time") -> pd.DataFrame:
    """``study_id``-indexed ``patient_id, series_uids (pre, early, late), image_root, n_phases``.

    ``selection=time``: the primary selection of the record (acquisition times, index fallback per study);
    ``index``: phases 0-2 by index. Early and late may be the same series (two-phase studies)."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in PHASE_RECORD_COLUMNS if c not in raw.columns]
    if missing:
        raise PooledCohortError(f"{path}: phase records lack columns {missing}")
    if raw[STUDY_ID].duplicated().any():
        raise PooledCohortError(f"{path}: duplicate study ids {raw.loc[raw[STUDY_ID].duplicated(), STUDY_ID].tolist()[:3]}")
    if selection == "time":
        series = [tuple(v) for v in raw[["pre_series", "early_series", "late_series"]].itertuples(index=False, name=None)]
    elif selection == "index":
        series = [tuple(str(v).split("|")) for v in raw["index_series"]]
    else:
        raise PooledCohortError(f"unknown phase_selection {selection!r}")
    bad = [s for s, uids in zip(raw[STUDY_ID], series) if len(uids) != 3 or not all(uids) or uids[0] in uids[1:]]
    if bad:
        raise PooledCohortError(f"{path}: phase_selection={selection}: no pre/early/late series for {bad[:3]}")
    if (raw["image_root"] == "").any():
        raise PooledCohortError(f"{path}: records without image_root: {raw.loc[raw['image_root'] == '', STUDY_ID].tolist()[:3]}")
    return pd.DataFrame({PATIENT_ID: raw[PATIENT_ID].to_numpy(), SERIES_UIDS: series, IMAGE_ROOT: raw["image_root"].to_numpy(),
                         "n_phases": pd.to_numeric(raw["n_phases"]).to_numpy()}, index=raw[STUDY_ID].to_numpy())


def _apply_phase_records(frame: pd.DataFrame, audit: pd.DataFrame, path: str, selection: str
                         ) -> tuple[pd.DataFrame, str]:
    records = read_phase_records(path, selection)
    known = frame[STUDY_ID].isin(records.index)
    for p, s in zip(frame.loc[~known, PATIENT_ID], frame.loc[~known, STUDY_ID]):
        hit = (audit[PATIENT_ID] == p) & (audit[STUDY_ID] == s)
        audit.loc[hit, ["status", "reason"]] = ["excluded", "no_phase_record"]
    out = frame[known].reset_index(drop=True)
    rows = records.loc[out[STUDY_ID]]
    keys = [canonical_patient_key(c, p) for c, p in zip(out[COLLECTION], rows[PATIENT_ID])]
    wrong = [s for s, a, b in zip(out[STUDY_ID], out[PATIENT_ID], keys) if a != b]
    if wrong:
        raise PooledCohortError(f"{path}: studies recorded for another patient than the cohort: {wrong[:3]}")
    out[SERIES_UIDS] = list(rows[SERIES_UIDS])
    out[IMAGE_ROOT] = rows[IMAGE_ROOT].to_numpy()
    out["phases_available"] = rows["n_phases"].to_numpy()
    same = int(sum(u[1] == u[2] for u in out[SERIES_UIDS]))
    return out, (f"phase_records: phase_selection={selection}, series (pre, early, late) for {len(out)} studies "
                 f"({same} with early == late); {int((~known).sum())} labelled studies without a record left out")


# ------------------------------------------------------------------------------------------------- frozen image features
def feature_columns(frame: pd.DataFrame, groups: Sequence[str]) -> list[str]:
    """Columns of the frozen image feature ``groups`` present in ``frame`` (by prefix, frame order)."""
    prefixes = tuple(IMAGE_FEATURE_GROUPS[g][0] for g in groups)
    return [c for c in frame.columns if prefixes and str(c).startswith(prefixes)]


def _load_feature_file(group: str, path: str) -> pd.DataFrame:
    if group == "mricore":
        from mribreast.data.mricore import load_pooled_mricore as load
    else:
        from mribreast.data.radiomics import load_pooled_radiomics as load
    table = load(path)
    return table if STUDY_ID in table.columns else table.rename_axis(STUDY_ID).reset_index()


def _feature_mask_note(path: str) -> str:
    """Which masks (and which segmenter training sets) a feature file was computed with, from the JSON its job wrote."""
    stem = Path(path).with_suffix("")
    for name in ("provenance", "manifest"):
        file = Path(f"{stem}_{name}.json")
        if file.is_file():
            content = json.loads(file.read_text(encoding="utf-8"))
            if "mask_origins" in content:
                return f"; masks {content['mask_origins']}, gate G-S {content.get('gate_g_s')}"
    return "; masks: not recorded next to the feature file"


def attach_image_features(frame: pd.DataFrame, cfg: Mapping[str, Any], groups: Sequence[str]
                          ) -> tuple[pd.DataFrame, dict[str, list[str]], list[str]]:
    """Left merge of the per-study feature files by ``study_id``; returns (frame, columns per group, notes)."""
    out, columns, notes = frame, {}, []
    for group in groups:
        prefix, key = IMAGE_FEATURE_GROUPS[group]
        if not cfg.get(key):
            raise PooledCohortError(f"feature group {group} needs {key}")
        table = _load_feature_file(group, str(cfg[key]))
        table = table.assign(**{STUDY_ID: table[STUDY_ID].astype(str)})
        if table[STUDY_ID].duplicated().any():
            raise PooledCohortError(f"{cfg[key]}: duplicate study ids")
        names = [c for c in table.columns if str(c).startswith(prefix)]
        if not names:
            raise PooledCohortError(f"{cfg[key]}: no {prefix}* columns")
        if PATIENT_ID in table:   # one study id must mean one patient in both tables
            owner = table.set_index(STUDY_ID)[PATIENT_ID].astype(str)
            both = out[out[STUDY_ID].isin(owner.index)]
            keys = [canonical_patient_key(c, owner[s]) for c, s in zip(both[COLLECTION], both[STUDY_ID])]
            if list(both[PATIENT_ID]) != keys:
                raise PooledCohortError(f"{cfg[key]}: some studies belong to another patient than in the cohort")
        out = out.merge(table[[STUDY_ID, *names]], on=STUDY_ID, how="left", validate="one_to_one")
        columns[group] = names
        have = out[names].notna().any(axis=1)
        coverage = {c: round(float(have[out[COLLECTION] == c].mean()), 3) for c in out[COLLECTION].unique()}
        notes.append(f"feature group {group}: {len(names)} columns, coverage per collection {coverage}"
                     + _feature_mask_note(str(cfg[key])))
    return out, columns, notes


class PooledCohortSource:
    """``contracts.CohortSource`` for ``cohort_profile=pooled`` (see the module docstring)."""

    def __init__(self, cfg: Mapping[str, Any] | None = None) -> None:
        self.cfg = dict(cfg or {})

    def load(self, cfg: Mapping[str, Any] | None = None) -> CohortTable:
        cfg = {**self.cfg, **dict(cfg or {})}
        try:
            spec = target_registry.require_active(cfg.get("target", target_registry.DEFAULT_TARGET))
        except target_registry.TargetError as exc:
            raise PooledCohortError(str(exc)) from exc
        if spec.is_default or not spec.external:
            raise PooledCohortError(f"target {spec.key} has no harmonised definition outside Duke; a pooled cohort "
                                    "needs a registry target with an external rule (targets.tsv)")
        label_def = spec.label_definition(int(cfg.get("positive_class", 1)))
        policy = policy_from_cfg(cfg)
        notes = [f"cohort_profile=pooled: target={spec.key} ({spec.kind}, family {spec.family}); label={label_def.to_json()}",
                 f"predictor_policy={policy.describe()}",
                 "patient precedence duke > mama_mia > ispy2 > tcga_breast; MAMA-MIA DUKE rows never used"]

        parts: list[pd.DataFrame] = []
        audits: list[pd.DataFrame] = []
        records_file = cfg.get("phase_records_file") or ""
        requested = cfg
        if records_file:   # pre + one post is enough: the record says which series are early and late
            cfg = {**cfg, "phase_count": 2, "phase_order": "explicit"}
        if cfg.get("clinical_features_file"):
            duke, duke_audit, duke_notes = _duke_rows(cfg, spec)
            parts.append(duke)
            audits.append(duke_audit)
            notes += duke_notes
        mama_duke = pd.DataFrame()
        for source in SOURCES[1:]:
            path = cfg.get(SOURCE_PATH_FIELDS[source])
            if not path:
                continue
            frame, audit = _external_rows(source, path, cfg, spec)
            if source == "mama_mia":
                is_duke = frame[COLLECTION] == "DUKE"
                mama_duke = frame[is_duke]
                drop = audit[PATIENT_ID].isin(set(mama_duke[PATIENT_ID])) & (audit[COLLECTION] == "DUKE")
                audit.loc[drop & (audit["status"] == "included"), ["status", "reason"]] = \
                    ["excluded", "duke_from_duke_source"]
                frame = frame[~is_duke]
            parts.append(frame)
            audits.append(audit)
        if not parts:
            raise PooledCohortError("cohort_profile=pooled: no input (clinical_features_file, mama_mia_cohort_file, "
                                    "ispy2_cohort_file, tcga_cohort_file)")

        # dedupe by canonical key: the first source (precedence order) keeps the patient
        owner: dict[str, str] = {}
        kept: list[pd.DataFrame] = []
        dropped: dict[str, int] = {}
        for frame, audit in zip(parts, audits):
            source = frame["source"].iloc[0] if len(frame) else ""
            taken = frame[PATIENT_ID].map(lambda p: owner.get(p, source) != source)
            for p, s in zip(frame.loc[taken, PATIENT_ID], frame.loc[taken, STUDY_ID]):
                hit = (audit[PATIENT_ID] == p) & (audit[STUDY_ID] == s)
                audit.loc[hit, ["status", "reason"]] = ["excluded", f"duplicate_patient:kept_from_{owner[p]}"]
            if taken.any():
                dropped[source] = int(frame.loc[taken, PATIENT_ID].nunique())
            frame = frame[~taken]
            for p in frame[PATIENT_ID]:
                owner.setdefault(p, source)
            kept.append(frame)
        audit = pd.concat(audits, ignore_index=True) if audits else _audit([])
        notes.append(f"deduplication: patients dropped as already loaded from an earlier source {dropped or 'none'}")

        frame = pd.concat([k for k in kept if len(k)], ignore_index=True) if any(len(k) for k in kept) else \
            pd.DataFrame(columns=[PATIENT_ID, STUDY_ID, LABEL, SERIES_UIDS, *BOOKKEEPING_COLUMNS])
        # label filter (Duke rows are labelled by the Duke source already)
        unlabelled = frame[LABEL].isna()
        for p, s in zip(frame.loc[unlabelled, PATIENT_ID], frame.loc[unlabelled, STUDY_ID]):
            hit = (audit[PATIENT_ID] == p) & (audit[STUDY_ID] == s)
            audit.loc[hit, ["status", "reason"]] = ["excluded", f"target_{spec.key}:no_label"]
        frame = frame[~unlabelled].reset_index(drop=True)
        if frame.empty:
            raise PooledCohortError("cohort_profile=pooled: no labelled study (see audit)")
        cfg = requested
        if records_file:
            frame, note = _apply_phase_records(frame, audit, records_file, cfg.get("phase_selection", "time"))
            notes.append(note)
            if frame.empty:
                raise PooledCohortError(f"{records_file}: no labelled study has a phase record")
        bad = frame[LABEL].dropna()
        if not bad.isin(range(spec.num_classes)).all():
            raise PooledCohortError(f"target {spec.key}: labels outside 0..{spec.num_classes - 1}")
        frame[COLLECTION_GROUP] = frame[COLLECTION].map(COLLECTION_GROUPS)
        frame[COHORT_ROLE] = np.where(frame[COLLECTION].isin(EXTERNAL_TEST_COLLECTIONS), "external_test", "development")
        check_canonical_keys(frame)

        continuous: list[str] = []
        categorical: list[str] = []
        branches = tuple(cfg.get("branches", ("image", "tabular")))
        image_features: list[str] = []
        if "image" in branches and cfg.get("image_feature_groups"):
            frame, by_group, group_notes = attach_image_features(frame, cfg, tuple(cfg["image_feature_groups"]))
            image_features = [c for names in by_group.values() for c in names]
            check_cfg(policy, image_features, cfg)
            check_label_leakage(frame, image_features)
            notes += group_notes
        if "tabular" in branches:
            frame, continuous, categorical, group_notes = _attach_predictors(frame, cfg, policy, spec)
            notes += group_notes

        if spec.family == "nat" and cfg.get("clinical_features_file") and len(mama_duke):
            check = duke_pcr_crosscheck(cfg["clinical_features_file"], mama_duke)
            notes.append(f"Duke pCR cross-check vs MAMA-MIA DUKE pcr (strict ypT0): {check}")
        counts = {c: {"studies": int((frame[COLLECTION] == c).sum()), "patients": int(frame.loc[frame[COLLECTION] == c,
                  PATIENT_ID].nunique()), "classes": frame.loc[frame[COLLECTION] == c, LABEL].astype(int)
                  .value_counts().sort_index().to_dict()} for c in COLLECTIONS if (frame[COLLECTION] == c).any()}
        notes.append(f"collections: {counts}")
        notes.append(f"external_test rows (cohort_role=external_test, never trained or tuned on): "
                     f"{int((frame[COHORT_ROLE] == 'external_test').sum())}")
        frame[LABEL] = frame[LABEL].astype("int64")
        columns = [PATIENT_ID, STUDY_ID, LABEL, SERIES_UIDS, *BOOKKEEPING_COLUMNS, *continuous, *categorical,
                   *image_features]
        return CohortTable(frame=frame[columns].reset_index(drop=True), continuous_columns=continuous,
                           categorical_columns=categorical, label=label_def, audit=audit.reset_index(drop=True),
                           notes=notes, default_collection="POOLED")

    def labels_for(self, cfg: Mapping[str, Any], targets: Sequence[str]) -> pd.DataFrame:
        """``study_id`` + one label column per target (NaN = not labelled), for multi-task label masking (task P5).
        Each target is loaded on its own (image branch only), so every column follows that target's registry rule."""
        out: pd.DataFrame | None = None
        for key in targets:
            table = self.load({**cfg, "target": key, "branches": ("image",)})
            column = table.frame[[STUDY_ID, LABEL]].rename(columns={LABEL: key})
            out = column if out is None else out.merge(column, on=STUDY_ID, how="outer")
        return pd.DataFrame(columns=[STUDY_ID]) if out is None else out


def _attach_predictors(frame: pd.DataFrame, cfg: Mapping[str, Any], policy, spec
                       ) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    groups = tuple(dict.fromkeys(cfg.get("feature_groups", ("clinical",))))
    unknown = [g for g in groups if g not in POOLED_PREDICTORS and g not in IMAGE_FEATURE_GROUPS]
    if unknown:
        raise PooledCohortError("cohort_profile=pooled builds only the feature groups "
                                f"{(*POOLED_PREDICTORS, *IMAGE_FEATURE_GROUPS)}; not {unknown}")
    image_groups = [g for g in groups if g in IMAGE_FEATURE_GROUPS]
    groups = tuple(g for g in groups if g in POOLED_PREDICTORS)
    image_columns: list[str] = []
    image_notes: list[str] = []
    if image_groups:
        frame, by_group, image_notes = attach_image_features(frame, cfg, image_groups)
        image_columns = [c for names in by_group.values() for c in names]
        check_cfg(policy, image_columns, cfg)
        check_label_leakage(frame, image_columns)
        if not groups:   # R1 / RAD: image-derived features only
            return frame, image_columns, [], image_notes
    forbidden = set(target_forbidden(policy, cfg))
    wanted = [c for g in groups for c in POOLED_PREDICTORS[g]]
    columns = [c for c in wanted if c not in forbidden]
    notes = []
    if len(columns) != len(wanted):
        notes.append(f"target {spec.key}: pooled predictors left out {[c for c in wanted if c in forbidden]} "
                     "(target source / policy profile pooled)")
    if not columns:
        raise PooledCohortError(f"every pooled predictor of {groups} is forbidden for target {spec.key}")
    values = pd.DataFrame(index=frame.index, columns=list(POOLED_DUKE_COLUMNS), dtype=float)
    duke = frame["source"] == "duke"
    if duke.any():
        table = target_registry.pooled_duke_features(cfg["clinical_features_file"])
        table[PATIENT_ID] = [canonical_patient_key("DUKE", p) for p in table[PATIENT_ID]]
        merged = frame.loc[duke, [PATIENT_ID]].merge(table, on=PATIENT_ID, how="left", validate="many_to_one")
        values.loc[duke, list(POOLED_DUKE_COLUMNS)] = merged[list(POOLED_DUKE_COLUMNS)].to_numpy(dtype=float)
    if (~duke).any():
        values.loc[~duke, list(POOLED_DUKE_COLUMNS)] = _external_predictors(frame.loc[~duke]).to_numpy(dtype=float)
    out = frame.copy()
    for column in columns:
        out[column] = values[column].astype(float)
    check_cfg(policy, columns, cfg)
    check_label_leakage(out, columns)
    continuous = [*[c for c in columns if c in POOLED_CONTINUOUS], *image_columns]
    categorical = [c for c in columns if c not in POOLED_CONTINUOUS]
    coverage = {c: {k: round(float(out.loc[out[COLLECTION] == k, c].notna().mean()), 3)
                    for k in out[COLLECTION].unique()} for c in columns}
    notes.append(f"pooled predictors {columns}; coverage per collection {coverage} (missing values are imputed "
                 "fold-locally)")
    notes += image_notes
    return out, continuous, categorical, notes


POOLED_DUKE_COLUMNS = tuple(target_registry.POOLED_DUKE_PREDICTORS)


def drop_external_test(table: CohortTable, cfg: Mapping[str, Any]) -> CohortTable:
    """Remove ``cohort_role=external_test`` rows unless ``cfg['split_scheme']`` honours COHORT_ROLE
    (:data:`SPLITS_HONOURING_COHORT_ROLE`), so no split scheme that ignores the role can train or tune on TCGA."""
    if cfg.get("split_scheme", "per_run") in SPLITS_HONOURING_COHORT_ROLE or COHORT_ROLE not in table.frame:
        return table
    held = table.frame[COHORT_ROLE] == "external_test"
    if not held.any():
        return table
    audit = table.audit.copy()
    for p, s in zip(table.frame.loc[held, PATIENT_ID], table.frame.loc[held, STUDY_ID]):
        hit = (audit[PATIENT_ID] == p) & (audit[STUDY_ID] == s)
        audit.loc[hit, ["status", "reason"]] = ["excluded", "external_test_held_out"]
    note = (f"split_scheme={cfg.get('split_scheme', 'per_run')} does not honour cohort_role: {int(held.sum())} "
            "external_test studies (TCGA) removed before splitting (they stay untouched)")
    return CohortTable(frame=table.frame[~held].reset_index(drop=True), continuous_columns=table.continuous_columns,
                       categorical_columns=table.categorical_columns, label=table.label, audit=audit,
                       notes=[*table.notes, note], default_collection=table.default_collection)


def filter_collection_groups(table: CohortTable, cfg: Mapping[str, Any]) -> CohortTable:
    """Keep only the development rows whose ``collection_group`` is in ``cfg['collection_filter']`` (empty = all).

    Used for internal patient-grouped CV within a subset of collections (pooled design 5.2 and gates G-init/G-HR:
    "within DUKE and UCSF_SAGITTAL only"); the removed rows are audited ``collection_filter``. ``external_test`` rows
    are not touched here (:func:`drop_external_test` and the split decide about them)."""
    wanted = tuple(cfg.get("collection_filter") or ())
    if not wanted:
        return table
    unknown = sorted(set(wanted) - set(DEVELOPMENT_GROUPS))
    if unknown:
        raise PooledCohortError(f"collection_filter: unknown collection groups {unknown}; known {DEVELOPMENT_GROUPS}")
    frame = table.frame
    drop = (frame[COHORT_ROLE] == "development") & ~frame[COLLECTION_GROUP].isin(wanted)
    kept = frame[~drop]
    if not (kept[COHORT_ROLE] == "development").any():
        raise PooledCohortError(f"collection_filter={','.join(wanted)} keeps no labelled development study")
    audit = table.audit.copy()
    for p, s in zip(frame.loc[drop, PATIENT_ID], frame.loc[drop, STUDY_ID]):
        hit = (audit[PATIENT_ID] == p) & (audit[STUDY_ID] == s)
        audit.loc[hit, ["status", "reason"]] = ["excluded", "collection_filter"]
    note = (f"collection_filter={','.join(sorted(wanted))}: {int(drop.sum())} development studies of other collection "
            "groups removed before splitting")
    return CohortTable(frame=kept.reset_index(drop=True), continuous_columns=table.continuous_columns,
                       categorical_columns=table.categorical_columns, label=table.label, audit=audit,
                       notes=[*table.notes, note], default_collection=table.default_collection)


def load_auxiliary(cfg: Mapping[str, Any]) -> AuxiliaryTable | None:
    """Label table of the extra heads (``multitask_targets``), or ``None`` without extra heads.

    One row per development study of the (``collection_filter``-ed) pooled cohort that has a label for at least one
    extra target, with the same series, image root and frozen features as the cohort rows, and one column
    ``target__<key>`` per target (NaN = not labelled, so pCR exists for neoadjuvant patients only). It holds labels of
    patients of EVERY fold: ``protocol.auxiliary.auxiliary_fit_rows`` cuts it down to the fit patients of one fold,
    and only that part reaches a trainer. ``external_test`` rows (TCGA) are never in it."""
    targets = tuple(sorted(cfg.get("multitask_targets") or ()))
    if not targets:
        return None
    rows: pd.DataFrame | None = None
    labels: pd.DataFrame | None = None
    for key in targets:
        sub = {**cfg, "target": key, "branches": ("image",), "positive_class": 1}
        table = filter_collection_groups(PooledCohortSource(sub).load(sub), sub)
        frame = development_frame(table.frame)
        column = frame[[STUDY_ID, LABEL]].rename(columns={LABEL: target_column(key)})
        labels = column if labels is None else labels.merge(column, on=STUDY_ID, how="outer")
        frame = frame.drop(columns=[LABEL])
        rows = frame if rows is None else pd.concat([rows, frame], ignore_index=True)
    assert rows is not None and labels is not None
    rows = rows.drop_duplicates(STUDY_ID).merge(labels, on=STUDY_ID, how="left", validate="one_to_one")
    check_canonical_keys(rows)
    return AuxiliaryTable(frame=rows.sort_values(STUDY_ID, kind="stable").reset_index(drop=True), targets=targets,
                          num_classes={k: target_registry.get_target(k).num_classes for k in targets})


def development_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows a split may assign to fit/selection/threshold/calibration/outer_eval (``cohort_role=development``)."""
    if COHORT_ROLE not in frame:
        return frame
    return frame[frame[COHORT_ROLE] == "development"]


__all__ = ["PooledCohortSource", "PooledCohortError", "canonical_collection", "canonical_patient_key",
           "check_canonical_keys", "duke_pcr_crosscheck", "drop_external_test", "development_frame",
           "filter_collection_groups", "DEVELOPMENT_GROUPS", "COLLECTIONS",
           "COLLECTION_GROUPS", "EXTERNAL_TEST_COLLECTIONS", "SOURCES", "SOURCE_PATH_FIELDS", "POOLED_PREDICTORS",
           "BOOKKEEPING_COLUMNS", "SPLITS_HONOURING_COHORT_ROLE", "IMAGE_FEATURE_GROUPS", "attach_image_features",
           "feature_columns", "load_auxiliary", "read_phase_records"]
