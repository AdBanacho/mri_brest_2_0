"""Pooled cohort (task P1, pooled design section 2): canonical keys, dedupe, harmonised labels, roles, identity.

Synthetic tables only: a synthetic Duke workbook + NBIA digest and hand-written external cohort.csv files (MAMA-MIA
with ISPY1/ISPY2/NACT/DUKE rows, TCIA I-SPY2 incl. an ACRIN-6698 row, TCGA). No image is read.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mribreast import cli
from mribreast.config import schema
from mribreast.contracts import COHORT_ROLE, COLLECTION, COLLECTION_GROUP, LABEL, PATIENT_ID, STUDY_ID, CohortTable
from mribreast.data import targets as T
from mribreast.data.pooled import (BOOKKEEPING_COLUMNS, PooledCohortError, PooledCohortSource, canonical_patient_key,
                                   check_canonical_keys, development_frame, drop_external_test, duke_pcr_crosscheck)
from mribreast.data.predictor_policy import PredictorPolicyError, check_cfg, policy_from_cfg, target_forbidden
from mribreast.synthetic.duke import write_duke_tables
from mribreast.synthetic.pooled import cohort_row as _row
from mribreast.synthetic.pooled import write_cohort as _write


def write_pooled_inputs(root: Path, n_duke: int = 40, seed: int = 3) -> dict:
    duke = write_duke_tables(root / "duke", n_patients=n_duke, seed=seed)
    mama = [
        _row("DUKE_001", "DUKE", er=1, pr=1, her2=0, hr=1, pcr=0, study="mama-duke-001"),   # never used
        _row("ISPY1_1001", "ISPY1", er=0, pr=0, her2=0, hr=0, pcr=1, age=41),
        _row("ISPY1_1002", "ISPY1", er=1, pr=0, her2=1, hr=1, pcr=0, age=55),
        _row("ISPY1_1003", "ISPY1", er=1, pr=1, her2=0, hr=1, pcr="", age=60),           # pCR unknown
        _row("NACT_01", "NACT", er=0, pr=0, her2=1, hr=0, pcr=1, age=38),
        _row("NACT_02", "NACT", er=1, pr=1, her2=0, hr=1, pcr=0, age=62),
        _row("ISPY2_100001", "ISPY2", her2=0, hr=0, pcr=1, age=45, phases=6),             # HR only (no ER/PR)
        _row("ISPY2_100002", "ISPY2", her2=1, hr=1, pcr=0, age=52, phases=6),
        _row("ISPY2_100003", "ISPY2", her2=0, hr=1, pcr=0, age=58, phases=6),
        _row("ISPY2_100004", "ISPY2", her2=1, hr=0, pcr=1, age=36, phases=6),
    ]
    ispy2 = [
        _row("ISPY2_100001", "ISPY2", her2=0, hr=0, pcr=1, age=45, study="tcia-100001"),  # duplicate of MAMA-MIA
        _row("ISPY2_200001", "ACRIN-6698", her2=0, hr=1, pcr=0, age=49, study="tcia-200001"),
        _row("ISPY2_200002", "ISPY2", her2=0, hr=0, pcr=0, age=47, study="tcia-200002"),
    ]
    tcga = [
        _row("TCGA-A1-A0SB", "TCGA-BRCA", er=0, pr=0, her2=0, hr="", age=51),             # HR from ER/PR
        _row("TCGA-A1-A0SD", "TCGA-BRCA", er=1, pr=0, her2=0, hr=1, age=63),
        _row("TCGA-A2-A0CL", "TCGA-BRCA", er=0, pr=0, her2=1, hr=0, age=44),
    ]
    return {"duke": duke, "mama_mia_cohort_file": _write(root, "mama_mia", mama),
            "ispy2_cohort_file": _write(root, "ispy2", ispy2), "tcga_cohort_file": _write(root, "tcga_breast", tcga)}


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    return write_pooled_inputs(tmp_path_factory.mktemp("pooled"))


def pooled_cfg(inputs, stage="train", **overrides):
    duke = inputs["duke"]
    values = {"profile": "general", "phase_order": "explicit", "phase_count": "3", "cohort_profile": "pooled",
              "target": "tn_hr", "clinical_features_file": str(duke["clinical_features_file"]),
              "metadata_file": str(duke["metadata_file"]), "image_root": "/images/duke",
              "mama_mia_cohort_file": inputs["mama_mia_cohort_file"], "ispy2_cohort_file": inputs["ispy2_cohort_file"],
              "tcga_cohort_file": inputs["tcga_cohort_file"], **overrides}
    return schema.resolve(stage, values)


def load(inputs, **overrides) -> CohortTable:
    cfg = pooled_cfg(inputs, **overrides)
    return PooledCohortSource(cfg).load(cfg)


# ------------------------------------------------------------------------------------------------- keys
@pytest.mark.parametrize("collection, raw, key", [
    ("DUKE", "Breast_MRI_007", "Breast_MRI_007"), ("DUKE", "DUKE_7", "Breast_MRI_007"),
    ("ISPY2", "ISPY2_123456", "ISPY2_123456"), ("ISPY2", "ISPY2-123456", "ISPY2_123456"),
    ("ACRIN-6698", "ACRIN-6698-123456", "ISPY2_123456"), ("ISPY2", "123456", "ISPY2_123456"),
    ("ISPY1", "ISPY1_1001", "ISPY1_1001"), ("NACT", "NACT_01", "NACT_01"),
    ("TCGA-BRCA", "TCGA-A1-A0SB", "TCGA-A1-A0SB"), ("TCGA", "tcga-a1-a0sb-01a", "TCGA-A1-A0SB"),
])
def test_canonical_patient_key(collection, raw, key):
    assert canonical_patient_key(collection, raw) == key


@pytest.mark.parametrize("collection, raw", [("DUKE", "ISPY2_1"), ("ISPY2", "TCGA-A1-A0SB"), ("MARS", "x1")])
def test_unknown_key_or_collection_is_an_error(collection, raw):
    with pytest.raises(PooledCohortError):
        canonical_patient_key(collection, raw)


def test_tc_p_01_keys_unique_across_collections(inputs):
    """TC-P-01: one canonical key belongs to exactly one collection and one source; study ids are unique."""
    frame = load(inputs).frame
    assert (frame.groupby(PATIENT_ID)[COLLECTION].nunique() == 1).all()
    assert (frame.groupby(PATIENT_ID)["source"].nunique() == 1).all()
    assert not frame[STUDY_ID].duplicated().any()
    clash = pd.DataFrame({PATIENT_ID: ["K1", "K1"], STUDY_ID: ["s1", "s2"], COLLECTION: ["ISPY1", "ISPY2"]})
    with pytest.raises(PooledCohortError, match="more than one collection"):
        check_canonical_keys(clash)
    with pytest.raises(PooledCohortError, match="study ids loaded twice"):
        check_canonical_keys(pd.DataFrame({PATIENT_ID: ["K1", "K2"], STUDY_ID: ["s1", "s1"],
                                           COLLECTION: ["ISPY1", "ISPY1"]}))


# ------------------------------------------------------------------------------------------------- dedupe
def test_dedupe_and_collection_sources(inputs):
    table = load(inputs)
    frame, audit = table.frame, table.audit.set_index(STUDY_ID)
    # MAMA-MIA DUKE is never loaded: Duke rows come from the Duke source only
    assert set(frame.loc[frame[COLLECTION] == "DUKE", "source"]) == {"duke"}
    assert "mama-duke-001" not in set(frame[STUDY_ID])
    assert audit.loc["mama-duke-001", "reason"] == "duke_from_duke_source"
    # MAMA-MIA ISPY2 == TCIA I-SPY2: the TCIA duplicate is dropped, the MAMA-MIA row kept
    assert frame.loc[frame[PATIENT_ID] == "ISPY2_100001", "source"].tolist() == ["mama_mia"]
    assert audit.loc["tcia-100001", "reason"] == "duplicate_patient:kept_from_mama_mia"
    # ACRIN-6698 cohort 1 is collection ISPY2 under the same key scheme
    acrin = frame[frame[PATIENT_ID] == "ISPY2_200001"]
    assert acrin[COLLECTION].tolist() == ["ISPY2"] and acrin["source_patient_id"].tolist() == ["ISPY2_200001"]
    assert set(frame[COLLECTION]) == {"DUKE", "ISPY1", "ISPY2", "NACT", "TCGA"}
    groups = frame.drop_duplicates(COLLECTION).set_index(COLLECTION)[COLLECTION_GROUP].to_dict()
    assert groups == {"DUKE": "DUKE", "ISPY1": "UCSF_SAGITTAL", "NACT": "UCSF_SAGITTAL", "ISPY2": "ISPY2",
                      "TCGA": "TCGA"}
    assert frame.loc[frame["source"] == "mama_mia", "image_root"].map(lambda p: p.endswith("nifti")).all()
    assert set(frame.loc[frame["source"] == "duke", "image_root"]) == {"/images/duke"}


# ------------------------------------------------------------------------------------------------- labels
def test_tn_hr_labels_per_collection(inputs):
    frame = load(inputs).frame.set_index(PATIENT_ID)
    expected = {"ISPY1_1001": 1, "ISPY1_1002": 0, "NACT_01": 0, "ISPY2_100001": 1, "ISPY2_100002": 0,
                "ISPY2_200002": 1, "TCGA-A1-A0SB": 1, "TCGA-A1-A0SD": 0, "TCGA-A2-A0CL": 0}
    assert {k: int(frame.loc[k, LABEL]) for k in expected} == expected
    duke = inputs["duke"]["patients"].set_index("patient_id")
    rows = frame[frame[COLLECTION] == "DUKE"]
    assert not set(rows.index) & set(duke.index[duke["her2"] == 2]), "HER2 borderline -> missing"
    p = duke.loc[rows.index]
    hr = (p["er"] == 1) | (p["pr"] == 1)
    assert (rows[LABEL] == (~hr & (p["her2"] == 0)).astype(int)).all()


def test_pcr_pooled_and_strict_per_collection(inputs):
    pooled = load(inputs, target="pcr_pooled").frame.set_index(PATIENT_ID)
    strict = load(inputs, target="pcr_pooled_strict").frame.set_index(PATIENT_ID)
    assert "ISPY1_1003" not in pooled.index                      # pCR unknown -> excluded
    assert not (pooled[COLLECTION] == "TCGA").any()               # no pCR in TCGA
    for key, value in {"ISPY1_1001": 1, "ISPY1_1002": 0, "NACT_01": 1, "ISPY2_100004": 1}.items():
        assert pooled.loc[key, LABEL] == strict.loc[key, LABEL] == value   # other collections: as reported
    code = inputs["duke"]["patients"].set_index("patient_id")["pcr_code"]
    duke_p, duke_s = pooled[pooled[COLLECTION] == "DUKE"][LABEL], strict[strict[COLLECTION] == "DUKE"][LABEL]
    c = code.loc[duke_p.index]
    assert (duke_p[c.isin([1, 3, 4])] == 1).all() and (duke_p[c == 2] == 0).all()
    assert not c.isin([5]).any() and c.notna().all()
    c = code.loc[duke_s.index]
    assert (duke_s[c == 1] == 1).all() and (duke_s[c.isin([2, 3, 4])] == 0).all()


def test_duke_12_case_flip_logic(inputs):
    """Codes 3 (DCIS only) and 4 (LCIS only) are pCR under ypT0/is and no pCR under ypT0 (= MAMA-MIA's Duke pcr)."""
    path = inputs["duke"]["clinical_features_file"]
    raw = T.read_workbook_sheet(path)
    j = [T.normalise_header(v) for v in raw.iloc[1]].index("Pathologic Response to Neoadjuvant Therapy")
    codes = [1] * 10 + [3] * 11 + [4] + [2] * 5 + [5] * 3
    raw.iloc[3:3 + len(codes), j] = codes
    raw.iloc[3 + len(codes):, j] = None
    raw.iloc[3:, _response_and_chemo(raw)[1]] = 1
    pooled, _ = T.target_labels(path, T.get_target("pcr_pooled"), raw=raw)
    strict, _ = T.target_labels(path, T.get_target("pcr_pooled_strict"), raw=raw)
    assert int(pooled["label"].sum()) == 22 and int(strict["label"].sum()) == 10
    assert int((pooled["label"] != strict["label"]).where(pooled["label"].notna()).sum()) == 12
    assert pooled["label"].iloc[len(codes) - 3:len(codes)].isna().all()    # code 5 unavailable -> missing
    ids = raw.iloc[3:3 + len(codes), 0].astype(str).tolist()
    mama = pd.DataFrame({PATIENT_ID: [canonical_patient_key("DUKE", i) for i in ids],
                         "pcr": [1 if c == 1 else (np.nan if c == 5 else 0) for c in codes]})
    check = duke_pcr_crosscheck(path, mama, raw=raw)
    assert check == {"n_compared": 27, "strict_agree": 27, "flips": 12, "workbook_ypt0is_vs_ypt0_differ": 12}


def _response_and_chemo(raw):
    names = [T.normalise_header(v) for v in raw.iloc[1]]
    return names.index("Pathologic Response to Neoadjuvant Therapy"), names.index("Neoadjuvant Chemotherapy")


@pytest.mark.parametrize("target", ["pcr_pooled", "pcr_pooled_strict"])
def test_duke_pcr_needs_neoadjuvant_chemotherapy(inputs, target):
    """A response recorded after endocrine or anti-HER2 therapy alone is no pCR label (analysis plan: chemotherapy)."""
    path = inputs["duke"]["clinical_features_file"]
    raw = T.read_workbook_sheet(path)
    response, chemo = _response_and_chemo(raw)
    raw.iloc[3:, response] = None
    raw.iloc[3:9, response] = [1, 2, 1, 2, 1, 2]
    raw.iloc[3:, chemo] = 1
    raw.iloc[3:9, chemo] = [1, 1, 0, 0, None, "NC"]
    labels, _ = T.target_labels(path, T.get_target(target), raw=raw)
    assert labels["label"].iloc[:2].tolist() == [1, 0] and labels["label"].iloc[2:].isna().all()
    assert labels["reason"].iloc[:2].tolist() == ["", ""]
    assert labels["reason"].iloc[2:4].tolist() == ["no_neoadjuvant_chemotherapy"] * 2
    assert labels["reason"].iloc[4:6].tolist() == ["neoadjuvant_chemotherapy_unknown"] * 2
    assert not labels["reason"].iloc[6:].str.contains("chemotherapy").any()     # no response at all: reason as before


def test_duke_pcr_without_a_chemotherapy_column_is_refused(inputs):
    path = inputs["duke"]["clinical_features_file"]
    raw = T.read_workbook_sheet(path)
    raw.iloc[1, _response_and_chemo(raw)[1]] = "Something else"
    with pytest.raises(T.TargetError, match="neoadjuvant_chemotherapy"):
        T.target_labels(path, T.get_target("pcr_pooled"), raw=raw)


def test_pcr_coding_must_name_the_categories(inputs):
    path = inputs["duke"]["clinical_features_file"]
    raw = T.read_workbook_sheet(path)
    j = [T.normalise_header(v) for v in raw.iloc[1]].index("Pathologic Response to Neoadjuvant Therapy")
    raw.iloc[2, j] = "{1 = yes, 2 = no}"
    with pytest.raises(T.TargetError, match="not guessed"):
        T.target_labels(path, T.get_target("pcr_pooled"), raw=raw)


def test_tn_hr_and_subtype4_hr_registry_rules(inputs):
    path = inputs["duke"]["clinical_features_file"]
    raw = T.read_workbook_sheet(path)
    tn_hr, _ = T.target_labels(path, T.get_target("tn_hr"), raw=raw)
    tn, _ = T.target_labels(path, T.get_target("triple_negative"), raw=raw)
    s4h, _ = T.target_labels(path, T.get_target("subtype4_hr"), raw=raw)
    s4, _ = T.target_labels(path, T.get_target("subtype4"), raw=raw)
    p = inputs["duke"]["patients"].set_index("patient_id").loc[tn_hr["patient_id"]]
    hr_pos_borderline = (((p["er"] == 1) | (p["pr"] == 1)) & (p["her2"] == 2)).to_numpy()
    assert hr_pos_borderline.any()
    assert tn_hr["label"][hr_pos_borderline].isna().all() and (tn["label"][hr_pos_borderline] == 0).all()
    assert s4h["label"].equals(s4["label"])        # same HR x HER2 groups as subtype4, external rule differs
    frame = pd.DataFrame({"hr_pos": [1, 0, np.nan, np.nan, 0], "er": [np.nan, np.nan, 0, 1, np.nan],
                          "pr": [np.nan, np.nan, 0, np.nan, np.nan], "her2": [0, 0, 1, 1, np.nan],
                          "subtype": ["luminal_a", "luminal_a", "luminal_a", "", ""]})   # free text ignored
    assert T.external_labels(T.get_target("tn_hr"), frame).tolist()[:4] == [0, 1, 0, 0]
    assert pd.isna(T.external_labels(T.get_target("tn_hr"), frame).iloc[4])
    assert T.external_labels(T.get_target("subtype4_hr"), frame).tolist()[:4] == [0, 3, 2, 1]


# ------------------------------------------------------------------------------------------------- roles
def test_tcga_is_flagged_external_test_and_removed_without_a_role_aware_split(inputs):
    table = load(inputs)
    roles = table.frame.set_index(PATIENT_ID)[COHORT_ROLE]
    assert set(roles[table.frame.set_index(PATIENT_ID)[COLLECTION] == "TCGA"]) == {"external_test"}
    assert set(roles[table.frame.set_index(PATIENT_ID)[COLLECTION] != "TCGA"]) == {"development"}
    assert not (development_frame(table.frame)[COLLECTION] == "TCGA").any()
    kept = drop_external_test(table, {"split_scheme": "per_run"})
    assert not (kept.frame[COHORT_ROLE] == "external_test").any()
    assert (kept.audit.loc[kept.audit[COLLECTION] == "TCGA", "reason"] == "external_test_held_out").all()
    assert len(kept.frame) == len(table.frame) - 3
    via_cli = cli.build_cohort(pooled_cfg(inputs))
    assert set(via_cli.frame[STUDY_ID]) == set(kept.frame[STUDY_ID])


# ------------------------------------------------------------------------------------------------- predictors
def test_pooled_predictors_and_bookkeeping_never_predictors(inputs):
    pcr = load(inputs, target="pcr_pooled", prediction_time="post_biopsy", feature_groups="clinical,pathology")
    assert pcr.continuous_columns == ["age_at_diagnosis_years"]
    assert pcr.categorical_columns == ["pathology_hr", "pathology_her2"]
    tn = load(inputs, feature_groups="clinical")
    assert tn.continuous_columns == ["age_at_diagnosis_years"] and tn.categorical_columns == []
    for table in (pcr, tn):
        assert not set(BOOKKEEPING_COLUMNS) & {*table.continuous_columns, *table.categorical_columns}
        frame = table.frame.set_index(PATIENT_ID)
        assert frame.loc["ISPY2_100001", "age_at_diagnosis_years"] == 45
    frame = pcr.frame.set_index(PATIENT_ID)
    assert frame.loc["ISPY2_100002", "pathology_hr"] == 1 and frame.loc["ISPY2_100002", "pathology_her2"] == 1
    duke = inputs["duke"]["patients"].set_index("patient_id")
    rows = frame[frame[COLLECTION] == "DUKE"]
    hr = ((duke.loc[rows.index, "er"] == 1) | (duke.loc[rows.index, "pr"] == 1)).astype(float)
    known = rows["pathology_hr"].notna()
    assert (rows.loc[known, "pathology_hr"] == hr[known]).all()


@pytest.mark.parametrize("target, receptors_allowed", [("pcr_pooled", True), ("pcr_pooled_strict", True),
                                                       ("tn_hr", False), ("hr_pos", False), ("her2_pos", False),
                                                       ("subtype4_hr", False)])
def test_policy_profile_pooled(inputs, target, receptors_allowed):
    extra = {"threshold_strategy": "fixed_0.5"} if T.get_target(target).num_classes > 2 else {}
    cfg = pooled_cfg(inputs, stage="validate", target=target, **extra)
    policy = policy_from_cfg(cfg)
    forbidden = set(target_forbidden(policy, cfg))
    assert {"collection", "collection_group", "cohort_role", "manufacturer", "field_strength", "plane",
            "scanner_ge", "pathology_grade"} <= forbidden
    assert ("pathology_hr" in forbidden) is (not receptors_allowed)
    assert ("pathology_her2" in forbidden) is (not receptors_allowed)
    for column in ("collection", "field_strength", "plane", "source"):
        with pytest.raises(PredictorPolicyError, match=column):
            check_cfg(policy, [column], cfg)
    duke_cfg = {**cfg, "cohort_profile": "duke"}
    assert "collection" not in set(target_forbidden(policy, duke_cfg))   # the Duke profile is unchanged


# ------------------------------------------------------------------------------------------------- config
def test_identity_unchanged_for_duke_and_pooled_fields_enter_only_when_pooled(inputs):
    base = schema.resolve("train", {})
    ident = schema.train_identity(base, {k: f"fp:{k}" for k in schema.FIELDS})
    assert not {"cohort_profile", *schema.POOLED_PATH_FIELDS} & set(ident)
    a = schema.train_id(pooled_cfg(inputs), {})
    b = schema.train_id(pooled_cfg(inputs, tcga_cohort_file=""), {})
    duke_tn = schema.train_id(schema.resolve("train", {"profile": "general", "phase_order": "explicit",
                                                       "target": "tn_hr"}), {})
    assert len({a, b, duke_tn}) == 3
    assert "cohort_profile" in schema.train_identity(pooled_cfg(inputs))


@pytest.mark.parametrize("overrides, message", [
    ({"cohort_profile": "duke"}, "only apply to cohort_profile=pooled"),
    ({"target": "oncotype", "profile": "general"}, "registry target"),
    ({"target": "node_pos"}, "no harmonised definition"),
    ({"mama_mia_cohort_file": "", "ispy2_cohort_file": ""}, "mama_mia_cohort_file and/or ispy2_cohort_file"),
    ({"split_scheme": "master"}, "master"),
    ({"box_mode": "roi_crop", "annotation_boxes_file": "boxes.xlsx"}, "box_mode=none"),
    ({"feature_groups": "clinical,kinetic"}, "feature groups"),
])
def test_pooled_combination_rules(inputs, overrides, message):
    with pytest.raises(schema.ConfigError, match=message):
        pooled_cfg(inputs, **overrides)


def test_required_inputs_include_the_pooled_files(inputs):
    keys = cli.required_inputs(pooled_cfg(inputs))
    assert {"clinical_features_file", "metadata_file", *schema.POOLED_PATH_FIELDS} <= set(keys)
    assert not set(schema.POOLED_PATH_FIELDS) & set(cli.required_inputs(schema.resolve("train", {})))


def test_existing_sources_default_to_one_collection(inputs):
    cfg = schema.resolve("train", {"profile": "general", "phase_order": "explicit", "target": "tn_hr",
                                   "phase_count": "3", "clinical_features_file": str(inputs["duke"]["clinical_features_file"]),
                                   "metadata_file": str(inputs["duke"]["metadata_file"])})
    duke = cli.build_cohort(cfg)
    assert COLLECTION not in duke.frame.columns
    assert set(duke.collections()) == {"DUKE"} and set(duke.cohort_roles()) == {"development"}
    pooled = load(inputs)
    assert pooled.collections().tolist() == pooled.frame[COLLECTION].tolist()


def test_labels_for_several_targets(inputs):
    cfg = pooled_cfg(inputs, target="pcr_pooled")
    labels = PooledCohortSource(cfg).labels_for(cfg, ["pcr_pooled", "tn_hr"])
    assert list(labels.columns) == [STUDY_ID, "pcr_pooled", "tn_hr"]
    row = labels.set_index(STUDY_ID).loc["st-TCGA-A1-A0SB"]
    assert pd.isna(row["pcr_pooled"]) and row["tn_hr"] == 1
