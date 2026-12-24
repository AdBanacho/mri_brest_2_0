"""Multi-target stage 1: registry, derivations from the workbook, config rules and identity (synthetic data only)."""

from __future__ import annotations


import numpy as np
import pandas as pd
import pytest

from mribreast.config import schema
from mribreast.contracts import label_definition
from mribreast.data import targets as T
from mribreast.synthetic.duke import write_duke_tables

ACTIVE = [k for k, s in T.REGISTRY.items() if s.status == "active" and not s.is_default]
W1 = ("grade3", "er_pos", "pr_pos", "her2_pos", "triple_negative", "node_pos", "rs25_erpos", "age_ge50",
      "scanner_ge", "pcr_duke")


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    info = write_duke_tables(tmp_path_factory.mktemp("tg"), n_patients=80, seed=11)
    return info, T.read_workbook_sheet(info["clinical_features_file"])


# ---------------------------------------------------------------- registry
def test_registry_matches_the_config_choices_and_w1_is_active():
    assert schema.FIELDS["target"].default == T.DEFAULT_TARGET
    assert tuple(schema.FIELDS["target"].choices) == tuple(T.REGISTRY)
    for key in W1:
        assert T.REGISTRY[key].status == "active", key
    for spec in T.REGISTRY.values():
        if spec.status == "planned":
            assert spec.note, f"{spec.key}: a planned target says why it is not implemented"
            with pytest.raises(T.TargetError, match="planned"):
                T.require_active(spec.key)


def test_oncotype_label_definition_is_byte_identical():
    for scheme in ("oncotype_binary_18", "oncotype_3class_18_31"):
        payload = label_definition(scheme).to_json()
        assert payload["rule"] == "label = number of cutoffs strictly below score (score <= cutoff[i] -> i)"
        assert list(payload) == ["scheme", "cutoffs", "class_names", "positive_class", "rule"]


def test_target_label_definition():
    spec = T.get_target("grade3")
    payload = spec.label_definition().to_json()
    assert payload["scheme"] == "grade3" and payload["cutoffs"] == [] and len(payload["class_names"]) == 2
    assert "grade3" in payload["rule"]
    with pytest.raises(T.TargetError):
        T.get_target("oncotype").label_definition()


# ---------------------------------------------------------------- derivations
@pytest.mark.parametrize("key", ACTIVE)
def test_every_active_target_derives_on_the_synthetic_workbook(tables, key):
    info, raw = tables
    labels, table = T.target_labels(info["clinical_features_file"], T.get_target(key), raw=raw)
    assert list(labels.columns[:4]) == ["patient_id", "target_value", "label", "reason"]
    known = labels["label"].dropna().astype(int)
    assert set(known) <= set(range(T.get_target(key).num_classes))
    assert known.nunique() >= 2, f"{key}: both classes present on synthetic data"
    assert labels.loc[labels["label"].isna(), "reason"].astype(str).str.len().gt(0).all()
    spec = T.get_target(key)
    assert set(table.letters) == {*spec.sources, *T.RULE_SOURCES.get(spec.rule, ())}


def test_derivations_follow_the_codings(tables):
    info, raw = tables
    patients = info["patients"].set_index("patient_id")
    grade, _ = T.target_labels(info["clinical_features_file"], T.get_target("grade3"), raw=raw)
    grade = grade.set_index("patient_id")
    g = patients.loc[grade.index, "grade"]
    assert (grade["label"].dropna() == (g[grade["label"].notna()] == 3).astype(float)).all()
    assert grade.loc[g.isna(), "label"].isna().all()
    vs1, _ = T.target_labels(info["clinical_features_file"], T.get_target("grade3_vs_1"), raw=raw)
    assert (vs1.set_index("patient_id").loc[g[g == 2].index, "reason"] == "grade_2_excluded").all()
    her2, _ = T.target_labels(info["clinical_features_file"], T.get_target("her2_pos"), raw=raw)
    her2 = her2.set_index("patient_id")
    borderline = patients.index[patients["her2"] == 2]
    assert len(borderline) and her2.loc[borderline, "label"].isna().all()
    tn, _ = T.target_labels(info["clinical_features_file"], T.get_target("triple_negative"), raw=raw)
    tn = tn.set_index("patient_id")["label"].dropna()
    p = patients.loc[tn.index]
    assert (tn == ((p["er"] == 0) & (p["pr"] == 0) & (p["her2"] == 0)).astype(float)).all()
    node, _ = T.target_labels(info["clinical_features_file"], T.get_target("node_pos"), raw=raw)
    node = node.set_index("patient_id")
    nx = patients.index[patients["n_stage"] == -1]
    assert (node.loc[nx, "reason"] == "nx_unknown").all()
    pcr, _ = T.target_labels(info["clinical_features_file"], T.get_target("pcr_duke"), raw=raw)
    pcr = pcr.set_index("patient_id")
    code = patients["pcr_code"]
    assert (pcr.loc[code[code == 1].index, "label"] == 1).all()
    assert (pcr.loc[code[code.isin([2, 3])].index, "label"] == 0).all()
    assert pcr.loc[code[code.isin([4, 5]) | code.isna()].index, "label"].isna().all()
    rs, _ = T.target_labels(info["clinical_features_file"], T.get_target("rs25_erpos"), raw=raw)
    rs = rs.set_index("patient_id").dropna(subset=["label"])
    assert (rs["label"] == (rs["target_value"] > 25).astype(float)).all()
    assert (patients.loc[rs.index, "er"] == 1).all() and (patients.loc[rs.index, "her2"] == 0).all()


def test_missing_or_ambiguous_header_is_named(tables):
    info, raw = tables
    broken = raw.copy()
    j = [T.normalise_header(v) for v in broken.iloc[1]].index("Nottingham grade")
    broken.iloc[1, j] = "Something else"
    with pytest.raises(T.TargetError, match=r"nottingham_grade.*expected letter AI.*matches: none"):
        T.target_labels(info["clinical_features_file"], T.get_target("grade3"), raw=broken)
    twice = raw.copy()
    k = [T.normalise_header(v) for v in twice.iloc[1]].index("PR")
    twice.iloc[1, k] = "ER"
    with pytest.raises(T.TargetError, match=r"source column 'er'.*matches: X 'ER', Y 'ER'"):
        T.target_labels(info["clinical_features_file"], T.get_target("er_pos"), raw=twice)


def test_unreadable_coding_is_an_error(tables):
    info, raw = tables
    broken = raw.copy()
    j = [T.normalise_header(v) for v in broken.iloc[1]].index("HER2")
    broken.iloc[2, j] = "see legend"
    with pytest.raises(T.TargetError, match="her2"):
        T.target_labels(info["clinical_features_file"], T.get_target("her2_pos"), raw=broken)


def test_parse_coding():
    assert T.parse_coding("{0 = neg,\n1 = pos, 2 = borderline}") == {0: "neg", 1: "pos", 2: "borderline"}
    assert T.parse_coding("{-1 = Nx, 0 = no}")[-1].lower().startswith("nx")
    assert T.parse_coding(None) == {}


def test_parse_coding_with_the_code_after_the_text():
    """The scanner columns of the real Duke workbook are written ``text=code`` (header strings copied from it)."""
    assert T.parse_coding("GE MEDICAL SYSTEMS=0, MPTronic software=1, SIEMENS=2") == {
        0: "GE MEDICAL SYSTEMS", 1: "MPTronic software", 2: "SIEMENS"}
    assert T.parse_coding("1.494=0,1.5=1,2.8936=2,3=3") == {0: "1.494", 1: "1.5", 2: "2.8936", 3: "3"}
    thickness = T.parse_coding("0.9=0,0.95=1,1=2,1.04=3,1.06=4,1.1=5")
    assert thickness[2] == "1" and thickness[0] == "0.9" and len(thickness) == 6


def test_scanner_columns_of_the_workbook_are_decoded(tables):
    from mribreast.reporting.pooled_cohort import load_characteristics

    info, raw = tables
    path, patients = info["clinical_features_file"], info["patients"].set_index("patient_id")
    names = [T.normalise_header(v) for v in raw.iloc[1]]
    ids = raw.iloc[3:, 0].astype(str)
    field = dict(zip(ids, raw.iloc[3:, names.index("Field Strength (Tesla)")].astype(int)))
    thick = dict(zip(ids, raw.iloc[3:, names.index("Slice Thickness")].astype(int)))
    table, _ = load_characteristics({"clinical_features_file": str(path)})
    code = patients["manufacturer_code"]
    assert table["manufacturer"].to_dict() == code.map({0: "GE", 1: "Other", 2: "Siemens"}).to_dict()
    # 1.494 T and 2.8936 T are the measured values of nominal 1.5 T and 3 T magnets
    assert table["field_strength"].to_dict() == {p: (1.5, 1.5, 3.0, 3.0)[c] for p, c in field.items()}
    assert table["slice_thickness_mm"].to_dict() == {p: (0.9, 0.95, 1.0)[c] for p, c in thick.items()}
    ge, _ = T.target_labels(path, T.get_target("scanner_ge"), raw=raw)
    assert ge.set_index("patient_id")["label"].to_dict() == (code == 0).astype(float).to_dict()


def test_external_labels():
    frame = pd.DataFrame({"er": [1, 0, np.nan], "grade": [3, 1, 2], "subtype": ["luminal_a", "triple_negative", None],
                          "age": [55, 40, np.nan], "manufacturer": ["GE MEDICAL SYSTEMS", "SIEMENS", None],
                          "her2": [0, 1, 0], "pcr": [1, 0, np.nan], "hr_pos": [1, 0, 1]})
    assert T.external_labels(T.get_target("er_pos"), frame).tolist()[:2] == [1, 0]
    assert pd.isna(T.external_labels(T.get_target("er_pos"), frame).iloc[2])
    assert T.external_labels(T.get_target("grade3"), frame).tolist() == [1, 0, 0]
    g31 = T.external_labels(T.get_target("grade3_vs_1"), frame)
    assert g31.iloc[:2].tolist() == [1, 0] and pd.isna(g31.iloc[2])
    assert T.external_labels(T.get_target("triple_negative"), frame).iloc[:2].tolist() == [0, 1]
    assert T.external_labels(T.get_target("subtype4"), frame).iloc[:2].tolist() == [0, 3]
    assert T.external_labels(T.get_target("age_ge50"), frame).iloc[:2].tolist() == [1, 0]
    assert T.external_labels(T.get_target("scanner_ge"), frame).iloc[:2].tolist() == [1, 0]
    assert T.external_labels(T.get_target("node_pos"), frame) is None


# ---------------------------------------------------------------- config rules + identity
def test_default_identity_is_unchanged_and_target_enters_only_when_set():
    base = schema.resolve("train", {})
    assert base["target"] == "oncotype" and base["split_scheme"] == "per_run"
    fields = schema.train_identity(base)
    assert "target" not in fields and "split_scheme" not in fields
    general = {"profile": "general", "phase_order": "explicit"}
    a = schema.train_id(schema.resolve("train", general), {})
    b = schema.train_id(schema.resolve("train", {**general, "target": "grade3"}), {})
    c = schema.train_id(schema.resolve("train", {**general, "target": "grade3", "split_scheme": "master"}), {})
    assert len({a, b, c}) == 3


@pytest.mark.parametrize("overrides, message", [
    ({"target": "grade3"}, "duke_legacy_3d"),
    ({"target": "grade3", "profile": "general", "phase_order": "explicit", "label_scheme": "oncotype_3class_18_31"},
     "label_scheme"),
    ({"target": "drfs", "profile": "general", "phase_order": "explicit"}, "planned"),
    ({"target": "er_pos", "profile": "general", "phase_order": "explicit", "prediction_time": "post_biopsy"},
     "post_biopsy"),
    ({"target": "t_stage_2plus", "profile": "general", "phase_order": "explicit", "box_mode": "roi_crop",
      "annotation_boxes_file": "boxes.xlsx"}, "size"),
    ({"target": "pcr_duke", "profile": "general", "phase_order": "explicit", "feature_groups": "clinical,pathology"},
     "pathology"),
])
def test_combination_rules(overrides, message):
    with pytest.raises(schema.ConfigError, match=message):
        schema.resolve("train", overrides)


def test_multiclass_target():
    cfg = schema.resolve("validate", {"target": "subtype4", "profile": "general", "phase_order": "explicit",
                                      "threshold_strategy": "fixed_0.5"})
    assert schema.num_classes(cfg) == 4
    with pytest.raises(schema.ConfigError, match="binary-only"):
        schema.resolve("validate", {"target": "subtype4", "profile": "general", "phase_order": "explicit"})


def test_pinned_target_ids():
    """Ids of the targets campaign (stable from now on; change only with a deliberate re-pin)."""
    general = {"profile": "general", "phase_order": "explicit"}
    assert schema.train_id(schema.resolve("train", general), {}) == schema.train_id(
        schema.resolve("train", {**general, "target": "oncotype", "split_scheme": "per_run"}), {})
    assert schema.train_id(schema.resolve("train", {**general, "target": "grade3"}), {}) == "tr-e04d217cf46d"
