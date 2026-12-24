"""Manuscript statistics (reporting/stats.py) and the ``paper`` command (reporting/paper.py)."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from mribreast import cli
from mribreast.protocol.train import run_training
from mribreast.protocol.validate import run_validation
from mribreast.reporting import stats
from mribreast.reporting.paper import flowchart_counts, patient_characteristics, paper
from tests.fakes import make_cfg, make_fake_cohort, make_trainers


# ----------------------------------------------------------------------------- stats
def _scores(n=300, shift=1.0, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return y, shift * y + rng.normal(size=n), rng.normal(size=n)


def test_auc_and_delong_agree_with_sklearn():
    y, good, noise = _scores()
    good[:20] = good[0]  # ties
    assert stats.auc(y, good) == pytest.approx(roc_auc_score(y, good), abs=1e-12)
    a, se, lo, hi = stats.delong_ci(y, good)
    assert a == pytest.approx(roc_auc_score(y, good), abs=1e-12)
    assert 0 < se < 0.05 and lo < a < hi
    assert np.isnan(stats.auc(np.ones(5), np.arange(5)))


def test_delong_paired():
    y, good, noise = _scores()
    same = stats.delong_paired(y, good, good.copy())
    assert same["delta"] == 0 and same["p"] == 1.0
    diff = stats.delong_paired(y, good, noise)
    assert diff["delta"] > 0.15 and diff["p"] < 1e-4 and diff["delta_lo"] < diff["delta"] < diff["delta_hi"]
    swapped = stats.delong_paired(y, noise, good)
    assert swapped["delta"] == pytest.approx(-diff["delta"]) and swapped["p"] == pytest.approx(diff["p"])


def test_benjamini_hochberg():
    q = stats.benjamini_hochberg([0.01, 0.04, 0.03, 0.2, np.nan])
    np.testing.assert_allclose(q[:4], [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.2])
    assert np.isnan(q[4])


def test_cluster_bootstrap_keeps_studies_of_a_patient_together():
    groups = ["a", "a", "b", "c", "c", "c"]
    for idx in stats.bootstrap_indices(groups, 50, seed=1):
        drawn = pd.Series(np.asarray(groups)[idx]).value_counts()
        assert all(count % {"a": 2, "b": 1, "c": 3}[g] == 0 for g, count in drawn.items())
    # same patients in a different row order draw the same patients
    rows_a = [np.asarray(list("xyz"))[i].tolist() for i in stats.bootstrap_indices(list("xyz"), 5, seed=3)]
    rows_b = [np.asarray(list("zyx"))[i].tolist() for i in stats.bootstrap_indices(list("zyx"), 5, seed=3)]
    assert rows_a == rows_b


def test_bootstrap_ci_covers_estimate():
    y, good, _ = _scores()
    idx = stats.bootstrap_indices([str(i) for i in range(len(y))], 300, seed=0)
    est, lo, hi = stats.bootstrap_ci(lambda i: stats.auc(y[i], good[i]), len(y), idx)
    assert lo < est < hi and hi - lo < 0.2


def test_threshold_for_sensitivity_reaches_target():
    y, good, _ = _scores(seed=4)
    for target in (0.8, 0.9, 0.95, 1.0):
        t = stats.threshold_for_sensitivity(y, good, target)
        sens = np.mean(good[y == 1] >= t)
        assert sens >= target
    assert np.isnan(stats.threshold_for_sensitivity(np.zeros(4), np.arange(4), 0.9))
    with pytest.raises(ValueError):
        stats.threshold_for_sensitivity(y, good, 0)


def test_operating_point_counts_and_wilson():
    op = stats.operating_point(np.array([1, 1, 1, 0, 0]), np.array([1, 1, 0, 0, 1]))
    assert (op["tp"], op["fn"], op["tn"], op["fp"]) == (2, 1, 1, 1)
    assert op["sensitivity"] == pytest.approx(2 / 3) and op["npv"] == pytest.approx(0.5)
    assert op["test_negative_fraction"] == pytest.approx(2 / 5)
    est, lo, hi = stats.wilson_ci(0, 10)
    assert est == 0 and lo == 0 and 0.2 < hi < 0.35


def test_calibration_of_a_calibrated_model():
    rng = np.random.default_rng(7)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    intercept, slope = stats.calibration_intercept_slope(y, p)
    assert abs(intercept) < 0.05 and abs(slope - 1) < 0.05
    overconfident = 1 / (1 + np.exp(-3 * np.log(p / (1 - p))))  # logits tripled
    assert stats.calibration_intercept_slope(y, overconfident)[1] == pytest.approx(1 / 3, abs=0.05)
    assert stats.brier(y, p) < stats.brier(y, np.full(p.size, 0.5))
    bins = stats.binned_calibration(y, p, 10)
    assert len(bins) == 10 and np.allclose(bins["observed"], bins["predicted"], atol=0.04)


def test_net_benefit():
    y = np.array([1, 1, 0, 0])
    t = np.array([0.25, 0.5])
    np.testing.assert_allclose(stats.net_benefit(y, np.ones(4), t), stats.net_benefit_treat_all(y, t))
    np.testing.assert_allclose(stats.net_benefit(y, np.array([1, 1, 0, 0.0]), t), [0.5, 0.5])


def test_formatting_follows_the_journal():
    assert stats.format_p(0.0004) == "< 0.001"
    assert stats.format_p(0.0042) == "0.004"
    assert stats.format_p(0.049) == "0.049"  # near the significance level: 3 decimals
    assert stats.format_p(0.234) == "0.23"
    assert stats.p_phrase(0.0001) == "*p* < 0.001" and stats.p_phrase(0.3) == "*p* = 0.30"
    assert stats.format_ci(0.712, 0.651, 0.774) == "0.71 (0.65–0.77)"
    assert stats.format_ci(-0.03, -0.18, 0.12) == "−0.03 (−0.18 to 0.12)"
    assert stats.format_proportion(60, 70, 60 / 70, 0.752, 0.931) == "85.7% (60/70; 75.2–93.1)"


# ----------------------------------------------------------------------------- cohort tables
def test_flowchart_counts_report_class_balance_of_exclusions():
    audit = pd.DataFrame({
        "patient_id": ["p1", "p2", "p3", "p4", "p5", "p5"],
        "study_id": ["s1", "s2", "s3", "s4", "s5", "s6"],
        "oncotype_score": [10, 30, np.nan, 12, 40, 40],
        "included": [True, True, False, False, True, True],
        "reason": ["", "", "missing_oncotype_score", "fewer_than_2_unique_series", "", ""]})
    evaluated = pd.DataFrame({"study_id": ["s1", "s2", "s5|s6"]})
    counts = flowchart_counts(audit, {"cutoffs": [18.0]}, evaluated, None).set_index("stage")
    assert counts.loc["Studies in the source collection", "patients"] == 5
    assert counts.loc["Excluded: missing_oncotype_score", "score_missing"] == 1
    assert counts.loc["Excluded: fewer_than_2_unique_series", "RS ≤ 18"] == 1
    included = counts.loc["Included in the study cohort"]
    assert (included["studies"], included["patients"], included["RS ≤ 18"], included["RS > 18"]) == (4, 3, 1, 3)
    assert counts.loc["Analysed (out-of-fold predictions)", "studies"] == 4


def test_patient_characteristics_one_row_per_patient():
    cohort = pd.DataFrame({
        "patient_id": ["a", "a", "b", "c", "d", "e", "f"], "study_id": list("1234567"),
        "label": [0, 0, 0, 1, 1, 1, 0], "series_uids": "x",
        "age_at_diagnosis_years": [40.0, 40.0, 41.0, 60.0, 61.0, 62.0, 39.0] ,
        "menopause": [0, 0, 0, 1, 1, np.nan, 0], "kinetic_x": 1.0})
    for i in range(10):  # enough distinct ages for a continuous variable
        cohort.loc[len(cohort)] = [f"z{i}", f"9{i}", i % 2, "x", 30.0 + i, 1, 1.0]
    t1 = patient_characteristics(cohort, {"cutoffs": [18.0]})
    assert t1.iloc[0]["Total"] == "16"
    assert not t1["variable"].str.contains("kinetic").any()
    assert t1["variable"].str.startswith("Age at diagnosis").any()
    meno = t1[t1["variable"].str.startswith("Menopausal") | (t1["variable"] == "")]
    assert {"0", "1", "Missing"} <= set(meno["level"])


# ----------------------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    root = tmp_path_factory.mktemp("paper")
    cohort = make_fake_cohort(60, multi_study=True, separation=1.0)
    trainers = make_trainers()
    fps = {"clinical_features_file": "sha256:c"}
    run_training(make_cfg("train"), cohort, trainers, checkpoint_root=root / "ck", input_fingerprints=fps)
    for alpha in (0.0, 0.5, 1.0):
        run_validation(make_cfg("validate", fusion_alpha=alpha, report_unit="patient"), cohort, trainers,
                       checkpoint_root=root / "ck", validation_root=root / "val", input_fingerprints=fps)
    return root


def test_paper_end_to_end(evaluated, tmp_path):
    root = evaluated
    out = tmp_path / "paper"
    ref = next(p for p in (root / "val").glob("*/ev-a0.5-*")).relative_to(root / "val").as_posix()
    result = paper(root / "val", out, reference=ref, checkpoint_root=root / "ck", n_boot=200, seed=1, formats=["png"])
    assert result["runs"] == 3 and result["main_runs"] == [ref]
    assert result["models"] == 3  # image, tabular, fused α=0.5; α=0/1 duplicates removed
    tables = out / "tables"
    for name in ("table1_patient_characteristics", "table2_discrimination", "table3_rule_out",
                 "table4_model_comparisons", "tableS1_configurations", "tableS2_fusion_weight", "tableS3_folds"):
        assert (tables / f"{name}.csv").is_file() and (tables / f"{name}.md").is_file(), name
    t2 = pd.read_csv(tables / "table2_discrimination.csv")
    assert set(t2.branch) == {"image", "tabular", "fusion"}
    assert (t2.n_patients == 60).all() and (t2.auc_lo < t2.auc_hi).all()
    # the pooled AUC equals the one validate wrote (same predictions, patient unit)
    manifest = json.loads((root / "val" / ref / "evaluation_manifest.json").read_text())
    for row in t2.itertuples():
        assert row.auc == pytest.approx(manifest["pooled_metrics"][row.branch]["auc_roc"], abs=1e-9)
    t3 = pd.read_csv(tables / "table3_rule_out.csv")
    assert set(t3.threshold_source) == {"per fold, threshold patients", "pooled out-of-fold (optimistic)"}
    pooled = t3[t3.threshold_source.str.startswith("pooled")]
    assert (pooled.sensitivity >= pooled.target_sensitivity - 1e-12).all()
    t4 = pd.read_csv(tables / "table4_model_comparisons.csv")
    assert len(t4) == 3 and t4.q.notna().all() and (t4.q >= t4.p - 1e-12).all()
    s2 = pd.read_csv(tables / "tableS2_fusion_weight.csv")
    assert sorted(s2.fusion_alpha) == [0.0, 0.5, 1.0]
    for stem in ("fig1_flowchart", "figS1_fusion_weight"):
        assert stem not in result["figures"] or (out / "figures" / f"{stem}.png").is_file()
    assert any(k.startswith("fig3_roc_") for k in result["figures"])
    assert any(k.startswith("fig4_calibration_dca_") for k in result["figures"])
    report = (out / "paper_report.md").read_text(encoding="utf-8")
    assert "Draft statistics paragraph" in report and "200 patient-level bootstrap" in report
    numbers = json.loads((out / "numbers.json").read_text(encoding="utf-8"))
    assert numbers["reference"] == ref and numbers["comparisons"]


def test_paper_is_deterministic_for_a_seed(evaluated, tmp_path):
    ref = next(p for p in (evaluated / "val").glob("*/ev-a0.5-*")).relative_to(evaluated / "val").as_posix()
    for name in ("a", "b"):
        paper(evaluated / "val", tmp_path / name, reference=ref, n_boot=100, seed=5, formats=["png"])
    assert ((tmp_path / "a" / "tables" / "table2_discrimination.csv").read_text()
            == (tmp_path / "b" / "tables" / "table2_discrimination.csv").read_text())


def test_paper_cli_and_errors(evaluated, tmp_path, capsys):
    rc = cli.main(["paper", "--validation_root", str(evaluated / "val"), "--out", str(tmp_path / "o"),
                   "--reference", "tr-", "--n_boot", "100", "--formats", "png", "--targets", "0.9"])
    # "tr-" is ambiguous (3 evaluations share the prefix) -> error, not a silent pick
    assert rc != 0
    rc = cli.main(["paper", "--validation_root", str(evaluated / "val"), "--out", str(tmp_path / "o"),
                   "--n_boot", "100", "--formats", "png"])
    assert rc == 0 and "paper:" in capsys.readouterr().out  # 3 runs <= 4: all are main runs
    # α = 0 / 0.5 / 1 share the image and tabular models: each model and comparison appears once
    assert len(pd.read_csv(tmp_path / "o" / "tables" / "table2_discrimination.csv")) == 3
    assert len(pd.read_csv(tmp_path / "o" / "tables" / "table4_model_comparisons.csv")) == 3
    with pytest.raises(ValueError):
        paper(evaluated / "val", tmp_path / "x", n_boot=10)


# ----------------------------------------------------------------------------- primary comparison across trainings
def test_tabular_branch_is_named_after_its_feature_groups():
    from mribreast.reporting.paper_figures import branch_name

    assert branch_name("tabular", "clinical") == "Clinical (tabular)"
    assert branch_name("tabular", "clinical,kinetic,morphology,heterogeneity") == "Clinical + radiomics (tabular)"
    assert branch_name("tabular", ["clinical", "mricore"]) == "Clinical + MRI-CORE embeddings (tabular)"
    assert branch_name("tabular") == "Tabular" and branch_name("image", "clinical") == "MRI (image)"


@pytest.fixture(scope="module")
def two_trainings(tmp_path_factory):
    """B1-like (image + clinical/radiomics tabular, fused) and A1-like (clinical-only tabular) trainings."""
    root = tmp_path_factory.mktemp("paper_primary")
    cohort = make_fake_cohort(60, multi_study=True, separation=1.0)
    fps = {"clinical_features_file": "sha256:c"}
    full, clin = make_trainers(), {"tabular": make_trainers(("tabular",), noise=0.8)["tabular"]}
    for cfg, trainers in ((dict(feature_groups="clinical,kinetic"), full), (dict(branches="tabular"), clin)):
        run_training(make_cfg("train", **cfg), cohort, trainers, checkpoint_root=root / "ck", input_fingerprints=fps)
        run_validation(make_cfg("validate", fusion_alpha=0.5, report_unit="patient", **cfg), cohort, trainers,
                       checkpoint_root=root / "ck", validation_root=root / "val", input_fingerprints=fps)
    return root


def test_primary_comparison_across_configurations(two_trainings, tmp_path):
    from mribreast.reporting.paper import load_runs

    runs, _ = load_runs(two_trainings / "val")
    b1 = next(r for r in runs if "fusion" in r.branches).run_id
    a1 = next(r for r in runs if r.branches == ["tabular"]).run_id
    out = tmp_path / "p"
    rc = cli.main(["paper", "--validation_root", str(two_trainings / "val"), "--out", str(out), "--reference", b1,
                   "--primary_comparison", f"{b1}:fusion", a1, "--n_boot", "100", "--formats", "png"])
    assert rc == 0
    t4 = pd.read_csv(out / "tables" / "table4_model_comparisons.csv")
    first = t4.iloc[0]
    assert first.family == "primary (pre-specified)" and first.run_id_b == a1 and pd.isna(first.q)
    assert "Clinical + radiomics (tabular)" not in first.comparison and "Clinical (tabular)" in first.comparison
    secondary = t4[t4.family == "secondary"]
    assert len(secondary) == 3 and secondary.q.notna().all()
    assert "Fused vs Clinical + radiomics (tabular)" in set(secondary.comparison)
    t2 = pd.read_csv(out / "tables" / "table2_discrimination.csv")
    assert len(t2) == 4 and set(t2.model) == {"MRI (image)", "Clinical + radiomics (tabular)", "Fused",
                                              "Clinical (tabular)"}
    numbers = json.loads((out / "numbers.json").read_text(encoding="utf-8"))
    assert numbers["primary_comparison"]["b"] == f"{a1}:tabular" and numbers["primary_comparison"]["n_common"] == 60
    assert "Primary (pre-specified)" in (out / "paper_report.md").read_text(encoding="utf-8")
    # a branch the evaluation does not have is an input error, not a traceback
    assert cli.main(["paper", "--validation_root", str(two_trainings / "val"), "--out", str(tmp_path / "q"),
                     "--primary_comparison", f"{a1}:image", b1, "--n_boot", "100"]) != 0


# ----------------------------------------------------------------------------- campaign selectors + summarize stage
@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    """Campaign-like trainings labelled by run file (experiment_id): B01 (fused, two alphas) and A01 (clinical)."""
    root = tmp_path_factory.mktemp("paper_campaign")
    cohort = make_fake_cohort(60, multi_study=True, separation=1.0)
    fps = {"clinical_features_file": "sha256:c"}
    full, clin = make_trainers(), {"tabular": make_trainers(("tabular",), noise=0.8)["tabular"]}
    runs = ((dict(experiment_id="B01_models", feature_groups="clinical,kinetic"), full, (0.5, 1.0)),
            (dict(experiment_id="A01_tabular_clinical", branches="tabular"), clin, (0.5,)))
    for cfg, trainers, alphas in runs:
        run_training(make_cfg("train", **cfg), cohort, trainers, checkpoint_root=root / "ck", input_fingerprints=fps)
        for alpha in alphas:
            run_validation(make_cfg("validate", fusion_alpha=alpha, report_unit="patient", **cfg), cohort, trainers,
                           checkpoint_root=root / "ck", validation_root=root / "val", input_fingerprints=fps)
    return root


B1 = "experiment_id=B01_models,feature_groups=clinical+kinetic,fusion_alpha=0.5"
A1 = "experiment_id=A01_tabular_clinical,fusion_alpha=0.5"


def test_selectors_match_one_evaluation(campaign):
    from mribreast.reporting.paper import load_runs, match_run, model_spec, split_label

    runs, _ = load_runs(campaign / "val")
    b1 = match_run(runs, B1)
    assert b1.config["experiment_id"] == "B01_models" and b1.alpha == 0.5
    with pytest.raises(ValueError, match="expected key=value"):  # list values are written a+b, not a,b
        match_run(runs, "experiment_id=B01_models,feature_groups=clinical,kinetic,fusion_alpha=0.5")
    assert match_run(runs, "experiment_id=B01_models,fusion_alpha=1") is not b1
    with pytest.raises(ValueError, match="matches 2 evaluations"):
        match_run(runs, "experiment_id=B01_models")
    with pytest.raises(ValueError, match="matches 0 evaluations"):
        match_run(runs, "experiment_id=B99")
    run, branch = model_spec(runs, f"{A1}:tabular")
    assert run.config["experiment_id"] == "A01_tabular_clinical" and branch == "tabular"
    assert split_label(f"{B1}=B1 reference") == (B1, "B1 reference")
    assert split_label("tr-abc/ev-a0.5=a=b") == ("tr-abc/ev-a0.5", "a=b")


def test_summarize_writes_the_paper_with_source_data(campaign, tmp_path, capsys):
    summary = tmp_path / "summary"
    rc = cli.main(["summarize", "--validation_root", str(campaign / "val"), "--summary_root", str(summary),
                   "--checkpoint_root", str(campaign / "ck"), "--expected_folds", "3",
                   "--paper_reference", B1, "--paper_primary_comparison", f"{B1}:fusion;{A1}:tabular",
                   "--paper_labels", f"{A1}=A1 clinical", "--paper_n_boot", "100"])
    assert rc == 0 and "paper:" in capsys.readouterr().out
    ranked = pd.read_csv(summary / "ranked_configurations.csv")
    assert "experiment_id" in ranked.columns
    out = summary / "paper"
    t4 = pd.read_csv(out / "tables" / "table4_model_comparisons.csv")
    assert t4.iloc[0].family == "primary (pre-specified)" and "A1 clinical" in t4.iloc[0].comparison
    s1 = pd.read_csv(out / "tables" / "tableS1_configurations.csv")
    assert any(c.startswith("B01_models") for c in s1.configuration)  # labels from experiment_id
    # a training scored at several α: fused rows carry their α, so no two rows look alike
    assert {"Fused (α = 0.5)"} <= set(s1.model) and not (s1.model == "Fused").any()
    assert "box_convention" in s1.columns
    src = out / "source_data"
    assert (src / "cohort.csv").is_file() and (src / "cohort_audit.csv").is_file()
    slug = next(p.name[len("fig3_roc_"):-4] for p in src.glob("fig3_roc_*.csv"))
    roc = pd.read_csv(src / f"fig3_roc_{slug}.csv")
    assert {"model", "branch", "fpr", "tpr", "tpr_lo", "tpr_hi", "operating_point"} <= set(roc.columns)
    assert roc.operating_point.sum() == roc.model.nunique() == 4  # MRI, tabular, fused + A1 comparator
    dca = pd.read_csv(src / f"fig4b_decision_curve_{slug}.csv")
    assert {"Treat all", "Treat none"} <= set(dca.model)
    assert len(pd.read_csv(src / f"fig4a_calibration_bins_{slug}.csv")) > 0
    assert len(pd.read_csv(src / f"fig4a_recalibration_{slug}.csv")) == 4 * 99
    # Table 1 reruns from the copied cohort once scratch is purged
    assert cli.main(["paper", "--validation_root", str(campaign / "val"), "--out", str(tmp_path / "again"),
                     "--reference", B1, "--cohort_dir", str(src), "--n_boot", "100", "--formats", "png"]) == 0
    assert (tmp_path / "again" / "tables" / "table1_patient_characteristics.csv").is_file()


def test_summarize_paper_errors(campaign, tmp_path):
    base = ["summarize", "--validation_root", str(campaign / "val"), "--summary_root", str(tmp_path / "s"),
            "--expected_folds", "3"]
    assert cli.main(base) == 0 and not (tmp_path / "s" / "paper").exists()  # no paper_reference: summary only
    assert cli.main(base + ["--paper_reference", "experiment_id=B01_models"]) != 0  # ambiguous: two alphas
    assert (tmp_path / "s" / "ranked_configurations.csv").is_file()  # the summary was still written
    assert cli.main(base + ["--paper_primary_comparison", f"{B1};{A1}"]) != 0  # needs paper_reference
    assert cli.main(base + ["--paper_reference", B1, "--paper_n_boot", "10"]) != 0


# ----------------------------------------------------------------------------- Duke box convention (v1 vs v2)
def test_box_reading_flags_the_v1_convention():
    from mribreast.reporting.paper import box_reading

    assert box_reading({"use_annotation_boxes": False, "box_mode": "none"}) is None   # no box: nothing to flag
    assert box_reading({"use_annotation_boxes": True, "box_mode": "none"}) == "legacy"  # v1 config: no field yet
    assert box_reading({"use_annotation_boxes": False, "box_mode": "roi_crop", "box_convention": "legacy"}) == "legacy"
    assert box_reading({"use_annotation_boxes": True, "box_convention": "tcia"}) == "tcia"
    # inputs derived from the boxes: MRI-CORE embeddings (v1 A03) and MRI-CORE masks
    assert box_reading({"feature_groups": ["clinical", "mricore"]}) == "legacy"
    assert box_reading({"feature_groups": "clinical,mricore", "box_convention": "tcia"}) == "tcia"
    assert box_reading({"mask_provider": "local_files", "mask_kind": "predicted"}) == "legacy"
    assert box_reading({"mask_provider": "local_files", "mask_kind": "manual"}) is None    # expert masks


def test_paper_warns_about_v1_box_runs(tmp_path):
    root = tmp_path
    cohort = make_fake_cohort(40, separation=1.0)
    trainers = make_trainers()
    fps = {"clinical_features_file": "sha256:c"}
    run_training(make_cfg("train"), cohort, trainers, checkpoint_root=root / "ck", input_fingerprints=fps)
    run_validation(make_cfg("validate", fusion_alpha=0.5, report_unit="patient"), cohort, trainers,
                   checkpoint_root=root / "ck", validation_root=root / "val", input_fingerprints=fps)
    run_dir = next((root / "val").glob("*/ev-*"))
    config_path = run_dir / "validation_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update(use_annotation_boxes=True)
    config.pop("box_convention", None)              # as in runs/archive/oncotype_v1
    config_path.write_text(json.dumps(config), encoding="utf-8")
    result = paper(root / "val", root / "paper", n_boot=100, formats=["png"])
    assert any("box_convention=legacy" in w for w in result["warnings"])
    assert "Superseded by box_convention=tcia" in (root / "paper" / "tables" / "tableS1_configurations.md").read_text(
        encoding="utf-8")


def test_fig2_reads_workbook_boxes_like_the_pipeline():
    """Figure 2b draws the box the models saw: box_convention=tcia (1-based, slice flip), not the v1 reading."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "docs" / "article" / "figures" / "make_fig2.py"
    spec = importlib.util.spec_from_file_location("make_fig2", path)
    fig2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig2)
    # workbook order: Start/End Row, Start/End Column, Start/End Slice -> (C0, C1, R0, R1, S0, S1), 0-based inclusive
    assert fig2.workbook_to_array_box((10, 20, 30, 40, 5, 8), (100, 90, 60), False) == (29, 39, 9, 19, 4, 7)
    # an image converted to LPS: columns and rows count from the other side
    assert fig2.workbook_to_array_box((10, 20, 30, 40, 5, 8), (100, 90, 60), False, (0, 1)) == (60, 70, 70, 80, 4, 7)
    # series whose file 1 is the highest slice: files 5..8 of 60 sit at array slices 52..55
    assert fig2.workbook_to_array_box((10, 20, 30, 40, 5, 8), (100, 90, 60), True) == (29, 39, 9, 19, 52, 55)
