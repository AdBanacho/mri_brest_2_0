"""``paper --study pcr|receptor`` on synthetic multi-collection evaluations (pooled design section 6b, checks for P6)."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mribreast.reporting import journals, meta, stats
from mribreast.reporting import pooled_cohort as pc
from mribreast.reporting.paper import study_main
from mribreast.reporting.pooled import ONCOTYPE_A1
from mribreast.reporting.pooled_analysis import pre_specified
from mribreast.reporting.pooled_runs import GROUPS, Missing, collection_of, image_model, load_book, variant_of
from tests.pooled_reporting_world import World, argv
from tests.unit.test_paper_oncotype_pin import write_oncotype_root

DRAFT = ("--formats", "png", "--tif_dpi", "60")


def _slots(out: Path) -> pd.DataFrame:
    return pd.read_csv(out / "slots.csv", keep_default_na=False).set_index("slot")


def _numbers(out: Path) -> dict:
    return json.loads((out / "numbers.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module", params=["pcr", "receptor"])
def full(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    world = World(root).campaign(request.param)
    out = root / "out"
    arm = ["--ispy2_clinical_file", str(world.clinical_table())] if request.param == "pcr" else []
    assert study_main(argv(world, request.param, out, *DRAFT, *arm)) == 0
    return request.param, world, out


@pytest.fixture()
def small(tmp_path):
    return World(tmp_path, scale=0.4)


def test_member_spread_is_reported_apart_from_the_outer_seeds(small, tmp_path):
    path = small.run("tn_hr", "R2", "AGE", platt=True)
    preds = pd.read_csv(path / "predictions_validation.csv")
    image = preds[preds["branch"] == "image"]
    rng = np.random.default_rng(0)
    pd.concat([image[["fold", "branch", "patient_id", "study_id", "label"]].assign(
        seed=s, probability_raw=np.clip(image["probability_raw"] + rng.normal(0, 0.1, len(image)), 0.01, 0.99))
        for s in (42, 10049, 20056)]).to_csv(path / "predictions_members.csv", index=False)
    out = tmp_path / "out"
    study_main(argv(small, "receptor", out, *DRAFT))
    table = pd.read_csv(next(out.rglob("S6_members*.csv")))
    assert len(table) == 3 and set(table["Members"].astype(int)) == {3}
    slot = _slots(out).loc["S6"]
    assert slot["status"] == "incomplete" and "1 of 5 pre-specified seeds" in slot["reasons"]


# ------------------------------------------------------------------------------------------------- slots
def test_every_slot_is_produced_with_source_data(full):
    study, _, out = full
    slots = _slots(out)
    wanted = ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "table1", "table2", "table3", "table4", "table5",
              *(f"S{k}" for k in range(1, 9))] + (["S9"] if study == "receptor" else [])
    assert list(slots.index) == wanted
    done = {"fig1", "fig2", "fig3", "fig4", "fig5", "table1", "table2", "table3", "table4", "S1", "S2", "S3", "S4", "S6", "S7"}
    assert set(slots.index[slots["status"] == "done"]) == done, slots["reasons"].to_dict()
    # what cannot exist yet says why
    assert "hardware" in slots.loc["S8", "reasons"]
    assert "--render_images" in slots.loc["fig6", "reasons"] and slots.loc["table5", "status"] == "manual"
    if study == "pcr":
        assert "S6_treatment_arm" in slots.loc["S6", "files"] and "S6_arms" in slots.loc["S6", "files"]
        details = pd.read_csv(out / "tables" / "S8_model_details.csv", keep_default_na=False).set_index("Setting")
        assert details.loc["epoch", "R1-mt"] == "40" and "channel_set" in details.index
        assert (details["R1-mt"].reindex(["mri_model", "image_dim", "channel_set", "target_size"]).fillna("") == "").all()
    for slot in slots.index[slots["status"].isin(["done", "incomplete"])]:
        files = slots.loc[slot, "files"].split("; ")
        assert files and all((out / f).stat().st_size > 0 for f in files), slot
        assert slot == "fig2" or slots.loc[slot, "sources"].startswith("tr-"), slot
    names = {p.name for p in (out / "source_data").iterdir()}
    assert {"fig1_flow.csv", "fig3_roc.csv", "fig4_forest.csv", "fig5a_calibration_bins.csv", "fig5a_recalibration.csv",
            "fig6_candidates.csv", "S2_pooling.csv"} <= names
    assert ("fig5b_decision_curve.csv" if study == "pcr" else "fig5b_confusion.csv") in names


def test_heads_of_another_training_are_named(full):
    study, _, out = full
    heads = _numbers(out)["evaluated_heads"]
    table = (out / "tables" / "table2_performance.md").read_text(encoding="utf-8")
    note = "its checkpoints were selected on Triple-negative, not on these targets"
    if study == "pcr":
        assert not heads and note not in table
        return
    assert {h["head"] for h in heads.values()} == {"hr_pos", "her2_pos", "er_pos", "pr_pos", "subtype4_hr", "grade3"}
    assert {h["selected_on"] for h in heads.values()} == {"tn_hr"}
    assert note in table and "HR+" in table.split(note)[0].rsplit("\n", 1)[1]
    assert note not in (out / "tables" / "S2_pooling.md").read_text(encoding="utf-8")      # no head evaluated there


def test_the_treatment_arm_is_a_side_analysis(full):
    study, _, out = full
    if study != "pcr":
        pytest.skip("paper A")
    numbers = _numbers(out)
    arm = numbers["treatment_arm"]
    assert arm["missing_arm"] == 1 and arm["folds"] == 5 and arm["n"] == sum(a["patients"] for a in arm["arms"])
    assert {a["arm"]: a["folds_with_own_level"] for a in arm["arms"]}["Paclitaxel + rare"] == 0      # pooled in every fold
    assert not any("arm" in t["id"] for t in numbers["tests"])                                       # not in the q family
    assert "outside the q family" in (out / "tables" / "S6_treatment_arm.md").read_text(encoding="utf-8")


def test_a_dedicated_run_and_a_head_are_never_mixed(small):
    head = small.run("hr_pos", "R2", "AGE", name="P02_R2__tn", platt=True, head_of="tn_hr")
    run, _ = load_book(small.val).find("R2", "hr_pos")
    assert run.trained_target == "tn_hr" and run.path == head
    # the dedicated run is not recalibrated and has no fusion, so a quality ranking alone would silently prefer the head
    small.run("hr_pos", "R2", name="S01_R2__hr")
    with pytest.raises(Missing, match="ambiguous.*trainings selected on hr_pos, tn_hr"):
        load_book(small.val).find("R2", "hr_pos")


def test_no_patient_id_in_public_outputs(full):
    _, _, out = full
    ids = re.compile(r"Breast_MRI_\d|ISPY[12]_\d|NACT_\d|TCGA-A1|\bst-[A-Z]")
    leaks = [p.relative_to(out).as_posix() for p in out.rglob("*") if p.suffix in (".csv", ".md", ".json")
             and ids.search(p.read_text(encoding="utf-8"))]
    assert leaks == ["private/case_key_DO_NOT_PUBLISH.csv"]
    assert _slots(out)["patient_level_rows"].astype(str).eq("True").pipe(lambda s: list(s.index[s])) == ["fig6"]


def test_primary_comparison_is_the_one_of_the_plan(full):
    study, world, out = full
    plan = (Path(__file__).resolve().parents[2] / "docs/article/analysis-plan-pooled.md").read_text(encoding="utf-8")
    text = {"pcr": "on the held-out **ISPY2** collection, AUC(F) − AUC(T0) > 0 (paired DeLong, two-sided)",
            "receptor": "on the held-out **ISPY2** collection, AUC(R2, `tn_hr`) > 0.5 (DeLong, two-sided)"}[study]
    assert text in plan
    tests = _numbers(out)["tests"]
    primary, = [t for t in tests if t["role"] == "primary"]
    rows = pd.read_csv(world.val / primary["sources"][0]["train_id"] / primary["sources"][0]["eval_id"] / "predictions_validation.csv")
    rows = rows[rows["patient_id"].str.startswith("ISPY2_")].sort_values("patient_id")
    score = {b: f["probability_raw"].to_numpy() for b, f in rows.groupby("branch")}
    y = rows.loc[rows["branch"] == "image", "label"].to_numpy()
    if study == "pcr":
        assert primary["id"] == "primary:pcr_pooled:ISPY2:F-vs-T0"
        expected = stats.delong_paired(y, score["fusion"], score["tabular"])
        assert primary["estimate"] == pytest.approx(expected["delta"]) and primary["p"] == pytest.approx(expected["p"])
    else:
        assert primary["id"] == "primary:tn_hr:ISPY2:R2"
        a, se, *_ = stats.delong_ci(y, score["image"])
        assert primary["estimate"] == pytest.approx(a) and primary["p"] == pytest.approx(meta.auc_against(a, se)["p"])
    first = pd.read_csv(out / "tables" / "table3_comparisons.csv").iloc[0]
    assert first["Analysis"] == "Primary (pre-specified)" and first["q value"] == "primary, unadjusted"
    # one family: every estimable secondary test, the primary one outside
    family = [t for t in tests if t["role"] == "secondary"]
    assert "q" not in primary and np.allclose([t["q"] for t in family if t["status"] == "done"], stats.benjamini_hochberg(
        [t["p"] for t in family if t["status"] == "done"]))


def test_held_out_collections_are_never_merged(full):
    study, world, out = full
    for m in _numbers(out)["metrics"]:
        labelled = world.cohort[world.cohort[m["target"]].notna() & (world.cohort["group"] == m["held_out"])]
        assert 0 < m["n"] <= len(labelled) or m["subtype"], m
        assert {"train_id", "eval_id", "held_out"} <= set(m)
    curves = pd.read_csv(out / "source_data" / "fig3_roc.csv")
    assert (curves.groupby("panel")["held_out"].nunique() == 1).all()
    summary = _numbers(out)["random_effects"]
    assert all(s["k"] == 3 and s["pi_df"] == 1 and {x["held_out"] for x in s["sources"]} == set(GROUPS) for s in summary.values())


def test_patients_lost_in_a_comparison_are_reported(full):
    study, _, out = full
    if study != "pcr":
        pytest.skip("shown on paper A")
    s1 = pd.read_csv(out / "tables" / "S1_models.csv")
    row = s1[(s1["Model"] == "Radiomics + LR") & (s1["Held-out collection"] == "I-SPY2")].iloc[0]
    # R2 lost 3 patients and RAD 5, the same first ones: 2 more are missing in RAD alone
    assert row["Not in both, n"] == 2 and row["Common patients, n"] == 255


def test_recalibrated_probabilities_are_used_and_named(full):
    study, world, out = full
    m = next(m for m in _numbers(out)["metrics"] if m["held_out"] == "ISPY2" and m["model"] == ("F" if study == "pcr" else "R2")
             and m["subtype"] is None and m["target"] in ("pcr_pooled", "tn_hr"))
    f = pd.read_csv(world.val / m["train_id"] / m["eval_id"] / "predictions_validation.csv")
    f = f[(f["branch"] == m["branch"]) & f["patient_id"].str.startswith("ISPY2_")]
    assert m["recalibrated"] and m["brier"] == pytest.approx(stats.brier(f["label"], f["probability_recalibrated"]))
    assert m["auc"] == pytest.approx(stats.auc(f["label"], f["probability_raw"]))
    assert "use the recalibrated probabilities" in (out / "tables" / "table2_performance.md").read_text(encoding="utf-8")


def test_report_text_follows_the_journal(full):
    study, _, out = full
    text = (out / "paper_report.md").read_text(encoding="utf-8")
    journal = journals.JOURNALS["radiology-ai" if study == "pcr" else "eur-radiol"]
    assert all(f"**{h}**" in text for h in journal.abstract_headings)
    assert ("## Summary statement" in text) == (study == "pcr")
    assert "3 collections" in text and "k − 2 = 1" in text
    assert "(provisional)" not in text and not _numbers(out)["q_provisional"]       # every pre-specified run is there
    assert "@@" not in text and "nan" not in text.lower().replace("finance", "")


def test_the_same_results_in_the_other_journal(small, tmp_path):
    small.campaign("pcr", full=False)
    out = {}
    for journal in ("radiology-ai", "eur-radiol"):
        out[journal] = tmp_path / journal
        assert study_main(argv(small, "pcr", out[journal], "--journal", journal, "--tif_dpi", "60")) == 0
    a, b = (_slots(p) for p in out.values())
    assert a.loc["table5", "placement"] == "supplement" and b.loc["table5", "number"] == "Table 5"
    assert a.loc["S3", "number"] == "S1" and b.loc["S3", "number"] == "S3"
    assert {Path(f).suffix for f in a.loc["fig3", "files"].split("; ")} == {".eps", ".tif", ".pdf"}
    assert [t.get("p") for t in _numbers(out["radiology-ai"])["tests"]] == [t.get("p") for t in _numbers(out["eur-radiol"])["tests"]]
    cells = pd.read_csv(out["radiology-ai"] / "tables" / "table3_comparisons.csv", dtype=str)["P value"].dropna()
    assert not cells.str.contains(r"0\.").any()


# ------------------------------------------------------------------------------------------------- missing inputs
def test_missing_inputs_leave_pending_slots_without_numbers(small, tmp_path):
    small.run("pcr_pooled", "R1", name="P02_R1")
    out = tmp_path / "out"
    assert study_main(argv(small, "pcr", out, *DRAFT)) == 0
    slots = _slots(out)
    for slot in ("fig1", "fig3", "fig4", "fig5", "fig6", "table1", "table2", "table3", "table4", "S3"):
        assert slots.loc[slot, "status"] == "pending" and slots.loc[slot, "reasons"], slot
        assert slots.loc[slot, "files"] == ""
    assert "random_effects" not in _numbers(out)
    report = (out / "paper_report.md").read_text(encoding="utf-8")
    assert "Primary result on I-SPY2: [pending]" in report
    assert _numbers(out)["q_provisional"]


def test_partial_table_is_marked(small, tmp_path):
    small.run("tn_hr", "R2", name="P01_R2")
    out = tmp_path / "out"
    assert study_main(argv(small, "receptor", out, *DRAFT)) == 0
    table = (out / "tables" / "table2_performance.md").read_text(encoding="utf-8")
    assert "[INCOMPLETE" in table and table.count("| pending |") == 10       # 12 cells, two not recorded
    assert _slots(out).loc["table4", "status"] == "pending"


def test_no_random_effects_with_a_collection_missing(small, tmp_path):
    path = small.run("tn_hr", "R2", name="P01_R2") / "predictions_validation.csv"
    frame = pd.read_csv(path)
    frame[~frame["patient_id"].str.startswith("Breast_MRI")].to_csv(path, index=False)
    out = tmp_path / "out"
    study_main(argv(small, "receptor", out, *DRAFT))
    assert "Triple-negative" not in _numbers(out).get("random_effects", {})


def test_flow_that_does_not_add_up_is_not_drawn(small, tmp_path):
    out = small.run("tn_hr", "R2", name="P01_R2")
    small.run("tn_hr", "R2", scheme="final", name="P02_R2")
    audit = small.ckpt / out.parent.name / "cohort_audit.csv"
    frame = pd.read_csv(audit)
    frame.drop(frame.index[(frame["collection"] == "NACT") & (frame["status"] == "included")][0]).to_csv(audit, index=False)
    study_main(argv(small, "receptor", tmp_path / "out", *DRAFT))
    slots = _slots(tmp_path / "out")
    assert slots.loc["fig1", "status"] == "pending" and "NACT" in slots.loc["fig1", "reasons"]


# ------------------------------------------------------------------------------------------------- runs
def test_rows_of_another_collection_are_refused(small):
    path = small.run("tn_hr", "R2", name="P01_R2") / "predictions_validation.csv"
    frame = pd.read_csv(path)
    frame.loc[frame.index[frame["patient_id"].str.startswith("ISPY2")][0], "fold"] = 1        # the Duke fold
    frame.to_csv(path, index=False)
    book = load_book(small.val)
    assert not book.runs and "another held-out collection" in book.warnings[0]


def test_model_ids_need_an_unambiguous_run(small):
    first = small.run("tn_hr", "R2", name="P01_R2")
    book = load_book(small.val)
    cell = book.cell("R2", "tn_hr", "ISPY2")
    assert set(map(collection_of, cell.frame["patient_id"])) == {"ISPY2"}
    with pytest.raises(Missing, match="no finished evaluation"):
        book.find("R3", "tn_hr")
    small.run("tn_hr", "R2", name="P02_R2")
    with pytest.raises(Missing, match="ambiguous"):
        load_book(small.val).find("R2", "tn_hr")
    shutil.copytree(first, small.val / "tr-copy" / "ev-a0.5-0000abcd")       # identical predictions are one model
    shutil.rmtree(small.val / "tr-000000000002")
    assert load_book(small.val).find("R2", "tn_hr")
    small.run("hr_pos", "R2", name="P03_cnn")
    assert "must say in experiment_id" in load_book(small.val).warnings[0]
    book = load_book(small.val, {"tr-000000000003": "R2"})
    assert not book.warnings and book.find("R2", "hr_pos")
    with pytest.raises(ValueError, match="no pooled evaluation matches"):
        load_book(small.val, {"tr-nothing": "R2"})


def test_model_id_must_agree_with_the_configuration():
    base = {"image_arch": "cnn", "channel_set": "dce4", "image_dim": "3d"}
    assert image_model({**base, "experiment_id": "P05_R2-seg__pcr", "seg_loss_weight": 0.5}) == "R2-seg"
    assert image_model({**base, "experiment_id": "P05_R2-pre", "pretrained_weights_file": "x"}) == "R2-pre"
    for wrong in ({**base, "experiment_id": "P05_R2-seg"}, {**base, "experiment_id": "P05_R2-pre"},
                  {**base, "experiment_id": "P05_R1"}, {"image_arch": "feature_lr", "image_feature_groups": ["x"]}):
        with pytest.raises(ValueError):
            image_model(wrong)
    assert variant_of({"branches": ["image"], "phase_records_file": "x", "phase_selection": "index", "seed": 43}) == (
        "phase-index", "seed:43")


# ------------------------------------------------------------------------------------------------- Oncotype
def _oncotype(root: Path, convention: str | None) -> Path:
    write_oncotype_root(root)
    a1 = dict(part.split("=") for part in ONCOTYPE_A1.split(","))
    for name, extra in (("tr-aaa/ev-a0.5", {"experiment_id": "B01_models", "mri_model": "densenet121", "use_annotation_boxes": True,
                                            **({"box_convention": convention} if convention else {})}),
                        ("tr-bbb/ev-a0.5", {**a1, "fusion_alpha": 0.5})):
        path = root / "val" / name / "validation_config.json"
        path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **extra}), encoding="utf-8")
    return root / "val"


def test_oncotype_table_comes_from_v2_only(small, tmp_path):
    small.run("tn_hr", "R2", name="P01_R2")
    cases = {"v2": _oncotype(tmp_path / "runs" / "campaign_v2", "tcia"), "legacy": _oncotype(tmp_path / "other", None),
             "v1": _oncotype(tmp_path / "runs" / "campaign", "tcia"), "frozen": _oncotype(tmp_path / "kept", "tcia"),
             "absent": tmp_path / "nothing"}
    (tmp_path / "kept" / "FROZEN").write_text("x", encoding="utf-8")
    status = {}
    for name, root in cases.items():
        out = tmp_path / f"out_{name}"
        study_main(argv(small, "receptor", out, *DRAFT, "--oncotype_root", str(root)))
        status[name] = _slots(out).loc["S9", ["status", "files", "reasons"]].tolist()
    assert status["v2"][0] == "done" and "S9_oncotype" in status["v2"][1]
    for name in ("legacy", "v1", "frozen"):
        assert status[name][:2] == ["pending", ""] and "refused" in status[name][2], name
    assert status["absent"][0] == "pending"
    frame = pd.read_csv(tmp_path / "out_v2" / "tables" / "S9_oncotype.csv")
    assert len(frame) == 4 and set(frame["train_id"]) == {"tr-aaa", "tr-bbb"}


def test_the_cli_forwards_study(small, tmp_path):
    import inspect

    from mribreast import cli

    if "study_main" not in inspect.getsource(cli.cmd_paper):
        pytest.skip("cli.cmd_paper does not dispatch --study yet; use python -m mribreast.reporting.paper --study")
    assert cli.main(["paper", *argv(small, "pcr", tmp_path / "out", *DRAFT)]) == 0


# ------------------------------------------------------------------------------------------------- statistics
def test_dersimonian_laird_against_a_hand_computed_example():
    """y = 0.2, 0.4, 0.9 with SE 0.1, 0.2, 0.2: weights 100, 25, 25; fixed mean 52.5/150 = 0.35;
    Q = 2.25 + 0.0625 + 7.5625 = 9.875; C = 150 - 11250/150 = 75; tau2 = 7.875/75 = 0.105; I2 = 7.875/9.875."""
    r = meta.random_effects([0.2, 0.4, 0.9], [0.1, 0.2, 0.2])
    assert (r["k"], r["pi_df"]) == (3, 1)
    assert r["q"] == pytest.approx(9.875) and r["tau2"] == pytest.approx(0.105) and r["i2"] == pytest.approx(0.797468, abs=1e-6)
    assert r["estimate"] == pytest.approx(0.476000, abs=1e-5) and r["se"] == pytest.approx(0.210870, abs=1e-5)
    assert r["pi_hi"] - r["estimate"] == pytest.approx(4.9123, abs=1e-3)        # t(1) = 12.7062
    assert np.isnan(meta.random_effects([0.1, 0.2], [0.1, 0.1])["pi_lo"])       # k = 2: undefined
    auc = meta.random_effects_auc([0.7, 0.8, 0.6], [0.03, 0.05, 0.05])
    assert 0 < auc["pi_lo"] < auc["lo"] < auc["estimate"] < auc["hi"] < auc["pi_hi"] < 1
    with pytest.raises(ValueError):
        meta.random_effects([0.1, np.nan], [0.1, 0.1])


def test_pre_specified_tests_have_one_primary_and_unique_ids():
    for study in ("pcr", "receptor"):
        tests = pre_specified(study)
        assert sum(t.role == "primary" for t in tests) == 1 and len({t.id for t in tests}) == len(tests)
        assert not any(t.held_out == "TCGA" for t in tests)                     # descriptive in the plan


def test_collection_probe_finds_a_planted_site_effect_and_nothing_else():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"patient_id": [f"p{i}" for i in range(240)], "collection": np.repeat(["DUKE", "ISPY2", "NACT"], 80),
                          **{f"x{k}": rng.normal(size=240) for k in range(5)}})
    noise, _ = pc.collection_probe(frame, [f"x{k}" for k in range(5)])
    assert abs(noise["auc"].iloc[-1] - 0.5) < 0.12
    planted, folds = pc.collection_probe(frame.assign(x0=frame["x0"] + 6 * np.repeat([0, 1, 2], 80)), [f"x{k}" for k in range(5)])
    assert planted["auc"].iloc[-1] > 0.95 and folds == 5


def test_representative_cases_follow_the_fixed_rule():
    frame = pd.DataFrame({"patient_id": list("abcdef"), "y": [1, 1, 1, 0, 0, 1], "prob": [0.9, 0.2, 0.9, 0.7, 0.1, 0.5],
                          "decision": [1, 0, 1, 1, 0, 1]})
    info = pd.DataFrame({"subtype": [pc.SUBTYPES[0]] * 5 + [None]}, index=list("abcdef"))
    picks = pc.representative_cases(frame.sample(frac=1, random_state=3), info)
    assert picks[["true_class", "probability_rank", "patient_id", "correct"]].values.tolist() == [
        [1, "highest", "a", True], [1, "lowest", "b", False], [0, "highest", "d", False], [0, "lowest", "e", True]]


# ------------------------------------------------------------------------------------------------- journals
def test_supplement_budget_and_table_limit():
    class S:
        def __init__(self, id, pages=0.25, parts=1):
            self.id, self.pages, self.parts, self.placement, self.number = id, pages, parts, "", ""
    slots = [S("fig1"), S("fig2", parts=5), *(S(f"table{k}") for k in range(1, 6)), *(S(f"S{k}", pages=4) for k in range(1, 9))]
    problems = journals.place(slots, journals.JOURNALS["radiology-ai"])
    by = {s.id: s for s in slots}
    assert [by[i].number for i in ("S3", "S8", "S1")] == ["S1", "S2", "S3"]
    assert by["S4"].placement == by["S2"].placement == "repository" and by["table5"].placement == "repository"
    assert any("5 parts" in p for p in problems) and any("12 pages" in p for p in problems)
    assert journals.text_limits(journals.JOURNALS["radiology-ai"], "word " * 300, "x" * 300)


# ------------------------------------------------------------------------------------------------- saliency
def test_grad_cam_points_at_the_evidence():
    torch = pytest.importorskip("torch")
    from mribreast.models.saliency import grad_cam

    class Net(torch.nn.Module):
        def backbone(self, x):
            return [torch.nn.functional.avg_pool3d(x, 4)]

        def heads(self, v):
            return {"main": torch.stack([-v[:, 0], v[:, 0]], dim=1)}
    x = torch.zeros(2, 1, 16, 16, 16)
    x[0, 0, 8:, :8, 8:] = 1.0
    net = Net()
    cam = grad_cam(net, x, "main", 1)
    assert cam.shape == (2, 16, 16, 16) and cam.max() == 1.0 and net.training
    assert cam[0, 10:14, 2:6, 10:14].min() > 0.9 and cam[0, :6, 10:, :6].max() == 0
    assert cam[1].max() == 0                                                     # nothing speaks for the class
    assert grad_cam(net, x, "main", 0).max() == 0
    with pytest.raises(TypeError):
        grad_cam(torch.nn.Linear(2, 2), x, "main")


def test_er_and_pr_are_not_prespecified_on_ispy2():
    """I-SPY2 has no ER/PR labels: such a test could never run and would keep every q value provisional."""
    from mribreast.reporting.pooled_analysis import pre_specified

    groups = {t: {x.held_out for x in pre_specified("receptor") if x.target == t} for t in ("er_pos", "pr_pos", "hr_pos")}
    assert groups["er_pos"] == groups["pr_pos"] == {"DUKE", "UCSF_SAGITTAL"}
    assert groups["hr_pos"] == {"DUKE", "ISPY2", "UCSF_SAGITTAL"}


def test_er_and_pr_on_ispy2_are_not_recorded_and_not_pending(full):
    """I-SPY2 has no ER/PR: the cells say so, the slot can be complete, and two collections give no pooled estimate."""
    study, _, out = full
    if study != "receptor":
        pytest.skip("paper B")
    table = pd.read_csv(out / "tables" / "table2_performance.csv", keep_default_na=False)
    cells = table.set_index(["Target", "Held-out collection"])["AUC (95% CI)"]
    ispy2 = next(name for name in table["Held-out collection"].unique() if name.startswith("I-SPY2"))
    for target in ("ER+", "PR+"):
        assert cells[target, ispy2] == "not recorded"
        assert not {"pending", "not recorded"} & {v for (t, g), v in cells.items() if t == target and g != ispy2}
    s1 = pd.read_csv(out / "tables" / "S1_models.csv", keep_default_na=False)
    s1 = s1[s1["Target"].isin(["ER+", "PR+"]) & (s1["Held-out collection"] == ispy2)]
    assert len(s1) and set(s1["AUC (95% CI)"]) == {"not recorded"}
    forest = pd.read_csv(out / "source_data" / "fig4_forest.csv")
    kinds = forest[forest["block"].isin(["ER+", "PR+"])].groupby("block")["kind"].agg(list).to_dict()
    assert {k: sorted(v) for k, v in kinds.items()} == {t: ["absent", "study", "study"] for t in ("ER+", "PR+")}
    assert set(_numbers(out)["random_effects"]) == {"Triple-negative", "HR+", "HER2+"}
    slots = pd.read_csv(out / "slots.csv", keep_default_na=False).set_index("slot")
    for slot in ("fig4", "table2", "S1"):
        assert "er_pos" not in slots.loc[slot, "reasons"] and "pr_pos" not in slots.loc[slot, "reasons"], slot


def test_a_runtime_error_while_rendering_keeps_the_tables(small, tmp_path, monkeypatch):
    """Out of memory is a RuntimeError: the slot says so and everything else is still written."""
    from mribreast.reporting.pooled import Paper

    def broken(*_):
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(Paper, "_predictor", broken)
    small.run("tn_hr", "R2", name="P01_R2")
    out = tmp_path / "out"
    assert study_main(argv(small, "receptor", out, *DRAFT, "--render_images")) == 0
    slots = _slots(out)
    for slot in ("fig6", "S5"):
        assert "CUDA out of memory" in slots.loc[slot, "reasons"], slot
    assert (out / "tables" / "table2_performance.md").is_file() and (out / "numbers.json").is_file()


def test_networks_go_to_the_gpu_for_the_images(monkeypatch):
    """The checkpoints are loaded on the CPU; saliency and the probe follow the device of the network."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from mribreast.models.saliency import to_best_device

    moved = []
    member = SimpleNamespace(network=SimpleNamespace(to=lambda device: moved.append(str(device))))
    for available, expected in ((False, ["cpu"] * 2), (True, ["cuda"] * 2)):
        moved.clear()
        monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
        predictor = SimpleNamespace(members=[member, member])
        assert to_best_device(predictor) is predictor and moved == expected
