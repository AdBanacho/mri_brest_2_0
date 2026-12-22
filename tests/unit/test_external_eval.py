"""External check (validate --external_cohort_file): protocol with fake branches, ids, summarize/paper separation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from mribreast.artifacts import is_complete, read_json
from mribreast.config import schema
from mribreast.contracts import PATIENT_ID, STUDY_ID, CohortTable
from mribreast.data.external import ExternalCohortSource, external_layout
from mribreast.protocol.external import run_external_evaluation
from mribreast.protocol.train import run_training
from mribreast.protocol.validate import run_validation
from mribreast.reporting.external import collect_external, surrogate_analyses
from mribreast.reporting.summarize import summarize
from mribreast.synthetic.external import write_external_cohort
from tests.fakes import make_cfg, make_fake_cohort, make_trainers

FPS = {"clinical_features_file": "sha256:clinical", "metadata_file": "sha256:meta"}
EXT_FPS = {"cohort_file": "sha256:a", "images": "sha256:b"}


def _external(tmp_path, cohort, **kwargs) -> CohortTable:
    info = write_external_cohort(tmp_path / "external", dataset="tcga_breast", n_patients=14, phases=4,
                                 shape=(6, 6, 3), short_phase_patients=(1,),
                                 duke_patient_ids=[cohort.frame[PATIENT_ID].iloc[0]], **kwargs)
    table = ExternalCohortSource(info["cohort_file"]).load(make_cfg("validate", phase_count=3))
    # the fake image branch scores a column: make it follow the latent risk (rs_research) as a real model would
    rs = table.frame["rs_research"].to_numpy(dtype=float)
    table.frame["signal_image"] = (rs - rs.mean()) / rs.std()
    return table


@pytest.fixture(scope="module")
def duke_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ext")
    cohort = make_fake_cohort(40)
    trainers = make_trainers(("image", "tabular"))
    run_training(make_cfg("train"), cohort, trainers, checkpoint_root=tmp / "ck", input_fingerprints=FPS)
    duke_eval = run_validation(make_cfg("validate"), cohort, trainers, checkpoint_root=tmp / "ck",
                               validation_root=tmp / "val", input_fingerprints=FPS)
    external = _external(tmp, cohort)
    geometry = pd.DataFrame({STUDY_ID: [external.frame[STUDY_ID].iloc[2]], "action": ["exclude"],
                             "reason": ["orientation_mismatch"]})
    calls_before = len(trainers["image"].calls)
    cfg = make_cfg("validate", external_cohort_file=str(tmp / "external" / "tcga_breast" / "cohort.csv"))
    out = run_external_evaluation(cfg, cohort, external, trainers["image"], checkpoint_root=tmp / "ck",
                                  validation_root=tmp / "val", input_fingerprints=FPS, external_fingerprints=EXT_FPS,
                                  dataset="tcga_breast", geometry=geometry)
    assert len(trainers["image"].calls) == calls_before          # nothing refitted
    return {"tmp": tmp, "cohort": cohort, "trainers": trainers, "external": external, "out": out, "cfg": cfg,
            "duke_eval": duke_eval, "geometry": geometry}


def test_layout_ids_and_manifest(duke_run):
    out, cfg = duke_run["out"], duke_run["cfg"]
    tid = out.parent.name
    assert out.parent == duke_run["duke_eval"].parent                  # <validation_root>/<train_id>/
    assert out.name == schema.external_eval_id(cfg, EXT_FPS, "tcga_breast") and out.name.startswith("ext-tcga_breast-")
    assert is_complete(out)
    names = {p.name for p in out.iterdir()}
    assert {"evaluation_manifest.json", "validation_config.json", "external_predictions.csv", "external_metrics.csv",
            "external_cohort_audit.csv", "external_geometry_audit.csv", "external_report.md", "COMPLETE"} <= names
    assert "validation_metrics.csv" not in names                       # never picked up as a Duke CV evaluation
    manifest = read_json(out / "evaluation_manifest.json")
    assert manifest["evaluation_kind"] == "external" and manifest["train_id"] == tid
    assert manifest["branches_evaluated"] == ["image"]
    assert manifest["branches_not_transferred"] == ["tabular", "fusion"]
    assert manifest["thresholds_source"].startswith(f"Duke evaluation {tid}/{duke_run['duke_eval'].name}")
    assert "not a validation of Oncotype" in manifest["surrogate_note"]
    duke_thresholds = read_json(duke_run["duke_eval"] / "decision_thresholds.json")["folds"]
    assert manifest["thresholds"] == {k: v["image"] for k, v in duke_thresholds.items()}


def test_exclusions_are_audited(duke_run):
    out, external = duke_run["out"], duke_run["external"]
    audit = pd.read_csv(out / "external_cohort_audit.csv", dtype=str, keep_default_na=False).set_index(STUDY_ID)
    overlap = external.frame[STUDY_ID].iloc[-1]          # reuses a Duke training patient id
    assert audit.loc[overlap, "reason"] == "overlaps_duke_training:patient_id"
    assert audit.loc[external.frame[STUDY_ID].iloc[2], "reason"] == "orientation_mismatch"
    assert (audit["reason"] == "insufficient_phases").sum() == 1
    manifest = read_json(out / "evaluation_manifest.json")
    assert manifest["excluded_by_reason"] == {"overlaps_duke_training": 1, "orientation_mismatch": 1,
                                              "insufficient_phases": 1}
    assert manifest["candidate_studies"] == 14 and manifest["evaluated_studies"] == 11
    predicted = set(pd.read_csv(out / "external_predictions.csv", dtype={STUDY_ID: str})[STUDY_ID])
    assert overlap not in predicted and len(predicted) == 11


def test_fold_predictions_ensemble_and_decisions(duke_run):
    out = duke_run["out"]
    pred = pd.read_csv(out / "external_predictions.csv", dtype={STUDY_ID: str, PATIENT_ID: str})
    assert set(pred["model"]) == {"fold_1", "fold_2", "fold_3", "ensemble"}
    assert (pred["branch"] == "image").all()
    assert {"rs_research", "hr_pos", "subtype", "grade", "collection", "manufacturer"} <= set(pred.columns)
    folds = pred[pred["model"] != "ensemble"].groupby(STUDY_ID)[["prob_0", "prob_1"]].mean()
    ens = pred[pred["model"] == "ensemble"].set_index(STUDY_ID)[["prob_0", "prob_1"]]
    np.testing.assert_allclose(ens.loc[folds.index].to_numpy(), folds.to_numpy(), atol=1e-12)
    thresholds = read_json(out / "evaluation_manifest.json")["thresholds"]
    for fold in (1, 2, 3):
        part = pred[pred["model"] == f"fold_{fold}"]
        assert np.allclose(part["threshold"], thresholds[str(fold)])
        assert (part["decision"] == (part["prob_1"] >= thresholds[str(fold)]).astype(int)).all()
    ensemble = pred[pred["model"] == "ensemble"]
    assert np.allclose(ensemble["threshold"], np.mean(list(thresholds.values())))


def test_surrogate_metrics(duke_run):
    metrics = pd.read_csv(duke_run["out"] / "external_metrics.csv")
    ens = {(r["surrogate"], r["analysis"]): r for r in metrics[metrics["model"] == "ensemble"].to_dict("records")
           if r["analysis"] != "mean_score"}
    assert ens[("rs_research", "spearman")]["estimate"] > 0.5           # the fake score follows rs_research
    assert ens[("rs_research", "auc")]["estimate"] > 0.8
    assert ens[("hr_pos", "auc")]["estimate"] < 0.5                     # higher score in HR-negative studies
    assert ("subtype", "kruskal_wallis") in ens and ("decision", "positive_rate") in ens
    assert ens[("rs_research", "auc")]["definition"].endswith("(median)")
    assert set(metrics["model"]) == {"fold_1", "fold_2", "fold_3", "ensemble"}


def test_rerun_is_idempotent_and_external_settings_change_the_id(duke_run):
    d = duke_run
    again = run_external_evaluation(d["cfg"], d["cohort"], d["external"], d["trainers"]["image"],
                                    checkpoint_root=d["tmp"] / "ck", validation_root=d["tmp"] / "val",
                                    input_fingerprints=FPS, external_fingerprints=EXT_FPS, dataset="tcga_breast",
                                    geometry=d["geometry"])
    assert again == d["out"]
    fixed = make_cfg("validate", external_cohort_file=d["cfg"]["external_cohort_file"], external_rs_cutoff="16")
    assert schema.external_eval_id(fixed, EXT_FPS, "tcga_breast") != d["out"].name
    assert schema.external_eval_id(d["cfg"], {**EXT_FPS, "cohort_file": "sha256:z"}, "tcga_breast") != d["out"].name
    # alpha does not change the external check (image branch only); the Duke eval id ignores the external keys
    alpha = make_cfg("validate", external_cohort_file=d["cfg"]["external_cohort_file"], fusion_alpha=1.0)
    assert schema.external_eval_id(alpha, EXT_FPS, "tcga_breast") == d["out"].name
    assert schema.eval_id(d["cfg"]) == schema.eval_id(make_cfg("validate")) == d["duke_eval"].name


def test_needs_a_complete_duke_evaluation_first(tmp_path):
    cohort = make_fake_cohort(30)
    trainers = make_trainers(("image",))
    run_training(make_cfg("train", branches="image"), cohort, trainers, checkpoint_root=tmp_path / "ck",
                 input_fingerprints=FPS)
    external = _external(tmp_path, cohort)
    cfg = make_cfg("validate", branches="image", external_cohort_file=str(tmp_path / "x" / "cohort.csv"))
    with pytest.raises(FileNotFoundError, match="run validate without external_cohort_file first"):
        run_external_evaluation(cfg, cohort, external, trainers["image"], checkpoint_root=tmp_path / "ck",
                                validation_root=tmp_path / "val", input_fingerprints=FPS,
                                external_fingerprints=EXT_FPS, dataset="x")
    with pytest.raises(FileNotFoundError, match="no training run"):
        run_external_evaluation(make_cfg("validate", branches="image", seed=7), cohort, external, trainers["image"],
                                checkpoint_root=tmp_path / "ck", validation_root=tmp_path / "val",
                                input_fingerprints=FPS, external_fingerprints=EXT_FPS, dataset="x")


def test_summarize_keeps_external_checks_out_of_the_ranking(duke_run, tmp_path):
    val = duke_run["tmp"] / "val"
    result = summarize(val, tmp_path / "summary", expected_folds=3, top_n=5, include_incomplete=False)
    assert result["discovered"] == 1 and all(not r.split("/")[1].startswith("ext-") for r in result["ranked_run_ids"])
    assert result["external_evaluations"] == [f"{duke_run['out'].parent.name}/{duke_run['out'].name}"]
    ranked = pd.read_csv(tmp_path / "summary" / "ranked_configurations.csv")
    assert not ranked["run_id"].str.contains("/ext-").any()
    external = pd.read_csv(tmp_path / "summary" / "external_evaluations.csv")
    assert set(external["dataset"]) == {"tcga_breast"} and set(external["model"]) >= {"ensemble"}
    report = (tmp_path / "summary" / "validation_report.md").read_text(encoding="utf-8")
    assert "## External checks (not ranked" in report
    assert len(collect_external(val)) == len(pd.read_csv(duke_run["out"] / "external_metrics.csv"))


def test_paper_writes_an_external_check_table(duke_run, tmp_path):
    from mribreast.reporting.paper import paper

    val = duke_run["tmp"] / "val"
    ref = f"{duke_run['duke_eval'].parent.name}/{duke_run['duke_eval'].name}"
    result = paper(val, tmp_path / "paper", reference=ref, n_boot=100, formats=["png"])
    table = pd.read_csv(tmp_path / "paper" / "tables" / "tableS_external_check.csv")
    assert set(table["External cohort"]) == {"tcga_breast"}
    assert {"AUC", "Spearman rho"} <= set(table["Analysis"])
    numbers = json.loads((tmp_path / "paper" / "numbers.json").read_text(encoding="utf-8"))
    assert numbers["external_check"] and result["main_runs"] == [ref]
    assert "Not part of the Duke cross-validated" in (tmp_path / "paper" / "tables" /
                                                      "tableS_external_check.md").read_text(encoding="utf-8")
    assert set(table["Role"]) == {"pre-specified reference"}
    assert "figS4_external_check" in result["figures"]
    assert (tmp_path / "paper" / "figures" / "figS4_external_check.png").is_file()
    assert "Fig. S4 External check" in (tmp_path / "paper" / "paper_report.md").read_text(encoding="utf-8")


def test_external_check_roles_and_figure_rows(duke_run):
    from mribreast.reporting.paper import external_forest_rows, external_role

    assert external_role("tr-a", "tr-a", ["tr-a"]) == "pre-specified reference"
    assert external_role("tr-b", "tr-a", ["tr-a", "tr-b"]) == "main analysis"
    assert external_role("tr-c", "tr-a", ["tr-a"]) == "exploratory"   # e.g. B11 checked after the v1 results
    external = collect_external(duke_run["tmp"] / "val")
    rows = external_forest_rows(external, {}, None)
    auc = external[(external["model"] == "ensemble") & (external["analysis"] == "auc")]
    assert len(rows) == int(np.isfinite(auc["estimate"].astype(float)).sum()) > 0
    assert all(r["label"].startswith("TCGA: ") and r["lo"] <= r["estimate"] <= r["hi"] for r in rows)
    assert {"TCGA: HR positive", "TCGA: HER2 positive"} <= {r["label"] for r in rows}
    assert any(r["label"].startswith("TCGA: research RS > ") for r in rows)
    assert external_forest_rows(external.iloc[0:0], {}, None) == []


def test_surrogate_analyses_edge_cases():
    units = pd.DataFrame({"score": [0.1, 0.2, 0.3, 0.4], "hr_pos": [1, 1, 1, 1], "rs_research": [5, 10, 20, 30],
                          "collection": ["A", "A", "B", "B"]})
    out = {(r["surrogate"], r["analysis"]): r for r in surrogate_analyses(units, rs_cutoff=12.0).to_dict("records")
           if r["analysis"] != "mean_score"}
    assert out[("hr_pos", "auc")]["note"] == "one class only"
    assert out[("rs_research", "auc")]["cutoff"] == 12.0
    assert out[("rs_research", "spearman")]["estimate"] == pytest.approx(1.0)
    assert ("collection", "kruskal_wallis") in out
    assert surrogate_analyses(pd.DataFrame({"score": [0.5]})).empty
