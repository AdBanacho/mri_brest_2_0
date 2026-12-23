"""What the pooled study concludes on synthetic cohorts with a known truth (:mod:`mribreast.synthetic.pooled`): a site
effect confounded with the prevalence, a pCR signal in one stratum only, a receptor signal, and nothing at all.

The models are the logistic ones on frozen features (seconds per run), trained and validated through the CLI and read
with the reporting code of the papers. Everything is seeded; the tolerances are at least two standard errors wide."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mribreast.reporting import stats
from mribreast.reporting.pooled_analysis import Analysis, Test
from mribreast.reporting.pooled_cohort import collection_probe, feature_table, load_characteristics
from mribreast.reporting.pooled_runs import load_book
from mribreast.synthetic.pooled import SIGNALS, write_world
from tests.e2e.test_e2e_pooled_contract import T0
from tests.e2e.test_e2e_pooled_models import _run
from tests.pooled_world import feature_overrides

GROUPS = ("DUKE", "ISPY2", "UCSF_SAGITTAL")
STRATA = ("HR+/HER2−", "HR+/HER2+", "HR−/HER2+", "HR−/HER2−")


def _world(tmp_path, signal, seed=0, n_duke=240, n_external=240):
    return write_world(tmp_path / f"world{seed}", n_duke=n_duke, n_external=n_external, seed=seed, images=False,
                       signals=SIGNALS[signal])


def _fit(world, root, groups="mricore", **overrides):
    return _run(world, root, **{**feature_overrides(world, "feature_lr", groups), "selection_split": "separate",
                                "report_unit": "patient", "recalibration": "platt", **overrides})


def _analysis(world, root, study="pcr"):
    book = load_book(root / "val")
    info, _ = load_characteristics({**world["base"], "phase_records_file": world["phase_records_file"]})
    return Analysis(study, book, info, n_boot=100)


def _aucs(analysis, model, target, subtype=None):
    return {g: analysis.metrics(analysis.cell(model, target, g), subtype)["auc"] for g in GROUPS}


def test_site_effect_alone_gives_no_loco_performance(tmp_path):
    """The features tell the collections apart and pCR prevalence differs between them, so mixed cross-validation looks
    predictive; on a held-out collection nothing is left."""
    world = _world(tmp_path, "site")
    _fit(world, tmp_path, target="pcr_pooled", experiment_id="P03_R1__pcr")
    analysis = _analysis(world, tmp_path)
    aucs = _aucs(analysis, "R1", "pcr_pooled")
    assert all(0.33 < a < 0.67 for a in aucs.values()), aucs
    assert np.mean(list(aucs.values())) == pytest.approx(0.5, abs=0.1), aucs

    features, columns = feature_table(world["pooled_mricore_file"], "mricore_")
    probe = collection_probe(features, columns)[0].set_index("Collection")["auc"]
    assert (probe.filter(regex="Duke|2").to_numpy() > 0.98).all() and len(probe.filter(regex="Duke|2")) == 2, probe.to_dict()

    mixed = _fit(world, tmp_path / "mixed", target="pcr_pooled", split_scheme="per_run", num_folds="5")
    p = pd.read_csv(mixed / "predictions_validation.csv").query("branch == 'image'")
    assert stats.auc(p["label"].to_numpy() == 1, p["probability_raw"].to_numpy()) > 0.6


def test_stratum_signal_is_found_in_that_stratum_only(tmp_path):
    world = _world(tmp_path, "stratum")
    _fit(world, tmp_path, target="pcr_pooled", experiment_id="P03_R1__pcr")
    analysis = _analysis(world, tmp_path)
    by_stratum = {s: analysis.metrics(analysis.cell("R1", "pcr_pooled", "ISPY2"), s)["auc"] for s in STRATA}
    assert by_stratum["HR−/HER2−"] > 0.8, by_stratum
    assert all(0.28 < by_stratum[s] < 0.72 for s in STRATA[:3]), by_stratum
    test = analysis._run(Test("t", "strata", "pcr_pooled", "ISPY2", "R1", subtype="HR−/HER2−"))
    assert test.status == "done" and test.p < 0.001


def test_no_signal_gives_no_significant_primary_result(tmp_path):
    """The two primary comparisons (image + T0 versus T0 on pCR; image versus 0.5 on triple-negative status), with the
    logistic models in place of R2, on four cohorts without any effect: at most one of the eight below 0.05."""
    p_values = {}
    for seed in range(4):
        root = tmp_path / str(seed)
        world = _world(root, "none", seed, n_duke=160, n_external=160)
        _fit(world, root, "radiomics_pooled", target="pcr_pooled", experiment_id="P05_RAD__pcr", **T0)
        _fit(world, root, target="tn_hr", experiment_id="P03_R1__tn")
        for study, test in (("pcr", Test("a", "primary", "pcr_pooled", "ISPY2", "RAD+T0", "T0")),
                            ("receptor", Test("b", "primary", "tn_hr", "ISPY2", "R1"))):
            done = _analysis(world, root, study)._run(test)
            assert done.status == "done", done.reason
            p_values[study, seed] = done.p
    assert sum(p < 0.05 for p in p_values.values()) <= 1, p_values
    assert min(p_values.values()) > 0.001, p_values


def test_receptor_signal_is_recovered_on_every_held_out_collection(tmp_path):
    world = _world(tmp_path, "receptor")
    for target in ("hr_pos", "tn_hr"):
        _fit(world, tmp_path, target=target, experiment_id=f"P03_R1__{target}")
    analysis = _analysis(world, tmp_path, "receptor")
    for target, floor in (("hr_pos", 0.8), ("tn_hr", 0.65)):
        aucs = _aucs(analysis, "R1", target)
        assert min(aucs.values()) > floor, (target, aucs)
    # and it is a receptor signal: her2 is not found
    _fit(world, tmp_path, target="her2_pos", experiment_id="P03_R1__her2")
    aucs = _aucs(_analysis(world, tmp_path, "receptor"), "R1", "her2_pos")
    assert np.mean(list(aucs.values())) == pytest.approx(0.5, abs=0.12), aucs


@pytest.mark.slow
def test_network_recovers_the_receptor_signal_from_images(tmp_path):
    """The dce4 network on lesion crops (planted enhancement difference), held-out collections of another plane/scale.

    The cohort must not be smaller: the checkpoint is the FIRST epoch with the best selection AUC, and with a handful of
    selection patients that is 1.0 after epoch 0 by luck, so an untrained network is kept. At lr 0.01 a fold collapsed."""
    world = write_world(tmp_path / "world", n_duke=80, n_external=48, images=True)
    out = _run(world, tmp_path, target="hr_pos", epoch="12", lr="0.003", batch_size="4", experiment_id="S01_R2__hr", selection_split="separate")
    p = pd.read_csv(out / "predictions_validation.csv").query("branch == 'image'")
    aucs = {f: stats.auc(g["label"].to_numpy() == 1, g["prob_1"].to_numpy()) for f, g in p.groupby("fold")}
    assert min(aucs.values()) > 0.75, aucs
