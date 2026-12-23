"""Review tests of task P5c: outer rows never reach a recalibration, an alpha or a threshold."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mribreast.contracts import COHORT_ROLE, LABEL, STUDY_ID
from mribreast.protocol import splits
from mribreast.protocol import validate as validate_module
from mribreast.protocol.recalibration import fit_platt
from mribreast.protocol.train import run_training
from mribreast.protocol.validate import RECALIBRATION_FILE, run_validation
from tests.fakes import make_trainers
from tests.unit.test_protocol_loco import _table, loco_cfg, make_pooled_frame


def _runs(tmp_path, monkeypatch, frame, scheme, **overrides):
    """Validate with every ``fit_platt`` call recorded as the number of rows it saw."""
    seen = []
    monkeypatch.setattr(validate_module, "fit_platt", lambda y, p: seen.append(len(y)) or fit_platt(y, p))
    trainers = make_trainers(noise=0.5)
    extra = {"fusion_alpha_selection": "inner", "recalibration": "platt"}
    train_cfg = {**loco_cfg(**overrides), "split_scheme": scheme}
    cfg = {**loco_cfg("validate", **overrides, **extra), "split_scheme": scheme}
    kw = dict(checkpoint_root=tmp_path / "c", input_fingerprints={})
    run_training(train_cfg, _table(frame), trainers, **kw)
    return run_validation(cfg, _table(frame), trainers, validation_root=tmp_path / "v", **kw), seen


@pytest.mark.parametrize("scheme, overrides", [("leave_collection_out", {"loco_train_groups": "DUKE"}),
                                               ("leave_collection_out", {"selection_split": "separate"}),
                                               ("final", {})])
def test_recalibration_sees_only_the_threshold_rows(tmp_path, monkeypatch, scheme, overrides):
    out, seen = _runs(tmp_path, monkeypatch, make_pooled_frame(seed=1), scheme, **overrides)
    plan = splits.load_split_plan(next((tmp_path / "c").glob("tr-*/split_manifest.csv")))
    role = "threshold" if overrides.get("selection_split") else "calibration"
    counts = [len(splits.role_rows(plan, f, (role,))) for f in splits.fold_numbers(plan) for _ in range(3)]
    params = pd.read_csv(out / RECALIBRATION_FILE)
    assert params["n"].tolist() == counts == seen
    outer = set(plan.loc[plan["role"] == "outer_eval", STUDY_ID]) if scheme == "final" else set()
    assert not outer & set(pd.read_csv(out / "predictions_calibration.csv", dtype=str)[STUDY_ID])


def test_corrupted_external_test_rows_change_nothing_that_is_fitted(tmp_path, monkeypatch):
    """Final model: wrong labels and shifted signals in the external test leave every fitted number unchanged."""
    frame = make_pooled_frame(seed=1)
    bad = frame.copy()
    external = bad[COHORT_ROLE] == "external_test"
    bad.loc[external, LABEL] = 1 - bad.loc[external, LABEL]
    bad.loc[external, ["signal_image", "signal_tabular"]] -= 5.0
    a, _ = _runs(tmp_path / "a", monkeypatch, frame, "final")
    b, _ = _runs(tmp_path / "b", monkeypatch, bad, "final")
    for name in (RECALIBRATION_FILE, "predictions_calibration.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(a / name), pd.read_csv(b / name))
    column = "fusion_alpha_selected"
    ma, mb = (pd.read_csv(d / "validation_metrics.csv") for d in (a, b))
    np.testing.assert_array_equal(ma[column], mb[column])
    assert (a / "decision_thresholds.json").read_text() == (b / "decision_thresholds.json").read_text()
