"""Independent leakage checks of task P7b: evaluating the heads of one training, and the I-SPY2 treatment arm."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mribreast.contracts import LABEL, PATIENT_ID
from mribreast.protocol import validate
from tests.unit.test_pooled_heads import SCHEMES, evaluate, trained, world  # noqa: F401 - fixtures

SRC = Path(validate.__file__).resolve().parents[1]


@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_held_out_labels_change_no_fitted_quantity(world, trained, scheme, monkeypatch):  # noqa: F811
    """Flip every held-out label of the evaluated head: the partner model, thresholds, recalibration, fusion weight and all
    probabilities must stay bit-identical; only the metrics may move."""
    trained(scheme)
    honest = evaluate(world, scheme, "hr_pos", root="honest")
    real = validate.head_fold

    def flipped(*args, **kwargs):
        fold = real(*args, **kwargs)
        return dataclasses.replace(fold, outer=fold.outer.assign(**{LABEL: 1 - fold.outer[LABEL]}))
    monkeypatch.setattr(validate, "head_fold", flipped)
    other = evaluate(world, scheme, "hr_pos", root="flipped")

    def read(folder, name):
        return pd.read_csv(folder / name, dtype={PATIENT_ID: str}, float_precision="round_trip")
    a, b = read(honest, "predictions_validation.csv"), read(other, "predictions_validation.csv")
    assert (a["label"] == 1 - b["label"]).all()
    pd.testing.assert_frame_equal(a.drop(columns="label"), b.drop(columns="label"))
    pd.testing.assert_frame_equal(read(honest, "predictions_calibration.csv"), read(other, "predictions_calibration.csv"))


def test_the_treatment_arm_reaches_no_model_input():
    """The policy allows no column named after the arm for any target, time or profile, and only the side analysis and the
    importer mention it."""
    import json

    policy = json.loads((SRC / "data" / "allowed_predictors_v2.json").read_text(encoding="utf-8"))
    for names in ("allowed_predictors_v1.json", "allowed_predictors_v2.json"):
        text = (SRC / "data" / names).read_text(encoding="utf-8")
        assert not re.search(r'"[a-z_]*(?:^|_|")(?:arm|treatment)(?:_|")', text)
    groups = [g for time in policy["prediction_times"].values() for g in time.values()]
    for column in ("arm", "treatment_arm", "assigned_treatment"):
        assert not any(column in g.get("columns", []) or any(column.startswith(p) for p in g.get("prefixes", [])) for g in groups)
    users = {p.relative_to(SRC).as_posix() for p in SRC.rglob("*.py")
             if re.search(r"""["']arm["']|treatment_arm""", p.read_text(encoding="utf-8"))}
    assert users <= {"reporting/treatment_arm.py", "reporting/pooled.py", "prepare/ispy2.py", "prepare/external.py"}, users
    assert "arm" not in {c for c in np.atleast_1d(list(__import__("mribreast.data.pooled", fromlist=["x"]).POOLED_PREDICTORS))}
