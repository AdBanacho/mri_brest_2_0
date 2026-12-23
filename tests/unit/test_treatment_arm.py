"""I-SPY2 treatment arm (reporting/treatment_arm.py): T0+arm against T0, patient-grouped, arms and gaps handled by rule."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mribreast.reporting import treatment_arm as ta


@pytest.fixture()
def table(tmp_path):
    rng = np.random.default_rng(1)
    n = 400
    arm = rng.choice(["Control", "A", "B", "rare"], n, p=[0.4, 0.3, 0.26, 0.04]).astype(object)
    hr, her2 = rng.integers(0, 2, n), rng.integers(0, 2, n)
    risk = 0.15 + 0.15 * (hr == 0) + 0.45 * (arm == "A")
    frame = pd.DataFrame({"Patient_ID": [str(100000 + i) for i in range(n)], "Arm": arm, "HR": hr, "HER2": her2, "MP": 0,
                          "pCR": (rng.random(n) < risk).astype(int), "Age_at_Screening": rng.integers(25, 80, n)})
    frame.loc[5, "Arm"] = None
    frame.loc[6, "Age_at_Screening"] = np.nan
    frame.loc[7, "pCR"] = np.nan

    def write(change=lambda f: f):
        path = tmp_path / "clinical.csv"
        change(frame.copy()).to_csv(path, index=False)
        return path
    return write


def test_an_informative_arm_raises_the_auc_and_a_shuffled_one_does_not(table):
    r = ta.analyse(table())
    assert r["n"] == 399 and r["excluded"]["pCR missing"] == 1 and r["missing_arm"] == 1
    assert r["difference"]["estimate"] > 0.05 and r["difference"]["lo"] > 0
    assert r["difference"]["estimate"] == pytest.approx(r["models"]["T0+arm"]["auc"] - r["models"]["T0"]["auc"])
    shuffled = ta.analyse(table(lambda f: f.assign(Arm=f["Arm"].sample(frac=1, random_state=0).to_numpy())))
    assert abs(shuffled["difference"]["estimate"]) < 0.04
    assert shuffled["models"]["T0"] == r["models"]["T0"]                 # the baseline never sees the arm


def test_arm_levels_come_from_the_fit_rows_only():
    fit = pd.Series(["Control"] * 40 + ["A"] * 30 + ["B"] * 29)
    levels = ta.arm_levels(fit, 30)
    assert levels == ["A", "Control", ta.SMALL]
    held = pd.Series(["A", "B", "never seen", None])
    assert ta.arm_matrix(held, levels).tolist() == [[1, 0, 0], [0, 0, 1], [0, 0, 1], [0, 0, 0]]
    assert ta.arm_levels(pd.concat([fit, pd.Series([None])]), 30)[-1] == ta.NOT_RECORDED


def test_every_patient_is_predicted_once_by_models_that_did_not_see_it(table, monkeypatch):
    from mribreast.tabular.models import GroupedCVLogisticRegression as Model

    seen, fit = [], Model.fit
    monkeypatch.setattr(Model, "fit", lambda self, X, y, **kw: (seen.append(set(kw["groups"])), fit(self, X, y, **kw))[1])
    frame = ta.read_arms(table()).dropna(subset=["pcr"]).reset_index(drop=True)
    pred, _ = ta.cross_validate(frame)
    assert pred[["T0", "T0+arm"]].notna().all().all() and len(seen) == 10
    for k in range(1, 6):
        held = set(pred.loc[pred["fold"] == k, "patient_id"])
        assert held and not held & seen[2 * k - 2] and seen[2 * k - 2] == seen[2 * k - 1]
    with pytest.raises(ValueError, match="one row per patient"):
        ta.cross_validate(pd.concat([frame, frame.iloc[:1]]))


def test_the_patients_and_labels_of_the_main_model_are_checked(table):
    path = table()
    frame = ta.read_arms(path).dropna(subset=["pcr"])
    labels = dict(zip(frame["patient_id"][:200], frame["pcr"][:200].astype(int)))
    assert ta.analyse(path, labels)["n"] == 200
    first = next(iter(labels))
    with pytest.raises(ValueError, match="another pCR label"):
        ta.analyse(path, {**labels, first: 1 - labels[first]})
    with pytest.raises(ValueError, match="not in"):
        ta.analyse(path, {**labels, "ISPY2_999999": 1})
