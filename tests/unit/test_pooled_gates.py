"""configs/pooled/gates.py: decision rules and the refusal of anything that is not a gate run."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys

import pytest

from tests.slurm.bashenv import ROOT

spec = importlib.util.spec_from_file_location("pooled_gates", ROOT / "configs" / "pooled" / "gates.py")
gates = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gates)


def write(root, name, auc, train_id, patients=("Breast_MRI_001", "ISPY1_1001", "NACT_01"), manifest=None, **config):
    path = root / "val" / train_id / "ev-1"
    path.mkdir(parents=True)
    cfg = {"experiment_id": name, "cohort_profile": "pooled", "target": "hr_pos", "split_scheme": "per_run",
           "num_folds": 5, "ensemble_seeds": 1, "report_unit": "patient", "seed": 42, "loco_train_groups": [],
           "collection_filter": ["DUKE", "UCSF_SAGITTAL"], "lr": 1e-4,
           "pretrained_weights_file": "w.pth" if name == gates.PRETRAINED else "", **config}
    (path / "validation_config.json").write_text(json.dumps(cfg))
    (path / "evaluation_manifest.json").write_text(json.dumps({"split_hash": "s", "cohort_fingerprint": "c", **(manifest or {})}))
    for file, rows in (("predictions_validation.csv", [{"patient_id": p} for p in patients]),
                       ("validation_metrics.csv", [{"fold": k, "image_auc_roc": auc + d} for k, d in
                                                   enumerate((-0.02, -0.01, 0, 0.01, 0.02), 1)])):
        with (path / file).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (path / "COMPLETE").touch()
    return root / "val"


@pytest.mark.parametrize("scratch, pretrained, init, hr", [
    (0.65, 0.655, "scratch", "pass"),      # |difference| < 0.01 -> DenseNet121
    (0.65, 0.66, "pretrained", "pass"), (0.65, 0.70, "pretrained", "pass"), (0.70, 0.65, "scratch", "pass"),
    (0.55, 0.58, "pretrained", "fail"), (0.595, 0.60, "scratch", "fail")])
def test_initialisation_and_hr_rules(tmp_path, scratch, pretrained, init, hr):
    write(tmp_path, gates.SCRATCH, scratch, "tr-1")
    decision = gates.decide(tmp_path / "val")
    assert decision["g_init"] == "pending" and decision["r2_init"] == ""       # one run decides nothing
    decision = gates.decide(write(tmp_path, gates.PRETRAINED, pretrained, "tr-2"))
    assert (decision["r2_init"], decision["g_hr"], decision["g_init"]) == (init, hr, "done")


@pytest.mark.parametrize("change, message", [
    ({"target": "pcr_pooled"}, "not the gate setting"), ({"split_scheme": "leave_collection_out"}, "not the gate setting"),
    ({"collection_filter": ["DUKE", "ISPY2"]}, "not the gate setting"), ({"experiment_id": "P02_R2__tn"}, "not a gate run"),
    ({"patients": ("Breast_MRI_001", "ISPY2_100001")}, "other collections")])
def test_other_results_are_refused(tmp_path, change, message):
    with pytest.raises(gates.GateError, match=message):
        gates.decide(write(tmp_path, gates.SCRATCH, 0.7, "tr-1", **change))


def test_runs_must_be_comparable(tmp_path):
    write(tmp_path, gates.SCRATCH, 0.7, "tr-1")
    with pytest.raises(gates.GateError, match="lr"):
        gates.decide(write(tmp_path, gates.PRETRAINED, 0.7, "tr-2", lr=1e-3))
    with pytest.raises(gates.GateError, match="two evaluations"):
        gates.decide(write(tmp_path, gates.SCRATCH, 0.7, "tr-3"))


def test_different_folds_are_refused(tmp_path):
    write(tmp_path, gates.SCRATCH, 0.7, "tr-1")
    with pytest.raises(gates.GateError, match="split_hash"):
        gates.decide(write(tmp_path, gates.PRETRAINED, 0.7, "tr-2", manifest={"split_hash": "other"}))


@pytest.mark.parametrize("last, auc, state", [(0.4, 0.6, "pass"), (0.8, 0.6, "fail"), ("nan", 0.6, "fail"), (0.4, 0.5, "fail")])
def test_pilot(tmp_path, last, auc, state):
    val = write(tmp_path, gates.PILOT, auc, "tr-9")
    for k in range(1, 6):
        fold = tmp_path / "ckpt" / "tr-9" / f"fold_{k}" / "image"
        fold.mkdir(parents=True)
        (fold / "history.csv").write_text(f"epoch,train_loss\n0,0.7\n1,{last}\n")
    assert gates.decide(val, tmp_path / "ckpt")["g_r3"] == state


def test_a_decision_is_never_changed_silently_and_bash_can_read_it(tmp_path, capsys):
    write(tmp_path, gates.SCRATCH, 0.7, "tr-1")
    val, out = write(tmp_path, gates.PRETRAINED, 0.7, "tr-2"), tmp_path / "decision.json"
    argv = ["--validation_root", str(val), "--out", str(out)]
    assert gates.main(argv) == 0 and '\n  "r2_init": "scratch",\n' in out.read_text()      # guard.sh reads this line
    out.write_text(out.read_text().replace('"scratch"', '"pretrained"'))
    assert gates.main(argv) == 2 and "already says" in capsys.readouterr().err
    assert '"pretrained"' in out.read_text()


def test_standard_library_only():
    text = (ROOT / "configs" / "pooled" / "gates.py").read_text(encoding="utf-8")
    modules = {line.split()[1].split(".")[0] for line in text.splitlines() if line.startswith(("import ", "from "))}
    assert modules <= set(sys.stdlib_module_names)
