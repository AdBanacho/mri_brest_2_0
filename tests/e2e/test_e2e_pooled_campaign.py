"""Shipped configs/pooled run files, trained and validated through the CLI on the synthetic pooled world.

Only locations and size are changed (paths, volume size, epochs, two seeds, CPU): split, heads, batch sampling, mask
policy, recalibration and inner fusion weight run exactly as configured."""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from mribreast import cli
from mribreast.config import schema
from mribreast.reporting.pooled_runs import load_book
from tests.pooled_world import write_world
from tests.slurm.bashenv import BASH, ROOT

pytestmark = [pytest.mark.slow, pytest.mark.skipif(BASH is None, reason="bash (>= 4.3) not available")]
POOLED = ROOT / "configs" / "pooled"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return write_world(tmp_path_factory.mktemp("pooled_campaign"), n_duke=40, n_external=24)


def _run(world, tmp_path: Path, name: str, task: int = 0, **small: str) -> Path:
    proc = subprocess.run([BASH, (ROOT / "run_experiment.slurm").as_posix(), "--validate", "--local", "--dry-run",
                           "--task-index", str(task), "--config", (POOLED / f"{name}.conf").as_posix()], cwd=ROOT,
                          env=dict(os.environ, POOLED_GATE_DECISION="/nonexistent"), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    line = next(ln for ln in proc.stdout.splitlines() if " -m mribreast " in ln)
    argv = shlex.split(line[line.index("-m mribreast"):])[3:]
    cfg = schema.resolve("validate", vars(schema.build_parser("validate").parse_args(argv)))
    for key, value in list(cfg.items()):       # every configured input -> the same input of the synthetic world
        if schema.FIELDS[key].section == "path" and value and key.endswith("_file"):
            cfg[key] = world.get(key) or world["base"].get(key) or ""
    cfg.update(prepared_root=str(tmp_path / "prep"), checkpoint_root=str(tmp_path / "ckpt"), logs_root=str(tmp_path / "logs"),
               validation_root=str(tmp_path / "val"), imaging_features_file="", annotation_boxes_file="", image_root="")
    overrides = {"num_workers": "0", "validate_num_workers": "0", "epoch": "2",
                 "trainer_extra_json": '{"enable_progress_bar": false, "accelerator": "cpu"}', **small}
    for stage in ("train", "validate"):
        args = []
        for f in schema.fields_for_stage(stage):
            value = overrides.get(f.key, schema.format_value(f, cfg[f.key]))
            args += [f"--{f.key}", str(value)] if f.key in cfg else []
        assert cli.main([stage, *args]) == 0
    return next(p for p in (tmp_path / "val").glob("tr-*/ev-*")
                if json.loads((p / "validation_config.json").read_text())["experiment_id"] == name)


def test_primary_runs_train_evaluate_and_are_found_by_the_report(world, tmp_path):
    tiny = {"target_size": "32 32 32", "ensemble_seeds": "2"}
    out = _run(world, tmp_path, "P01_R2__pcr", **tiny)
    members = pd.read_csv(out / "predictions_members.csv")
    assert set(members["branch"]) == {"image", "fusion"} and members["seed"].nunique() == 2
    assert (out / "recalibration_parameters.csv").is_file()
    _run(world, tmp_path, "P03_R1__targets")
    _run(world, tmp_path, "S03_R2-2D__pcr", target_size_2d="32 32", ensemble_seeds="2")
    book = load_book(tmp_path / "val")
    assert not book.warnings
    for model in ("F", "R2", "T0", "R1", "R2-2D"):
        assert book.find(model, "pcr_pooled")


def test_gate_run_is_read_by_the_gate_tool(world, tmp_path):
    _run(world, tmp_path, "G01_R2-scratch__init", target_size="32 32 32")
    spec = importlib.util.spec_from_file_location("pooled_gates", POOLED / "gates.py")
    gates = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gates)
    decision = gates.decide(tmp_path / "val")
    run = decision["runs"]["G01_R2-scratch__init"]
    assert len(run["fold_aucs"]) == 5 and decision["g_init"] == decision["g_hr"] == "pending"
    history = next((tmp_path / "ckpt").glob("tr-*/fold_1/image/**/history.csv"))
    assert "train_loss" in pd.read_csv(history).columns          # what the G-R3 rule reads
