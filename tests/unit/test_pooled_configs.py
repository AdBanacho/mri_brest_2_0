"""configs/pooled: every argv of every run file passes the Python CLI, the reporting assigns each run the model its file
name says, the fixed settings are the same everywhere, and every run the papers expect has a configuration."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

from mribreast.config import schema
from mribreast.reporting.pooled_analysis import pre_specified
from mribreast.reporting.pooled_runs import fused_model, image_model, scheme_of, tabular_model, variant_of
from tests.slurm.bashenv import BASH, ROOT
from tests.unit.test_controller_cli_parity import split_argv

pytestmark = [pytest.mark.bash, pytest.mark.skipif(BASH is None, reason="bash (>= 4.3) not available")]

POOLED = ROOT / "configs" / "pooled"
RUNS = sorted(p.stem for p in POOLED.glob("[A-Z][0-9][0-9]_*.conf"))
INITS = ("scratch", "pretrained")
# Absolute on the platform that runs the test ("/weights/..." or "<drive>:/weights/..."): the CLI makes relative paths
# absolute, and "C:/..." is a relative path on Linux.
WEIGHTS = Path(ROOT.anchor, "weights", "resnet_18_23dataset.pth").as_posix()


@pytest.fixture(scope="session")
def resolved(tmp_path_factory):
    """``(run, init) -> [resolved validate configuration of every task]``; train and validate share every train key."""
    root = tmp_path_factory.mktemp("pooled_configs")
    for init in INITS:
        (root / f"{init}.json").write_text(json.dumps({"r2_init": init}, indent=2), encoding="utf-8")

    @lru_cache(maxsize=None)
    def load(run: str, init: str, stage: str = "validate") -> list[dict]:
        env = dict(os.environ, POOLED_GATE_DECISION=(root / f"{init}.json").as_posix(), MEDICALNET_WEIGHTS=WEIGHTS)
        proc = subprocess.run([BASH, (ROOT / "run_experiment.slurm").as_posix(), f"--{stage}", "--local", "--dry-run",
                               "--config", (POOLED / f"{run}.conf").as_posix()], cwd=ROOT, env=env, capture_output=True,
                              text=True, timeout=600)
        assert proc.returncode == 0, proc.stderr
        configs = []
        for line in proc.stdout.splitlines():
            if line.startswith("Local task "):
                name, emitted, tail = split_argv(shlex.split(line.split(": ", 1)[1]))
                assert name == stage and set(emitted) == {f.key for f in schema.fields_for_stage(stage)}
                configs.append(schema.resolve(stage, vars(schema.build_parser(stage).parse_args(tail))))
        assert configs
        return configs
    return load


def cells(cfg: dict) -> set[tuple]:
    """What reporting reads from one evaluation: (model, target, scheme, variant)."""
    models = [image_model(cfg)]
    if "tabular" in cfg["branches"]:
        models += [tabular_model(cfg), fused_model(models[0], tabular_model(cfg))]
    return {(m, schema.eval_target(cfg), scheme_of(cfg), variant_of(cfg)) for m in models}


@pytest.mark.parametrize("run", RUNS)
def test_argv_model_id_and_fixed_settings(resolved, run):
    named = re.match(r"[A-Z]\d\d_(.+?)__", run).group(1)
    follows_gate = named in ("R2", "R2-seg", "R2-other")
    for init in INITS if follows_gate else INITS[:1]:
        for cfg in resolved(run, init):
            expected = named if named != "R2-other" else {"scratch": "R2-pre", "pretrained": "R2-scratch"}[init]
            assert image_model(cfg) == expected and cfg["experiment_id"] == run.replace("R2-other", expected)
            assert cfg["cohort_profile"] == "pooled" and cfg["report_unit"] == "patient"
            assert cfg["selection_split"] == "separate" and cfg["phase_records_file"]
            assert cfg["recalibration"] == "platt"         # a four-class head turns it off itself (schema.recalibrates)
            assert schema.recalibrates(cfg) == (schema.eval_target(cfg) != "subtype4_hr")
            # equal inner AUC keeps the lower inner loss; frozen features + LR select no checkpoint
            assert cfg["checkpoint_tie_break"] == ("earliest" if cfg["image_arch"] == "feature_lr" else "val_loss")
            assert cfg["ensemble_seeds"] == (1 if run[0] == "G" or cfg["image_arch"] == "feature_lr" else 5)
            assert bool(cfg["tcga_cohort_file"]) == run.startswith("F") == (cfg["split_scheme"] == "final")
            gates = "gates" in Path(cfg["validation_root"]).parts
            assert gates == run.startswith("G") == ("gates" in Path(cfg["checkpoint_root"]).parts)
            if named not in ("R2", "R2-seg", "R2-other", "R2-scratch", "R2-pre"):
                continue
            pretrained = expected == "R2-pre" or (expected in ("R2", "R2-seg") and init == "pretrained")
            assert (cfg["mri_model"], cfg["pretrained_weights_file"]) == (
                ("resnet18", WEIGHTS) if pretrained else ("densenet121", ""))
            assert (cfg["channel_set"], cfg["target_size"], cfg["crop_spacing"], cfg["mask_kind"]) == (
                "dce4", (96, 96, 96), 1.0, "mixed")
            assert (cfg["optimizer"], cfg["lr"], cfg["epoch"], cfg["batch_size"], cfg["augmentation"]) == (
                "adamw", 1e-4, 30, 8, "light")
            assert cfg["batch_sampling"] == "balanced_group"


def test_train_and_validate_argv_agree_on_the_training(resolved):
    for run in ("P01_R2__pcr", "P04_R1__single", "O23_R3__pcr"):
        train, val = resolved(run, "scratch", "train"), resolved(run, "scratch")
        assert [schema.train_identity(c) for c in train] == [schema.train_identity(c) for c in val]


def test_heads_are_evaluated_from_the_tn_run_and_pcr_keeps_its_own(resolved):
    trainings = {}
    for run in RUNS:
        for cfg in resolved(run, "scratch"):
            head = schema.eval_target(cfg)
            if head != cfg["target"]:
                assert cfg["target"] == "tn_hr" and head in cfg["multitask_targets"] and head not in ("pcr_pooled", "tn_hr")
                trainings.setdefault(run, set()).add(head)
    receptors = {"hr_pos", "her2_pos", "er_pos", "pr_pos"}
    assert trainings == {"P02_R2__tn": receptors | {"subtype4_hr"}, "F01_R2__tcga_tn": receptors | {"subtype4_hr"},
                         "S04_R2-2D__tn": receptors, "O14_R2__duke_tn": receptors | {"grade3"}}
    # one training, one evaluation directory per head
    ids = [(schema.train_id(c, FPS), schema.eval_id(c)) for c in resolved("P02_R2__tn", "scratch")]
    assert len({t for t, _ in ids}) == 1 and len({e for _, e in ids}) == 6


def test_gate_runs_differ_only_in_the_initialisation_and_never_see_ispy2(resolved):
    (scratch,), (pretrained,), (pilot,) = (resolved(r, "scratch") for r in RUNS if r.startswith("G"))
    differ = {k for k in scratch if scratch[k] != pretrained[k]}
    assert differ == {"mri_model", "pretrained_weights_file", "experiment_id"}
    for cfg in (scratch, pretrained, pilot):
        assert cfg["target"] == "hr_pos" and not cfg["multitask_targets"] and cfg["split_scheme"] == "per_run"
        assert set(cfg["collection_filter"]) == {"DUKE", "UCSF_SAGITTAL"}


@pytest.mark.parametrize("init", INITS)
def test_every_expected_run_has_exactly_one_configuration(resolved, init):
    have: dict[tuple, list[str]] = {}
    for run in RUNS:
        if run[0] == "G":
            continue
        for cfg in resolved(run, init if "R2" in run else "scratch"):
            for cell in cells(cfg):
                have.setdefault(cell, []).append(run)
    other = "R2-pre" if init == "scratch" else "R2-scratch"
    missing = []
    for study in ("pcr", "receptor"):
        for test in pre_specified(study, other):
            for model, variant in ((test.a, test.variant_a), (test.b, test.variant_b)):
                if model and (model, test.target, test.scheme, tuple(sorted(variant))) not in have:
                    missing.append((model, test.target, test.scheme, variant))
    assert not missing
    wanted = [("R2", t, "final", ()) for t in ("tn_hr", "hr_pos", "her2_pos", "er_pos", "pr_pos", "subtype4_hr")]
    wanted += [("R2", t, "internal:DUKE", ()) for t in ("tn_hr", "er_pos", "pr_pos", "her2_pos", "grade3")]
    wanted += [(m, t, "loco", ()) for m in ("R2", "AGE", "AGE+R2", "R2-2D", "RAD")
               for t in ("hr_pos", "her2_pos", "er_pos", "pr_pos")]
    wanted += [("R2", t, "loco", (f"seed:{s}",)) for t in ("pcr_pooled", "tn_hr") for s in (43, 44, 45, 46)]
    assert not [w for w in wanted if w not in have]
    # an R2 slot filled twice with different predictions would be "ambiguous" in the report
    doubled = {c: r for c, r in have.items() if len(r) > 1 and c[0] not in ("T0", "AGE")}
    assert not doubled


#: ``{init: {"<run>#<task>": [train_id, eval_id]}}`` with fixed fake fingerprints instead of file contents, so nothing
#: here depends on local paths. The ids of the real runs do depend on where the data live: phase_records.csv and the
#: unified mask manifest hold absolute paths and enter the identity by content. A different id here means that finished
#: trainings would be redone: re-pin only together with a deliberate change of the analysis plan.
PINNED = ROOT / "tests" / "fixtures" / "pooled_ids.json"
FPS = {f.key: f"fp:{f.key}" for f in schema.FIELDS.values() if f.section == "path" and f.identity}


def pooled_ids(resolved, init: str) -> dict[str, list[str]]:
    return {f"{run}#{i}": [schema.train_id(cfg, FPS), schema.eval_id(cfg)]
            for run in RUNS for i, cfg in enumerate(resolved(run, init))}


@pytest.mark.parametrize("init", INITS)
def test_pinned_pooled_ids(resolved, init):
    got = pooled_ids(resolved, init)
    assert got == json.loads(PINNED.read_text(encoding="utf-8"))[init]
    # no two tasks with different settings share a directory
    assert len({tuple(v) for v in got.values()}) == len(got)


def test_pinned_ids_do_not_depend_on_local_paths(resolved):
    for run in ("P01_R2__pcr", "P03_R1__targets", "O23_R3__pcr", "O10_R2__box_pcr"):
        for cfg in resolved(run, "pretrained"):
            moved = {k: f"/elsewhere/{v}" if v and schema.FIELDS[k].section == "path" else v for k, v in cfg.items()}
            assert schema.train_id(moved, FPS) == schema.train_id(cfg, FPS) and schema.eval_id(moved) == schema.eval_id(cfg)
