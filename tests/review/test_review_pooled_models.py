"""Independent leakage review of the pooled models (pooled design 4 and 5.6): the trainer never sees a label, for any
head, of a patient outside the fit role, and TCGA never enters the final model's training."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mribreast import cli
from mribreast.contracts import COHORT_ROLE, COLLECTION_GROUP, LABEL, PATIENT_ID, STUDY_ID, FoldData, target_column
from mribreast.models import multitask
from mribreast.protocol.train import run_training
from mribreast.protocol.validate import run_validation
from tests.pooled_world import world_cfg, write_world


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return write_world(tmp_path_factory.mktemp("review_models"), images=False)


class Spy:
    """Records everything a trainer is given."""

    branch = "image"

    def __init__(self):
        self.seen: list[FoldData] = []

    def fit(self, data):
        self.seen.append(data)
        return self

    def predict_proba(self, frame):
        return np.full((len(frame), 2), 0.5)

    def save(self, directory):
        (directory / "spy.txt").write_text("x", encoding="utf-8")

    load = None


@pytest.mark.parametrize("target, extra, scheme", [
    ("pcr_pooled", "hr_pos,her2_pos,subtype4_hr", "leave_collection_out"),
    ("hr_pos", "her2_pos,pcr_pooled", "leave_collection_out"),
    ("hr_pos", "her2_pos,pcr_pooled", "final"),
    ("pcr_pooled", "hr_pos,her2_pos", "per_run"),
])
def test_no_held_out_label_reaches_any_head(world, tmp_path, target, extra, scheme):
    cfg = world_cfg(world, target=target, multitask_targets=extra, split_scheme=scheme, num_folds="3")
    cohort = cli.build_cohort(cfg)
    spy = Spy()
    train_dir = run_training(cfg, cohort, {"image": spy}, checkpoint_root=tmp_path, input_fingerprints={},
                             auxiliary=cli.build_auxiliary(cfg))
    plan = pd.read_csv(train_dir / "split_manifest.csv", dtype={STUDY_ID: str, PATIENT_ID: str})
    group = cohort.frame.set_index(PATIENT_ID)[COLLECTION_GROUP]
    assert len(spy.seen) == plan["fold"].nunique()
    aux_only_total = 0
    for data in spy.seen:
        part = plan[plan["fold"] == data.fold]
        forbidden = set(part.loc[part["role"] != "fit", PATIENT_ID])
        held_groups = set(group.loc[list(set(part.loc[part["role"] == "outer_eval", PATIENT_ID]))]) \
            if scheme != "per_run" else set()
        rows, labels = multitask.training_rows(data, [target, *sorted(extra.split(","))])
        assert not set(rows[PATIENT_ID]) & forbidden
        assert not set(rows[COLLECTION_GROUP]) & held_groups
        assert (rows[COHORT_ROLE] == "development").all()
        assert set(part.loc[part["role"] == "fit", PATIENT_ID]) <= set(rows[PATIENT_ID])
        unlabelled = rows[~rows[PATIENT_ID].isin(set(cohort.frame[PATIENT_ID]))]
        assert (labels[unlabelled.index.to_numpy(), 0] == multitask.MISSING).all()
        aux_only_total += len(unlabelled)
        # nothing the trainer holds carries an extra label of a selection patient
        assert not [c for c in data.selection.columns if c.startswith(target_column(""))]
        assert not [c for c in data.fit.columns if c.startswith(target_column(""))]
        for column in [c for c in data.auxiliary.columns if c.startswith(target_column(""))]:
            assert not set(data.auxiliary.loc[data.auxiliary[column].notna(), PATIENT_ID]) & forbidden
    if target == "pcr_pooled":
        assert aux_only_total > 0
    if scheme == "final":
        tcga = set(cohort.frame.loc[cohort.frame[COHORT_ROLE] == "external_test", PATIENT_ID])
        assert tcga and set(plan.loc[plan["role"] == "outer_eval", PATIENT_ID]) == tcga


def test_changing_every_non_fit_label_changes_nothing_a_trainer_gets(world, tmp_path):
    """Corrupt all labels of the held-out patients in the auxiliary table: the trainer's input is identical."""
    cfg = world_cfg(world, target="hr_pos", multitask_targets="her2_pos,pcr_pooled")
    cohort = cli.build_cohort(cfg)
    clean, dirty = cli.build_auxiliary(cfg), cli.build_auxiliary(cfg)
    a, b = Spy(), Spy()
    run_training(cfg, cohort, {"image": a}, checkpoint_root=tmp_path / "a", input_fingerprints={}, auxiliary=clean)
    first = a.seen[0]
    keep = set(first.auxiliary[STUDY_ID])
    for t in dirty.targets:
        outside = ~dirty.frame[STUDY_ID].isin(keep)
        dirty.frame.loc[outside, target_column(t)] = 1 - dirty.frame.loc[outside, target_column(t)]
    run_training(cfg, cohort, {"image": b}, checkpoint_root=tmp_path / "b", input_fingerprints={}, auxiliary=dirty)
    pd.testing.assert_frame_equal(first.auxiliary, b.seen[0].auxiliary)
    pd.testing.assert_frame_equal(first.fit, b.seen[0].fit)


def test_validating_the_main_target_never_loads_auxiliary_labels(tmp_path, monkeypatch):
    """Only ``eval_head`` (task P7b) may read the extra labels in the validate stage; there they define the head's rows and
    tests/review/test_review_pooled_heads.py checks what they may influence."""
    from tests.pooled_world import feature_overrides, world_cfg, write_world

    world = write_world(tmp_path, images=False)

    def config(stage, **extra):
        return world_cfg(world, stage, **feature_overrides(world, "feature_mlp"), target="tn_hr", multitask_targets="hr_pos",
                         mlp_hidden_layers="4", epoch="1", **extra)
    train = config("train")
    cohort = cli.build_cohort(train)
    run_training(train, cohort, cli.build_trainers(train, cohort), checkpoint_root=tmp_path / "ckpt",
                 input_fingerprints={}, auxiliary=cli.build_auxiliary(train))

    def forbidden(*args, **kwargs):
        raise AssertionError("auxiliary labels were read")
    monkeypatch.setattr(cli, "build_auxiliary", forbidden)
    monkeypatch.setattr("mribreast.protocol.validate.head_fold", forbidden)
    cfg = config("validate")
    head = cli.build_head(cfg)
    assert head is None
    run_validation(cfg, cohort, cli.build_trainers(cfg, cohort), checkpoint_root=tmp_path / "ckpt",
                   validation_root=tmp_path / "val", input_fingerprints={}, head=head)
    with pytest.raises(AssertionError, match="were read"):
        cli.build_head(config("validate", eval_head="hr_pos"))


def test_train_and_validate_code_does_not_import_prepare():
    from pathlib import Path

    root = Path(multitask.__file__).parents[1]
    for path in [*(root / "models").glob("*.py"), *(root / "protocol").glob("*.py"), *(root / "imaging").glob("*.py")]:
        lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines()]
        assert not [l for l in lines if l.startswith(("import mribreast.prepare", "from mribreast.prepare",
                                                      "from mribreast import prepare"))], path
