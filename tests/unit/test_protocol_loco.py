"""split_scheme=leave_collection_out and collection_filter (task P4, pooled design 5.1/5.2, gates G-init/G-HR).

Small synthetic multi-collection frames (DUKE, ISPY2, ISPY1+NACT = UCSF_SAGITTAL, TCGA external test); a few
patients have two studies. No image is read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mribreast import cli
from mribreast.artifacts import ArtifactMismatch, read_json
from mribreast.config import schema
from mribreast.contracts import (COHORT_ROLE, COLLECTION, COLLECTION_GROUP, LABEL, PATIENT_ID, SERIES_UIDS, STUDY_ID,
                                 CohortTable)
from mribreast.data import targets as T
from mribreast.data.pooled import (COLLECTION_GROUPS, SPLITS_HONOURING_COHORT_ROLE, PooledCohortError,
                                   PooledCohortSource, filter_collection_groups)
from mribreast.protocol import splits
from mribreast.protocol.train import run_training
from mribreast.protocol.validate import run_validation
from tests.fakes import make_cfg, make_trainers
from tests.unit.test_data_pooled import pooled_cfg, write_pooled_inputs

LOCO = "leave_collection_out"
SIZES = {"DUKE": 40, "ISPY2": 36, "ISPY1": 14, "NACT": 10, "TCGA": 8}


def make_pooled_frame(sizes=SIZES, seed=0, two_studies_every=5) -> pd.DataFrame:
    """One row per study; every ``two_studies_every``-th patient has two studies (same label)."""
    rng = np.random.default_rng(seed)
    rows = []
    for collection, n in sizes.items():
        labels = rng.permutation(np.arange(n) % 2)
        for i in range(n):
            pid = f"{collection}_{i:03d}"
            for j in range(2 if i % two_studies_every == 0 else 1):
                label = int(labels[i])
                rows.append({PATIENT_ID: pid, STUDY_ID: f"{pid}.s{j}", LABEL: label,
                             SERIES_UIDS: (f"{pid}.{j}.0", f"{pid}.{j}.1"), COLLECTION: collection,
                             COLLECTION_GROUP: COLLECTION_GROUPS[collection],
                             COHORT_ROLE: "external_test" if collection == "TCGA" else "development",
                             "signal_image": 1.5 * label + rng.normal(), "signal_tabular": 1.5 * label + rng.normal()})
    frame = pd.DataFrame(rows)
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)   # collections interleaved


def loco_cfg(stage="train", **overrides):
    base = {"cohort_profile": "pooled", "target": "hr_pos", "profile": "general", "phase_order": "explicit",
            "split_scheme": LOCO, "clinical_features_file": "duke.xlsx", "mama_mia_cohort_file": "mama.csv",
            "threshold_calibration_folds": 3}
    base.update(overrides)
    return make_cfg(stage, **base)


def _groups(part: pd.DataFrame) -> set[str]:
    return set(part[COLLECTION_GROUP].astype(str))


# ------------------------------------------------------------------------------------------------- fold structure
@pytest.mark.parametrize("mode, roles", [("shared", {"fit", "calibration", "outer_eval"}),
                                         ("separate", {"fit", "selection", "threshold", "outer_eval"})])
def test_one_fold_per_collection_group_held_out_only_in_outer_eval(mode, roles):
    frame = make_pooled_frame()
    plan = splits.make_split_plan(frame, loco_cfg(selection_split=mode))
    assert list(plan.columns) == splits.plan_columns(True)
    assert splits.held_out_groups(plan) == {1: "DUKE", 2: "ISPY2", 3: "UCSF_SAGITTAL"}
    tcga = set(frame.loc[frame[COLLECTION] == "TCGA", STUDY_ID])
    assert not tcga & set(plan[STUDY_ID]), "external_test rows are never in a LOCO plan"
    dev = frame[frame[COHORT_ROLE] == "development"]
    for fold, held in splits.held_out_groups(plan).items():
        part = plan[plan["fold"] == fold]
        assert set(part["role"]) == roles
        evals = part[part["role"] == "outer_eval"]
        assert set(evals[STUDY_ID]) == set(dev.loc[dev[COLLECTION_GROUP] == held, STUDY_ID])
        training = part[part["role"] != "outer_eval"]
        assert held not in _groups(training)
        assert _groups(training) == set(COLLECTION_GROUPS[c] for c in SIZES if c != "TCGA") - {held}
        assert (part["held_out_group"] == held).all()
        assert splits.fold_meta(plan, fold)["held_out_group"] == held


def test_loco_ignores_num_folds_and_expected_folds_follow_the_groups():
    frame = make_pooled_frame()
    a = splits.make_split_plan(frame, loco_cfg(num_folds=5))
    b = splits.make_split_plan(frame, loco_cfg(num_folds=2))
    assert splits.split_hash(a) == splits.split_hash(b)
    assert splits.expected_fold_numbers(loco_cfg(), frame) == [1, 2, 3]
    assert splits.expected_fold_numbers(make_cfg("train", num_folds=4), frame) == [1, 2, 3, 4]


def test_inner_split_is_patient_grouped_and_stratified_by_collection_and_label():
    frame = make_pooled_frame()
    plan = splits.make_split_plan(frame, loco_cfg(threshold_calibration_folds=3))
    for fold in splits.fold_numbers(plan):
        part = plan[plan["fold"] == fold]
        fit, cal = part[part["role"] == "fit"], part[part["role"] == "calibration"]
        assert not set(fit[PATIENT_ID]) & set(cal[PATIENT_ID])
        train_part = part[part["role"] != "outer_eval"]
        # every (collection, label) stratum of the training groups gives floor/ceil(n / effective_inner_folds) of its
        # patients to the calibration part
        eff = int(part["effective_inner_folds"].iloc[0])
        for (collection, label), stratum in train_part.groupby([COLLECTION, LABEL]):
            n = stratum[PATIENT_ID].nunique()
            got = cal[(cal[COLLECTION] == collection) & (cal[LABEL] == label)][PATIENT_ID].nunique()
            assert abs(got - n / eff) < 1, (fold, collection, label, got, n, eff)   # exact per stratum


def test_inner_stratified_split_contract():
    strata = np.array(["A"] * 20 + ["B"] * 20)
    groups = np.array([f"p{i // 2}" for i in range(40)])   # two rows (studies) per patient, one label each
    labels = np.repeat(np.array([0, 1] * 10), 2)
    fit, cal, eff = splits.make_inner_stratified_split(labels, strata, groups, requested_folds=4, random_state=1)
    assert eff == 4 and not set(groups[fit]) & set(groups[cal])
    assert sorted(np.concatenate([fit, cal]).tolist()) == list(range(40))
    with pytest.raises(ValueError, match="exactly one label"):
        splits.make_inner_stratified_split(np.array([0, 1, 0, 1]), np.array(["A"] * 4), np.array(["p", "p", "q", "r"]))
    with pytest.raises(ValueError, match="two patient groups"):
        splits.make_inner_stratified_split(np.array([0, 1, 1, 1]), np.array(["A"] * 4), np.array(["p", "q", "r", "s"]))


def test_loco_plan_is_deterministic_and_seed_changes_only_the_inner_split():
    frame = make_pooled_frame()
    a, b = splits.make_split_plan(frame, loco_cfg()), splits.make_split_plan(frame, loco_cfg())
    assert splits.split_hash(a) == splits.split_hash(b)
    c = splits.make_split_plan(frame, loco_cfg(seed=7))
    assert splits.split_hash(a) != splits.split_hash(c)
    evals = lambda p: p[p["role"] == "outer_eval"].groupby("fold")[STUDY_ID].apply(frozenset).to_dict()  # noqa: E731
    assert evals(a) == evals(c)


def test_split_hash_includes_the_collection_assignment(tmp_path):
    frame = make_pooled_frame()
    plan = splits.make_split_plan(frame, loco_cfg())
    path = tmp_path / "split_manifest.csv"
    h = splits.save_split_plan(plan, path)
    loaded = splits.load_split_plan(path)
    assert list(loaded.columns) == splits.plan_columns(True) and splits.split_hash(loaded) == h
    relabelled = plan.copy()
    relabelled[COLLECTION] = relabelled[COLLECTION].replace({"NACT": "ISPY1"})
    assert splits.split_hash(relabelled) != h
    # a frozen plan whose collection assignment no longer matches the cohort is rejected
    moved = frame.copy()
    moved.loc[moved[COLLECTION] == "NACT", COLLECTION] = "ISPY1"
    with pytest.raises(splits.SplitError, match="collections differ"):
        splits.validate_split_plan(plan, moved)
    regrouped = frame.copy()
    first = regrouped.loc[regrouped[COLLECTION] == "NACT", PATIENT_ID].iloc[0]
    regrouped.loc[regrouped[PATIENT_ID] == first, [COLLECTION, COLLECTION_GROUP]] = ["ISPY2", "ISPY2"]
    with pytest.raises(splits.SplitError, match="collection groups differ"):
        splits.validate_split_plan(plan, regrouped)


def test_existing_schemes_keep_exactly_the_old_plan_columns():
    frame = make_pooled_frame()
    dev = frame[frame[COHORT_ROLE] == "development"]
    plan = splits.make_split_plan(dev, make_cfg("train"))
    assert list(plan.columns) == list(splits.SPLIT_COLUMNS) and not splits.is_loco_plan(plan)
    assert splits.held_out_groups(plan) == {}
    assert "held_out_group" not in splits.fold_meta(plan, 1)


def test_loco_rejections():
    frame = make_pooled_frame()
    with pytest.raises(splits.SplitError, match="held-out collection"):
        splits.make_split_plan(frame, {**loco_cfg(), "selection_split": "outer"})
    one = make_pooled_frame({"DUKE": 30, "TCGA": 6})
    with pytest.raises(splits.SplitError, match=">= 2 development collection groups"):
        splits.make_split_plan(one, loco_cfg())
    with pytest.raises(splits.SplitError, match="collection_group"):
        splits.make_split_plan(frame.drop(columns=[COLLECTION_GROUP]), loco_cfg())
    clash = frame.copy()
    pid = clash.loc[clash[STUDY_ID].str.endswith(".s1") & (clash[COLLECTION] == "DUKE"), PATIENT_ID].iloc[0]
    idx = clash.index[clash[PATIENT_ID] == pid][0]
    clash.loc[idx, [COLLECTION, COLLECTION_GROUP]] = ["ISPY2", "ISPY2"]
    with pytest.raises(splits.SplitError, match="several collection groups"):
        splits.make_split_plan(clash, loco_cfg())


# ------------------------------------------------------------------------------------------------- schema / identity
@pytest.mark.parametrize("overrides, message", [
    ({"cohort_profile": "duke", "mama_mia_cohort_file": "", "target": "oncotype"}, "needs cohort_profile=pooled"),
    ({"selection_split": "outer", "branches": "image"}, "held-out collection"),
    ({"collection_filter": "DUKE"}, ">= 2 collection groups"),
    ({"mama_mia_cohort_file": "", "ispy2_cohort_file": "ispy2.csv", "clinical_features_file": ""}, ">= 2 collection"),
    ({"clinical_features_file": "", "collection_filter": "DUKE,ISPY2"}, "no configured input provides"),
])
def test_schema_rejects_bad_loco_combinations(overrides, message):
    with pytest.raises(schema.ConfigError, match=message):
        loco_cfg(**overrides)


def test_collection_filter_needs_pooled():
    with pytest.raises(schema.ConfigError, match="collection_filter .*cohort_profile=pooled"):
        make_cfg("train", collection_filter="DUKE")


def test_new_fields_enter_identity_only_when_not_default():
    default = make_cfg("train")
    assert "collection_filter" not in schema.train_identity(default)
    assert "split_scheme" not in schema.train_identity(default)
    per_run = loco_cfg(split_scheme="per_run")
    loco = loco_cfg()
    assert "collection_filter" not in schema.train_identity(loco)
    assert schema.train_identity(loco)["split_scheme"] == LOCO
    assert schema.train_id(per_run) != schema.train_id(loco)
    ab = loco_cfg(split_scheme="per_run", collection_filter="UCSF_SAGITTAL,DUKE")
    ba = loco_cfg(split_scheme="per_run", collection_filter="DUKE,UCSF_SAGITTAL")
    assert schema.train_identity(ab)["collection_filter"] == "DUKE,UCSF_SAGITTAL"
    assert schema.train_id(ab) == schema.train_id(ba) != schema.train_id(per_run)
    assert schema.eval_id(loco_cfg("validate")) == schema.eval_id(loco_cfg("validate", split_scheme="per_run"))


# ------------------------------------------------------------------------------------------------- collection filter
def _table(frame: pd.DataFrame) -> CohortTable:
    audit = pd.DataFrame({PATIENT_ID: frame[PATIENT_ID], STUDY_ID: frame[STUDY_ID], "status": "included",
                          "reason": ""})
    return CohortTable(frame=frame, continuous_columns=[], categorical_columns=[],
                       label=T.get_target("hr_pos").label_definition(1), audit=audit, notes=[])


def test_collection_filter_keeps_only_the_named_groups_and_audits_the_rest():
    frame = make_pooled_frame()
    table = filter_collection_groups(_table(frame), {"collection_filter": ("DUKE", "UCSF_SAGITTAL")})
    kept = table.frame
    assert set(kept.loc[kept[COHORT_ROLE] == "development", COLLECTION_GROUP]) == {"DUKE", "UCSF_SAGITTAL"}
    assert (kept[COHORT_ROLE] == "external_test").sum() == (frame[COHORT_ROLE] == "external_test").sum()
    dropped = table.audit[table.audit["reason"] == "collection_filter"]
    assert set(dropped[STUDY_ID]) == set(frame.loc[frame[COLLECTION_GROUP] == "ISPY2", STUDY_ID])
    assert filter_collection_groups(_table(frame), {"collection_filter": ()}).frame is not None
    with pytest.raises(PooledCohortError, match="unknown collection groups"):
        filter_collection_groups(_table(frame), {"collection_filter": ("TCGA",)})
    # internal patient-grouped CV within the kept groups (existing per_run scheme, after drop of external_test)
    dev = kept[kept[COHORT_ROLE] == "development"]
    plan = splits.make_split_plan(dev, make_cfg("train", num_folds=3))
    assert _groups(plan.merge(dev[[STUDY_ID, COLLECTION_GROUP]], on=STUDY_ID)) == {"DUKE", "UCSF_SAGITTAL"}


# ------------------------------------------------------------------------------------------------- composition root
@pytest.fixture(scope="module")
def pooled_inputs(tmp_path_factory):
    return write_pooled_inputs(tmp_path_factory.mktemp("pooled_loco"), n_duke=48, seed=5)


def test_build_cohort_keeps_tcga_for_loco_but_the_plan_never_uses_it(pooled_inputs):
    assert LOCO in SPLITS_HONOURING_COHORT_ROLE
    cfg = pooled_cfg(pooled_inputs, target="hr_pos", split_scheme=LOCO, threshold_calibration_folds="2")
    frame = cli.build_cohort(cfg).frame
    tcga = set(frame.loc[frame[COHORT_ROLE] == "external_test", STUDY_ID])
    assert tcga, "LOCO keeps the external_test rows in the cohort (final-model input), the split ignores them"
    plan = splits.make_split_plan(frame, cfg)
    assert not tcga & set(plan[STUDY_ID])
    assert splits.held_out_groups(plan) == {1: "DUKE", 2: "ISPY2", 3: "UCSF_SAGITTAL"}


def test_build_cohort_applies_the_collection_filter(pooled_inputs):
    cfg = pooled_cfg(pooled_inputs, target="hr_pos", collection_filter="DUKE,UCSF_SAGITTAL", num_folds="2",
                     threshold_calibration_folds="2")
    cohort = cli.build_cohort(cfg)
    assert set(cohort.frame[COLLECTION_GROUP]) == {"DUKE", "UCSF_SAGITTAL"}   # per_run: TCGA dropped as before
    assert any(n.startswith("collection_filter=DUKE,UCSF_SAGITTAL") for n in cohort.notes)
    full = PooledCohortSource(cfg).load(cfg)
    assert len(full.frame) > len(cohort.frame)


# ------------------------------------------------------------------------------------------------- train / validate
def test_train_validate_resume_and_mismatch_with_loco(tmp_path):
    frame = make_pooled_frame()
    cohort = _table(frame)
    cohort = CohortTable(frame=frame, continuous_columns=["signal_tabular"], categorical_columns=[],
                         label=cohort.label, audit=cohort.audit, notes=[])
    trainers = make_trainers(("image", "tabular"))
    fps = {"clinical_features_file": "sha256:c", "mama_mia_cohort_file": "sha256:m"}
    train_dir = run_training(loco_cfg("train"), cohort, trainers, checkpoint_root=tmp_path / "ck",
                             input_fingerprints=fps)
    manifest = read_json(train_dir / "train_manifest.json")
    assert manifest["num_folds"] == 3
    assert manifest["held_out_groups"] == {"1": "DUKE", "2": "ISPY2", "3": "UCSF_SAGITTAL"}
    assert read_json(train_dir / "fold_2" / "fold_manifest.json")["held_out_group"] == "ISPY2"
    tcga = set(frame.loc[frame[COHORT_ROLE] == "external_test", STUDY_ID])
    for call in trainers["image"].calls:
        held = {1: "DUKE", 2: "ISPY2", 3: "UCSF_SAGITTAL"}[call["fold"]]
        used = set(call["fit"]) | set(call["selection"])
        assert not used & tcga
        assert not used & set(frame.loc[frame[COLLECTION_GROUP] == held, STUDY_ID])
    out = run_validation(loco_cfg("validate"), cohort, trainers, checkpoint_root=tmp_path / "ck",
                         validation_root=tmp_path / "val", input_fingerprints=fps)
    metrics = pd.read_csv(out / "validation_metrics.csv")
    assert metrics["held_out_group"].tolist() == ["DUKE", "ISPY2", "UCSF_SAGITTAL"]
    assert read_json(out / "evaluation_manifest.json")["held_out_groups"]["3"] == "UCSF_SAGITTAL"
    preds = pd.read_csv(out / "predictions_validation.csv")
    assert not set(preds[STUDY_ID].astype(str)) & tcga
    # resume: nothing is refitted
    again = make_trainers(("image", "tabular"))
    run_training(loco_cfg("train"), cohort, again, checkpoint_root=tmp_path / "ck", input_fingerprints=fps)
    assert again["image"].calls == []
    # a changed collection assignment changes the cohort fingerprint: ArtifactMismatch, never a silent reuse
    moved = frame.copy()
    moved.loc[moved[COLLECTION] == "NACT", COLLECTION] = "ISPY1"
    with pytest.raises(ArtifactMismatch):
        run_training(loco_cfg("train"), CohortTable(frame=moved, continuous_columns=["signal_tabular"],
                                                    categorical_columns=[], label=cohort.label, audit=cohort.audit,
                                                    notes=[]),
                     make_trainers(("image", "tabular")), checkpoint_root=tmp_path / "ck", input_fingerprints=fps)
