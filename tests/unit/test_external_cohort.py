"""External cohort source (cohort.csv per docs/datasets/external-contract.md) and the header geometry audit."""

from __future__ import annotations

import nibabel as nib
import pandas as pd
import pytest

from mribreast.config import schema
from mribreast.contracts import LABEL, SERIES_UIDS, STUDY_ID
from mribreast.data.external import (ExternalCohortError, ExternalCohortSource, external_layout, read_cohort_csv,
                                     validate_cohort_frame)
from mribreast.imaging.external_audit import geometry_audit, reference_orientations
from mribreast.synthetic.external import write_external_cohort
from mribreast.synthetic.imaging import SYNTHETIC_AFFINE, write_nifti_series


def _cfg(**overrides):
    return schema.resolve("validate", {k: str(v) for k, v in overrides.items()})


@pytest.fixture(scope="module")
def cohort_dir(tmp_path_factory):
    return write_external_cohort(tmp_path_factory.mktemp("ext"), dataset="TCGA-Breast", n_patients=8, phases=5,
                                 short_phase_patients=(1,), reoriented_patients=(2,), shape=(8, 8, 4))


def test_layout_and_dataset_name(cohort_dir):
    layout = external_layout(cohort_dir["cohort_file"])
    assert layout.dataset == "tcga_breast"
    assert layout.image_root == cohort_dir["root"] / "nifti"
    assert layout.masks_manifest == cohort_dir["root"] / "masks_manifest.csv"
    assert external_layout(cohort_dir["root"]).cohort_file == cohort_dir["cohort_file"]


def test_source_builds_image_frame_with_phase_rule_and_audit(cohort_dir):
    table = ExternalCohortSource(cohort_dir["cohort_file"]).load(_cfg(phase_count=3))
    frame = table.frame
    assert {"patient_id", "study_id", LABEL, SERIES_UIDS, "collection", "manufacturer", "field_strength",
            "rs_research", "hr_pos", "subtype", "grade"} <= set(frame.columns)
    assert (frame[LABEL] == -1).all()                      # no Oncotype outside Duke
    assert table.continuous_columns == [] and table.categorical_columns == []
    assert all(len(uids) == 3 for uids in frame[SERIES_UIDS])   # pre + first 2 posts of 5
    raw = read_cohort_csv(cohort_dir["cohort_file"])
    first = raw.iloc[0]
    assert frame.iloc[0][SERIES_UIDS] == tuple(first["series_uids"].split("|")[:3])
    audit = table.audit.set_index(STUDY_ID)
    short = raw.iloc[1]["study_id"]
    assert audit.loc[short, "status"] == "excluded" and audit.loc[short, "reason"] == "insufficient_phases"
    assert short not in set(frame[STUDY_ID])
    assert audit.loc[first["study_id"], "notes"] == "truncated_5_to_3"
    assert len(audit) == 8 and (audit["status"] == "included").sum() == 7


def test_more_phases_needed_than_any_study_has_excludes_everything(cohort_dir):
    table = ExternalCohortSource(cohort_dir["cohort_file"]).load(_cfg(phase_count=6))
    assert table.frame.empty and set(table.audit["reason"]) == {"insufficient_phases"}


def _good() -> pd.DataFrame:
    return pd.DataFrame({"patient_id": ["A", "B"], "study_id": ["1.1", "1.2"], "collection": ["X", "X"],
                         "series_uids": ["1.1.1|1.1.2", "1.2.1|1.2.2"], "phase_count": ["2", "2"],
                         "hr_pos": ["1", ""], "subtype": ["luminal_a", ""], "grade": ["3", ""],
                         "rs_research": ["12.5", ""]}).astype(str)


@pytest.mark.parametrize("change, message", [
    (lambda f: f.drop(columns=["collection"]), "missing required column"),
    (lambda f: f.assign(study_id=["1.1", "1.1"]), "duplicate study_id"),
    (lambda f: f.assign(phase_count=["3", "2"]), "phase_count=3 but series_uids lists 2"),
    (lambda f: f.assign(series_uids=["1.1.1|1.1.1", "1.2.1|1.2.2"]), "repeats a series"),
    (lambda f: f.assign(series_uids=["1.1.1|a b", "1.2.1|1.2.2"]), "invalid UID"),
    (lambda f: f.assign(hr_pos=["pos", ""]), "hr_pos='pos'"),
    (lambda f: f.assign(hr_pos=["2", ""]), "hr_pos='2'"),
    (lambda f: f.assign(grade=["4", ""]), "grade='4'"),
    (lambda f: f.assign(subtype=["LumA", ""]), "subtype codes ['LumA']"),
    (lambda f: f.assign(rs_research=["high", ""]), "rs_research is not numeric"),
    (lambda f: f.assign(patient_id=["", "B"]), "empty patient_id"),
])
def test_contract_violations_are_reported(change, message):
    validate_cohort_frame(_good())
    with pytest.raises(ExternalCohortError, match=message.replace("[", r"\[").replace("]", r"\]")
                       .replace("(", r"\(").replace(")", r"\)")):
        validate_cohort_frame(change(_good()))


def test_oncotype_score_is_dropped_and_missing_file_is_clear(tmp_path):
    frame = _good().assign(oncotype_score=["20", ""])
    (tmp_path / "x").mkdir()
    frame.to_csv(tmp_path / "x" / "cohort.csv", index=False)
    table = ExternalCohortSource(tmp_path / "x" / "cohort.csv").load(_cfg(phase_count=2))
    assert "oncotype_score" not in table.frame.columns
    assert any("oncotype_score present" in n for n in table.notes)
    with pytest.raises(ExternalCohortError, match="not found"):
        ExternalCohortSource(tmp_path / "missing" / "cohort.csv").load(_cfg())


def test_geometry_audit_orientation_missing_files_and_grids(cohort_dir, tmp_path):
    table = ExternalCohortSource(cohort_dir["cohort_file"]).load(_cfg(phase_count=3))
    frame = table.frame
    # Duke-like reference: the synthetic Duke writer uses the same affine as the unrotated external volumes
    duke = pd.DataFrame({"patient_id": ["D"], "study_id": ["9.9"], LABEL: [0], SERIES_UIDS: [("9.9.1",)]})
    write_nifti_series(tmp_path / "duke", duke, shape=(8, 8, 4))
    reference = reference_orientations(["9.9.1", "not.there"], tmp_path / "duke")
    assert sum(reference.values()) == 1
    reoriented = cohort_dir["studies"].iloc[2][STUDY_ID]
    audit = geometry_audit(frame, cohort_dir["image_root"], reference, subtraction_mode="none",
                           orientation_policy="exclude").set_index(STUDY_ID)
    assert audit.loc[reoriented, "action"] == "exclude" and audit.loc[reoriented, "reason"] == "orientation_mismatch"
    others = audit.drop(index=reoriented)
    assert (others["action"] == "include").all() and others["orientation_match"].all()
    kept = geometry_audit(frame, cohort_dir["image_root"], reference, subtraction_mode="none",
                          orientation_policy="keep").set_index(STUDY_ID)
    assert kept.loc[reoriented, "action"] == "flag"
    # a missing series file is excluded, never a crash in the loader
    broken = frame.copy()
    broken.at[0, SERIES_UIDS] = broken.at[0, SERIES_UIDS][:2] + ("2.25.missing",)
    audit = geometry_audit(broken, cohort_dir["image_root"], reference, subtraction_mode="none",
                           orientation_policy="exclude")
    assert audit.iloc[0]["action"] == "exclude" and audit.iloc[0]["reason"].startswith("missing_series_file")
    # no reference orientation (Duke images unreadable): flagged, not excluded
    flagged = geometry_audit(frame, cohort_dir["image_root"], None, subtraction_mode="none",
                             orientation_policy="exclude")
    assert set(flagged["action"]) == {"flag"}


def test_phase_grid_mismatch_only_matters_for_subtraction(cohort_dir):
    table = ExternalCohortSource(cohort_dir["cohort_file"]).load(_cfg(phase_count=3))
    frame = table.frame.iloc[[0]].copy()
    other = cohort_dir["studies"].iloc[2][SERIES_UIDS][0]     # an axis-swapped series: another grid
    frame.at[frame.index[0], SERIES_UIDS] = frame.iloc[0][SERIES_UIDS][:2] + (other,)
    reference = ["".join(nib.aff2axcodes(SYNTHETIC_AFFINE))]
    plain = geometry_audit(frame, cohort_dir["image_root"], reference, subtraction_mode="none",
                           orientation_policy="exclude")
    sub = geometry_audit(frame, cohort_dir["image_root"], reference, subtraction_mode="post_minus_pre",
                         orientation_policy="exclude")
    assert plain.iloc[0]["action"] == "include" and not plain.iloc[0]["phases_same_grid"]
    assert sub.iloc[0]["action"] == "exclude" and sub.iloc[0]["reason"] == "phase_grid_mismatch"


PHASE_KEYS = ("1.2.840.113619.2.5_ph2", "1.3.6.1.4.1.14519.5.p1", "mamamia-ISPY2_100899-0001")


def test_phase_keys_are_accepted_as_nifti_names_and_separators_rejected(tmp_path):
    """cohort.csv series_uids name files under nifti/: split-series phase keys are valid, paths are not."""
    from mribreast.imaging.geometry import series_path, validate_uid

    for key in PHASE_KEYS:
        (tmp_path / f"{key}.nii.gz").write_bytes(b"x")
        assert validate_uid(key) == key and series_path(tmp_path, key).name == f"{key}.nii.gz"
    for bad in ("../x", "a/b", "a\b", "..", ".", "a b", "c:x"):
        with pytest.raises(ValueError):
            validate_uid(bad)
    ok = _good().assign(series_uids=["|".join(PHASE_KEYS[:2]), PHASE_KEYS[2] + "|x.p2"])
    validate_cohort_frame(ok)
    with pytest.raises(ExternalCohortError, match="invalid UID"):
        validate_cohort_frame(_good().assign(series_uids=["1.1.1|../1.1.2", "1.2.1|1.2.2"]))
