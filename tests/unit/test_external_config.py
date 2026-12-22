"""External-check config keys: existing train_id / eval_id unchanged, combination rules, external id."""

from __future__ import annotations

import pytest

from mribreast.config import schema

# Computed with the code before the external keys existed (git HEAD 22279a9), fingerprint {"image_root": "sha:x"}.
PINNED = {
    "default": ({}, "tr-a2976cd217a3", "ev-a0.5-aa2a1cd5"),
    "box": ({"box_mode": "roi_crop", "annotation_boxes_file": "x"}, "tr-bd8515a36d4f", "ev-a0.5-aa2a1cd5"),
    "alpha": ({"fusion_alpha": "1", "report_unit": "patient"}, "tr-a2976cd217a3", "ev-a1-fb067ca7"),
}


@pytest.mark.parametrize("name", list(PINNED))
def test_existing_ids_are_unchanged(name):
    overrides, tid, eid = PINNED[name]
    cfg = schema.resolve("validate", overrides)
    assert schema.train_id(cfg, {"image_root": "sha:x"}) == tid
    assert schema.eval_id(cfg) == eid
    # setting the external keys never moves the Duke ids (they belong to the external id only)
    external = {"external_rs_cutoff": "20", "external_orientation_policy": "keep"}
    if name != "box":   # box_mode models cannot be applied externally (no Duke box at inference)
        external["external_cohort_file"] = "/x/tcga/cohort.csv"
    ext = schema.resolve("validate", {**overrides, **external})
    assert schema.train_id(ext, {"image_root": "sha:x"}) == tid and schema.eval_id(ext) == eid
    assert not set(schema.EXTERNAL_IDENTITY_FIELDS) & set(schema.eval_identity(ext))


def test_external_fields_are_validate_only():
    for key in schema.EXTERNAL_IDENTITY_FIELDS:
        assert schema.FIELDS[key].section == "validate"
        assert key not in {f.key for f in schema.fields_for_stage("train")}


@pytest.mark.parametrize("overrides, message", [
    ({"branches": "tabular"}, "tabular-only training cannot be applied"),
    ({"box_mode": "roi_crop", "annotation_boxes_file": "x"}, "box_mode models need a Duke annotation box"),
    ({"profile": "general", "image_dim": "2d", "image_source": "manifest_2d"}, "needs image_source=nifti"),
])
def test_external_check_combination_rules(overrides, message):
    schema.resolve("validate", overrides)            # fine without an external cohort
    with pytest.raises(schema.ConfigError, match=message):
        schema.resolve("validate", {**overrides, "external_cohort_file": "/x/cohort.csv"})


def test_rs_cutoff_values():
    assert schema.external_cutoff(schema.resolve("validate", {})) is None
    assert schema.external_cutoff(schema.resolve("validate", {"external_rs_cutoff": "25"})) == 25.0
    with pytest.raises(schema.ConfigError, match="external_rs_cutoff"):
        schema.resolve("validate", {"external_rs_cutoff": "high"})


def test_external_eval_id_hashes_data_and_settings():
    cfg = schema.resolve("validate", {"external_cohort_file": "/x/cohort.csv"})
    fps = {"cohort_file": "sha256:1", "images": "sha256:2"}
    eid = schema.external_eval_id(cfg, fps, "ispy2")
    assert eid.startswith("ext-ispy2-") and len(eid) == len("ext-ispy2-") + 8
    assert schema.external_eval_id(cfg, {**fps, "images": "sha256:3"}, "ispy2") != eid
    moved = schema.resolve("validate", {"external_cohort_file": "/elsewhere/cohort.csv"})
    assert schema.external_eval_id(moved, fps, "ispy2") == eid      # content, not the path, is the identity
    strategy = schema.resolve("validate", {"external_cohort_file": "/x/cohort.csv", "threshold_strategy": "fixed_0.5"})
    assert schema.external_eval_id(strategy, fps, "ispy2") != eid
