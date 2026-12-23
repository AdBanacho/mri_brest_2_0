"""duke_lesion_source=annotation_box (task P5c): the Duke box centres the pooled crop, other collections keep masks."""

from __future__ import annotations

import pickle
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from mribreast import cli
from mribreast.config import schema
from mribreast.contracts import COLLECTION, IMAGE_ROOT, PATIENT_ID, SERIES_UIDS, STUDY_ID
from mribreast.imaging.annotations import COLUMNS
from mribreast.imaging.boxes.policies import BoxPolicyError
from mribreast.imaging.pooled_input import BOX_SOURCE, PooledInputSettings, PooledStudyInput, build_crop, \
    pooled_settings_from_cfg
from mribreast.synthetic.imaging import duke_box_row, synthetic_descending, write_slice_order_sidecar
from tests.pooled_world import feature_overrides, world_cfg, write_world


def lesion_box(world, study):
    roi = np.argwhere(np.asarray(nib.load(str(world["root"] / "masks" / f"{study}.nii.gz")).dataobj) > 0)
    return roi.min(axis=0), roi.max(axis=0)          # array indices, inclusive


def single_study(frame):
    """Without the synthetic Duke patients that have two studies (one box per patient: ambiguous, tested below)."""
    duke = frame[frame[COLLECTION] == "DUKE"]
    several = duke.loc[duke[PATIENT_ID].duplicated(keep=False), PATIENT_ID]
    return frame[~frame[PATIENT_ID].isin(several)].reset_index(drop=True)


def write_boxes(world, name="boxes.csv", skip=(), shift=0):
    """Workbook with the tight box of every Duke mask, plus the converter sidecars."""
    frame = single_study(cli.build_cohort(world_cfg(world)).frame)
    duke = frame[frame[COLLECTION] == "DUKE"]
    rows = []
    for row in duke.to_dict("records"):
        low, high = lesion_box(world, row[STUDY_ID])
        patient = row["source_patient_id"]
        for uid in dict.fromkeys(row[SERIES_UIDS]):
            write_slice_order_sidecar(row[IMAGE_ROOT], uid, 12, synthetic_descending(patient))
        if patient not in skip:
            rows.append(duke_box_row(patient, low + [shift, 0, 0], high + [shift, 0, 0], 12))
    path = Path(world["root"]) / name
    pd.DataFrame(rows, columns=list(COLUMNS)).to_csv(path, index=False)
    return str(path), duke


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    world = write_world(tmp_path_factory.mktemp("duke_box"))
    world["boxes"], world["duke_rows"] = write_boxes(world)
    return world


def _source(world, **overrides):
    cfg = world_cfg(world, **{"duke_lesion_source": BOX_SOURCE, "annotation_boxes_file": world["boxes"], **overrides})
    return PooledStudyInput(pooled_settings_from_cfg(cfg), cli.build_mask_provider(cfg)), single_study(
        cli.build_cohort(cfg).frame)


def test_duke_uses_the_box_and_the_others_their_masks(world):
    boxed, frame = _source(world)
    masked, _ = _source(world, duke_lesion_source="mask", annotation_boxes_file=None)
    a, b = boxed.resolve(frame, 1), masked.resolve(frame, 1)
    assert len(a.items) == len(b.items) == len(frame)
    duke = set(world["duke_rows"][STUDY_ID])
    descending = 0
    for x, y in zip(a.items, b.items):
        assert (x.mask_source == BOX_SOURCE) == (x.study_id in duke) == (x.box is not None)
        if x.study_id not in duke:
            assert x.payload == y.payload and x.mask_source == y.mask_source     # same cache entry
            continue
        low, high = lesion_box(world, x.study_id)
        assert x.box == (tuple(low), tuple(high + 1)), "slice flip of descending series"
        descending += synthetic_descending(x.mask_key.patient_id)
        assert x.payload != y.payload
        # tight box and mask have the same bounding box, hence the same window: network channels are identical
        np.testing.assert_array_equal(boxed.load(x)[:4], masked.load(y)[:4])
    assert descending, "the synthetic cohort must contain flipped series"
    audit = a.audit.set_index(a.audit[STUDY_ID].astype(str))
    assert list(a.audit.columns) == list(b.audit.columns)
    assert (audit.loc[sorted(duke), "source"] == BOX_SOURCE).all()
    assert (audit.loc[sorted(duke), "lesion_extent_mm"] != "").all()


def test_moved_box_moves_the_window(world):
    path, _ = write_boxes(world, "moved.csv", shift=2)
    a, frame = _source(world)
    b, _ = _source(world, annotation_boxes_file=path)
    duke = frame[frame[COLLECTION] == "DUKE"].head(1)
    x, y = a.resolve(duke, 1).items[0], b.resolve(duke, 1).items[0]
    assert x.payload != y.payload                     # the box is part of the cache key
    np.testing.assert_allclose(a.load(x)[0, 2:], b.load(y)[0, :-2], atol=1e-5)      # 2 voxels = 4 mm = 2 crop voxels


def test_missing_box_policies_and_missing_sidecar(world):
    first = world["duke_rows"].iloc[0]
    path, _ = write_boxes(world, "one_missing.csv", skip=(first["source_patient_id"],))
    source, frame = _source(world, annotation_boxes_file=path)
    with pytest.raises(BoxPolicyError, match="missing_box"):
        source.resolve(frame, 1)
    source, frame = _source(world, annotation_boxes_file=path, box_missing_policy="drop")
    items = source.resolve(frame, 1)
    assert set(frame[STUDY_ID]) - {i.study_id for i in items.items} == {first[STUDY_ID]}, "never replaced by the mask"
    row = items.audit[items.audit[STUDY_ID].astype(str) == first[STUDY_ID]].iloc[0]
    assert (row["status"], row["action"]) == ("missing_box", "drop")
    sidecar = Path(first[IMAGE_ROOT]) / "_conversion" / f"{first[SERIES_UIDS][0]}.json"
    text = sidecar.read_text(encoding="utf-8")
    sidecar.unlink()
    try:
        source, frame = _source(world)
        with pytest.raises(BoxPolicyError, match="missing_slice_order"):
            source.resolve(frame, 1)
    finally:
        sidecar.write_text(text, encoding="utf-8")


def test_two_studies_of_one_patient_are_ambiguous(world):
    source, frame = _source(world)
    row = frame[frame[COLLECTION] == "DUKE"].head(1)
    twice = pd.concat([row, row.assign(**{STUDY_ID: "other"})], ignore_index=True)
    with pytest.raises(BoxPolicyError, match="ambiguous"):
        source.resolve(twice, 1)


def test_duke_mask_problems_do_not_matter_with_boxes(world, tmp_path):
    """No Duke mask at all: the box run does not read them, the mask run fails."""
    manifest = pd.read_csv(world["mask_manifest_file"], dtype=str, keep_default_na=False)
    manifest = manifest[~manifest[STUDY_ID].isin(world["duke_rows"][STUDY_ID])]
    manifest.to_csv(tmp_path / "m.csv", index=False)
    source, frame = _source(world, mask_manifest_file=str(tmp_path / "m.csv"))
    assert len(source.resolve(frame, 1).items) == len(frame)
    source, frame = _source(world, mask_manifest_file=str(tmp_path / "m.csv"), duke_lesion_source="mask",
                            annotation_boxes_file=None)
    with pytest.raises(Exception, match="missing"):
        source.resolve(frame, 1)


def test_2d_box_takes_the_middle_slice():
    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    volume = np.broadcast_to(np.arange(20, dtype=np.float32), (24, 24, 20)).copy()
    roi = np.zeros((24, 24, 20), bool)
    roi[8:14, 9:15, 4:13] = True                       # middle slice 8 -> z = 16 mm
    settings = PooledInputSettings(image_dim="2d", size=(12, 10), spacing=2.0, slices=3, slice_selection="mask_max_area")
    _, a = build_crop([(volume, affine)] * 3, roi, affine, settings, roi_is_box=True)
    assert a[2, 3] == 14 and a[2, 2] == 2               # slices at 14, 16, 18 mm
    _, b = build_crop([(volume, affine)] * 3, roi, affine, settings)
    assert b[2, 3] != a[2, 3]                          # argmax of equal areas would be an edge slice


def test_source_survives_pickling_for_workers(world):
    source, frame = _source(world)
    item = source.resolve(frame[frame[COLLECTION] == "DUKE"].head(1), 1).items[0]
    clone, twin = pickle.loads(pickle.dumps((source, item)))
    np.testing.assert_array_equal(clone.load(twin), source.load(item))


@pytest.mark.parametrize("overrides, message", [
    ({"annotation_boxes_file": None}, "annotation_boxes_file"),
    ({"box_convention": "legacy"}, "box_convention=tcia"),
    ({"box_missing_policy": "full_image"}, "error or drop"),
    ({"collection_filter": "ISPY2,UCSF_SAGITTAL"}, "DUKE rows"),
    ({"seg_loss_weight": "0.2"}, "seg_loss_weight"),
    ({"box_mode": "roi_crop"}, "box_mode"),
    ({"cohort_profile": "duke", "mama_mia_cohort_file": None, "tcga_cohort_file": None, "split_scheme": "per_run"},
     "cohort_profile=pooled"),
])
def test_rules(world, overrides, message):
    with pytest.raises(schema.ConfigError, match=message):
        world_cfg(world, **{"duke_lesion_source": BOX_SOURCE, "annotation_boxes_file": world["boxes"], **overrides})


def test_frozen_feature_models_refuse_boxes(world):
    with pytest.raises(schema.ConfigError, match="duke_lesion_source"):
        world_cfg(world, **{**feature_overrides(world, "feature_lr"), "duke_lesion_source": BOX_SOURCE,
                            "annotation_boxes_file": world["boxes"]})


def test_identity_and_required_input(world):
    plain = world_cfg(world)
    boxed = world_cfg(world, duke_lesion_source=BOX_SOURCE, annotation_boxes_file=world["boxes"])
    dropped = world_cfg(world, duke_lesion_source=BOX_SOURCE, annotation_boxes_file=world["boxes"],
                        box_missing_policy="drop")
    keys = {"duke_lesion_source", "box_convention", "box_missing_policy"}
    assert not keys & set(schema.train_identity(plain)) and keys <= set(schema.train_identity(boxed))
    assert len({schema.train_id(c) for c in (plain, boxed, dropped)}) == 3
    assert cli._input_fingerprints(boxed)["annotation_boxes_file"].startswith("sha256:")
    assert "annotation_boxes_file" in cli.required_inputs(boxed)
    assert "annotation_boxes_file" not in cli.required_inputs(plain)
