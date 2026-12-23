"""Pooled crop input (channel_set=dce4): per-study roots, phase order, geometry, scaling, mixed masks, filters."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mribreast import cli
from mribreast.contracts import COLLECTION, IMAGE_ROOT, PATIENT_ID, SERIES_UIDS, STUDY_ID
from mribreast.data.pooled import PooledCohortError, read_phase_records
from mribreast.imaging.masks.local import LocalFileMaskProvider
from mribreast.imaging.masks.policies import MaskPolicyError
from mribreast.imaging.pooled_input import (PooledInputSettings, PooledStudyInput, augment_light, build_crop,
                                            dce4_channels, lesion_window, pooled_settings_from_cfg, sample_grid)
from tests.pooled_world import AXIAL, SAGITTAL, _affine, world_cfg, write_world


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return write_world(tmp_path_factory.mktemp("pooled_input"))


def _source(world, **overrides) -> tuple[PooledStudyInput, pd.DataFrame]:
    cfg = world_cfg(world, **overrides)
    return PooledStudyInput(pooled_settings_from_cfg(cfg), cli.build_mask_provider(cfg)), cli.build_cohort(cfg).frame


# ------------------------------------------------------------------------------------------------- cohort rows
def test_series_are_pre_early_late_and_roots_are_per_study(world):
    time = cli.build_cohort(world_cfg(world)).frame.set_index(PATIENT_ID)
    index = cli.build_cohort(world_cfg(world, phase_selection="index")).frame.set_index(PATIENT_ID)
    ispy2 = "ISPY2_100001"
    assert time.loc[ispy2, SERIES_UIDS] == tuple(f"{ispy2}-ph{k}" for k in (0, 2, 5))
    assert index.loc[ispy2, SERIES_UIDS] == tuple(f"{ispy2}-ph{k}" for k in (0, 1, 2))
    nact = time.loc["NACT_01", SERIES_UIDS]
    assert nact[1] == nact[2] != nact[0]                              # two-phase study: early == late is allowed
    roots = time.groupby(COLLECTION)[IMAGE_ROOT].unique()
    assert roots["DUKE"][0].endswith("duke_images") and roots["ISPY1"][0].endswith("nifti")
    assert roots["DUKE"][0] != roots["ISPY2"][0] != roots["TCGA"][0]
    source, frame = _source(world)
    for item in source.resolve(frame, 1).items:
        row = frame.set_index(STUDY_ID).loc[item.study_id]
        assert all(str(p).startswith(row[IMAGE_ROOT]) for p in item.paths)
        assert [p.replace("\\", "/").rsplit("/", 1)[1][:-7] for p in item.paths] == list(row[SERIES_UIDS])


def test_study_without_phase_record_is_audited(world, tmp_path):
    records = pd.read_csv(world["phase_records_file"], dtype=str)
    records[records[PATIENT_ID] != "ISPY1_1001"].to_csv(tmp_path / "r.csv", index=False)
    table = cli.build_cohort(world_cfg(world, phase_records_file=str(tmp_path / "r.csv")))
    assert "ISPY1_1001" not in set(table.frame[PATIENT_ID])
    assert table.audit.loc[table.audit[PATIENT_ID] == "ISPY1_1001", "reason"].tolist() == ["no_phase_record"]
    pd.concat([records, records.iloc[[0]]]).to_csv(tmp_path / "dup.csv", index=False)
    with pytest.raises(PooledCohortError, match="duplicate study"):
        read_phase_records(tmp_path / "dup.csv")
    records.assign(early_series=records["pre_series"]).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(PooledCohortError, match="no pre/early/late"):
        read_phase_records(tmp_path / "bad.csv")


# ------------------------------------------------------------------------------------------------- geometry
def _settings(**kw):
    return PooledInputSettings(**{"size": (16, 16, 16), "spacing": 2.0, **kw})


@pytest.mark.parametrize("matrix", [AXIAL, SAGITTAL], ids=["axial", "sagittal"])
def test_crop_has_the_same_patient_axes_for_every_plane(matrix):
    """A bright block left-posterior-superior of the lesion lands at high indices of all three axes."""
    affine = _affine(matrix, np.array([10.0, -5.0, 3.0]))
    shape = (20, 18, 12)
    world = np.stack(np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"), -1) @ affine[:3, :3].T + affine[:3, 3]
    offset = world - np.array([10.0, -5.0, 3.0])
    roi = np.abs(offset).max(axis=-1) < 4
    pre = np.random.default_rng(0).normal(100, 1, shape).astype(np.float32)
    early = pre + 300.0 * ((offset[..., 0] < -5) & (offset[..., 1] < -5) & (offset[..., 2] > 5))
    data, out_affine = build_crop([(pre, affine), (early, affine), (pre, affine)], roi, affine, _settings())
    assert data.shape == (5, 16, 16, 16) and data.dtype == np.float32
    peak = np.argwhere(data[1] > data[1].max() / 2).mean(axis=0)
    assert (peak > 9).all()
    centre = out_affine @ np.array([7.5, 7.5, 7.5, 1.0])
    np.testing.assert_allclose(centre[:3], lesion_window(roi, affine, (32, 32, 32))[0], atol=1e-6)
    assert np.diag(out_affine)[:3].tolist() == [-2.0, -2.0, 2.0]
    assert data[4, 7:9, 7:9, 7:9].all() and set(np.unique(data[4])) == {0.0, 1.0}


def test_sample_grid_reads_exact_values_and_zero_outside():
    volume = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    out = sample_grid(volume, np.eye(4), np.array([-3.0, 1, 2]), np.array([0.0, 4]), np.array([2.5]))
    assert (out[0] == 0).all()
    np.testing.assert_allclose(out[1, 1, 0], volume[1, 4, 2:4].mean())


def test_phases_on_different_grids_are_aligned():
    fine = _affine(AXIAL, np.zeros(3))
    coarse = fine.copy()
    coarse[:3, :3] *= 1.5
    def ramp(a):
        ijk = np.stack(np.meshgrid(*(np.arange(n) for n in (20, 18, 12)), indexing="ij"), -1)
        return ((ijk @ a[:3, :3].T + a[:3, 3])[..., 0] + 200).astype(np.float32)
    coarse[:3, 3] = -coarse[:3, :3] @ ((np.array([20, 18, 12]) - 1) / 2)
    roi = np.zeros((20, 18, 12), bool)
    roi[9:11, 8:10, 5:7] = True
    data, _ = build_crop([(ramp(fine), fine), (ramp(coarse), coarse), (ramp(fine), fine)], roi, fine,
                         _settings(size=(8, 8, 4)))
    np.testing.assert_allclose(data[0], data[1], atol=1e-4)


def test_channels_use_pre_contrast_scale_and_safe_division():
    pre = np.array([[0.0, 50.0, 100.0]])
    early = np.array([[10.0, 100.0, 100.0]])
    out = dce4_channels(pre, early, early, (0.0, 100.0))
    np.testing.assert_allclose(out[0], [[0, 0.5, 1.0]])
    np.testing.assert_allclose(out[1], [[0.1, 1.0, 1.0]], rtol=1e-6)
    np.testing.assert_allclose(out[3], [[2.0, 1.0, 0.0]], rtol=1e-6)     # 10 / max(0, 5 % of p99)
    assert np.isfinite(dce4_channels(np.zeros((1, 2)), np.ones((1, 2)) * 1e6, np.ones((1, 2)), (0.0, 1.0))).all()


def test_multifocal_lesion_larger_than_the_window_centres_on_the_largest_part():
    roi = np.zeros((40, 10, 10), bool)
    roi[2:4, 4:6, 4:6] = True
    roi[30:36, 3:7, 3:7] = True
    centre, low, high = lesion_window(roi, np.eye(4), (16, 16, 16))
    np.testing.assert_allclose(centre, [32.5, 4.5, 4.5])
    assert low[0] == 2 and high[0] == 35
    np.testing.assert_allclose(lesion_window(roi, np.eye(4), (64, 64, 64))[0][0], 18.5)


def test_2d_slices_max_area_and_spread():
    affine = np.eye(4)
    z = np.arange(20)
    radius = np.clip(6 - np.abs(z - 13), 0, None)          # widest slice at z = 13, lesion z = 8..18
    x, y = np.meshgrid(np.arange(24), np.arange(24), indexing="ij")
    roi = (np.abs(x[..., None] - 12) < radius) & (np.abs(y[..., None] - 12) < radius)
    volume = np.broadcast_to(z.astype(np.float32), (24, 24, 20)).copy()
    args = dict(image_dim="2d", size=(12, 10), spacing=1.0, slices=3)
    data, a = build_crop([(volume, affine)] * 3, roi, affine, PooledInputSettings(slice_selection="mask_max_area", **args))
    assert data.shape == (5, 12, 10, 3)
    assert a[2, 3] == 12 and data[4, ..., 1].sum() >= data[4, ..., 0].sum()
    spread, a = build_crop([(volume, affine)] * 3, roi, affine, PooledInputSettings(slice_selection="mask_all", **args))
    assert np.all(spread[4].sum(axis=(0, 1)) > 0) and spread.shape == data.shape


# ------------------------------------------------------------------------------------------------- masks
def test_mixed_masks_and_filters(world):
    source, frame = _source(world)
    items = source.resolve(frame, 1)
    assert len(items.items) == len(frame) and {i.mask_source for i in items.items} == {"manual", "predicted"}
    with pytest.raises(MaskPolicyError, match="source_mismatch"):
        s, f = _source(world, mask_kind="manual")
        s.resolve(f, 1)
    source, frame = _source(world, mask_origin_filter="expert_mama_mia,tcga_lesion", mask_missing_policy="drop")
    kept = source.resolve(frame, 1)
    assert {i.mask_source for i in kept.items} == {"manual"} and len(kept.items) < len(frame)
    assert (kept.audit["action"] == "drop").sum() == len(frame) - len(kept.items)
    manifest = pd.read_csv(world["mask_manifest_file"], dtype=str, keep_default_na=False)
    flagged = set(manifest.loc[manifest["qc_flag"] == "1", STUDY_ID]) & set(frame[STUDY_ID])
    source, frame = _source(world, mask_qc_filter="unflagged", mask_missing_policy="drop")
    dropped = set(frame[STUDY_ID]) - {i.study_id for i in source.resolve(frame, 1).items}
    assert dropped == flagged and flagged
    with pytest.raises(ValueError, match="no mask left"):
        LocalFileMaskProvider(world["mask_manifest_file"], origins=("expert_duke_mapped",))


def test_mask_of_another_patient_is_rejected(world, tmp_path):
    manifest = pd.read_csv(world["mask_manifest_file"], dtype=str, keep_default_na=False)
    manifest.loc[manifest[PATIENT_ID] == "ISPY1_1001", PATIENT_ID] = "ISPY1_9999"
    manifest.to_csv(tmp_path / "m.csv", index=False)
    source, frame = _source(world, mask_manifest_file=str(tmp_path / "m.csv"))
    with pytest.raises(ValueError, match="ISPY1_9999"):
        source.resolve(frame, 1)
    # the source spelling of the same patient is accepted
    manifest.loc[manifest[PATIENT_ID] == "ISPY1_9999", PATIENT_ID] = "ISPY1-1001"
    manifest.to_csv(tmp_path / "m2.csv", index=False)
    source, frame = _source(world, mask_manifest_file=str(tmp_path / "m2.csv"))
    assert len(source.resolve(frame, 1).items) == len(frame)


def test_cache_reuse_and_key(world, tmp_path):
    source, frame = _source(world, prepared_root=str(tmp_path / "a"))
    item = source.resolve(frame, 1).items[0]
    first = source.load(item)
    entries = list((tmp_path / "a" / "dce4").rglob("*.npz"))
    assert len(entries) == 1
    np.testing.assert_array_equal(source.load(item), first)
    assert len(list((tmp_path / "a" / "dce4").rglob("*.npz"))) == 1
    other, _ = _source(world, prepared_root=str(tmp_path / "a"), crop_spacing="1.0")
    assert other.resolve(frame, 1).items[0].payload != item.payload


def test_light_augmentation_moves_mask_with_image():
    data = np.random.default_rng(0).random((5, 6, 6, 6)).astype(np.float32)
    data[4] = data[0] > 0.5
    out = augment_light(data, np.random.default_rng(3), (1, 2, 3))
    scale = out[0].sum() / data[0].sum()
    np.testing.assert_array_equal(out[4], (out[0] / scale > 0.5).astype(np.float32))
    assert 0.9 <= scale <= 1.1 and not np.shares_memory(out, data)
    np.testing.assert_allclose(np.sort(out[3].ravel()), np.sort(data[3].ravel()))    # enhancement is not rescaled
