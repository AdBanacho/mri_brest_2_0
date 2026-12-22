"""Cache sharing/invalidation, lock fallback, and bounded memory of the image data path (small synthetic arrays)."""

from __future__ import annotations

import errno
import os
import shutil
import time
import types
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from mribreast.contracts import Geometry, ImageKey, MaskRecord
from mribreast.imaging import locking
from mribreast.imaging.boxes import BoxInput
from mribreast.imaging.boxes.dual import build_dual_stream
from mribreast.imaging.boxes.roi_crop import build_roi_crop
from mribreast.imaging.cache import (CACHE_SCHEMA_VERSION, VolumeCache, cache_key, cache_key_payload, load_entry,
                                     source_fingerprint)
from mribreast.imaging.datasets import ImageDataset, ItemBuilder, audit_copy
from mribreast.imaging.geometry import geometry_from_affine
from mribreast.imaging.loader import StudyVolumeLoader
from mribreast.imaging.masks.policies import MaskDecision, apply_mask_mode
from mribreast.imaging.settings import ImagingSettings

SHAPE = (12, 10, 6)
AFFINE = np.diag([0.7, 0.8, 2.0, 1.0])


def _write(path: Path, seed: int, shape=SHAPE) -> Path:
    data = np.random.default_rng(seed).normal(100, 20, shape).astype(np.int16)
    nib.save(nib.Nifti1Image(data, AFFINE), str(path))
    return path


def _study(root: Path, n: int = 3) -> list[str]:
    uids = [f"u{i}" for i in range(n)]
    for i, uid in enumerate(uids):
        _write(root / f"{uid}.nii.gz", i)
    return uids


# ----------------------------------------------------------------------------- keys / invalidation
def test_gzip_fingerprint_follows_content_not_mtime_or_location(tmp_path):
    source = _write(tmp_path / "a.nii.gz", 0)
    copy_dir = tmp_path / "copy"
    copy_dir.mkdir()
    copy = copy_dir / "a.nii.gz"
    shutil.copyfile(source, copy)                       # new mtime, other directory (e.g. restored scratch)
    os.utime(copy, (time.time() + 1000, time.time() + 1000))
    assert source_fingerprint(source) == source_fingerprint(copy)
    assert "mtime_ns" not in source_fingerprint(source)
    _write(copy, 1)                                       # different voxels -> different key
    assert source_fingerprint(source) != source_fingerprint(copy)


def test_uncompressed_source_fingerprint_keeps_mtime(tmp_path):
    source = _write(tmp_path / "a.nii", 0)
    before = source_fingerprint(source)
    os.utime(source, (time.time() + 1000, time.time() + 1000))
    assert "mtime_ns" in before and source_fingerprint(source) != before


def test_target_entries_are_shared_by_configs_that_differ_only_in_model_inputs(tmp_path):
    """box_mode / margins / phase_count do not enter the key: one prepared entry per (series, target)."""
    uids = _study(tmp_path)
    prepared = tmp_path / "prep"
    for channels in (3, 4):                               # phase_count 3 vs 4 (zero-padded channel)
        StudyVolumeLoader(tmp_path, subtraction_mode="none", channels=channels, target_size=(6, 5, 3),
                          prepared_root=prepared).load(uids)
    entries = sorted(prepared.rglob("*.npz"))
    assert len(entries) == 3
    data, affine = load_entry(entries[0])
    assert data.dtype == np.float32 and data.shape == (6, 5, 3) and affine.shape == (4, 4)
    with np.load(entries[0]) as archive:                  # uncompressed: members are stored, not deflated
        assert int(archive["version"]) == CACHE_SCHEMA_VERSION
    import zipfile
    with zipfile.ZipFile(entries[0]) as archive:
        assert {info.compress_type for info in archive.infolist()} == {zipfile.ZIP_STORED}
    # the warm-up builds exactly these entries and nothing more
    loader = StudyVolumeLoader(tmp_path, subtraction_mode="none", channels=3, target_size=(6, 5, 3),
                               prepared_root=prepared)
    assert loader.warm(uids) == 0
    assert StudyVolumeLoader(tmp_path, subtraction_mode="none", channels=3, target_size=(4, 4, 2),
                             prepared_root=prepared).warm(uids) == 3


def test_native_grid_is_not_cached_and_crop_equals_full_load(tmp_path):
    uids = _study(tmp_path)
    prepared, subtraction = tmp_path / "prep", tmp_path / "sub"
    for mode, channels in (("none", 4), ("consecutive", 2)):
        loader = StudyVolumeLoader(tmp_path, subtraction_mode=mode, channels=channels, target_size=None,
                                   prepared_root=prepared, subtraction_root=subtraction)
        full = loader.load(uids)
        starts, ends = (2, 1, 1), (9, 7, 5)
        crop = loader.load(uids, crop=(starts, ends))
        region = (slice(None),) + tuple(slice(a, b) for a, b in zip(starts, ends))
        np.testing.assert_array_equal(crop.data, full.data[region])
        assert crop.data.flags.c_contiguous and crop.data.dtype == np.float32
        # the crop's affine maps its voxel 0 to the full volume's voxel `starts`
        np.testing.assert_allclose(crop.affine @ [0, 0, 0, 1], full.affine @ [*starts, 1])
        assert loader.spatial_shape(uids) == SHAPE
        with pytest.raises(ValueError, match="outside grid"):
            loader.load(uids, crop=((0, 0, 0), (13, 10, 6)))
    assert not prepared.exists() and not subtraction.exists()     # native volumes never written to disk


def test_stale_temp_files_of_killed_builders_are_removed(tmp_path):
    source = _write(tmp_path / "s.nii.gz", 0)
    cache = VolumeCache(tmp_path / "cache")
    payload = cache_key_payload("phase", [("uid", source)], {"t": 1})
    path = cache.entry_path("phase", cache_key(payload))
    path.parent.mkdir(parents=True)
    stale = path.parent / f".{path.stem}.dead.npz"
    fresh = path.parent / f".{path.stem}.live.npz"
    other = path.parent / ".otherkey.dead.npz"
    for leftover in (stale, fresh, other):
        leftover.write_bytes(b"partial")
    old = time.time() - 2 * 3600
    os.utime(stale, (old, old))
    os.utime(other, (old, old))
    cache.get_or_build("phase", payload, lambda: (np.ones((2, 2, 2), np.float32), np.eye(4)))
    assert not stale.exists() and fresh.exists() and other.exists()


def test_lock_degrades_to_atomic_publish_when_flock_is_unsupported(tmp_path, monkeypatch):
    def flock(fd, op):
        if op != fake.LOCK_UN:
            raise OSError(errno.ENOSYS, "Function not implemented")

    fake = types.SimpleNamespace(LOCK_SH=1, LOCK_EX=2, LOCK_UN=8, flock=flock)
    monkeypatch.setattr(locking, "fcntl", fake)
    monkeypatch.setattr(locking, "_warned_unsupported", set())
    source = _write(tmp_path / "s.nii.gz", 0)
    cache = VolumeCache(tmp_path / "cache")
    payload = cache_key_payload("phase", [("uid", source)], {})
    with pytest.warns(RuntimeWarning, match="file locks are not supported"):
        first = cache.get_or_build("phase", payload, lambda: (np.full((2, 2, 2), 5, np.float32), np.eye(4)))
    second = cache.get_or_build("phase", payload, lambda: pytest.fail("rebuilt"))
    assert first.built and not second.built and float(second.data.sum()) == 40.0

    def broken(fd, op):
        raise OSError(errno.EBADF, "bad file descriptor")

    monkeypatch.setattr(fake, "flock", broken)
    with pytest.raises(OSError, match="bad file descriptor"):        # real errors still surface
        cache.get_or_build("phase", payload, lambda: (np.zeros((2, 2, 2), np.float32), np.eye(4)))


# ----------------------------------------------------------------------------- memory
class _OwningProvider:
    """Plain MaskRecord provider (owns its voxels, like external providers)."""

    def __init__(self, root: Path):
        self.root = root
        self.calls = 0

    def get(self, key: ImageKey, fold=None):
        self.calls += 1
        mask = np.zeros(SHAPE, np.int64)
        mask[3:6, 2:5, 1:3] = 1
        return MaskRecord(key=key, array=mask, geometry=geometry_from_affine(SHAPE, AFFINE),
                          class_codes={0: "background", 1: "lesion"}, source="manual", fingerprint="f")

    def describe(self):
        return {}


def _frame(n: int, uids: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"patient_id": [f"p{i}" for i in range(n)], "study_id": [f"s{i}" for i in range(n)],
                         "label": [i % 2 for i in range(n)], "series_uids": ["|".join(uids)] * n})


@pytest.mark.parametrize("dim", ["3d", "2d"])
def test_item_tables_do_not_keep_mask_voxels(tmp_path, dim):
    uids = _study(tmp_path)
    s = ImagingSettings(image_dim=dim, image_root=str(tmp_path), phase_count=3, target_size=(6, 5, 3),
                        mask_mode="mask_channel", slice_selection="mask_max_area" if dim == "2d" else "center",
                        slices_per_study=2)
    table = ItemBuilder(s, _OwningProvider(tmp_path), None).build(_frame(5, uids), None)
    assert table.decisions and len(table.items)
    assert sum(np.asarray(d.record.array).nbytes for d in table.decisions) == 0
    audit = pd.DataFrame([d.audit_row() for d in table.decisions])
    assert set(audit["fingerprint"]) == {"f"} and set(audit["status"]) == {"ok"}


def test_audit_copy_keeps_metadata_and_leaves_lazy_records_alone():
    key = ImageKey("p", "s", "u", "")
    record = MaskRecord(key=key, array=np.ones((4, 4), np.int64), geometry=Geometry(shape=(4, 4)),
                        class_codes={0: "b", 1: "l"}, source="manual", model_id="m", fingerprint="x")
    decision = MaskDecision(key, "ok", "use", record, "", "mask_mode")
    light = audit_copy(decision)
    assert light.audit_row() == decision.audit_row() and light.record.array.size == 0
    assert decision.record.array.size == 16                                 # the original is untouched

    class Lazy(MaskRecord):
        @property
        def array(self):  # type: ignore[override]
            raise AssertionError("audit_copy must not decode a lazy record")

    lazy = MaskDecision(key, "ok", "use", object.__new__(Lazy), "", "mask_mode")
    assert audit_copy(lazy) is lazy


def _native(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(2,) + SHAPE).astype(np.float32)


@pytest.mark.parametrize("builder", ["roi_crop", "dual_stream"])
def test_box_builders_load_only_the_crop_and_match_the_full_path(builder):
    native = _native()
    box = ((3, 2, 1), (7, 6, 4))
    s = ImagingSettings(box_mode=builder, target_size=(6, 6, 4), box_local_size=(4, 4, 2), box_margin=0.25)
    target = np.zeros((2, 6, 6, 4), np.float32)
    full = BoxInput(target=target, native=lambda: native, box=box, source_shape=SHAPE)
    requested: list = []

    def crop(starts, ends):
        requested.append((tuple(starts), tuple(ends)))
        return native[(slice(None),) + tuple(slice(a, b) for a, b in zip(starts, ends))].copy()

    lazy = BoxInput(target=lambda: target, native=lambda: pytest.fail("full native volume loaded"), box=box,
                    source_shape=SHAPE, native_shape=lambda: SHAPE, native_crop=crop)
    run = build_roi_crop if builder == "roi_crop" else build_dual_stream
    log_full, log_lazy = [], []
    a, b = run(full, s, log_full), run(lazy, s, log_lazy)
    for x, y in zip(a if isinstance(a, tuple) else (a,), b if isinstance(b, tuple) else (b,)):
        np.testing.assert_array_equal(x, y)
    assert log_full == log_lazy and len(requested) == 1


def test_roi_crop_fallback_and_target_are_lazy():
    calls = []
    s = ImagingSettings(box_mode="roi_crop", target_size=(6, 6, 4))
    native = _native()
    ctx = BoxInput(target=lambda: calls.append("target") or np.ones((2, 6, 6, 4), np.float32), native=lambda: native,
                   box=((3, 2, 1), (7, 6, 4)), source_shape=SHAPE)
    build_roi_crop(ctx, s)
    assert calls == []                                    # a box crop never reads the target-size volume
    ctx.box, ctx.source_shape = None, None
    assert build_roi_crop(ctx, s).shape == (2, 6, 6, 4) and calls == ["target"]


def test_3d_mask_roi_crop_precrop_matches_full_native_path(tmp_path):
    uids = _study(tmp_path, 2)
    provider = _OwningProvider(tmp_path)
    s = ImagingSettings(image_root=str(tmp_path), phase_count=2, target_size=(6, 5, 3), mask_mode="roi_crop",
                        roi_margin=0.5)
    table = ItemBuilder(s, provider, None).build(_frame(1, uids), None)
    ds = ImageDataset(table.items, s, channels=2, provider=provider)
    out = ds.load_item(0)
    native = StudyVolumeLoader(tmp_path, subtraction_mode="none", channels=2, target_size=None).load(uids)
    expected = apply_mask_mode(native.data, provider.get(ImageKey("p0", "s0", uids[0], "")).array, "roi_crop",
                               roi_classes=(1,), margin=0.5, out_size=(6, 5, 3))
    np.testing.assert_array_equal(out, expected)


def test_3d_dataset_does_not_memoise_studies(tmp_path):
    uids = _study(tmp_path, 2)
    s = ImagingSettings(image_root=str(tmp_path), phase_count=2, target_size=(6, 5, 3),
                        prepared_root=str(tmp_path / "prep"))
    table = ItemBuilder(s, None, None).build(_frame(3, uids), None)
    ds = ImageDataset(table.items, s, channels=2)
    for index in range(len(ds)):
        ds.load_item(index)
    assert ds._last is None
